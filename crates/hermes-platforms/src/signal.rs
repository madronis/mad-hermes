//! Signal messenger adapter backed by the signal-cli REST API.
//!
//! [`SignalAdapter`] parses signal-cli envelopes and sends text through the
//! REST bridge's `POST /v2/send` route:
//!
//! - the bridge base URL is validated with [`SsrfPolicy::validate_url`]
//!   (HTTPS by default; loopback HTTP only with the explicit private-target
//!   test flag), then resolved and address-pinned for every send batch;
//! - the registered account, direct recipients, and group targets are
//!   validated strictly, so malformed numbers, traversal-shaped group ids,
//!   and control characters never reach a request body;
//! - an optional bearer or basic credential is held in [`zeroize::Zeroizing`] buffers
//!   and never appears in [`Debug`] output or bounded error previews;
//! - long bodies are chunked at 8000 characters, bounded to 32 chunks, and
//!   accepted senders are admitted only through a [`hermes_security::PairingGate`];
//! - bounded REST receive batches and incremental SSE polling reuse the same
//!   validated, address-pinned destination and pairing-gated envelope parser,
//!   deduplicate deliveries through a bounded replay cache keyed on the same
//!   deterministic event id the webhook parser derives, and resume a poll
//!   from a validated `Last-Event-ID` cursor without dropping messages that
//!   were already parsed when the duration limit expired.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::adapter::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use async_trait::async_trait;
use base64::Engine as _;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::{ACCEPT, AUTHORIZATION, HeaderName, HeaderValue};
use serde_json::Value;
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_ERROR_BODY_BYTES, PairingAuth, pinned_http_client, read_error_body_bounded,
    resolve_and_validate, sanitize_url_error, scrub_error_preview, scrub_url_for_debug,
    strip_error_control_sequences, validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const SIGNAL_PLATFORM: &str = "signal";

/// Maximum UTF-8 characters per outbound Signal text chunk.
pub const SIGNAL_MAX_MESSAGE_CHARS: usize = 8_000;

/// Maximum Signal group identifier length in bytes.
pub const SIGNAL_MAX_GROUP_ID_BYTES: usize = 256;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum accepted sender-identity length, in characters.
const MAX_SENDER_CHARS: usize = 256;

/// Maximum bytes returned by one REST receive response.
const SIGNAL_MAX_RECEIVE_BODY_BYTES: usize = 2 * 1024 * 1024;

/// Maximum envelopes accepted from one REST receive response or SSE poll.
const SIGNAL_MAX_RECEIVE_BATCH: usize = 128;

/// Maximum bytes in one SSE line, excluding its line ending.
pub const SIGNAL_SSE_MAX_LINE_BYTES: usize = 64 * 1024;

/// Maximum bytes in the joined data payload of one SSE event.
pub const SIGNAL_SSE_MAX_EVENT_BYTES: usize = 256 * 1024;

/// Maximum unconsumed bytes retained by the SSE parser.
pub const SIGNAL_SSE_MAX_BUFFERED_BYTES: usize = 512 * 1024;

/// Maximum raw bytes read during one bounded SSE poll.
const SIGNAL_SSE_MAX_READ_BYTES: usize = 4 * 1024 * 1024;

/// Maximum duration of one bounded SSE poll.
const SIGNAL_SSE_MAX_DURATION: Duration = Duration::from_secs(30);

/// Maximum length of one `Last-Event-ID` cursor value, in bytes.
pub const SIGNAL_SSE_MAX_ID_BYTES: usize = 256;

/// Replay-cache entry lifetime, in seconds: the redelivery window a
/// reconnecting or retrying bridge can span before a repeated event id is
/// treated as fresh again.
const SIGNAL_REPLAY_TTL_SECS: i64 = 600;

/// Maximum replay-cache entries before the oldest are evicted.
const SIGNAL_MAX_REPLAY_CACHE_ENTRIES: usize = 4_096;

/// One complete event produced by [`SignalSseParser`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SignalSseEvent {
    /// Optional value supplied by the last `event` field.
    pub event_type: Option<String>,
    /// Data lines joined with a single newline, without a trailing newline.
    pub data: String,
    /// Optional value supplied by the last `id` field.
    pub id: Option<String>,
    /// Optional integer reconnection delay supplied by the last `retry` field.
    pub retry: Option<u64>,
}

/// Incremental, allocation-bounded parser for signal-cli Server-Sent Events.
///
/// Lines may end with `\n`, `\r\n`, or a standalone `\r`; a trailing `\r`
/// waits for one more byte so it can pair with a `\n` that opens the next
/// chunk, and a single leading UTF-8 BOM is stripped once at stream start.
/// Complete events are buffered as soon as their terminating blank line is
/// observed and can be taken one at a time with
/// [`SignalSseParser::next_event`], so a bounded consumer never has to
/// accept more events than it asked for. Consumed bytes are dropped by an
/// internal cursor that compacts only once it holds back half the buffer, so
/// line-dense chunks cost O(n) work instead of one shift per line. Invalid
/// UTF-8, oversized lines, oversized event data, and excess buffering fail
/// closed and poison the parser against subsequent input. An incomplete
/// event at EOF is discarded as required by the SSE protocol.
pub struct SignalSseParser {
    /// Buffered bytes, including those already consumed by `read_pos`.
    buffer: Vec<u8>,
    /// Index of the first unconsumed byte in `buffer`.
    read_pos: usize,
    /// Completed events not yet taken with [`SignalSseParser::next_event`].
    pending_events: VecDeque<SignalSseEvent>,
    event_type: Option<String>,
    data: String,
    has_data: bool,
    id: Option<String>,
    retry: Option<u64>,
    failed: bool,
    /// Whether the stream may still open with a UTF-8 BOM.
    at_stream_start: bool,
}

impl Default for SignalSseParser {
    fn default() -> Self {
        Self {
            buffer: Vec::new(),
            read_pos: 0,
            pending_events: VecDeque::new(),
            event_type: None,
            data: String::new(),
            has_data: false,
            id: None,
            retry: None,
            failed: false,
            at_stream_start: true,
        }
    }
}

impl SignalSseParser {
    /// Construct an empty incremental parser.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed an arbitrary byte fragment and return every newly completed event.
    pub fn push_chunk(&mut self, chunk: &[u8]) -> HermesResult<Vec<SignalSseEvent>> {
        self.push_chunk_bounded(chunk, usize::MAX)?;
        Ok(self.pending_events.drain(..).collect())
    }

    /// Feed one byte fragment, completing at most `max_pending` events.
    ///
    /// Parsing halts once `max_pending` events sit in the buffer; the
    /// unprocessed remainder stays buffered and resumes on the next feed once
    /// events have been taken with [`SignalSseParser::next_event`].
    pub fn push_chunk_bounded(&mut self, chunk: &[u8], max_pending: usize) -> HermesResult<()> {
        if self.failed {
            return Err(HermesError::Protocol(
                "signal SSE parser is in a failed state".to_owned(),
            ));
        }
        if let Err(error) = self.push_chunk_inner(chunk, max_pending) {
            self.failed = true;
            self.buffer.clear();
            self.read_pos = 0;
            self.pending_events.clear();
            self.reset_event();
            return Err(error);
        }
        Ok(())
    }

    /// Take the oldest completed event, when one is buffered.
    pub fn next_event(&mut self) -> Option<SignalSseEvent> {
        self.pending_events.pop_front()
    }

    /// Number of completed events buffered but not yet taken.
    #[must_use]
    pub fn pending_event_count(&self) -> usize {
        self.pending_events.len()
    }

    /// Finish the stream and discard any event without its terminating blank line.
    pub fn finish(&mut self) -> HermesResult<()> {
        if self.failed {
            return Err(HermesError::Protocol(
                "signal SSE parser is in a failed state".to_owned(),
            ));
        }
        let unconsumed = self.buffer.len() - self.read_pos;
        if unconsumed > SIGNAL_SSE_MAX_LINE_BYTES {
            self.failed = true;
            self.buffer.clear();
            self.read_pos = 0;
            self.pending_events.clear();
            self.reset_event();
            return Err(HermesError::Validation(format!(
                "signal SSE line exceeds {SIGNAL_SSE_MAX_LINE_BYTES} bytes"
            )));
        }
        self.buffer.clear();
        self.read_pos = 0;
        self.reset_event();
        Ok(())
    }

    fn push_chunk_inner(&mut self, chunk: &[u8], max_pending: usize) -> HermesResult<()> {
        let mut offset = 0_usize;
        loop {
            self.process_complete_lines(max_pending)?;
            if offset >= chunk.len() {
                return Ok(());
            }
            self.compact();
            let capacity = SIGNAL_SSE_MAX_BUFFERED_BYTES.saturating_sub(self.buffer.len());
            if capacity == 0 {
                return Err(HermesError::Validation(format!(
                    "signal SSE buffer exceeds {SIGNAL_SSE_MAX_BUFFERED_BYTES} bytes"
                )));
            }
            let take = capacity.min(chunk.len() - offset);
            self.buffer.extend_from_slice(&chunk[offset..offset + take]);
            offset += take;
            self.trim_stream_start_bom();
        }
    }

    /// Discard consumed bytes once they hold back half the buffer.
    ///
    /// Compaction runs only when the cursor passes half the buffer or the
    /// buffer is fully consumed, so a line-dense stream shifts each byte O(1)
    /// times instead of once per completed line.
    fn compact(&mut self) {
        if self.read_pos == 0 {
            return;
        }
        if self.read_pos == self.buffer.len() || self.read_pos >= self.buffer.len() / 2 {
            self.buffer.drain(..self.read_pos);
            self.read_pos = 0;
        }
    }

    /// Strip a single leading UTF-8 BOM at stream start.
    ///
    /// While the first bytes are a strict prefix of the BOM the parser waits
    /// for more input; any other leading byte ends the stream-start window.
    fn trim_stream_start_bom(&mut self) {
        const BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];
        if !self.at_stream_start {
            return;
        }
        if self.buffer.len() >= BOM.len() {
            if self.buffer.starts_with(&BOM) {
                self.buffer.drain(..BOM.len());
            }
            self.at_stream_start = false;
        } else if self.buffer[..] != BOM[..self.buffer.len()] {
            self.at_stream_start = false;
        }
    }

    /// Process complete buffered lines until `max_pending` events are buffered.
    fn process_complete_lines(&mut self, max_pending: usize) -> HermesResult<()> {
        while self.pending_events.len() < max_pending {
            let Some((line_end, next_pos)) = self.next_line_bounds()? else {
                return Ok(());
            };
            let line_start = self.read_pos;
            self.read_pos = next_pos;
            self.process_line(line_start, line_end)?;
        }
        Ok(())
    }

    /// Locate the next line plus the position after its terminator.
    ///
    /// Returns `Ok(None)` while no complete line is buffered; a trailing `\r`
    /// waits for one more byte so it can pair with a `\n` that opens the next
    /// chunk. Scanning fails closed once an unterminated line exceeds
    /// [`SIGNAL_SSE_MAX_LINE_BYTES`].
    fn next_line_bounds(&self) -> HermesResult<Option<(usize, usize)>> {
        let data = &self.buffer[self.read_pos..];
        for (index, byte) in data.iter().enumerate() {
            if index > SIGNAL_SSE_MAX_LINE_BYTES {
                return Err(HermesError::Validation(format!(
                    "signal SSE line exceeds {SIGNAL_SSE_MAX_LINE_BYTES} bytes"
                )));
            }
            match *byte {
                b'\n' => return Ok(Some((self.read_pos + index, self.read_pos + index + 1))),
                b'\r' => {
                    let absolute = self.read_pos + index;
                    if absolute + 1 == self.buffer.len() {
                        return Ok(None);
                    }
                    let after = if self.buffer[absolute + 1] == b'\n' {
                        absolute + 2
                    } else {
                        absolute + 1
                    };
                    return Ok(Some((absolute, after)));
                }
                _ => {}
            }
        }
        if data.len() > SIGNAL_SSE_MAX_LINE_BYTES {
            return Err(HermesError::Validation(format!(
                "signal SSE line exceeds {SIGNAL_SSE_MAX_LINE_BYTES} bytes"
            )));
        }
        Ok(None)
    }

    /// Handle one buffered line spanning `[start, end)`, terminator excluded.
    fn process_line(&mut self, start: usize, end: usize) -> HermesResult<()> {
        if start == end {
            self.dispatch_event();
            return Ok(());
        }
        if self.buffer[start] == b':' {
            return Ok(());
        }
        let colon = self.buffer[start..end]
            .iter()
            .position(|byte| *byte == b':')
            .map(|colon| start + colon);
        let (field_end, value_start) = match colon {
            Some(colon) => {
                let mut value_start = colon + 1;
                if value_start < end && self.buffer[value_start] == b' ' {
                    value_start += 1;
                }
                (colon, value_start)
            }
            None => (end, end),
        };
        let field = std::str::from_utf8(&self.buffer[start..field_end]).map_err(|_| {
            HermesError::Protocol("signal SSE field name is not valid UTF-8".to_owned())
        })?;
        match field {
            "data" => {
                let value = std::str::from_utf8(&self.buffer[value_start..end]).map_err(|_| {
                    HermesError::Protocol("signal SSE data is not valid UTF-8".to_owned())
                })?;
                let separator = usize::from(self.has_data);
                let next_len = self
                    .data
                    .len()
                    .saturating_add(separator)
                    .saturating_add(value.len());
                if next_len > SIGNAL_SSE_MAX_EVENT_BYTES {
                    return Err(HermesError::Validation(format!(
                        "signal SSE event data exceeds {SIGNAL_SSE_MAX_EVENT_BYTES} bytes"
                    )));
                }
                if self.has_data {
                    self.data.push('\n');
                }
                self.data.push_str(value);
                self.has_data = true;
            }
            "event" => {
                let value = std::str::from_utf8(&self.buffer[value_start..end]).map_err(|_| {
                    HermesError::Protocol("signal SSE event name is not valid UTF-8".to_owned())
                })?;
                self.event_type = Some(value.to_owned());
            }
            "id" => {
                let value = std::str::from_utf8(&self.buffer[value_start..end]).map_err(|_| {
                    HermesError::Protocol("signal SSE event id is not valid UTF-8".to_owned())
                })?;
                if !value.contains('\0') {
                    self.id = Some(value.to_owned());
                }
            }
            "retry" => {
                let digits = &self.buffer[value_start..end];
                if !digits.is_empty()
                    && digits.iter().all(u8::is_ascii_digit)
                    && let Ok(value) = std::str::from_utf8(digits)
                    && let Ok(retry) = value.parse::<u64>()
                {
                    self.retry = Some(retry);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn dispatch_event(&mut self) {
        if self.has_data {
            self.pending_events.push_back(SignalSseEvent {
                event_type: self.event_type.take(),
                data: std::mem::take(&mut self.data),
                id: self.id.take(),
                retry: self.retry.take(),
            });
        }
        self.reset_event();
    }

    fn reset_event(&mut self) {
        self.event_type = None;
        self.data.clear();
        self.has_data = false;
        self.id = None;
        self.retry = None;
    }
}

/// One authorized inbound Signal message with its replay identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SignalReceivedEnvelope {
    /// Deterministic replay-safe event id
    /// (`<sender>:<scope>:<kind>:<timestamp>`) shared with the module-level
    /// webhook parser.
    pub event_id: String,
    /// `id` field of the SSE frame that delivered the message, when present.
    pub sse_id: Option<String>,
    /// The authorized inbound message.
    pub message: InboundMessage,
}

/// One bounded receive or SSE poll batch.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SignalSseBatch {
    /// Deduplicated, authorized inbound envelopes in delivery order.
    pub envelopes: Vec<SignalReceivedEnvelope>,
    /// `id` field of the last fully processed SSE event, for the
    /// `Last-Event-ID` header of a later reconnecting poll.
    pub last_event_id: Option<String>,
}

/// Validate a caller-supplied `Last-Event-ID` cursor.
///
/// The value must be non-empty, at most [`SIGNAL_SSE_MAX_ID_BYTES`] bytes,
/// and free of control characters, so it can never inject header framing.
fn validate_last_event_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "signal SSE last event id must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > SIGNAL_SSE_MAX_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "signal SSE last event id must be at most {SIGNAL_SSE_MAX_ID_BYTES} bytes"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "signal SSE last event id must not contain control characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

// Delivered-event replay cache.
// ---------------------------------------------------------------------------

/// One recorded Signal replay-cache entry.
struct SignalReplayEntry {
    /// SHA-256 digest of one delivered event id.
    digest: [u8; 32],
    /// Unix second after which the entry expires.
    expires_at: i64,
}

/// Bounded, TTL-evicting replay cache for delivered Signal event ids.
///
/// Entries are recorded only after a message passes the pairing gate, so
/// unauthorized senders cannot fill the cache. The cache is shared through
/// an [`Arc`] so [`SignalAdapter`] stays [`Clone`], it is bounded to
/// [`SIGNAL_MAX_REPLAY_CACHE_ENTRIES`] entries with a
/// [`SIGNAL_REPLAY_TTL_SECS`] lifetime, and it is keyed by the digest of the
/// deterministic event id, so a reconnecting or retrying receive against a
/// replaying bridge never delivers one paired-sender message twice.
#[derive(Clone)]
struct SignalReplayCache {
    state: Arc<Mutex<Vec<SignalReplayEntry>>>,
    ttl_secs: i64,
    max_entries: usize,
}

impl SignalReplayCache {
    /// Construct an empty cache with the shared TTL and entry cap.
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(Vec::new())),
            ttl_secs: SIGNAL_REPLAY_TTL_SECS,
            max_entries: SIGNAL_MAX_REPLAY_CACHE_ENTRIES,
        }
    }

    /// Lock the entries, recovering from lock poisoning.
    fn locked_entries(&self) -> std::sync::MutexGuard<'_, Vec<SignalReplayEntry>> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Whether an event id is fresh, recording it when it is.
    fn check_and_record(&self, event_id: &str) -> bool {
        let digest = replay_event_digest(event_id);
        let now_secs = OffsetDateTime::now_utc().unix_timestamp();
        let mut entries = self.locked_entries();
        entries.retain(|entry| entry.expires_at > now_secs);
        if entries.iter().any(|entry| entry.digest == digest) {
            return false;
        }
        entries.push(SignalReplayEntry {
            digest,
            expires_at: now_secs.saturating_add(self.ttl_secs),
        });
        let overflow = entries.len().saturating_sub(self.max_entries);
        entries.drain(..overflow);
        true
    }
}

/// Digest one deterministic event id for replay recording.
fn replay_event_digest(event_id: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(event_id.as_bytes());
    let digest = hasher.finalize();
    let mut output = [0_u8; 32];
    output.copy_from_slice(digest.as_slice());
    output
}

/// Optional authentication for a signal-cli REST bridge.
#[derive(Clone)]
enum SignalAuth {
    /// No authentication header.
    None,
    /// `Authorization: Bearer <token>`.
    Bearer(Zeroizing<String>),
    /// `Authorization: Basic <base64(username:password)>`.
    Basic {
        /// Basic-auth username.
        username: String,
        /// Basic-auth password held in a zeroizing buffer.
        password: Zeroizing<String>,
    },
}

impl SignalAuth {
    /// Validate that the configured credential can form a safe header.
    fn validate(&self) -> HermesResult<()> {
        match self {
            Self::None => Ok(()),
            Self::Bearer(token) => {
                validate_header_secret("signal bearer token", token.as_str())?;
                Ok(())
            }
            Self::Basic { username, password } => {
                validate_basic_username(username)?;
                validate_identity_field(
                    "signal basic-auth password",
                    password.as_str(),
                    MAX_SECRET_CHARS,
                )
            }
        }
    }

    /// Build the sensitive authorization header, when one is configured.
    fn header_value(&self) -> HermesResult<Option<HeaderValue>> {
        match self {
            Self::None => Ok(None),
            Self::Bearer(token) => {
                let value = Zeroizing::new(format!("Bearer {}", token.as_str()));
                let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
                    HermesError::Validation(
                        "signal bearer token is not valid HTTP header text".to_owned(),
                    )
                })?;
                header.set_sensitive(true);
                Ok(Some(header))
            }
            Self::Basic { username, password } => {
                let joined = Zeroizing::new(format!("{username}:{}", password.as_str()));
                let encoded = Zeroizing::new(
                    base64::engine::general_purpose::STANDARD.encode(joined.as_str().as_bytes()),
                );
                let value = Zeroizing::new(format!("Basic {}", encoded.as_str()));
                let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
                    HermesError::Validation(
                        "signal basic-auth credential is not valid HTTP header text".to_owned(),
                    )
                })?;
                header.set_sensitive(true);
                Ok(Some(header))
            }
        }
    }

    /// Replace every configured secret with the standard redaction marker.
    fn scrub(&self, raw: &str) -> String {
        let mut scrubbed = strip_error_control_sequences(raw);
        match self {
            Self::None => {}
            Self::Bearer(token) => {
                if !token.is_empty() {
                    scrubbed = scrubbed.replace(token.as_str(), "[REDACTED]");
                }
            }
            Self::Basic { username, password } => {
                if !password.is_empty() {
                    scrubbed = scrubbed.replace(password.as_str(), "[REDACTED]");
                }
                if !username.is_empty() && !password.is_empty() {
                    let joined = Zeroizing::new(format!("{username}:{}", password.as_str()));
                    let encoded = Zeroizing::new(
                        base64::engine::general_purpose::STANDARD
                            .encode(joined.as_str().as_bytes()),
                    );
                    scrubbed = scrubbed.replace(encoded.as_str(), "[REDACTED]");
                }
            }
        }
        scrubbed
    }
}

impl fmt::Debug for SignalAuth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self {
            Self::None => "none",
            Self::Bearer(_) => "bearer",
            Self::Basic { .. } => "basic",
        };
        formatter
            .debug_struct("SignalAuth")
            .field("kind", &kind)
            .finish_non_exhaustive()
    }
}

/// Configuration for the Signal REST adapter.
///
/// The account is a validated E.164 number. An optional bearer token or
/// basic-auth pair is stored in [`Zeroizing`] buffers, and [`Debug`] output
/// always redacts credentials and URL userinfo/query data.
#[derive(Clone)]
pub struct SignalConfig {
    /// Validated bridge base URL without a trailing slash.
    api_base: String,
    /// Registered E.164 account number.
    account: String,
    /// Optional bridge authentication.
    auth: SignalAuth,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl SignalConfig {
    /// Construct a configuration without bridge authentication.
    pub fn new(api_base: impl Into<String>, account: impl AsRef<str>) -> HermesResult<Self> {
        Self::new_with_private_access(api_base, account, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        account: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let account = validate_signal_account(account.as_ref())?.to_owned();
        Ok(Self {
            api_base,
            account,
            auth: SignalAuth::None,
            allow_private,
        })
    }

    /// Construct a configuration with a bearer credential.
    pub fn new_with_bearer_token(
        api_base: impl Into<String>,
        account: impl AsRef<str>,
        token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(api_base, account, allow_private)?.with_bearer_token(token)
    }

    /// Construct a configuration with basic-auth credentials.
    pub fn new_with_basic_auth(
        api_base: impl Into<String>,
        account: impl AsRef<str>,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(api_base, account, allow_private)?
            .with_basic_auth(username, password)
    }

    /// Attach or replace the bridge bearer token.
    pub fn with_bearer_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        let token = validate_header_secret("signal bearer token", token.as_ref())?;
        self.auth = SignalAuth::Bearer(Zeroizing::new(token.to_owned()));
        Ok(self)
    }

    /// Alias for [`SignalConfig::with_bearer_token`].
    pub fn with_auth_token(self, token: impl AsRef<str>) -> HermesResult<Self> {
        self.with_bearer_token(token)
    }

    /// Attach or replace bridge basic-auth credentials.
    pub fn with_basic_auth(
        mut self,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
    ) -> HermesResult<Self> {
        let username = validate_basic_username_owned(username.as_ref())?;
        validate_identity_field(
            "signal basic-auth password",
            password.as_ref(),
            MAX_SECRET_CHARS,
        )?;
        self.auth = SignalAuth::Basic {
            username,
            password: Zeroizing::new(password.as_ref().to_owned()),
        };
        Ok(self)
    }

    /// Replace the API base URL, preserving the current private-target policy.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// The adapter re-validates the stored URL before every construction and
    /// send, so turning this back off fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated bridge base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Validated E.164 account number.
    pub fn account(&self) -> &str {
        &self.account
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether any bridge credential is configured.
    pub fn has_auth(&self) -> bool {
        !matches!(self.auth, SignalAuth::None)
    }

    /// Register bridge credentials for exact-match redaction without exposing them.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        match &self.auth {
            SignalAuth::None => {}
            SignalAuth::Bearer(token) => scope.set("SIGNAL_BEARER_TOKEN", token.as_str())?,
            SignalAuth::Basic { username, password } => {
                scope.set("SIGNAL_BASIC_USER", username.as_str())?;
                scope.set("SIGNAL_BASIC_PASS", password.as_str())?;
            }
        }
        Ok(())
    }
}

impl fmt::Debug for SignalConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SignalConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("account", &self.account)
            .field("auth", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the signal-cli REST base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "signal API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "signal API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "signal API base URL must not contain a query or fragment".to_owned(),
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
            "signal API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a non-empty, bounded, header-safe credential.
fn validate_header_secret<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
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
    Ok(trimmed)
}

/// Validate a basic-auth username.
fn validate_basic_username(raw: &str) -> HermesResult<()> {
    validate_identity_field("signal basic-auth username", raw, MAX_SECRET_CHARS)?;
    let trimmed = raw.trim();
    if trimmed.contains(':') {
        return Err(HermesError::Validation(
            "signal basic-auth username must not contain ':'".to_owned(),
        ));
    }
    if !trimmed.is_ascii() {
        return Err(HermesError::Validation(
            "signal basic-auth username must be ASCII".to_owned(),
        ));
    }
    Ok(())
}

/// Validate and return an owned basic-auth username.
fn validate_basic_username_owned(raw: &str) -> HermesResult<String> {
    validate_basic_username(raw)?;
    Ok(raw.trim().to_owned())
}

/// Validate a strict E.164 account number.
///
/// The value must begin with `+`, contain 7 through 15 digits, and start with
/// a non-zero country-code digit. The returned slice is trimmed.
pub fn validate_signal_account(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "signal account must not be empty".to_owned(),
        ));
    }
    let Some(digits) = trimmed.strip_prefix('+') else {
        return Err(HermesError::Validation(
            "signal account must be an E.164 number beginning with '+'".to_owned(),
        ));
    };
    if !(7..=15).contains(&digits.len()) || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(HermesError::Validation(
            "signal account must contain 7 to 15 digits after '+'".to_owned(),
        ));
    }
    if digits.starts_with('0') {
        return Err(HermesError::Validation(
            "signal account country code must not begin with '0'".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate a Signal group identifier.
///
/// Group identifiers may be signal-cli base64 values with an optional
/// `group.` or `group:` prefix. They are bounded in size and restricted to
/// ASCII base64 characters, `-`, and `_`; whitespace, control characters,
/// dots, and traversal sequences are rejected.
pub fn validate_signal_group_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    let group = trimmed
        .strip_prefix("group.")
        .or_else(|| trimmed.strip_prefix("group:"))
        .unwrap_or(trimmed);
    if group.is_empty() {
        return Err(HermesError::Validation(
            "signal group id must not be empty".to_owned(),
        ));
    }
    if group.len() > SIGNAL_MAX_GROUP_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "signal group id must be at most {SIGNAL_MAX_GROUP_ID_BYTES} bytes"
        )));
    }
    if !group.bytes().all(|byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=' | b'-' | b'_')
    }) {
        return Err(HermesError::Validation(
            "signal group id must contain only ASCII base64 characters, '-', '_'".to_owned(),
        ));
    }
    Ok(group)
}

/// Validate a Signal service identifier (UUID or explicit service-id form).
pub fn validate_signal_service_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().count() > MAX_SENDER_CHARS {
        return Err(HermesError::Validation(
            "signal service id must be non-empty and bounded".to_owned(),
        ));
    }
    if trimmed
        .strip_prefix("PNI:")
        .or_else(|| trimmed.strip_prefix("u:"))
        .is_some_and(|value| {
            !value.is_empty()
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        })
    {
        return Ok(trimmed);
    }
    let uuid_like = trimmed.len() == 36
        && trimmed
            .bytes()
            .enumerate()
            .all(|(index, byte)| match index {
                8 | 13 | 18 | 23 => byte == b'-',
                _ => byte.is_ascii_hexdigit(),
            });
    if uuid_like {
        Ok(trimmed)
    } else {
        Err(HermesError::Validation(
            "signal service id must be a UUID, PNI:<id>, or u:<id>".to_owned(),
        ))
    }
}

/// Normalize a direct E.164 recipient or a `group.<id>` target.
///
/// Direct recipients are returned exactly as trimmed E.164 values. Group
/// targets must use a `group.<id>` or `group:<id>` prefix and are normalized
/// to `group.<id>`.
pub fn validate_signal_recipient(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.starts_with("group.") || trimmed.starts_with("group:") {
        let group = validate_signal_group_id(trimmed)?;
        return Ok(format!("group.{group}"));
    }
    Ok(validate_signal_account(trimmed)?.to_owned())
}

/// Validate and normalize an inbound channel id for outbound routing.
///
/// A `group:<id>` or `group.<id>` channel becomes `group.<id>`; a direct
/// channel must be an E.164 number.
pub fn validate_signal_channel_id(raw: &str) -> HermesResult<String> {
    validate_signal_recipient(raw)
}

/// Signal REST adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct SignalAdapter {
    /// Validated configuration.
    config: SignalConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
    /// Whether the gateway owns sender authorization and durable replay claims.
    gateway_managed_pairing: bool,
    /// Delivered-event replay cache shared with every clone of this adapter.
    replay_cache: SignalReplayCache,
}

impl SignalAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(config: SignalConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        Self::build(config, pairing, false)
    }

    /// Construct an adapter whose inbound sender authorization and durable
    /// replay claims are enforced by the supervising gateway.
    ///
    /// Polled envelopes are still structurally validated, but unpaired senders
    /// are yielded so the gateway can process pairing commands and apply its
    /// `allow_from` policy. Callers must dispatch every yielded envelope through
    /// their own authorization and durable replay controls before handling it.
    pub fn new_with_gateway_managed_pairing(config: SignalConfig) -> HermesResult<Self> {
        Self::build(config, "gateway-managed-signal-pairing", true)
    }

    fn build(
        mut config: SignalConfig,
        pairing: impl IntoPairingGate,
        gateway_managed_pairing: bool,
    ) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        let account = config.account.clone();
        validate_signal_account(&account)?.clone_into(&mut config.account);
        config.auth.validate()?;
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
            gateway_managed_pairing,
            replay_cache: SignalReplayCache::new(),
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &SignalConfig {
        &self.config
    }

    fn accepts_delivery(&self, event_id: &str) -> bool {
        self.gateway_managed_pairing || self.replay_cache.check_and_record(event_id)
    }

    /// Receive and authorize one bounded batch of signal-cli REST envelopes.
    ///
    /// The bridge account is appended as a URL path segment, credentials are
    /// sent only to the pinned destination, and a response larger than 2 MiB
    /// or a batch larger than 128 envelopes is rejected rather than
    /// truncated: the envelope array is counted during deserialization, so
    /// excess elements are never allocated. By default each envelope is admitted
    /// only through the pairing gate and deduplicated by its deterministic event
    /// id, so a retrying receive never delivers one message twice. Gateway-managed
    /// adapters instead yield envelopes for the gateway's authorization and
    /// durable replay controls.
    pub async fn receive_envelopes(&self) -> HermesResult<SignalSseBatch> {
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        self.config.auth.validate()?;
        let endpoint = build_receive_url(&base, &self.config.account)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let mut request = client.get(url.as_str());
        if let Some(authorization) = self.config.auth.header_value()? {
            request = request.header(AUTHORIZATION, authorization);
        }
        let response = request.send().await.map_err(|error| {
            signal_request_error("signal receive transport failure", error, &self.config.auth)
        })?;
        let status = response.status();
        if !status.is_success() {
            let body =
                Zeroizing::new(read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await);
            let preview = scrub_signal_error(body.as_str(), &self.config.auth);
            return Err(HermesError::Provider(format!(
                "signal receive returned HTTP {status}: {preview}"
            )));
        }
        let body = read_signal_body_bounded(
            response,
            SIGNAL_MAX_RECEIVE_BODY_BYTES,
            "signal receive",
            &self.config.auth,
        )
        .await?;
        let payload = serde_json::from_slice::<SignalReceiveBody>(&body).map_err(|_| {
            HermesError::Protocol(
                "signal receive response was not a bounded envelope array".to_owned(),
            )
        })?;
        if payload.overflowed {
            return Err(HermesError::Validation(format!(
                "signal receive batch exceeds {SIGNAL_MAX_RECEIVE_BATCH} envelopes"
            )));
        }
        let mut batch = SignalSseBatch::default();
        for item in &payload.envelopes {
            for (event_id, message) in self.parse_paired_events(item) {
                if self.authorize_inbound(&message).is_err() {
                    continue;
                }
                if self.accepts_delivery(&event_id) {
                    batch.envelopes.push(SignalReceivedEnvelope {
                        event_id,
                        sse_id: None,
                        message,
                    });
                }
            }
        }
        Ok(batch)
    }

    /// Poll one bounded batch from the signal-cli Server-Sent Events stream.
    ///
    /// At most 128 frames, 4 MiB, and 30 seconds are consumed; the caller's
    /// limits further reduce those caps. A supplied `last_event_id` cursor is
    /// validated and sent as the `Last-Event-ID` header so a reconnecting poll
    /// resumes after the last accepted event. Only the request and its
    /// response headers are bounded by the duration limit; once the stream is
    /// open, every parsed message is preserved, and a deadline that expires
    /// mid-stream returns the partial batch instead of dropping it.
    /// Unauthorized envelopes and keepalive events with empty data are
    /// ignored; malformed event payloads and all transport, HTTP, UTF-8, and
    /// size failures fail closed with credentials scrubbed. By default delivered
    /// messages are deduplicated through the adapter replay cache; gateway-managed
    /// delivery uses the gateway's durable replay ledger instead. The
    /// `last_event_id` in the returned batch names the last fully processed
    /// frame, never one left unread when the event budget runs out.
    pub async fn poll_sse_batch(
        &self,
        max_events: usize,
        max_duration: Duration,
        last_event_id: Option<&str>,
    ) -> HermesResult<SignalSseBatch> {
        if max_events == 0 || max_duration.is_zero() {
            return Ok(SignalSseBatch::default());
        }
        let max_events = max_events.min(SIGNAL_MAX_RECEIVE_BATCH);
        let max_duration = max_duration.min(SIGNAL_SSE_MAX_DURATION);
        let cursor = match last_event_id {
            Some(raw) => Some(validate_last_event_id(raw)?),
            None => None,
        };
        let deadline = tokio::time::Instant::now() + max_duration;
        self.poll_sse_batch_inner(max_events, deadline, cursor)
            .await
    }

    async fn poll_sse_batch_inner(
        &self,
        max_events: usize,
        deadline: tokio::time::Instant,
        last_event_id: Option<&str>,
    ) -> HermesResult<SignalSseBatch> {
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        self.config.auth.validate()?;
        let endpoint = build_events_url(&base, &self.config.account)?;
        let (url, addrs) = match tokio::time::timeout_at(
            deadline,
            resolve_and_validate(endpoint.as_str(), self.config.allow_private),
        )
        .await
        {
            Ok(result) => result?,
            Err(_elapsed) => {
                return Err(HermesError::Timeout(
                    "signal SSE connection exceeded its duration limit".to_owned(),
                ));
            }
        };
        let client = pinned_http_client(url.domain(), &addrs)?;
        let mut request = client
            .get(url.as_str())
            .header(ACCEPT, HeaderValue::from_static("text/event-stream"));
        if let Some(cursor) = last_event_id {
            let header = HeaderValue::from_str(cursor).map_err(|_| {
                HermesError::Validation(
                    "signal SSE last event id is not valid HTTP header text".to_owned(),
                )
            })?;
            request = request.header(HeaderName::from_static("last-event-id"), header);
        }
        if let Some(authorization) = self.config.auth.header_value()? {
            request = request.header(AUTHORIZATION, authorization);
        }
        // Only the request and its response headers are bounded by the
        // deadline before the stream opens; past this point every parsed
        // message is preserved and a later expiry returns the partial batch.
        let response = match tokio::time::timeout_at(deadline, request.send()).await {
            Ok(result) => result.map_err(|error| {
                signal_request_error("signal SSE transport failure", error, &self.config.auth)
            })?,
            Err(_elapsed) => {
                return Err(HermesError::Timeout(
                    "signal SSE response headers exceeded its duration limit".to_owned(),
                ));
            }
        };
        let status = response.status();
        if !status.is_success() {
            let body =
                Zeroizing::new(read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await);
            let preview = scrub_signal_error(body.as_str(), &self.config.auth);
            return Err(HermesError::Provider(format!(
                "signal SSE returned HTTP {status}: {preview}"
            )));
        }
        if response.content_length().is_some_and(|length| {
            length > u64::try_from(SIGNAL_SSE_MAX_READ_BYTES).unwrap_or(u64::MAX)
        }) {
            return Err(HermesError::Validation(format!(
                "signal SSE response exceeds {SIGNAL_SSE_MAX_READ_BYTES} bytes"
            )));
        }

        let mut response = response;
        let mut parser = SignalSseParser::new();
        let mut batch = SignalSseBatch::default();
        let mut cursor = last_event_id.map(str::to_owned);
        let mut read_bytes = 0_usize;
        let mut seen_events = 0_usize;
        let mut clean_eof = false;
        'poll: while seen_events < max_events {
            // Take every buffered event before waiting for more input so the
            // cursor never advances past an undelivered frame.
            while seen_events < max_events {
                let Some(event) = parser.next_event() else {
                    break;
                };
                seen_events += 1;
                let sse_id = event
                    .id
                    .as_deref()
                    .and_then(|id| validate_last_event_id(id).ok())
                    .map(str::to_owned);
                if !event.data.trim().is_empty() {
                    let payload = serde_json::from_str::<Value>(&event.data).map_err(|_| {
                        HermesError::Protocol("signal SSE event data was not valid JSON".to_owned())
                    })?;
                    for (event_id, message) in self.parse_inbound_pairs(&payload) {
                        if self.authorize_inbound(&message).is_err() {
                            continue;
                        }
                        if self.accepts_delivery(&event_id) {
                            batch.envelopes.push(SignalReceivedEnvelope {
                                event_id,
                                sse_id: sse_id.clone(),
                                message,
                            });
                        }
                    }
                }
                if let Some(id) = sse_id {
                    cursor = Some(id);
                }
            }
            if seen_events >= max_events {
                break 'poll;
            }
            let chunk = match tokio::time::timeout_at(deadline, response.chunk()).await {
                // A mid-stream expiry preserves every parsed message.
                Err(_elapsed) => break 'poll,
                Ok(Err(error)) if error.is_timeout() => break 'poll,
                Ok(Err(error)) => {
                    return Err(signal_request_error(
                        "signal SSE read failure",
                        error,
                        &self.config.auth,
                    ));
                }
                Ok(Ok(None)) => {
                    clean_eof = true;
                    break 'poll;
                }
                Ok(Ok(Some(chunk))) => chunk,
            };
            read_bytes = read_bytes.saturating_add(chunk.len());
            if read_bytes > SIGNAL_SSE_MAX_READ_BYTES {
                return Err(HermesError::Validation(format!(
                    "signal SSE response exceeds {SIGNAL_SSE_MAX_READ_BYTES} bytes"
                )));
            }
            parser.push_chunk_bounded(&chunk, max_events - seen_events)?;
        }
        if clean_eof {
            parser.finish()?;
        }
        batch.last_event_id = cursor;
        Ok(batch)
    }

    /// Unwrap JSON-RPC style containers into their envelope payload.
    fn parse_inbound_pairs(&self, payload: &Value) -> Vec<(String, InboundMessage)> {
        let mut payload = payload;
        for _ in 0..2 {
            let Some(nested) = ["params", "result"].iter().find_map(|key| {
                payload
                    .get(*key)
                    .filter(|value| value.is_object() || value.is_array())
            }) else {
                break;
            };
            payload = nested;
        }
        self.parse_paired_events(payload)
    }

    /// Parse signal-cli REST envelopes into inbound text messages.
    ///
    /// The payload may be one envelope object, an array of envelopes, or an
    /// object with an `envelopes` array. Sync messages, self echo, malformed
    /// senders or groups, empty bodies, envelopes with a missing, invalid, or
    /// negative `timestamp`, and envelopes without a data message are
    /// skipped. Attachment-only envelopes are skipped rather than fetching
    /// sender-chosen content. Batch arrays are bounded exactly like the
    /// module-level webhook parser: at most
    /// [`crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS`] elements are inspected
    /// and at most [`crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES`] + 1
    /// messages are returned.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        Ok(self
            .parse_paired_events(payload)
            .into_iter()
            .map(|(_, message)| message)
            .collect())
    }

    /// Parse a payload into inbound messages paired with replay event ids.
    ///
    /// Traverses exactly like [`SignalAdapter::parse_inbound_events`], but
    /// every returned message carries the deterministic event id shared with
    /// the module-level webhook parser, so the receive paths can deduplicate
    /// redeliveries. The pairing gate is not applied here.
    fn parse_paired_events(&self, payload: &Value) -> Vec<(String, InboundMessage)> {
        let mut pairs = Vec::new();
        let mut inspected = 0_usize;
        if let Some(items) = payload.as_array() {
            self.parse_bounded_pairs(items, &mut inspected, &mut pairs);
        } else if let Some(items) = payload.get("envelopes").and_then(Value::as_array) {
            self.parse_bounded_pairs(items, &mut inspected, &mut pairs);
        } else {
            self.parse_one_pair(payload, &mut pairs);
        }
        pairs
    }

    /// Parse one bounded run of adapter payload elements.
    ///
    /// Mirrors the module-level webhook parser: traversal halts once the
    /// shared inspected-item budget is spent or the batch-message cap is
    /// exceeded, so a hostile payload cannot drive unbounded work through
    /// the adapter path.
    fn parse_bounded_pairs(
        &self,
        items: &[Value],
        inspected: &mut usize,
        pairs: &mut Vec<(String, InboundMessage)>,
    ) {
        for item in items {
            if *inspected >= crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS
                || pairs.len() > crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES
            {
                return;
            }
            *inspected += 1;
            self.parse_one_pair(item, pairs);
        }
    }

    /// Parse one envelope into zero or one message and its replay event id.
    fn parse_one_pair(&self, candidate: &Value, pairs: &mut Vec<(String, InboundMessage)>) {
        let envelope = candidate
            .get("envelope")
            .filter(|value| value.is_object())
            .unwrap_or(candidate);
        let Some(parts) = parse_signal_envelope_parts(envelope) else {
            return;
        };
        // The bridge account's own echo never re-enters the inbound path.
        if parts.sender_id == self.config.account.as_str() {
            return;
        }
        let message = InboundMessage {
            platform: SIGNAL_PLATFORM.to_owned(),
            channel_id: parts.channel_id,
            sender_id: parts.sender_id,
            text: parts.text,
            timestamp: parts.timestamp,
        };
        pairs.push((parts.event_id, message));
    }

    /// Alias for [`SignalAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`SignalAdapter::parse_inbound_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`SignalAdapter::parse_inbound_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Authorize an inbound Signal message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(SIGNAL_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{SIGNAL_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        if self.gateway_managed_pairing {
            Ok(())
        } else {
            self.auth.authorize(SIGNAL_PLATFORM, &msg.sender_id)
        }
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.gateway_managed_pairing || self.auth.is_authorized(SIGNAL_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        if self.gateway_managed_pairing {
            Ok(())
        } else {
            self.auth.authorize(SIGNAL_PLATFORM, sender_id)
        }
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(SIGNAL_PLATFORM, sender_id, code)
    }

    /// Send text to an E.164 recipient or group target.
    ///
    /// Long bodies are split at [`SIGNAL_MAX_MESSAGE_CHARS`] characters (at
    /// most 32 chunks). The destination is resolved, SSRF-validated, and
    /// address-pinned once for the entire batch.
    pub async fn send_message(&self, target: &str, text: &str) -> HermesResult<()> {
        let target = validate_signal_recipient(target)?;
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        self.config.auth.validate()?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "signal outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, SIGNAL_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "signal outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_send_url(&base)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let authorization = self.config.auth.header_value()?;
        for chunk in &chunks {
            let payload = serde_json::json!({
                "message": chunk.as_str(),
                "number": self.config.account.as_str(),
                "recipients": [target.as_str()],
            });
            let mut request = client.post(url.as_str()).json(&payload);
            if let Some(header) = authorization.as_ref() {
                request = request.header(AUTHORIZATION, header.clone());
            }
            let response = request
                .send()
                .await
                .map_err(|error| signal_transport_error(error, &self.config.auth))?;
            let status = response.status();
            if !status.is_success() {
                let body =
                    Zeroizing::new(read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await);
                let preview = scrub_signal_error(body.as_str(), &self.config.auth);
                return Err(HermesError::Provider(format!(
                    "signal send returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`SignalAdapter::send_message`].
    pub async fn send_text(&self, target: &str, text: &str) -> HermesResult<()> {
        self.send_message(target, text).await
    }

    /// Send text to a bare Signal group identifier.
    pub async fn send_group_message(&self, group_id: &str, text: &str) -> HermesResult<()> {
        let group_id = validate_signal_group_id(group_id)?;
        let target = format!("group.{group_id}");
        self.send_message(&target, text).await
    }
}

impl fmt::Debug for SignalAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SignalAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for SignalAdapter {
    fn platform(&self) -> &str {
        SIGNAL_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, SIGNAL_PLATFORM)?;
        validate_signal_channel_id(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Constant-time verification of a Signal webhook bearer token.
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

/// Parse signal-cli JSON-RPC / REST webhook envelopes into inbound messages.
///
/// Accepts a JSON-RPC notification (`params.envelope`), a REST envelope
/// wrapper (`envelope`), an `envelopes` array, a bare envelope array, or a
/// single envelope object. Sync traffic, malformed senders or groups, empty
/// bodies, envelopes with an unparsable or negative `timestamp`, and envelopes
/// without a data message are skipped. Edits must carry a parsable
/// `editMessage.targetMessageTimestamp`, and an envelope carrying both
/// `dataMessage` and `editMessage` is delivered as a plain message so a
/// varying edit target cannot mint fresh replay ids. The replay event id
/// embeds the sender, the conversation scope (`dm` or `group:<id>`), the
/// delivery kind (`msg` or `edit:<target-timestamp>`), and the canonical
/// envelope timestamp, so repeated deliveries deduplicate while a DM, a
/// group, and an edit from one sender in the same millisecond never collide.
/// At most [`crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES`] + 1 messages are
/// returned, and at most [`crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS`]
/// payload elements are inspected.
#[must_use]
pub fn parse_webhook_events(payload: &Value) -> Vec<crate::webhook::InboundWebhook> {
    let mut messages = Vec::new();
    let mut inspected = 0_usize;
    collect_signal_envelopes(payload, 0, &mut inspected, &mut messages);
    messages
}

/// Recursively unwrap bounded Signal webhook containers into envelopes.
///
/// At most [`crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS`] array items and
/// nested nodes are inspected in total; deeper or later elements are left
/// untouched so a hostile payload cannot drive unbounded work. Container keys
/// (`envelope`, `envelopes`, `params`, `result`) are followed only when their
/// value is an object or array, so `{"envelope": null, ...}` never hides the
/// sibling fields of the object that carries it.
fn collect_signal_envelopes(
    value: &Value,
    depth: usize,
    inspected: &mut usize,
    messages: &mut Vec<crate::webhook::InboundWebhook>,
) {
    if depth > 4
        || messages.len() > crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES
        || *inspected >= crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS
    {
        return;
    }
    *inspected += 1;
    if let Some(items) = value.as_array() {
        if depth >= 4 {
            return;
        }
        for item in items {
            if *inspected >= crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS
                || messages.len() > crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES
            {
                return;
            }
            collect_signal_envelopes(item, depth + 1, inspected, messages);
        }
        return;
    }
    if value.is_object() {
        for key in ["envelope", "envelopes", "params", "result"] {
            if let Some(nested) = value
                .get(key)
                .filter(|nested| nested.is_object() || nested.is_array())
            {
                collect_signal_envelopes(nested, depth + 1, inspected, messages);
                return;
            }
        }
    }
    parse_signal_envelope(value, messages);
}

/// Resolve the canonical sender identity of one signal-cli envelope.
///
/// The E.164 phone number wins whenever the bridge supplies one
/// (`sourceNumber`, then `source`), because both spellings are trimmed by
/// [`validate_signal_account`] to the same canonical form. Envelopes that
/// carry only a service identifier fall back to the UUID or service-id form
/// (`sourceUuid`, then `source`), validated by
/// [`validate_signal_service_id`] and canonicalized to ASCII lowercase so
/// mixed-case spellings of one service identifier derive a single sender
/// identity, pairing record, and replay event id. An envelope reporting only
/// a UUID therefore derives a different id than one reporting the matching
/// phone number; the derived replay event id keys on whichever spelling the
/// bridge supplied, and both spellings are deterministic for a fixed
/// envelope.
fn signal_envelope_sender(envelope: &Value) -> Option<String> {
    envelope
        .get("sourceNumber")
        .and_then(Value::as_str)
        .and_then(|raw| validate_signal_account(raw).ok())
        .or_else(|| {
            envelope
                .get("source")
                .and_then(Value::as_str)
                .and_then(|raw| validate_signal_account(raw).ok())
        })
        .map(str::to_owned)
        .or_else(|| {
            envelope
                .get("sourceUuid")
                .and_then(Value::as_str)
                .and_then(|raw| validate_signal_service_id(raw).ok())
                .map(str::to_ascii_lowercase)
        })
        .or_else(|| {
            envelope
                .get("source")
                .and_then(Value::as_str)
                .and_then(|raw| validate_signal_service_id(raw).ok())
                .map(str::to_ascii_lowercase)
        })
}

/// Validated fields of one signal-cli envelope.
struct SignalEnvelopeParts {
    /// Canonical sender identity.
    sender_id: String,
    /// Reply channel (`group:<id>` or the sender for a direct message).
    channel_id: String,
    /// Session chat kind (`dm` or `group`).
    chat_type: &'static str,
    /// Plain text body.
    text: String,
    /// Strictly parsed delivery instant.
    timestamp: OffsetDateTime,
    /// Deterministic replay-safe event id.
    event_id: String,
}

/// Parse one signal-cli envelope into its validated fields and replay id.
///
/// Shared by the module-level webhook parser and the adapter's REST and SSE
/// receive paths, so every delivery of one envelope derives the same
/// `<sender>:<scope>:<kind>:<timestamp>` event id. Sync traffic, malformed
/// senders, groups, or timestamps, empty bodies, and envelopes without a data
/// message yield `None`; a missing, invalid, or negative `timestamp` is
/// rejected rather than rewritten to the current time, and edits must carry
/// a parsable `editMessage.targetMessageTimestamp`. An envelope carrying both
/// `dataMessage` and `editMessage` is delivered as a plain message so a
/// varying edit target cannot mint fresh replay ids.
fn parse_signal_envelope_parts(envelope: &Value) -> Option<SignalEnvelopeParts> {
    // Sync traffic can contain our own outbound echo; never feed it back into
    // the inbound path.
    if envelope.get("syncMessage").is_some() {
        return None;
    }
    let sender = signal_envelope_sender(envelope)?;
    // An envelope carrying both `dataMessage` and `editMessage` is ambiguous:
    // it is parsed as a plain data delivery, because keying it as an edit
    // would let a replay vary `editMessage.targetMessageTimestamp` and mint
    // fresh event ids for the same content indefinitely.
    let edit_message = envelope
        .get("editMessage")
        .filter(|value| value.is_object())
        .filter(|_| envelope.get("dataMessage").is_none());
    let data_message = envelope
        .get("dataMessage")
        .or_else(|| edit_message.and_then(|edit| edit.get("dataMessage")))?;
    let text = crate::webhook::bounded_text(data_message.get("message"))?;
    let raw_timestamp = envelope
        .get("timestamp")
        .or_else(|| data_message.get("timestamp"));
    let timestamp = raw_timestamp.and_then(signal_timestamp_millis)?;
    // A parseable millisecond count that still cannot name a real instant is
    // rejected rather than silently rewritten to the current time.
    let occurred_at = signal_timestamp_datetime(timestamp)?;
    let (channel_id, scope, chat_type) = if let Some(group_info) = data_message.get("groupInfo") {
        let group_id = group_info.get("groupId").and_then(Value::as_str)?;
        let group_id = validate_signal_group_id(group_id).ok()?;
        let scope = format!("group:{group_id}");
        (scope.clone(), scope, "group")
    } else {
        (sender.clone(), "dm".to_owned(), "dm")
    };
    let kind = if edit_message.is_some() {
        // An edit must name the message it replaces; without a parsable
        // `targetMessageTimestamp` the envelope is skipped rather than keyed
        // on a substituted value.
        let target = envelope
            .get("editMessage")
            .and_then(|edit| edit.get("targetMessageTimestamp"))
            .and_then(signal_timestamp_millis)?;
        format!("edit:{target}")
    } else {
        "msg".to_owned()
    };
    let event_id = format!("{sender}:{scope}:{kind}:{timestamp}");
    if event_id.len() > crate::webhook::MAX_WEBHOOK_EVENT_ID_BYTES
        || event_id.chars().any(char::is_control)
    {
        return None;
    }
    Some(SignalEnvelopeParts {
        sender_id: sender,
        channel_id,
        chat_type,
        text: text.to_owned(),
        timestamp: occurred_at,
        event_id,
    })
}

/// Parse one signal-cli envelope into zero or one inbound webhook message.
///
/// The derived event id is
/// `<sender>:<scope>:<kind>:<timestamp>`, where `<scope>` is `dm` or
/// `group:<group-id>`, `<kind>` is `msg` or `edit:<target-timestamp>`, and
/// `<timestamp>` is the canonical decimal rendering of the strictly parsed
/// non-negative millisecond timestamp. Group identifiers cannot contain `:`
/// under [`validate_signal_group_id`], so the four segments stay unambiguous.
fn parse_signal_envelope(envelope: &Value, messages: &mut Vec<crate::webhook::InboundWebhook>) {
    let Some(parts) = parse_signal_envelope_parts(envelope) else {
        return;
    };
    messages.push(crate::webhook::InboundWebhook {
        sender_id: Some(parts.sender_id),
        channel_id: Some(parts.channel_id),
        chat_type: Some(parts.chat_type.to_owned()),
        reported_chat_type: crate::webhook::reported_chat_type(Some(parts.chat_type)),
        event_id: Some(parts.event_id),
        text: parts.text,
        timestamp: parts.timestamp,
    });
}

/// Parse a signal-cli timestamp scalar into a canonical non-negative
/// millisecond count.
///
/// Numeric scalars must be integer-valued and non-negative. String scalars
/// must be non-empty, at most 32 characters, and consist solely of ASCII
/// digits, so signs, whitespace, and non-digit characters are rejected, and
/// the value is parsed as `i64` so digit strings beyond `i64::MAX` fail
/// closed instead of being preserved verbatim. Leading zeros collapse
/// through the parsed integer: `"01700000000000"` yields `1700000000000`,
/// matching the equivalent numeric scalar.
fn signal_timestamp_millis(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number.as_i64().filter(|millis| *millis >= 0),
        Value::String(text)
            if !text.is_empty()
                && text.len() <= 32
                && text.bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            text.parse::<i64>().ok()
        }
        _ => None,
    }
}

/// Convert a canonical non-negative millisecond count into an instant.
///
/// Returns `None` when the count cannot name a real instant, so callers fail
/// closed instead of falling back to the current time.
fn signal_timestamp_datetime(millis: i64) -> Option<OffsetDateTime> {
    OffsetDateTime::from_unix_timestamp(millis.checked_div(1_000)?).ok()
}

fn build_signal_endpoint(api_base: &str, path: &[&str]) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "signal API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "signal API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(path.iter().copied());
    drop(segments);
    Ok(url)
}

/// Build the `/v2/send` endpoint below a validated bridge base URL.
fn build_send_url(api_base: &str) -> HermesResult<Url> {
    build_signal_endpoint(api_base, &["v2", "send"])
}

fn build_receive_url(api_base: &str, account: &str) -> HermesResult<Url> {
    let account = validate_signal_account(account)?;
    let mut url = build_signal_endpoint(api_base, &["v1", "receive", account])?;
    let encoded_path = url.path().replace('+', "%2B");
    url.set_path(&encoded_path);
    Ok(url)
}

fn build_events_url(api_base: &str, account: &str) -> HermesResult<Url> {
    let account = validate_signal_account(account)?;
    let mut url = build_signal_endpoint(api_base, &["v1", "events"])?;
    url.query_pairs_mut().append_pair("account", account);
    Ok(url)
}

async fn read_signal_body_bounded(
    mut response: reqwest::Response,
    max_bytes: usize,
    operation: &str,
    auth: &SignalAuth,
) -> HermesResult<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|length| length > u64::try_from(max_bytes).unwrap_or(u64::MAX))
    {
        return Err(HermesError::Validation(format!(
            "{operation} response exceeds {max_bytes} bytes"
        )));
    }
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| signal_request_error(&format!("{operation} read failure"), error, auth))?
    {
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return Err(HermesError::Validation(format!(
                "{operation} response exceeds {max_bytes} bytes"
            )));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn signal_transport_error(error: reqwest::Error, auth: &SignalAuth) -> HermesError {
    signal_request_error("signal send transport failure", error, auth)
}

fn signal_request_error(operation: &str, error: reqwest::Error, auth: &SignalAuth) -> HermesError {
    let raw = error.without_url().to_string();
    let detail = auth.scrub(&raw);
    let detail = scrub_error_preview(&detail, "");
    HermesError::Provider(format!("{operation}: {detail}"))
}

/// Scrub every configured credential, generic secret shape, and length cap
/// from an upstream response preview.
fn scrub_signal_error(raw: &str, auth: &SignalAuth) -> String {
    let stripped = auth.scrub(raw);
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

/// A deserialized envelope array bounded to the receive batch cap.
///
/// The visitor stops storing elements at [`SIGNAL_MAX_RECEIVE_BATCH`] and
/// drains the remainder without allocating, so a hostile 2 MiB body cannot
/// build an unbounded in-memory array before the count is checked.
struct SignalEnvelopes {
    /// At most [`SIGNAL_MAX_RECEIVE_BATCH`] envelope elements.
    envelopes: Vec<Value>,
    /// Whether the source array exceeded the batch cap.
    overflowed: bool,
}

impl<'de> serde::Deserialize<'de> for SignalEnvelopes {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct EnvelopesVisitor;
        impl<'de> serde::de::Visitor<'de> for EnvelopesVisitor {
            type Value = SignalEnvelopes;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a signal envelope array")
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut envelopes = Vec::new();
                while let Some(item) = seq.next_element::<Value>()? {
                    if envelopes.len() >= SIGNAL_MAX_RECEIVE_BATCH {
                        // Consume the remainder without allocating so the
                        // deserializer reaches the end of the body.
                        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                        return Ok(SignalEnvelopes {
                            envelopes,
                            overflowed: true,
                        });
                    }
                    envelopes.push(item);
                }
                Ok(SignalEnvelopes {
                    envelopes,
                    overflowed: false,
                })
            }
        }
        deserializer.deserialize_seq(EnvelopesVisitor)
    }
}

/// One REST receive body: a bare bounded envelope array or a wrapper object
/// carrying one `envelopes` array.
struct SignalReceiveBody {
    /// Envelope elements of the receiving batch.
    envelopes: Vec<Value>,
    /// Whether the source array exceeded the batch cap.
    overflowed: bool,
}

impl<'de> serde::Deserialize<'de> for SignalReceiveBody {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct BodyVisitor;
        impl<'de> serde::de::Visitor<'de> for BodyVisitor {
            type Value = SignalReceiveBody;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a signal envelope array or an envelopes object")
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut envelopes = Vec::new();
                while let Some(item) = seq.next_element::<Value>()? {
                    if envelopes.len() >= SIGNAL_MAX_RECEIVE_BATCH {
                        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                        return Ok(SignalReceiveBody {
                            envelopes,
                            overflowed: true,
                        });
                    }
                    envelopes.push(item);
                }
                Ok(SignalReceiveBody {
                    envelopes,
                    overflowed: false,
                })
            }
            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut bounded: Option<SignalEnvelopes> = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "envelopes" {
                        bounded = Some(map.next_value()?);
                    } else {
                        let _ignored = map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                match bounded {
                    Some(bounded) => Ok(SignalReceiveBody {
                        envelopes: bounded.envelopes,
                        overflowed: bounded.overflowed,
                    }),
                    None => Err(serde::de::Error::custom(
                        "signal receive response must be an envelope array",
                    )),
                }
            }
        }
        deserializer.deserialize_any(BodyVisitor)
    }
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex, MutexGuard};

    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{HeaderMap, StatusCode, Uri};
    use axum::routing::{get, post};
    use serde_json::Value;
    use tokio::net::TcpListener;

    use super::*;
    use crate::testutil::MockServer;

    /// Lock a shared mock log, recovering from lock poisoning.
    fn lock_log<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
        match lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    #[derive(Debug, Clone)]
    struct CapturedGet {
        path: String,
        query: Option<String>,
        authorization: Option<String>,
        accept: Option<String>,
        last_event_id: Option<String>,
    }

    async fn spawn_get_mock(
        status: StatusCode,
        content_type: &'static str,
        body: String,
    ) -> Result<(SocketAddr, Arc<Mutex<Vec<CapturedGet>>>), Box<dyn std::error::Error>> {
        let captured: Arc<Mutex<Vec<CapturedGet>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/{*path}",
            get(move |uri: Uri, headers: HeaderMap| {
                let log = captured_for_handler.clone();
                let body = body.clone();
                async move {
                    log.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(CapturedGet {
                            path: uri.path().to_owned(),
                            query: uri.query().map(str::to_owned),
                            authorization: headers
                                .get("authorization")
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                            accept: headers
                                .get("accept")
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                            last_event_id: headers
                                .get("last-event-id")
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                        });
                    (status, [("content-type", content_type)], body)
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        tokio::spawn(async move {
            let Ok(_served) = axum::serve(listener, app).await else {
                panic!("mock server failed to serve");
            };
        });
        Ok((address, captured))
    }

    /// Serve one SSE frame, then hold the connection open without more data.
    ///
    /// The stream never reaches EOF, so a poll must return its partial batch
    /// when its duration limit expires mid-stream.
    async fn spawn_hanging_sse_server(
        frame: String,
    ) -> Result<SocketAddr, Box<dyn std::error::Error>> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let frame = frame.clone();
                tokio::spawn(async move {
                    let mut scratch = [0_u8; 8_192];
                    // Read the request head so the client is never blocked.
                    let _ =
                        tokio::time::timeout(Duration::from_secs(10), socket.read(&mut scratch))
                            .await;
                    let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n";
                    if socket.write_all(head.as_bytes()).await.is_err() {
                        return;
                    }
                    if socket.write_all(frame.as_bytes()).await.is_err() {
                        return;
                    }
                    // Hold the connection open without further data.
                    let _ = socket.read(&mut scratch).await;
                });
            }
        });
        Ok(address)
    }

    /// Accept a connection and never answer it.
    async fn spawn_silent_server() -> Result<SocketAddr, Box<dyn std::error::Error>> {
        use tokio::io::AsyncReadExt;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    let mut scratch = [0_u8; 8_192];
                    let _ = socket.read(&mut scratch).await;
                    tokio::time::sleep(Duration::from_secs(5)).await;
                });
            }
        });
        Ok(address)
    }

    fn loopback_adapter_at(
        address: SocketAddr,
    ) -> Result<SignalAdapter, Box<dyn std::error::Error>> {
        let config = SignalConfig::new_with_bearer_token(
            format!("http://{address}"),
            "+15551234567",
            test_secret("bearer"),
            true,
        )?;
        Ok(SignalAdapter::new(config, test_secret("pairing"))?)
    }

    fn receive_envelope_at(sender: &str, text: &str, timestamp: i64) -> Value {
        serde_json::json!({
            "envelope": {
                "sourceNumber": sender,
                "timestamp": timestamp,
                "dataMessage": { "message": text }
            }
        })
    }

    fn receive_envelope(sender: &str, text: &str) -> Value {
        receive_envelope_at(sender, text, 1_700_000_000_000_i64)
    }

    fn pair_sender(
        adapter: &SignalAdapter,
        sender: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let code = adapter.issue_pairing_code()?;
        adapter.pair(sender, &code)?;
        Ok(())
    }

    /// Build a synthetic credential without embedding a literal that resembles
    /// a production key.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    fn default_adapter() -> Result<SignalAdapter, Box<dyn std::error::Error>> {
        let config = SignalConfig::new("https://signal.example.org", "+15551234567")?;
        Ok(SignalAdapter::new(config, test_secret("pairing"))?)
    }

    /// Loopback adapter with a bearer credential.
    fn loopback_adapter(server: &MockServer) -> Result<SignalAdapter, Box<dyn std::error::Error>> {
        let config = SignalConfig::new_with_bearer_token(
            format!("http://127.0.0.1:{}", server.address.port()),
            "+15551234567",
            test_secret("bearer"),
            true,
        )?;
        Ok(SignalAdapter::new(config, test_secret("pairing"))?)
    }

    /// Spawn a loopback server with a fixed response body.
    async fn spawn_error_mock(
        status: StatusCode,
        body: &'static str,
    ) -> Result<SocketAddr, Box<dyn std::error::Error>> {
        let app = Router::new().route(
            "/{*path}",
            post(move |_uri: Uri| async move { (status, body) }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        tokio::spawn(async move {
            let Ok(_served) = axum::serve(listener, app).await else {
                panic!("mock server failed to serve");
            };
        });
        Ok(address)
    }

    /// One captured request from the local mock.
    #[derive(Debug, Clone)]
    struct CapturedPost {
        _authorization: Option<String>,
        _body: Value,
    }

    /// Spawn a mock that records POST bodies and answers with `status`.
    async fn spawn_capture_mock(
        status: StatusCode,
    ) -> Result<(SocketAddr, Arc<Mutex<Vec<CapturedPost>>>), Box<dyn std::error::Error>> {
        let captured: Arc<Mutex<Vec<CapturedPost>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/{*path}",
            post(move |headers: HeaderMap, bytes: Bytes| {
                let log = captured_for_handler.clone();
                async move {
                    log.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(CapturedPost {
                            _authorization: headers
                                .get("authorization")
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                            _body: serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
                        });
                    (status, "{}")
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        tokio::spawn(async move {
            let Ok(_served) = axum::serve(listener, app).await else {
                panic!("mock server failed to serve");
            };
        });
        Ok((address, captured))
    }

    #[test]
    fn account_group_and_recipient_validation_fail_closed() -> Result<(), Box<dyn std::error::Error>>
    {
        assert_eq!(validate_signal_account(" +15551234567 ")?, "+15551234567");
        for bad in [
            "",
            " + ",
            "15551234567",
            "+0123456",
            "+123456",
            "+1234567890123456",
            "+1555 1234567",
            "+1555\n1234567",
            "+1555abc4567",
        ] {
            assert!(
                validate_signal_account(bad).is_err(),
                "account accepted: {bad:?}"
            );
        }

        assert_eq!(validate_signal_group_id("group.AAAA+/==")?, "AAAA+/==");
        let oversized_group = "A".repeat(SIGNAL_MAX_GROUP_ID_BYTES + 1);
        for bad in [
            "",
            "group.",
            "group:..",
            "group.AAAA/../x",
            "group.AAAA BBB",
            "group.AAAA\nBBBB",
            "group.é",
            oversized_group.as_str(),
        ] {
            assert!(
                validate_signal_group_id(bad).is_err(),
                "group id accepted: {bad:?}"
            );
        }

        assert_eq!(validate_signal_recipient("+15551234567")?, "+15551234567");
        assert_eq!(
            validate_signal_recipient("group:AAAA+/==")?,
            "group.AAAA+/=="
        );
        assert_eq!(validate_signal_channel_id("group.AAAA")?, "group.AAAA");
        assert!(validate_signal_recipient("group./../x").is_err());
        assert!(validate_signal_service_id("PNI:1234-abcd").is_ok());
        assert!(validate_signal_service_id("123e4567-e89b-12d3-a456-426614174000").is_ok());
        assert!(validate_signal_service_id("not a service id").is_err());
        Ok(())
    }

    #[test]
    fn config_refuses_private_targets_and_control_characters() {
        let userinfo_url = format!(
            "https://{}",
            ["user:secret", "signal.example.org"].join("@")
        );
        for bad in [
            "",
            "   ",
            "http://signal.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://signal.example.org",
            userinfo_url.as_str(),
            "https://signal.example.org?token=1",
            "https://signal.example.org#fragment",
            "https://signal.example.org/\u{1}path",
        ] {
            assert!(
                SignalConfig::new(bad, "+15551234567").is_err(),
                "URL accepted: {bad}"
            );
        }
    }

    #[test]
    fn loopback_private_access_round_trips() -> Result<(), Box<dyn std::error::Error>> {
        let error = SignalConfig::new("https://signal.example.org/\u{1}path", "+15551234567")
            .err()
            .map_or_default(|error| error.to_string());
        assert!(error.contains("control characters"), "{error}");
        assert!(!error.contains("signal.example.org"), "{error}");

        let config =
            SignalConfig::new_with_private_access("http://127.0.0.1:8080/", "+15551234567", true)?;
        assert_eq!(config.api_base(), "http://127.0.0.1:8080");
        assert!(config.allows_private_targets());
        let adapter = SignalAdapter::new(config.clone(), test_secret("pairing"))?;
        assert!(
            SignalAdapter::new(
                adapter.config().clone().with_private_access(false),
                test_secret("pairing")
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn credentials_are_validated_and_redacted_in_debug() -> Result<(), Box<dyn std::error::Error>> {
        let bearer = test_secret("bearer");
        let password = test_secret("password");
        let config = SignalConfig::new("https://signal.example.org", "+15551234567")?
            .with_basic_auth("bridge-user", &password)?;
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");

        let config = config.with_bearer_token(&bearer)?;
        assert!(config.has_auth());
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        let adapter = SignalAdapter::new(config, test_secret("pairing"))?;
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");

        assert!(
            SignalConfig::new("https://signal.example.org", "+15551234567")?
                .with_bearer_token("bad\r\ntoken")
                .is_err()
        );
        assert!(
            SignalConfig::new("https://signal.example.org", "+15551234567")?
                .with_bearer_token("tok-é")
                .is_err()
        );
        assert!(
            SignalConfig::new("https://signal.example.org", "+15551234567")?
                .with_basic_auth("bad:user", &password)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn inbound_parser_handles_direct_group_sync_and_malformed_envelopes()
    -> Result<(), Box<dyn std::error::Error>> {
        let adapter = default_adapter()?;
        let direct = serde_json::json!({
            "envelope": {
                "sourceNumber": "+15557654321",
                "sourceUuid": "123e4567-e89b-12d3-a456-426614174000",
                "timestamp": 1_700_000_000_123_i64,
                "dataMessage": {
                    "message": "hello",
                    "timestamp": 1_700_000_000_123_i64
                }
            }
        });
        let group = serde_json::json!({
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_001_000_i64,
            "dataMessage": {
                "message": "group hello",
                "groupInfo": { "groupId": "AAAA+/==", "groupName": "Example" }
            }
        });
        let sync = serde_json::json!({
            "sourceNumber": "+15557654321",
            "syncMessage": { "sentMessage": { "message": "echo" } }
        });
        let attachment_only = serde_json::json!({
            "sourceNumber": "+15557654321",
            "dataMessage": { "attachments": [{ "id": "AAAA" }] }
        });
        let malformed_group = serde_json::json!({
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_002_000_i64,
            "dataMessage": {
                "message": "bad group",
                "groupInfo": { "groupId": "../bad" }
            }
        });
        let messages = adapter.parse_inbound_events(&serde_json::json!([
            direct,
            group,
            sync,
            attachment_only,
            malformed_group
        ]))?;
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].platform, SIGNAL_PLATFORM);
        assert_eq!(messages[0].sender_id, "+15557654321");
        assert_eq!(messages[0].channel_id, "+15557654321");
        assert_eq!(messages[0].text, "hello");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);
        assert_eq!(messages[1].channel_id, "group:AAAA+/==");
        assert_eq!(messages[1].text, "group hello");

        assert_eq!(
            adapter
                .parse_webhook_messages(
                    &serde_json::json!({ "envelope": { "source": "+15557654321" } })
                )?
                .len(),
            0
        );
        assert_eq!(
            adapter
                .parse_inbound_messages(&serde_json::json!({ "envelopes": [] }))?
                .len(),
            0
        );
        Ok(())
    }

    #[test]
    fn inbound_event_batches_and_message_texts_are_bounded()
    -> Result<(), Box<dyn std::error::Error>> {
        let adapter = default_adapter()?;
        let envelope = |index: usize| {
            serde_json::json!({
                "sourceNumber": "+15557654321",
                "timestamp": 1_700_000_000_000_i64 + i64::try_from(index).unwrap_or(0),
                "dataMessage": { "message": "hello" }
            })
        };
        // A hostile array (bare or under `envelopes`) far beyond the
        // inspected-item budget is clamped to the shared batch cap.
        let oversized: Vec<Value> = (0..crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS + 32)
            .map(&envelope)
            .collect();
        for payload in [
            Value::Array(oversized.clone()),
            serde_json::json!({ "envelopes": oversized }),
        ] {
            let bounded = adapter.parse_inbound_events(&payload)?;
            assert!(
                bounded.len() <= crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES + 1,
                "adapter batch not bounded: {}",
                bounded.len()
            );
        }
        let messages =
            adapter.parse_inbound_events(&serde_json::json!([envelope(0), envelope(1)]))?;
        assert_eq!(messages.len(), 2);

        // Message text flows through the shared bounded gate: oversized and
        // non-string bodies are skipped exactly like the webhook parser.
        let oversized_text = "a".repeat(crate::webhook::MAX_WEBHOOK_TEXT_BYTES + 1);
        for message in [Value::String(oversized_text), serde_json::json!(42)] {
            let parsed = adapter.parse_inbound_events(&serde_json::json!({
                "sourceNumber": "+15557654321",
                "timestamp": 1_700_000_000_000_i64,
                "dataMessage": { "message": message }
            }))?;
            assert_eq!(parsed.len(), 0, "unbounded text accepted: {message:?}");
        }
        Ok(())
    }

    #[test]
    fn webhook_event_ids_scope_kind_and_timestamps_canonically() {
        let base = |timestamp: Value| {
            serde_json::json!({
                "sourceNumber": "+15557654321",
                "timestamp": timestamp,
                "dataMessage": { "message": "hello", "timestamp": 1_700_000_000_000_i64 }
            })
        };
        let direct = parse_webhook_events(&base(serde_json::json!(1_700_000_000_000_i64)));
        assert_eq!(direct.len(), 1);
        assert_eq!(
            direct[0].event_id.as_deref(),
            Some("+15557654321:dm:msg:1700000000000")
        );
        assert_eq!(direct[0].chat_type.as_deref(), Some("dm"));
        assert_eq!(direct[0].timestamp.unix_timestamp(), 1_700_000_000_i64);

        // The same sender, the same millisecond, but a group conversation:
        // the scope segment keeps the replay ids distinct.
        let group = parse_webhook_events(&serde_json::json!({
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": {
                "message": "group hello",
                "timestamp": 1_700_000_000_000_i64,
                "groupInfo": { "groupId": "AAAA+/==" }
            }
        }));
        assert_eq!(group.len(), 1);
        assert_eq!(
            group[0].event_id.as_deref(),
            Some("+15557654321:group:AAAA+/==:msg:1700000000000")
        );
        assert_eq!(group[0].chat_type.as_deref(), Some("group"));

        // An edit of a direct message in the same millisecond stays distinct
        // through its delivery-kind segment.
        let edit = parse_webhook_events(&serde_json::json!({
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_000_000_i64,
            "editMessage": {
                "targetMessageTimestamp": 1_700_000_000_000_i64,
                "dataMessage": {
                    "message": "edited hello",
                    "timestamp": 1_700_000_000_000_i64
                }
            }
        }));
        assert_eq!(edit.len(), 1);
        assert_eq!(
            edit[0].event_id.as_deref(),
            Some("+15557654321:dm:edit:1700000000000:1700000000000")
        );

        // Leading zeros collapse through the parsed integer, so a padded
        // string redelivery and the numeric original share one event id.
        let padded = parse_webhook_events(&base(serde_json::json!("01700000000000")));
        assert_eq!(padded.len(), 1);
        assert_eq!(padded[0].event_id.as_deref(), direct[0].event_id.as_deref());

        // Negative, signed, spaced, empty, non-numeric, fractional, and
        // overflowing timestamps all fail closed: the envelope is skipped
        // rather than rewritten to another instant.
        for bad in [
            serde_json::json!(-1_i64),
            serde_json::json!("+1700000000000"),
            serde_json::json!(" 1700000000000"),
            serde_json::json!("1700000000000 "),
            serde_json::json!(""),
            serde_json::json!("17e12"),
            serde_json::json!(1_700_000_000_000.5_f64),
            serde_json::json!("99999999999999999999"),
        ] {
            assert_eq!(
                parse_webhook_events(&base(bad.clone())).len(),
                0,
                "timestamp accepted: {bad}"
            );
        }
    }

    #[test]
    fn webhook_edits_require_targets_and_cannot_mint_replay_ids() {
        // An envelope carrying both `dataMessage` and `editMessage` is a
        // plain delivery: varying `editMessage.targetMessageTimestamp` must
        // never mint a fresh replay event id for the same content.
        let both = |target: Option<i64>| {
            let mut envelope = serde_json::json!({
                "sourceNumber": "+15557654321",
                "timestamp": 1_700_000_000_000_i64,
                "dataMessage": {
                    "message": "spoofed edit body",
                    "timestamp": 1_700_000_000_000_i64
                }
            });
            if let Some(target) = target {
                envelope["editMessage"] = serde_json::json!({
                    "targetMessageTimestamp": target,
                    "dataMessage": {
                        "message": "spoofed edit body",
                        "timestamp": 1_700_000_000_000_i64
                    }
                });
            }
            envelope
        };
        let plain = parse_webhook_events(&both(None));
        assert_eq!(plain.len(), 1);
        assert_eq!(
            plain[0].event_id.as_deref(),
            Some("+15557654321:dm:msg:1700000000000")
        );
        for target in [1_700_000_000_500_i64, 1_700_000_000_999_i64] {
            let replay = parse_webhook_events(&both(Some(target)));
            assert_eq!(replay.len(), 1);
            assert_eq!(
                replay[0].event_id.as_deref(),
                plain[0].event_id.as_deref(),
                "varying edit target minted a fresh replay id"
            );
        }

        // A genuine edit without a parsable `targetMessageTimestamp` is
        // skipped rather than keyed on a substituted timestamp.
        for target in [
            serde_json::Value::Null,
            serde_json::json!(-1_i64),
            serde_json::json!("not-a-timestamp"),
        ] {
            let edit = serde_json::json!({
                "sourceNumber": "+15557654321",
                "timestamp": 1_700_000_000_000_i64,
                "editMessage": {
                    "targetMessageTimestamp": target,
                    "dataMessage": {
                        "message": "edited body",
                        "timestamp": 1_700_000_000_000_i64
                    }
                }
            });
            assert_eq!(
                parse_webhook_events(&edit).len(),
                0,
                "edit without target accepted: {target}"
            );
        }
    }

    #[test]
    fn service_id_senders_normalize_to_one_lowercase_identity()
    -> Result<(), Box<dyn std::error::Error>> {
        // Mixed-case spellings of one service identifier derive one sender
        // identity and one replay event id.
        let envelope = |source: &str| {
            serde_json::json!({
                "sourceUuid": source,
                "timestamp": 1_700_000_000_000_i64,
                "dataMessage": {
                    "message": "hello",
                    "timestamp": 1_700_000_000_000_i64
                }
            })
        };
        let upper = parse_webhook_events(&envelope("123E4567-E89B-12D3-A456-426614174000"));
        let lower = parse_webhook_events(&envelope("123e4567-e89b-12d3-a456-426614174000"));
        assert_eq!(upper.len(), 1);
        assert_eq!(lower.len(), 1);
        assert_eq!(
            upper[0].sender_id.as_deref(),
            Some("123e4567-e89b-12d3-a456-426614174000")
        );
        assert_eq!(lower[0].sender_id, upper[0].sender_id);
        assert_eq!(
            lower[0].event_id.as_deref(),
            Some("123e4567-e89b-12d3-a456-426614174000:dm:msg:1700000000000")
        );

        // Service-id spellings canonicalize the same way through the
        // adapter path, so one sender pairs under one identity.
        let adapter = default_adapter()?;
        let messages = adapter.parse_inbound_events(&serde_json::json!({
            "source": "PNI:ABCD-2345",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": { "message": "hello" }
        }))?;
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, "pni:abcd-2345");
        assert_eq!(messages[0].channel_id, "pni:abcd-2345");
        Ok(())
    }

    #[test]
    fn webhook_containers_are_guarded_and_bounded() {
        // A null `envelope` key is not a container, so the sibling fields of
        // the object that carries it are still parsed.
        let sibling = parse_webhook_events(&serde_json::json!({
            "envelope": null,
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": { "message": "hello" }
        }));
        assert_eq!(sibling.len(), 1);
        assert_eq!(
            sibling[0].event_id.as_deref(),
            Some("+15557654321:dm:msg:1700000000000")
        );

        // An envelope array far beyond the inspected-item budget is bounded:
        // only the first budgeted items are inspected.
        let oversized: Vec<Value> = (0..crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS + 32)
            .map(|index| {
                serde_json::json!({
                    "sourceNumber": "+15557654321",
                    "timestamp": 1_700_000_000_000_i64 + i64::try_from(index).unwrap_or(0),
                    "dataMessage": { "message": "hello" }
                })
            })
            .collect();
        let bounded = parse_webhook_events(&Value::Array(oversized.clone()));
        assert!(bounded.len() <= crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES + 1);

        // Verify the traversal actually halts once the batch cap is reached
        // rather than scanning the entire trailing suffix.
        let mut inspected = 0_usize;
        let mut collected = Vec::new();
        collect_signal_envelopes(&Value::Array(oversized), 0, &mut inspected, &mut collected);
        assert!(
            inspected <= crate::webhook::MAX_WEBHOOK_BATCH_MESSAGES + 2,
            "traversal did not stop at batch cap: inspected={inspected}"
        );

        // Verify arrays nested past the depth cap halt without scanning children.
        let deep_array = serde_json::json!([[[[[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]]]]);
        let mut deep_inspected = 0_usize;
        let mut deep_collected = Vec::new();
        collect_signal_envelopes(&deep_array, 0, &mut deep_inspected, &mut deep_collected);
        assert!(
            deep_inspected <= 5,
            "traversal scanned past depth cap: inspected={deep_inspected}"
        );

        // A scalar `envelope` key is not a container either; the recursion
        // must skip it instead of returning early on the scalar.
        let scalar_wrapper = parse_webhook_events(&serde_json::json!({
            "envelope": "not-a-container",
            "params": {
                "sourceNumber": "+15557654321",
                "timestamp": 1_700_000_000_000_i64,
                "dataMessage": { "message": "nested hello" }
            }
        }));
        assert_eq!(scalar_wrapper.len(), 1);
        assert_eq!(scalar_wrapper[0].text, "nested hello");
    }

    #[test]
    fn adapter_envelopes_share_webhook_event_ids() -> Result<(), Box<dyn std::error::Error>> {
        let adapter = default_adapter()?;
        let envelope = serde_json::json!({
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": { "message": "hello", "timestamp": 1_700_000_000_000_i64 }
        });
        let webhook = parse_webhook_events(&envelope);
        assert_eq!(webhook.len(), 1);
        let messages = adapter.parse_inbound_events(&envelope)?;
        assert_eq!(messages.len(), 1);
        // The receive paths derive the same replay id as the webhook parser.
        let paired = adapter.parse_paired_events(&envelope);
        assert_eq!(paired.len(), 1);
        let expected_id = webhook[0]
            .event_id
            .clone()
            .unwrap_or_else(|| "missing-event-id".to_owned());
        assert_eq!(paired[0].0, expected_id);
        Ok(())
    }

    #[test]
    fn adapter_paths_reject_missing_and_negative_timestamps()
    -> Result<(), Box<dyn std::error::Error>> {
        let adapter = default_adapter()?;
        let base = |timestamp: Option<Value>| {
            let mut envelope = serde_json::json!({
                "sourceNumber": "+15557654321",
                "dataMessage": { "message": "hello" }
            });
            if let Some(timestamp) = timestamp {
                envelope["timestamp"] = timestamp;
            }
            envelope
        };
        // A missing, negative, non-numeric, or fractional timestamp is
        // rejected rather than rewritten to the current time.
        for bad in [
            None,
            Some(serde_json::json!(-1_i64)),
            Some(serde_json::json!("not-a-timestamp")),
            Some(serde_json::json!(1_700_000_000_000.5_f64)),
        ] {
            assert_eq!(
                adapter.parse_inbound_events(&base(bad.clone()))?.len(),
                0,
                "timestamp accepted: {bad:?}"
            );
        }
        let messages =
            adapter.parse_inbound_events(&base(Some(serde_json::json!(1_700_000_000_000_i64))))?;
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);
        Ok(())
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() -> Result<(), Box<dyn std::error::Error>> {
        let adapter = default_adapter()?;
        let message = InboundMessage::new(SIGNAL_PLATFORM, "group:AAAA", "+15557654321", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized("+15557654321"));
        let code = adapter.issue_pairing_code()?;
        adapter.pair("+15557654321", &code)?;
        assert!(adapter.is_authorized("+15557654321"));
        adapter.authorize_inbound(&message)?;
        assert!(adapter.pair("+15557654322", &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn send_rejects_bad_targets_and_media_without_network_io()
    -> Result<(), Box<dyn std::error::Error>> {
        let (address, captured) = spawn_capture_mock(StatusCode::OK).await?;
        let config = SignalConfig::new_with_bearer_token(
            format!("http://127.0.0.1:{}", address.port()),
            "+15551234567",
            test_secret("bearer"),
            true,
        )?;
        let adapter = SignalAdapter::new(config, test_secret("pairing"))?;

        for target in ["", "  ", "15551234567", "group..", "group/x"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let mut text_and_media =
            OutboundMessage::new(SIGNAL_PLATFORM, "+15557654321", "summary text");
        text_and_media
            .media
            .push("https://example.com/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(SIGNAL_PLATFORM, "+15557654321", "");
        media_only.media.push("/tmp/secret-chart.png".to_owned());
        for message in [text_and_media, media_only] {
            let Err(error) = adapter.send(message).await else {
                panic!("media send unexpectedly succeeded");
            };
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("does not support outbound media attachments"),
                "{error}"
            );
        }
        assert_eq!(lock_log(&captured).len(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn send_posts_chunked_payloads_with_bearer_auth() -> Result<(), Box<dyn std::error::Error>>
    {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server)?;
        let text = "a".repeat(9_000);

        adapter
            .send(OutboundMessage::new(SIGNAL_PLATFORM, "+15557654321", &text))
            .await?;

        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        let expected_authorization = format!("Bearer {}", test_secret("bearer"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/v2/send");
            assert_eq!(
                call.authorization.as_deref(),
                Some(expected_authorization.as_str())
            );
            assert_eq!(call.body["number"], "+15551234567");
            assert_eq!(call.body["recipients"][0], "+15557654321");
        }
        assert_eq!(
            calls[0].body["message"]
                .as_str()
                .unwrap_or("")
                .chars()
                .count(),
            SIGNAL_MAX_MESSAGE_CHARS
        );
        let joined: String = calls
            .iter()
            .map(|call| call.body["message"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(joined, text);
        Ok(())
    }

    #[tokio::test]
    async fn send_posts_group_targets_and_basic_auth() -> Result<(), Box<dyn std::error::Error>> {
        let server = MockServer::spawn(StatusCode::OK).await;
        let password = test_secret("password");
        let config = SignalConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "+15551234567",
            true,
        )?
        .with_basic_auth("bridge-user", &password)?;
        let adapter = SignalAdapter::new(config, test_secret("pairing"))?;

        adapter.send_message("group:AAAA+/==", "group body").await?;

        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].body["recipients"][0], "group.AAAA+/==");
        let authorization = calls[0].authorization.as_deref().unwrap_or("");
        assert!(authorization.starts_with("Basic "), "{authorization}");
        assert!(!authorization.contains(&password), "{authorization}");
        Ok(())
    }

    #[tokio::test]
    async fn send_surfaces_bounded_redacted_error_bodies() -> Result<(), Box<dyn std::error::Error>>
    {
        let password = test_secret("password");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {password} and password={password} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::BAD_GATEWAY, body).await?;
        let config = SignalConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "+15551234567",
            true,
        )?
        .with_basic_auth("bridge-user", &password)?;
        let adapter = SignalAdapter::new(config, test_secret("pairing"))?;

        let Err(error) = adapter.send_message("+15557654321", "hello").await else {
            panic!("upstream failure unexpectedly succeeded");
        };
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("502"), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
        Ok(())
    }

    #[test]
    fn error_scrubbing_redacts_all_configured_credentials() {
        let bearer = test_secret("bearer");
        let password = test_secret("password");
        let auth = SignalAuth::Basic {
            username: "bridge-user".to_owned(),
            password: Zeroizing::new(password.clone()),
        };
        let raw = format!("failure for {password} {}", "x".repeat(2_000));
        let preview = scrub_signal_error(&raw, &auth);
        assert!(!preview.contains(&password), "{preview}");
        assert!(!preview.contains(&bearer), "{preview}");
        assert!(preview.chars().count() <= crate::MAX_ERROR_BODY_CHARS);
        let auth = SignalAuth::Bearer(Zeroizing::new(bearer.clone()));
        let raw = format!("failure for {bearer} {}", "x".repeat(2_000));
        let preview = scrub_signal_error(&raw, &auth);
        assert!(!preview.contains(&bearer), "{preview}");
        assert!(preview.contains("[REDACTED]"), "{preview}");
    }

    #[test]
    fn error_scrubbing_strips_ansi_before_secret_replacement() {
        let secret = "prefixSuffix";
        let auth = SignalAuth::Bearer(Zeroizing::new(secret.to_owned()));
        let preview = scrub_signal_error("prefix\u{1b}[31mSuffix\r\nterminal\u{1b}[2Jclear", &auth);
        assert!(!preview.contains(secret), "{preview}");
        assert!(preview.contains("[REDACTED]"), "{preview}");
        assert!(preview.contains("terminalclear"), "{preview}");
        assert!(!preview.chars().any(char::is_control), "{preview}");
    }

    #[test]
    fn sse_parser_handles_fragmented_crlf_multiline_data_and_comments()
    -> Result<(), Box<dyn std::error::Error>> {
        let stream = b": comment\r\nid: 42\r\nretry: 2500\r\nevent: receive\r\ndata: first\r\ndata: second\r\n\r\ndata: done\n\n";
        let mut parser = SignalSseParser::new();
        let mut events = Vec::new();
        for chunk in stream.chunks(3) {
            events.extend(parser.push_chunk(chunk)?);
        }
        parser.finish()?;
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].event_type.as_deref(), Some("receive"));
        assert_eq!(events[0].id.as_deref(), Some("42"));
        assert_eq!(events[0].retry, Some(2_500));
        assert_eq!(events[0].data, "first\nsecond");
        assert_eq!(events[1].data, "done");
        assert_eq!(events[1].event_type, None);
        Ok(())
    }

    #[test]
    fn sse_parser_handles_bom_cr_only_and_split_crlf_terminators()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut parser = SignalSseParser::new();
        // A BOM split across chunks is stripped once before field parsing.
        assert_eq!(parser.push_chunk(&[0xEF, 0xBB])?.len(), 0);
        assert_eq!(parser.push_chunk(&[0xBF])?.len(), 0);
        // A trailing `\r` pairs with the `\n` that opens the next chunk, so
        // the CRLF split across the chunk boundary still ends one line.
        assert_eq!(parser.push_chunk(b"data: one\r")?.len(), 0);
        let events = parser.push_chunk(b"\n\rdata: two\n\r\n")?;
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].data, "one");
        assert_eq!(events[1].data, "two");
        // A lone `\r` at the very end of a chunk is not treated as a
        // terminator until the pairing byte (or EOF) resolves it.
        assert_eq!(parser.push_chunk(b"data: three\r")?.len(), 0);
        assert_eq!(parser.push_chunk(b"data: four\r\r")?.len(), 0);
        let events = parser.push_chunk(b"\r")?;
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "three\nfour");
        Ok(())
    }

    #[test]
    fn sse_parser_emits_empty_data_keepalive_frames() -> Result<(), Box<dyn std::error::Error>> {
        // `data:` keepalives are emitted as events with empty or blank data;
        // the poll loop decides to skip them instead of failing to parse JSON.
        let mut parser = SignalSseParser::new();
        let events = parser.push_chunk(b"data:\n\ndata:   \n\n")?;
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].data.len(), 0);
        assert_eq!(events[1].data.trim().len(), 0);
        Ok(())
    }

    #[test]
    fn sse_parser_bounded_extraction_stops_at_the_pending_cap()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut parser = SignalSseParser::new();
        let mut stream = Vec::new();
        for index in 0..24 {
            stream.extend_from_slice(format!("id: {index}\ndata: x\n\n").as_bytes());
        }
        // One dense chunk completes no more events than the pending cap.
        parser.push_chunk_bounded(&stream, 4)?;
        assert_eq!(parser.pending_event_count(), 4);
        // Taking one event frees capacity; an empty feed resumes the halted
        // parse of the unprocessed remainder.
        let mut delivered = Vec::new();
        let Some(first) = parser.next_event() else {
            panic!("expected first event");
        };
        delivered.push(first.id);
        parser.push_chunk_bounded(b"", 4)?;
        assert_eq!(parser.pending_event_count(), 4);
        // Repeated bounded draining loses and duplicates nothing: every event
        // of the dense chunk is delivered exactly once, in order.
        for _ in 0..10 {
            while let Some(event) = parser.next_event() {
                delivered.push(event.id);
            }
            parser.push_chunk_bounded(b"", 4)?;
        }
        assert_eq!(delivered.len(), 24);
        assert_eq!(delivered[0].as_deref(), Some("0"));
        assert_eq!(delivered[23].as_deref(), Some("23"));
        Ok(())
    }

    #[test]
    fn sse_parser_compacts_line_dense_streams_without_loss()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut parser = SignalSseParser::new();
        let mut stream = String::new();
        for index in 0..200 {
            stream.push_str("id: ");
            stream.push_str(&index.to_string());
            stream.push('\n');
            stream.push_str("data: ");
            stream.push_str(&"x".repeat(32));
            stream.push_str("\n\n");
        }
        let mut events = Vec::new();
        for chunk in stream.as_bytes().chunks(7) {
            events.extend(parser.push_chunk(chunk)?);
        }
        parser.finish()?;
        assert_eq!(events.len(), 200);
        assert_eq!(events[0].id.as_deref(), Some("0"));
        assert_eq!(events[199].id.as_deref(), Some("199"));
        Ok(())
    }

    #[test]
    fn sse_parser_rejects_oversized_and_invalid_input_fail_closed() {
        let mut parser = SignalSseParser::new();
        let oversized_line = "x".repeat(SIGNAL_SSE_MAX_LINE_BYTES + 1);
        let Err(error) = parser.push_chunk(oversized_line.as_bytes()) else {
            panic!("oversized line accepted");
        };
        assert!(error.to_string().contains("line exceeds"), "{error}");
        assert!(parser.push_chunk(b"data: later\n\n").is_err());

        let mut parser = SignalSseParser::new();
        let mut oversized_event = String::new();
        for _ in 0..5 {
            oversized_event.push_str("data: ");
            oversized_event.push_str(&"x".repeat(60_000));
            oversized_event.push('\n');
        }
        oversized_event.push('\n');
        let Err(error) = parser.push_chunk(oversized_event.as_bytes()) else {
            panic!("oversized event accepted");
        };
        assert!(error.to_string().contains("event data exceeds"), "{error}");

        let mut parser = SignalSseParser::new();
        assert!(parser.push_chunk(b"data: \xff\n\n").is_err());
    }

    #[tokio::test]
    async fn receive_envelopes_authenticates_and_filters_unpaired_senders()
    -> Result<(), Box<dyn std::error::Error>> {
        let payload = serde_json::json!([
            receive_envelope("+15557654321", "paired hello"),
            receive_envelope_at("+15557654322", "unpaired hello", 1_700_000_001_000_i64)
        ]);
        let (address, captured) = spawn_get_mock(
            StatusCode::OK,
            "application/json",
            serde_json::to_string(&payload)?,
        )
        .await?;
        let adapter = loopback_adapter_at(address)?;
        pair_sender(&adapter, "+15557654321")?;

        let batch = adapter.receive_envelopes().await?;

        assert_eq!(batch.envelopes.len(), 1);
        assert_eq!(batch.envelopes[0].message.sender_id, "+15557654321");
        assert_eq!(batch.envelopes[0].message.text, "paired hello");
        assert_eq!(
            batch.envelopes[0].event_id,
            "+15557654321:dm:msg:1700000000000"
        );
        assert_eq!(batch.envelopes[0].sse_id, None);
        let calls = lock_log(&captured).clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].path, "/v1/receive/%2B15551234567");
        assert_eq!(calls[0].query, None);
        assert_eq!(
            calls[0].authorization.as_deref(),
            Some(format!("Bearer {}", test_secret("bearer")).as_str())
        );
        Ok(())
    }

    #[tokio::test]
    async fn receive_envelopes_rejects_oversized_bodies_and_redacts_errors()
    -> Result<(), Box<dyn std::error::Error>> {
        let (address, _) = spawn_get_mock(
            StatusCode::OK,
            "application/json",
            "x".repeat(SIGNAL_MAX_RECEIVE_BODY_BYTES + 1),
        )
        .await?;
        let adapter = loopback_adapter_at(address)?;
        let Err(error) = adapter.receive_envelopes().await else {
            panic!("oversized receive body accepted");
        };
        assert!(error.to_string().contains("response exceeds"), "{error}");

        let bearer = test_secret("bearer");
        let (address, _) = spawn_get_mock(
            StatusCode::UNAUTHORIZED,
            "text/plain",
            format!("upstream echoed {bearer}"),
        )
        .await?;
        let adapter = loopback_adapter_at(address)?;
        let Err(error) = adapter.receive_envelopes().await else {
            panic!("unauthorized receive accepted");
        };
        let rendered = error.to_string();
        assert!(rendered.contains("401"), "{rendered}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        Ok(())
    }

    #[tokio::test]
    async fn receive_envelopes_bounds_batch_during_deserialization()
    -> Result<(), Box<dyn std::error::Error>> {
        // One more envelope than the batch cap is rejected while the array is
        // still being deserialized, before unbounded elements are allocated.
        let oversized: Vec<Value> = (0..=SIGNAL_MAX_RECEIVE_BATCH)
            .map(|_| serde_json::json!({}))
            .collect();
        for payload in [
            Value::Array(oversized.clone()),
            serde_json::json!({ "envelopes": oversized }),
        ] {
            let (address, _) = spawn_get_mock(
                StatusCode::OK,
                "application/json",
                serde_json::to_string(&payload)?,
            )
            .await?;
            let adapter = loopback_adapter_at(address)?;
            let Err(error) = adapter.receive_envelopes().await else {
                panic!("oversized receive batch accepted");
            };
            assert!(
                error.to_string().contains("exceeds"),
                "wrong rejection: {error}"
            );
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
        }
        // A batch at exactly the cap is accepted and parses to no messages,
        // because an empty object is not a signal envelope.
        let exact: Vec<Value> = (0..SIGNAL_MAX_RECEIVE_BATCH)
            .map(|_| serde_json::json!({}))
            .collect();
        let (address, _) = spawn_get_mock(
            StatusCode::OK,
            "application/json",
            serde_json::to_string(&Value::Array(exact))?,
        )
        .await?;
        let adapter = loopback_adapter_at(address)?;
        let batch = adapter.receive_envelopes().await?;
        assert_eq!(batch.envelopes.len(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn receive_envelopes_deduplicates_replayed_deliveries()
    -> Result<(), Box<dyn std::error::Error>> {
        let payload = serde_json::to_string(&serde_json::json!([
            receive_envelope_at("+15557654321", "first", 1_700_000_000_000_i64),
            receive_envelope_at("+15557654321", "second", 1_700_000_001_000_i64),
        ]))?;
        let (address, _) = spawn_get_mock(StatusCode::OK, "application/json", payload).await?;
        let adapter = loopback_adapter_at(address)?;
        pair_sender(&adapter, "+15557654321")?;

        let first = adapter.receive_envelopes().await?;
        assert_eq!(first.envelopes.len(), 2);
        // A retrying receive against a replaying bridge delivers nothing new.
        let second = adapter.receive_envelopes().await?;
        assert_eq!(second.envelopes.len(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn sse_poll_yields_authorized_messages_and_resumes_from_cursor()
    -> Result<(), Box<dyn std::error::Error>> {
        let first = serde_json::json!({
            "jsonrpc": "2.0",
            "method": "receive",
            "params": receive_envelope("+15557654321", "first paired")
        });
        let second = serde_json::json!({
            "jsonrpc": "2.0",
            "method": "receive",
            "params": receive_envelope_at("+15557654322", "unpaired", 1_700_000_001_000_i64)
        });
        let third = serde_json::json!({
            "jsonrpc": "2.0",
            "method": "receive",
            "params": receive_envelope_at("+15557654321", "last paired", 1_700_000_002_000_i64)
        });
        let stream = format!(
            ": keepalive\n\nevent: receive\nid: 9\ndata: {first}\n\ndata: {second}\n\ndata: {third}\n\n"
        );
        let (address, captured) =
            spawn_get_mock(StatusCode::OK, "text/event-stream", stream).await?;
        let adapter = loopback_adapter_at(address)?;
        pair_sender(&adapter, "+15557654321")?;

        let limited = adapter
            .poll_sse_batch(1, Duration::from_secs(2), None)
            .await?;
        assert_eq!(limited.envelopes.len(), 1);
        assert_eq!(limited.envelopes[0].message.text, "first paired");
        assert_eq!(
            limited.envelopes[0].event_id,
            "+15557654321:dm:msg:1700000000000"
        );
        assert_eq!(limited.envelopes[0].sse_id.as_deref(), Some("9"));
        // The cursor names the last fully processed frame, never a later one.
        assert_eq!(limited.last_event_id.as_deref(), Some("9"));

        let resumed = adapter
            .poll_sse_batch(8, Duration::from_secs(2), limited.last_event_id.as_deref())
            .await?;
        // The replayed first frame is deduplicated; only the new paired
        // message carried by the third frame is delivered. The cursor keeps
        // the last id the stream supplied, which is still the first frame.
        assert_eq!(resumed.envelopes.len(), 1);
        assert_eq!(resumed.envelopes[0].message.text, "last paired");
        assert_eq!(resumed.last_event_id.as_deref(), Some("9"));

        let calls = lock_log(&captured).clone();
        assert_eq!(calls.len(), 2);
        for (index, call) in calls.iter().enumerate() {
            assert_eq!(call.path, "/v1/events");
            assert!(
                call.query
                    .as_deref()
                    .is_some_and(|query| query.contains("account=%2B15551234567")),
                "{call:?}"
            );
            assert_eq!(call.accept.as_deref(), Some("text/event-stream"));
            assert_eq!(
                call.authorization.as_deref(),
                Some(format!("Bearer {}", test_secret("bearer")).as_str())
            );
            assert_eq!(
                call.last_event_id,
                if index == 0 {
                    None
                } else {
                    Some("9".to_owned())
                }
            );
        }

        let empty = adapter
            .poll_sse_batch(0, Duration::from_secs(2), None)
            .await?;
        assert_eq!(empty.envelopes.len(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn sse_poll_returns_partial_batch_when_deadline_expires_mid_stream()
    -> Result<(), Box<dyn std::error::Error>> {
        let payload = receive_envelope("+15557654321", "slow hello");
        let frame = format!("id: 41\ndata: {payload}\n\n");
        let address = spawn_hanging_sse_server(frame).await?;
        let adapter = loopback_adapter_at(address)?;
        pair_sender(&adapter, "+15557654321")?;

        let batch = adapter
            .poll_sse_batch(8, Duration::from_millis(400), None)
            .await?;

        // Every message parsed before the deadline expired is preserved and
        // the poll returns the partial batch instead of a timeout error.
        assert_eq!(batch.envelopes.len(), 1);
        assert_eq!(batch.envelopes[0].message.text, "slow hello");
        assert_eq!(
            batch.envelopes[0].event_id,
            "+15557654321:dm:msg:1700000000000"
        );
        assert_eq!(batch.envelopes[0].sse_id.as_deref(), Some("41"));
        assert_eq!(batch.last_event_id.as_deref(), Some("41"));
        Ok(())
    }

    #[tokio::test]
    async fn sse_poll_times_out_before_the_stream_opens() -> Result<(), Box<dyn std::error::Error>>
    {
        let address = spawn_silent_server().await?;
        let adapter = loopback_adapter_at(address)?;
        let Err(error) = adapter
            .poll_sse_batch(8, Duration::from_millis(300), None)
            .await
        else {
            panic!("silent server unexpectedly produced a stream");
        };
        // Only the connection and response headers time out; a stream that
        // never opens surfaces a timeout error.
        assert!(matches!(error, HermesError::Timeout(_)), "{error}");
        Ok(())
    }

    #[tokio::test]
    async fn sse_poll_rejects_invalid_last_event_id_cursors()
    -> Result<(), Box<dyn std::error::Error>> {
        let (address, _) =
            spawn_get_mock(StatusCode::OK, "text/event-stream", String::new()).await?;
        let adapter = loopback_adapter_at(address)?;
        let oversized = "x".repeat(SIGNAL_SSE_MAX_ID_BYTES + 1);
        for bad in [
            "",
            "  ",
            "id\nwith framing",
            "id\rwith framing",
            oversized.as_str(),
        ] {
            let Err(error) = adapter
                .poll_sse_batch(1, Duration::from_secs(2), Some(bad))
                .await
            else {
                panic!("invalid cursor accepted: {bad:?}");
            };
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn sse_poll_skips_empty_oversized_and_control_bearing_event_ids()
    -> Result<(), Box<dyn std::error::Error>> {
        assert!(validate_last_event_id("bad\rid").is_err());
        let payload = receive_envelope("+15557654321", "cursor recovery");
        let oversized = "x".repeat(SIGNAL_SSE_MAX_ID_BYTES + 1);
        let stream = format!(
            "id:\ndata: {payload}\n\nid: {oversized}\ndata: {payload}\n\nid: bad\u{7}\ndata: {payload}\n\nid: recovered\ndata: {payload}\n\n"
        );
        let (address, _) = spawn_get_mock(StatusCode::OK, "text/event-stream", stream).await?;
        let config = SignalConfig::new_with_bearer_token(
            format!("http://{address}"),
            "+15551234567",
            test_secret("bearer"),
            true,
        )?;
        let adapter = SignalAdapter::new_with_gateway_managed_pairing(config)?;

        let batch = adapter
            .poll_sse_batch(8, Duration::from_secs(2), None)
            .await?;

        assert_eq!(batch.envelopes.len(), 4);
        assert!(
            batch
                .envelopes
                .iter()
                .take(3)
                .all(|envelope| envelope.sse_id.is_none())
        );
        assert_eq!(
            batch
                .envelopes
                .last()
                .map(|envelope| envelope.sse_id.as_deref()),
            Some(Some("recovered"))
        );
        assert_eq!(batch.last_event_id.as_deref(), Some("recovered"));
        Ok(())
    }

    #[tokio::test]
    async fn sse_poll_skips_keepalive_events_without_aborting()
    -> Result<(), Box<dyn std::error::Error>> {
        let payload = receive_envelope("+15557654321", "after keepalives");
        let stream = format!("data:\n\ndata:   \n\n: comment\n\ndata: {payload}\n\n");
        let (address, _) = spawn_get_mock(StatusCode::OK, "text/event-stream", stream).await?;
        let adapter = loopback_adapter_at(address)?;
        pair_sender(&adapter, "+15557654321")?;

        let batch = adapter
            .poll_sse_batch(8, Duration::from_secs(2), None)
            .await?;

        // Empty and whitespace-only data frames are skipped cleanly instead
        // of aborting the poll with a JSON parse failure.
        assert_eq!(batch.envelopes.len(), 1);
        assert_eq!(batch.envelopes[0].message.text, "after keepalives");
        Ok(())
    }

    #[tokio::test]
    async fn sse_poll_rejects_oversized_event_frames() -> Result<(), Box<dyn std::error::Error>> {
        let mut stream = String::new();
        for _ in 0..5 {
            stream.push_str("data: ");
            stream.push_str(&"x".repeat(60_000));
            stream.push('\n');
        }
        stream.push('\n');
        let (address, _) = spawn_get_mock(StatusCode::OK, "text/event-stream", stream).await?;
        let adapter = loopback_adapter_at(address)?;
        let Err(error) = adapter
            .poll_sse_batch(1, Duration::from_secs(2), None)
            .await
        else {
            panic!("oversized SSE event accepted");
        };
        assert!(error.to_string().contains("event data exceeds"), "{error}");
        Ok(())
    }

    #[test]
    fn receive_and_event_urls_preserve_base_paths() -> Result<(), Box<dyn std::error::Error>> {
        let receive = build_receive_url("https://example.org/bridge/", "+15551234567")?;
        assert_eq!(receive.path(), "/bridge/v1/receive/%2B15551234567");
        let events = build_events_url("https://example.org/bridge/", "+15551234567")?;
        assert_eq!(events.path(), "/bridge/v1/events");
        assert_eq!(events.query(), Some("account=%2B15551234567"));
        Ok(())
    }

    #[test]
    fn send_url_preserves_base_path() -> Result<(), Box<dyn std::error::Error>> {
        let url = build_send_url("https://example.org/bridge/")?;
        assert_eq!(url.path(), "/bridge/v2/send");
        assert_eq!(url.scheme(), "https");
        Ok(())
    }
}
