//! Async accept-ack-worker-outbox pipeline for outbound platform messaging.
//!
//! This module defines a bounded, fire-and-forget outbox that batches outbound
//! [`OutboundPlatformMessage`] payloads behind a single [`PlatformOutbox`] and
//! drains them through a background worker. Each message carries its own
//! [`OutboundTransport`] driver, so multiple platforms (WhatsApp Cloud API, LINE
//! Messaging API, ...) can share one outbox.
//!
//! The pipeline is deliberately simple:
//!
//! 1. **accept** - `PlatformOutbox::try_enqueue` pushes an envelope onto a
//!    bounded Tokio channel, returning [`OutboundDeliveryReceipt::RejectedFull`]
//!    immediately when the in-flight window is saturated;
//! 2. **ack** - the sender receives a `tokio::sync::mpsc::Receiver` that yields
//!    a final [`OutboundDeliveryReceipt`] once the worker finishes;
//! 3. **worker** - a `tokio::task::JoinHandle` drains the channel, redacts the
//!    message text against the configured [`SecretScope`], invokes
//!    [`OutboundTransport::deliver`], and applies bounded exponential backoff
//!    on transient (408 / 429 / 5xx) errors only;
//! 4. **outbox** - `PlatformOutbox::shutdown` tears down the sender and waits
//!    for the worker to finish every queued item within a five-second budget.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_cron::{DeliveryFuture, DeliveryItem, DeliveryOutcome, DeliverySink};
use hermes_platforms::{
    LineConfig, LineMessagingTransport, PlatformAdapter, PlatformRegistry, WhatsAppCloudTransport,
    WhatsAppConfig,
};
use hermes_security::Redactor;
use tokio::sync::mpsc;
use uuid::Uuid;
use zeroize::Zeroizing;

/// Maximum number of outbound messages buffered by the channel at once.
pub const MAX_OUTBOX_PENDING: usize = 256;

/// Maximum number of delivery attempts per message (initial try plus retries).
pub const MAX_OUTBOX_ATTEMPTS: u8 = 3;

/// Per-attempt timeout for the transport `deliver` call.
pub const OUTBOX_SEND_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum number of response bytes accepted from an upstream provider.
pub const MAX_OUTBOUND_RESPONSE_BYTES: usize = 64 * 1024;

/// Maximum bytes of message text retained per outbound payload (256 KiB).
///
/// Larger text is truncated on a UTF-8 character boundary at construction so a
/// single oversized message cannot pin an unbounded amount of memory in the
/// bounded outbox channel.
const MAX_OUTBOUND_MESSAGE_BYTES: usize = 256 * 1024;

/// Default drain budget for [`PlatformOutbox::shutdown`].
///
/// Callers that must coordinate an in-flight delivery (for example the cron
/// delivery pump) should read this value instead of hard-coding a timeout so
/// their join budget stays strictly greater than the outbox drain budget.
pub const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum time a cron delivery sink waits for one outbox receipt, covering
/// all internal attempts, per-send timeouts, and backoff.
pub const OUTBOX_CRON_RECEIPT_TIMEOUT: Duration = Duration::from_secs(60);

/// Backoff base in milliseconds; doubles each retry.
const BACKOFF_BASE_MS: u64 = 100;

/// An outbound message queued for one chat platform.
///
/// `reply_token` is stored in a [`Zeroizing`] buffer so it is wiped on drop and
/// never appears in [`Debug`] output alongside the rest of the message.
#[derive(Clone)]
pub struct OutboundPlatformMessage {
    /// Destination platform label (`whatsapp`, `line`, ...).
    platform: String,
    /// Platform-specific channel, chat, or conversation recipient identifier.
    destination: String,
    /// Optional single-use reply token carried by the originating webhook.
    reply_token: Option<Zeroizing<String>>,
    /// Optional thread or room identifier for threaded platforms.
    thread_id: Option<String>,
    /// Message text, redacted before transmission by the outbox worker.
    text: String,
    /// Whether the raw message text exceeded `MAX_OUTBOUND_MESSAGE_BYTES` in
    /// [`Self::new`], so the outbox worker must trim a trailing
    /// `scope.max_secret_len()` window after scoped redaction.
    text_truncated: bool,
    /// Client-supplied idempotency key for duplicate detection.
    idempotency_key: String,
}

impl OutboundPlatformMessage {
    /// Construct a new outbound message with a fresh idempotency key.
    pub fn new(
        platform: impl Into<String>,
        destination: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        let raw_text = text.into();
        let text_truncated = raw_text.len() > MAX_OUTBOUND_MESSAGE_BYTES;
        Self {
            platform: platform.into(),
            destination: destination.into(),
            reply_token: None,
            thread_id: None,
            text: truncate_utf8(raw_text, MAX_OUTBOUND_MESSAGE_BYTES),
            text_truncated,
            idempotency_key: Uuid::new_v4().to_string(),
        }
    }

    /// Builder: attach a single-use reply token.
    pub fn with_reply_token(mut self, reply_token: impl Into<String>) -> Self {
        self.reply_token = Some(Zeroizing::new(reply_token.into()));
        self
    }

    /// Builder: attach a thread or room identifier.
    pub fn with_thread_id(mut self, thread_id: impl Into<String>) -> Self {
        self.thread_id = Some(thread_id.into());
        self
    }

    /// Destination platform label.
    pub fn platform(&self) -> &str {
        &self.platform
    }

    /// Destination recipient identifier.
    pub fn destination(&self) -> &str {
        &self.destination
    }

    /// Single-use reply token, when present.
    pub fn reply_token(&self) -> Option<&str> {
        self.reply_token.as_deref().map(String::as_str)
    }

    /// Thread or room identifier, when present.
    pub fn thread_id(&self) -> Option<&str> {
        self.thread_id.as_deref()
    }

    /// Message text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Idempotency key assigned at construction time.
    pub fn idempotency_key(&self) -> &str {
        &self.idempotency_key
    }
}

impl std::fmt::Debug for OutboundPlatformMessage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text_summary = format!("<redacted len={}>", self.text.len());
        formatter
            .debug_struct("OutboundPlatformMessage")
            .field("platform", &self.platform)
            .field("destination", &self.destination)
            .field(
                "reply_token",
                &self.reply_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("thread_id", &self.thread_id)
            .field("text", &text_summary)
            .field("text_truncated", &self.text_truncated)
            .field("idempotency_key", &self.idempotency_key)
            .finish()
    }
}

/// Outcome of one delivery attempt, reported back through the ack channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutboundDeliveryReceipt {
    /// Message was accepted by the provider (optionally with a provider id).
    Sent {
        /// Provider-assigned message id, when returned.
        provider_message_id: Option<String>,
        /// One-based attempt count reaching the provider.
        attempts: u8,
    },
    /// Message was rejected after all retries were exhausted.
    Failed {
        /// HTTP status, when available.
        status: Option<u16>,
        /// Whether the outbox classified the failure as transient.
        retryable: bool,
        /// Bounded error detail (credentials already scrubbed).
        message: String,
        /// One-based attempt count.
        attempts: u8,
    },
    /// The outbox channel was saturated and the message was dropped.
    RejectedFull,
}

/// Deterministic refusal from [`PlatformOutbox::try_enqueue_configured`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutboundEnqueueError {
    /// The requested platform slug or alias is not in the canonical registry.
    UnknownPlatform,
    /// No outbound transport is active for the requested platform.
    Unconfigured,
    /// The bounded outbox channel is full or the worker has been shut down.
    QueueFull,
}

impl OutboundEnqueueError {
    /// Stable lowercase machine-readable code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::UnknownPlatform => "unknown_platform",
            Self::Unconfigured => "platform_unconfigured",
            Self::QueueFull => "outbox_full",
        }
    }
}

impl std::fmt::Display for OutboundEnqueueError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::UnknownPlatform => "unknown platform",
            Self::Unconfigured => "platform outbound transport is not configured",
            Self::QueueFull => "platform outbox is full",
        })
    }
}

impl std::error::Error for OutboundEnqueueError {}

/// Structured error returned by [`OutboundTransport::deliver`].
///
/// `retryable` is derived from both the originating error variant and the
/// provider HTTP status: only 408, 429, 5xx, timeouts, and I/O failures are
/// retryable. Validation, security, configuration, authentication, not-found,
/// and cancellation failures fail fast, status-less provider errors fail
/// closed, and any 4xx status other than 408 and 429 is never retried.
#[derive(Debug, Clone)]
pub struct OutboundError {
    /// HTTP status, when available from the provider response.
    status: Option<u16>,
    /// Whether the caller should retry.
    retryable: bool,
    /// Bounded, credential-scrubbed error message.
    message: String,
    /// Wider pre-scoped buffer (up to `MAX_OUTBOUND_MESSAGE_BYTES`) so the
    /// outbox worker can apply `SecretScope` redaction before capping at
    /// `MAX_OUTBOUND_RESPONSE_BYTES` without bisecting a secret at 64 KiB.
    raw_scrubbed: String,
    /// Whether the input exceeded `MAX_OUTBOUND_MESSAGE_BYTES` prior to scoped
    /// redaction.
    raw_truncated: bool,
}

impl OutboundError {
    /// Construct a new outbound error.
    ///
    /// A 4xx status other than 408 and 429 is permanently non-retryable
    /// regardless of the `retryable` argument, so a misbehaving transport
    /// cannot force client errors into the retry loop.
    #[allow(clippy::needless_pass_by_value)]
    pub fn new(status: Option<u16>, retryable: bool, message: String) -> Self {
        let generic = Redactor::redact_text(&message, None);
        let raw_truncated = generic.len() > MAX_OUTBOUND_MESSAGE_BYTES;
        let raw_scrubbed = truncate_utf8(generic, MAX_OUTBOUND_MESSAGE_BYTES);
        let bounded = truncate_utf8(raw_scrubbed.clone(), MAX_OUTBOUND_RESPONSE_BYTES);
        Self {
            status,
            retryable: retryable && !is_permanent_client_status(status),
            message: bounded,
            raw_scrubbed,
            raw_truncated,
        }
    }

    /// Render the error message after applying `scope` redaction before
    /// truncating to `MAX_OUTBOUND_RESPONSE_BYTES`.
    fn scoped_message(&self, scope: &SecretScope) -> String {
        let candidate = trim_truncated_tail(&self.raw_scrubbed, self.raw_truncated, scope);
        let scrubbed = Redactor::redact_text(candidate, Some(scope));
        truncate_utf8(scrubbed, MAX_OUTBOUND_RESPONSE_BYTES)
    }

    /// HTTP status, when available.
    pub fn status(&self) -> Option<u16> {
        self.status
    }

    /// Whether the error is retryable.
    ///
    /// Client failures (4xx other than 408 and 429) are always reported as not
    /// retryable, even when the error was constructed with `retryable = true`.
    pub fn is_retryable(&self) -> bool {
        self.retryable && !is_permanent_client_status(self.status)
    }

    /// Whether the error is retryable.
    pub fn retryable(&self) -> bool {
        self.is_retryable()
    }

    /// Credential-scrubbed error detail.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Classify a [`HermesError`] into an [`OutboundError`].
    ///
    /// The error string is expected to follow the format produced by the
    /// platform adapters, e.g. `"... returned HTTP 401 Unauthorized: ..."`
    /// where the status code is followed by its reason phrase. Classification
    /// is fail-closed: only transient variants and provider failures with a
    /// retryable status (408, 429, or 5xx) are retried; a status-less provider
    /// error is never retried.
    pub fn from_hermes_error(error: &HermesError) -> Self {
        let (status, message) = extract_http_status_and_message(error);
        let retryable = is_retryable_hermes_error(error, status);
        Self::new(status, retryable, message)
    }
}

/// A permanent client failure: any 4xx status except 408 and 429.
fn is_permanent_client_status(status: Option<u16>) -> bool {
    matches!(status, Some(code) if (400..=499).contains(&code) && code != 408 && code != 429)
}

/// Map a [`HermesError`] to a fail-closed retry decision.
///
/// Only transient transport failures and provider errors with a retryable
/// status (408, 429, or 5xx) are retried. A status-less provider error is
/// unrecognized and therefore fails closed.
fn is_retryable_hermes_error(error: &HermesError, status: Option<u16>) -> bool {
    match error {
        HermesError::Provider(_) => matches!(status, Some(408 | 429 | 500..=599)),
        HermesError::Io(_) | HermesError::Timeout(_) => true,
        HermesError::Config(_)
        | HermesError::Serialization(_)
        | HermesError::NotFound(_)
        | HermesError::Security(_)
        | HermesError::Tool(_)
        | HermesError::Storage(_)
        | HermesError::Conflict(_)
        | HermesError::Protocol(_)
        | HermesError::Validation(_)
        | HermesError::Cancelled(_) => false,
    }
}

impl std::fmt::Display for OutboundError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.status {
            Some(status) => write!(formatter, "HTTP {status}: {}", self.message),
            None => write!(formatter, "{}", self.message),
        }
    }
}

/// Async transport driver for a single platform.
///
/// Implementors live in `hermes-gateway` to satisfy the orphan rule: the trait
/// is local while the receiver types (`WhatsAppCloudTransport`,
/// `LineMessagingTransport`) are foreign.
#[async_trait]
pub trait OutboundTransport: Send + Sync {
    /// Stable lowercase platform label matching the message.
    fn platform(&self) -> &str;

    /// Deliver a single redacted message.
    ///
    /// Returns `Ok(Some(id))` when the provider echoed a message id,
    /// `Ok(None)` when delivery succeeded without an echoed id, or
    /// `Err(OutboundError)` when the provider rejected the message.
    async fn deliver(&self, msg: OutboundPlatformMessage) -> Result<Option<String>, OutboundError>;
}

/// Envelope pairing a message with its transport for the worker loop.
struct OutboundEnvelope {
    /// The message to deliver.
    message: OutboundPlatformMessage,
    /// Driver selected for this specific message.
    transport: Arc<dyn OutboundTransport>,
    /// Sender used to report the final [`OutboundDeliveryReceipt`].
    reply_tx: Option<mpsc::Sender<OutboundDeliveryReceipt>>,
}

/// A bounded, background-drained outbox for outbound platform messages.
pub struct PlatformOutbox {
    /// Sender half of the bounded channel (held as `Option` so shutdown can
    /// close it exactly once even when the outbox is shared through an `Arc`).
    sender: StdMutex<Option<mpsc::Sender<OutboundEnvelope>>>,
    /// Background worker join handle, taken by the first shutdown caller.
    worker: tokio::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
    /// Preconfigured transports keyed by canonical registry slug.
    transports: BTreeMap<String, Arc<dyn OutboundTransport>>,
}

impl PlatformOutbox {
    /// Construct a new outbox with the given secret scope for redaction.
    ///
    /// Spawns the worker task immediately; it drains the channel until the
    /// sender is dropped and all queued items are processed.
    pub fn new(scope: SecretScope) -> Self {
        let (sender, receiver) = mpsc::channel::<OutboundEnvelope>(MAX_OUTBOX_PENDING);
        let worker = tokio::spawn(Self::run_worker(receiver, scope));
        Self {
            sender: StdMutex::new(Some(sender)),
            worker: tokio::sync::Mutex::new(Some(worker)),
            transports: BTreeMap::new(),
        }
    }

    /// Attach one preconfigured outbound transport.
    ///
    /// The transport is keyed by its canonical [`PlatformRegistry`] slug, so
    /// callers can enqueue by slug or alias through
    /// [`PlatformOutbox::try_enqueue_configured`]. Unknown platform labels are
    /// ignored rather than widening the accepted transport surface.
    #[must_use]
    pub fn with_transport(mut self, transport: Arc<dyn OutboundTransport>) -> Self {
        if let Some(descriptor) = PlatformRegistry::find(transport.platform()) {
            self.transports
                .insert(descriptor.slug.to_owned(), transport);
        }
        self
    }

    /// Attach several preconfigured transports.
    #[must_use]
    pub fn with_transports(
        mut self,
        transports: impl IntoIterator<Item = Arc<dyn OutboundTransport>>,
    ) -> Self {
        for transport in transports {
            self = self.with_transport(transport);
        }
        self
    }

    /// Build a live outbox from the active secret scope when WhatsApp Cloud
    /// and/or LINE outbound credentials are present.
    ///
    /// WhatsApp requires `WHATSAPP_PHONE_NUMBER_ID` plus either
    /// `WHATSAPP_ACCESS_TOKEN` or `WHATSAPP_TOKEN`; LINE requires
    /// `LINE_CHANNEL_ACCESS_TOKEN`. The inbound-only WhatsApp app secret and
    /// verify token and the LINE channel secret are used when present, with a
    /// fixed non-secret outbound-only placeholder when absent. Returns `None`
    /// when neither transport is configured.
    pub fn from_secret_scope(secrets: &SecretScope) -> HermesResult<Option<Self>> {
        let mut transports: Vec<Arc<dyn OutboundTransport>> = Vec::new();

        let whatsapp_phone = scoped_secret(secrets, "WHATSAPP_PHONE_NUMBER_ID");
        let whatsapp_token = scoped_secret(secrets, "WHATSAPP_ACCESS_TOKEN")
            .or_else(|| scoped_secret(secrets, "WHATSAPP_TOKEN"));
        if let (Some(phone), Some(token)) = (whatsapp_phone, whatsapp_token) {
            let app_secret = scoped_secret(secrets, "WHATSAPP_APP_SECRET")
                .unwrap_or_else(|| Zeroizing::new(OUTBOUND_ONLY_PLACEHOLDER.to_owned()));
            let verify_token = scoped_secret(secrets, "WHATSAPP_VERIFY_TOKEN")
                .unwrap_or_else(|| Zeroizing::new(OUTBOUND_ONLY_PLACEHOLDER.to_owned()));
            let config = WhatsAppConfig::new(
                phone.as_str(),
                token.as_str(),
                app_secret.as_str(),
                verify_token.as_str(),
            )?;
            transports.push(Arc::new(WhatsAppCloudOutTransport::new(config)?));
        }

        if let Some(token) = scoped_secret(secrets, "LINE_CHANNEL_ACCESS_TOKEN") {
            let channel_secret = scoped_secret(secrets, "LINE_CHANNEL_SECRET")
                .unwrap_or_else(|| Zeroizing::new(OUTBOUND_ONLY_PLACEHOLDER.to_owned()));
            let config = LineConfig::new(token.as_str(), channel_secret.as_str())?;
            transports.push(Arc::new(LineMessagingOutTransport::new(config)?));
        }

        if transports.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self::new(secrets.clone()).with_transports(transports)))
    }

    /// Whether an outbound transport is active for a canonical slug or alias.
    #[must_use]
    pub fn has_transport(&self, slug_or_alias: &str) -> bool {
        PlatformRegistry::find(slug_or_alias)
            .is_some_and(|descriptor| self.transports.contains_key(descriptor.slug))
    }

    /// Whether the WhatsApp Cloud outbound transport is active.
    #[must_use]
    pub fn whatsapp_cloud_active(&self) -> bool {
        self.has_transport("whatsapp")
    }

    /// Whether the LINE Messaging outbound transport is active.
    #[must_use]
    pub fn line_messaging_active(&self) -> bool {
        self.has_transport("line")
    }

    /// Borrow one configured transport by canonical slug or alias.
    #[must_use]
    pub fn transport_for(&self, slug_or_alias: &str) -> Option<Arc<dyn OutboundTransport>> {
        let descriptor = PlatformRegistry::find(slug_or_alias)?;
        self.transports.get(descriptor.slug).map(Arc::clone)
    }

    /// Canonical slugs with an active outbound transport, in registry order
    /// for stable JSON and table output.
    #[must_use]
    pub fn active_transport_platforms(&self) -> Vec<String> {
        PlatformRegistry::all()
            .iter()
            .filter(|descriptor| self.transports.contains_key(descriptor.slug))
            .map(|descriptor| descriptor.slug.to_owned())
            .collect()
    }

    /// Non-blocking enqueue using the transport preconfigured for the
    /// message's platform slug or alias.
    ///
    /// The message platform is canonicalized before it reaches the transport.
    pub fn try_enqueue_configured(
        &self,
        mut message: OutboundPlatformMessage,
    ) -> Result<mpsc::Receiver<OutboundDeliveryReceipt>, OutboundEnqueueError> {
        let descriptor = PlatformRegistry::find(message.platform())
            .ok_or(OutboundEnqueueError::UnknownPlatform)?;
        let transport = self
            .transports
            .get(descriptor.slug)
            .map(Arc::clone)
            .ok_or(OutboundEnqueueError::Unconfigured)?;
        descriptor.slug.clone_into(&mut message.platform);
        self.try_enqueue(message, transport)
            .map_err(|_| OutboundEnqueueError::QueueFull)
    }

    /// Non-blocking enqueue.
    ///
    /// Returns a receiver that yields the final [`OutboundDeliveryReceipt`],
    /// or [`OutboundDeliveryReceipt::RejectedFull`] immediately when the
    /// channel is saturated or the outbox has been shut down.
    pub fn try_enqueue(
        &self,
        message: OutboundPlatformMessage,
        transport: Arc<dyn OutboundTransport>,
    ) -> Result<mpsc::Receiver<OutboundDeliveryReceipt>, OutboundDeliveryReceipt> {
        let (reply_tx, reply_rx) = mpsc::channel(1);
        let envelope = OutboundEnvelope {
            message,
            transport,
            reply_tx: Some(reply_tx),
        };
        let sender = match self.sender.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        match sender.as_ref() {
            Some(sender) => {
                if sender.try_send(envelope).is_ok() {
                    Ok(reply_rx)
                } else {
                    Err(OutboundDeliveryReceipt::RejectedFull)
                }
            }
            None => Err(OutboundDeliveryReceipt::RejectedFull),
        }
    }

    /// Drain budget used by [`PlatformOutbox::shutdown`].
    ///
    /// Exposed so shutdown coordinators can size their own join deadline
    /// strictly above the outbox drain budget.
    #[must_use]
    pub const fn shutdown_timeout() -> Duration {
        DEFAULT_SHUTDOWN_TIMEOUT
    }

    /// Drain remaining items and join the worker within the shutdown budget.
    ///
    /// The method takes `&self` so it can be invoked through
    /// `Arc<PlatformOutbox>` during graceful gateway shutdown. It is
    /// idempotent; concurrent or repeated callers observe the same drain.
    pub async fn shutdown(&self) {
        let _ = self.shutdown_with_timeout(Self::shutdown_timeout()).await;
    }

    /// Drain remaining items and join the worker within `timeout`.
    ///
    /// Returns `true` when the worker drained and joined cleanly before the
    /// deadline, or `false` when it was aborted on the deadline and then
    /// joined so no detached task is left running.
    pub(crate) async fn shutdown_with_timeout(&self, timeout: Duration) -> bool {
        let sender = match self.sender.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        drop(sender);
        let mut worker_guard = self.worker.lock().await;
        let Some(mut worker) = worker_guard.take() else {
            return true;
        };
        drop(worker_guard);
        match tokio::time::timeout(timeout, &mut worker).await {
            Ok(Ok(())) => true,
            Ok(Err(_)) => false,
            Err(_) => {
                worker.abort();
                let _ = worker.await;
                false
            }
        }
    }

    /// Background worker: redact, deliver, retry on transient errors.
    async fn run_worker(mut receiver: mpsc::Receiver<OutboundEnvelope>, scope: SecretScope) {
        while let Some(envelope) = receiver.recv().await {
            let candidate = trim_truncated_tail(
                envelope.message.text(),
                envelope.message.text_truncated,
                &scope,
            );
            let redacted_text = Redactor::redact_text(candidate, Some(&scope));
            let mut redacted_message = envelope.message.clone();
            redacted_message.text = truncate_utf8(redacted_text, MAX_OUTBOUND_MESSAGE_BYTES);
            redacted_message.text_truncated = false;

            let mut receipt = OutboundDeliveryReceipt::Failed {
                status: None,
                retryable: false,
                message: "worker drained without delivery attempt".to_owned(),
                attempts: 0,
            };

            for attempt in 0..MAX_OUTBOX_ATTEMPTS {
                let result = tokio::time::timeout(
                    OUTBOX_SEND_TIMEOUT,
                    envelope.transport.deliver(redacted_message.clone()),
                )
                .await;

                match result {
                    Ok(Ok(Some(id))) => {
                        receipt = OutboundDeliveryReceipt::Sent {
                            provider_message_id: Some(id),
                            attempts: attempt + 1,
                        };
                        break;
                    }
                    Ok(Ok(None)) => {
                        receipt = OutboundDeliveryReceipt::Sent {
                            provider_message_id: None,
                            attempts: attempt + 1,
                        };
                        break;
                    }
                    Ok(Err(error)) => {
                        let safe_message = error.scoped_message(&scope);
                        receipt = OutboundDeliveryReceipt::Failed {
                            status: error.status(),
                            retryable: error.is_retryable(),
                            message: safe_message,
                            attempts: attempt + 1,
                        };
                        if !error.is_retryable() || attempt + 1 >= MAX_OUTBOX_ATTEMPTS {
                            break;
                        }
                    }
                    Err(_) => {
                        receipt = OutboundDeliveryReceipt::Failed {
                            status: None,
                            retryable: true,
                            message: "send timeout".to_owned(),
                            attempts: attempt + 1,
                        };
                        if attempt + 1 >= MAX_OUTBOX_ATTEMPTS {
                            break;
                        }
                    }
                }

                let backoff = Duration::from_millis(BACKOFF_BASE_MS << attempt);
                tokio::time::sleep(backoff).await;
            }

            if let Some(reply_tx) = envelope.reply_tx {
                let _ = reply_tx.send(receipt).await;
            }
        }
    }
}

/// Fixed non-secret stand-in for inbound-only credentials that an
/// outbound-only transport constructor requires.
const OUTBOUND_ONLY_PLACEHOLDER: &str = "hermes-outbound-only-placeholder";

/// Read one trimmed, non-empty scalar from a secret scope without exposing the
/// value outside a zeroizing buffer.
fn scoped_secret(secrets: &SecretScope, key: &str) -> Option<Zeroizing<String>> {
    secrets
        .get(key)
        .map(|value| Zeroizing::new(value.trim().to_owned()))
        .filter(|value| !value.is_empty())
}

/// Cron delivery sink that routes WhatsApp Cloud and LINE targets through a
/// live [`PlatformOutbox`].
pub struct PlatformOutboxCronSink {
    outbox: Arc<PlatformOutbox>,
}

impl PlatformOutboxCronSink {
    /// Construct a sink over a shared live outbox.
    #[must_use]
    pub fn new(outbox: Arc<PlatformOutbox>) -> Self {
        Self { outbox }
    }
}

impl DeliverySink for PlatformOutboxCronSink {
    fn deliver(&self, item: &DeliveryItem) -> DeliveryFuture<'_> {
        let outbox = Arc::clone(&self.outbox);
        let platform = item.platform.clone();
        let target = item.target.clone();
        let payload = item.payload.clone();
        Box::pin(async move {
            let Some(descriptor) = PlatformRegistry::find(&platform) else {
                return DeliveryOutcome::PermanentError("unknown platform".to_owned());
            };
            if !matches!(descriptor.slug, "whatsapp" | "line") {
                return DeliveryOutcome::PermanentError(
                    "cron delivery sink does not handle this platform".to_owned(),
                );
            }
            let message = OutboundPlatformMessage::new(descriptor.slug, target, payload);
            let mut receipt = match outbox.try_enqueue_configured(message) {
                Ok(receiver) => receiver,
                Err(OutboundEnqueueError::QueueFull) => {
                    return DeliveryOutcome::RetryableError("platform outbox is full".to_owned());
                }
                Err(OutboundEnqueueError::Unconfigured) => {
                    return DeliveryOutcome::PermanentError(
                        "platform outbound transport is not configured".to_owned(),
                    );
                }
                Err(OutboundEnqueueError::UnknownPlatform) => {
                    return DeliveryOutcome::PermanentError("unknown platform".to_owned());
                }
            };
            match tokio::time::timeout(OUTBOX_CRON_RECEIPT_TIMEOUT, receipt.recv()).await {
                Ok(Some(OutboundDeliveryReceipt::Sent { .. })) => DeliveryOutcome::Delivered,
                Ok(Some(OutboundDeliveryReceipt::Failed {
                    retryable, message, ..
                })) if retryable => DeliveryOutcome::RetryableError(message),
                Ok(Some(OutboundDeliveryReceipt::Failed { message, .. })) => {
                    DeliveryOutcome::PermanentError(message)
                }
                Ok(Some(OutboundDeliveryReceipt::RejectedFull)) => {
                    DeliveryOutcome::RetryableError("platform outbox is full".to_owned())
                }
                Ok(None) => DeliveryOutcome::RetryableError(
                    "platform outbox closed without a delivery receipt".to_owned(),
                ),
                Err(_) => DeliveryOutcome::RetryableError(
                    "platform outbox delivery receipt timed out".to_owned(),
                ),
            }
        })
    }
}

/// WhatsApp Cloud API outbound transport.
///
/// Wraps [`WhatsAppCloudTransport`] and implements [`OutboundTransport`].
pub struct WhatsAppCloudOutTransport {
    inner: WhatsAppCloudTransport,
}

impl WhatsAppCloudOutTransport {
    /// Construct from a validated WhatsApp config, creating a throwaway
    /// pairing gate suitable for outbound-only use.
    pub fn new(config: hermes_platforms::WhatsAppConfig) -> HermesResult<Self> {
        let adapter = WhatsAppCloudTransport::new(config)?;
        Ok(Self { inner: adapter })
    }

    /// Wrap an existing [`WhatsAppCloudTransport`] directly.
    pub fn from_transport(inner: WhatsAppCloudTransport) -> Self {
        Self { inner }
    }

    /// Borrow the underlying transport.
    pub fn transport(&self) -> &WhatsAppCloudTransport {
        &self.inner
    }
}

impl Clone for WhatsAppCloudOutTransport {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl std::fmt::Debug for WhatsAppCloudOutTransport {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WhatsAppCloudOutTransport")
            .field("config", self.inner.config())
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl OutboundTransport for WhatsAppCloudOutTransport {
    fn platform(&self) -> &str {
        self.inner.adapter().platform()
    }

    async fn deliver(&self, msg: OutboundPlatformMessage) -> Result<Option<String>, OutboundError> {
        let outbound = hermes_platforms::adapter::OutboundMessage::new(
            msg.platform(),
            msg.destination(),
            msg.text(),
        );
        match self.inner.adapter().send(outbound).await {
            Ok(()) => Ok(None),
            Err(error) => Err(OutboundError::from_hermes_error(&error)),
        }
    }
}

/// LINE Messaging API outbound transport.
///
/// Wraps [`LineMessagingTransport`] and implements [`OutboundTransport`].
pub struct LineMessagingOutTransport {
    inner: LineMessagingTransport,
}

impl LineMessagingOutTransport {
    /// Construct from a validated LINE config, creating a throwaway
    /// pairing gate suitable for outbound-only use.
    pub fn new(config: hermes_platforms::LineConfig) -> HermesResult<Self> {
        let adapter = LineMessagingTransport::new(config)?;
        Ok(Self { inner: adapter })
    }

    /// Wrap an existing [`LineMessagingTransport`] directly.
    pub fn from_transport(inner: LineMessagingTransport) -> Self {
        Self { inner }
    }

    /// Borrow the underlying transport.
    pub fn transport(&self) -> &LineMessagingTransport {
        &self.inner
    }
}

impl Clone for LineMessagingOutTransport {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl std::fmt::Debug for LineMessagingOutTransport {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LineMessagingOutTransport")
            .field("config", self.inner.config())
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl OutboundTransport for LineMessagingOutTransport {
    fn platform(&self) -> &str {
        PlatformAdapter::platform(self.inner.adapter())
    }

    async fn deliver(&self, msg: OutboundPlatformMessage) -> Result<Option<String>, OutboundError> {
        let text = msg.text();
        let result = match msg.reply_token() {
            Some(token) => self.inner.adapter().send_reply(token, text).await,
            None => {
                self.inner
                    .adapter()
                    .send_push(msg.destination(), text)
                    .await
            }
        };
        match result {
            Ok(()) => Ok(None),
            Err(error) => Err(OutboundError::from_hermes_error(&error)),
        }
    }
}

/// Markers that introduce an HTTP status code in adapter error strings,
/// matched case-insensitively.
const HTTP_STATUS_MARKERS: [&str; 2] = ["http", "status"];

/// Truncate `text` to at most `max_bytes` bytes without splitting a UTF-8
/// character, returning it unchanged when it already fits.
fn truncate_utf8(mut text: String, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    text
}

/// Trim the final `scope.max_secret_len()` bytes from an already-truncated
/// pre-redaction string on a UTF-8 boundary so a secret straddling the cap
/// cannot survive even when earlier scoped redactions expand the text.
fn trim_truncated_tail<'a>(text: &'a str, truncated: bool, scope: &SecretScope) -> &'a str {
    if !truncated {
        return text;
    }
    let max_secret = scope.max_secret_len();
    if max_secret == 0 {
        return text;
    }
    let safe_end = text.len().saturating_sub(max_secret);
    let end = text.floor_char_boundary(safe_end);
    &text[..end]
}

/// Extract the HTTP status (if present) and bounded message from a
/// [`HermesError`].
///
/// Platform adapters render provider failures as `"... {operation} returned
/// HTTP {status} {reason}: {preview}"`, where `{status} {reason}` is the
/// `reqwest::StatusCode` display (for example `401 Unauthorized`). This
/// helper scans for a three-digit code in `100..=599` following an `HTTP` or
/// `status` marker and keeps the trailing text as the bounded detail. The
/// rendered error is passed through [`Redactor::redact_text`] first so a
/// credential echoed by a provider never reaches [`OutboundError::message`].
/// When no code is found, the full (already-redacted) message is used and
/// `status` is `None`.
fn extract_http_status_and_message(error: &HermesError) -> (Option<u16>, String) {
    let message = Redactor::redact_text(&error.to_string(), None);
    match find_http_status(&message) {
        Some((status, detail)) => (Some(status), detail),
        None => (None, message),
    }
}

/// Find the first HTTP status code introduced by an `HTTP` or `status`
/// marker, returning the code plus the detail text that follows it.
///
/// A code only counts when exactly three digits in `100..=599` follow the
/// marker (separated by whitespace), so stray numbers in URLs or prose never
/// masquerade as statuses.
fn find_http_status(message: &str) -> Option<(u16, String)> {
    let haystack = message.to_ascii_lowercase();
    for marker in HTTP_STATUS_MARKERS {
        for (marker_start, _) in haystack.match_indices(marker) {
            let marker_end = marker_start + marker.len();
            if let Some((status, digits_end)) = parse_status_after(&haystack, marker_end) {
                return Some((status, detail_after(message, digits_end)));
            }
        }
    }
    None
}

/// Parse the three-digit status code that follows a status marker.
///
/// Requires at least one whitespace between the marker and the digits, and
/// rejects numbers that are not exactly three digits or fall outside
/// `100..=599`. Returns the code plus the byte offset just past its digits.
fn parse_status_after(haystack: &str, mut cursor: usize) -> Option<(u16, usize)> {
    let bytes = haystack.as_bytes();
    let mut separated = false;
    while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
        separated = true;
        cursor += 1;
    }
    let digits = haystack.get(cursor..cursor + 3)?;
    if !separated
        || !digits.bytes().all(|b| b.is_ascii_digit())
        || bytes.get(cursor + 3).is_some_and(u8::is_ascii_digit)
    {
        return None;
    }
    let status: u16 = digits.parse().ok()?;
    (100..=599)
        .contains(&status)
        .then_some((status, cursor + 3))
}

/// Build the bounded detail text that follows an HTTP status code.
///
/// Leading whitespace and one `:` separator are trimmed; when nothing usable
/// follows the code, the full message is kept instead.
fn detail_after(message: &str, digits_end: usize) -> String {
    let rest = message[digits_end..].trim_start();
    let detail = rest.strip_prefix(':').map_or(rest, str::trim_start);
    if detail.is_empty() {
        message.to_owned()
    } else {
        detail.to_owned()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

    /// A transport that fails the first `fail_until` calls, then succeeds.
    #[derive(Clone)]
    struct FailingTransport {
        platform: String,
        fail_until: Arc<AtomicU8>,
        calls: Arc<AtomicU32>,
        captured: Arc<StdMutex<Vec<String>>>,
    }

    impl FailingTransport {
        fn new(platform: &str, fail_until: u8) -> Self {
            Self {
                platform: platform.to_owned(),
                fail_until: Arc::new(AtomicU8::new(fail_until)),
                calls: Arc::new(AtomicU32::new(0)),
                captured: Arc::new(StdMutex::new(Vec::new())),
            }
        }
    }

    #[async_trait]
    impl OutboundTransport for FailingTransport {
        fn platform(&self) -> &str {
            &self.platform
        }

        async fn deliver(
            &self,
            msg: OutboundPlatformMessage,
        ) -> Result<Option<String>, OutboundError> {
            let count = self.calls.fetch_add(1, Ordering::SeqCst);
            if let Ok(mut captured) = self.captured.lock() {
                captured.push(msg.text().to_owned());
            }
            let threshold = self.fail_until.load(Ordering::SeqCst);
            if count < u32::from(threshold) {
                Err(OutboundError::new(
                    Some(503),
                    true,
                    format!("attempt {} failed", count + 1),
                ))
            } else {
                Ok(Some(format!("msg-{count}")))
            }
        }
    }

    fn test_scope() -> SecretScope {
        let mut scope = SecretScope::in_memory();
        scope.set("TEST_SECRET", "super-secret-value").unwrap();
        scope
    }

    #[tokio::test]
    async fn try_enqueue_succeeds_when_channel_has_capacity() {
        let scope = test_scope();
        let outbox = PlatformOutbox::new(scope);
        let transport = Arc::new(FailingTransport::new("test", 0));
        let msg = OutboundPlatformMessage::new("test", "dest", "hello");
        let result = outbox.try_enqueue(msg, transport);
        assert!(result.is_ok());
        outbox.shutdown().await;
    }

    #[tokio::test]
    async fn try_enqueue_rejects_when_full() {
        let scope = test_scope();
        let outbox = PlatformOutbox::new(scope);
        let transport = Arc::new(FailingTransport::new("test", 0));
        for i in 0..MAX_OUTBOX_PENDING {
            let msg = OutboundPlatformMessage::new("test", "dest", format!("msg-{i}"));
            let result = outbox.try_enqueue(msg, transport.clone());
            assert!(result.is_ok(), "enqueue {i} should succeed");
        }
        let msg = OutboundPlatformMessage::new("test", "dest", "overflow");
        let result = outbox.try_enqueue(msg, transport);
        assert!(matches!(result, Err(OutboundDeliveryReceipt::RejectedFull)));
        outbox.shutdown().await;
    }

    #[tokio::test]
    async fn retry_succeeds_on_transient_error() {
        let scope = test_scope();
        let outbox = PlatformOutbox::new(scope);
        let transport = Arc::new(FailingTransport::new("test", 1));
        let msg = OutboundPlatformMessage::new("test", "dest", "retry me");
        let mut reply_tx = outbox.try_enqueue(msg, transport).unwrap();
        let receipt = reply_tx.recv().await;
        assert!(matches!(
            receipt,
            Some(OutboundDeliveryReceipt::Sent {
                provider_message_id: Some(_),
                attempts: 2,
            })
        ));
        outbox.shutdown().await;
    }

    #[tokio::test]
    async fn no_retry_on_permanent_client_error() {
        #[derive(Clone)]
        struct PermanentFailTransport;

        #[async_trait]
        impl OutboundTransport for PermanentFailTransport {
            #[allow(clippy::unnecessary_literal_bound)]
            fn platform(&self) -> &str {
                "test"
            }
            async fn deliver(
                &self,
                _msg: OutboundPlatformMessage,
            ) -> Result<Option<String>, OutboundError> {
                Err(OutboundError::new(
                    Some(401),
                    false,
                    "Unauthorized".to_owned(),
                ))
            }
        }

        let scope = test_scope();
        let outbox = PlatformOutbox::new(scope);
        let transport = Arc::new(PermanentFailTransport);
        let msg = OutboundPlatformMessage::new("test", "dest", "fail fast");
        let mut reply_tx = outbox.try_enqueue(msg, transport).unwrap();
        let receipt = reply_tx.recv().await;
        assert!(matches!(
            receipt,
            Some(OutboundDeliveryReceipt::Failed {
                status: Some(401),
                attempts: 1,
                ..
            })
        ));
        outbox.shutdown().await;
    }

    #[tokio::test]
    async fn text_is_redacted_before_dispatch() {
        let scope = test_scope();
        let outbox = PlatformOutbox::new(scope);
        let transport = Arc::new(FailingTransport::new("test", 0));
        let msg = OutboundPlatformMessage::new("test", "dest", "value is super-secret-value");
        let mut reply_tx = outbox.try_enqueue(msg, transport.clone()).unwrap();
        let receipt = reply_tx.recv().await;
        assert!(matches!(
            receipt,
            Some(OutboundDeliveryReceipt::Sent { .. })
        ));
        {
            let captured = transport.captured.lock().unwrap();
            assert!(
                captured.iter().any(|text| text.contains("[REDACTED]")),
                "transport should have received redacted text, got: {captured:?}"
            );
            assert!(
                captured
                    .iter()
                    .all(|text| !text.contains("super-secret-value")),
                "raw secret must not reach transport"
            );
        }
        outbox.shutdown().await;
    }

    #[tokio::test]
    async fn reply_token_is_redacted_in_debug() {
        let msg = OutboundPlatformMessage::new("test", "dest", "hello").with_reply_token("s3cr3t");
        let debug = format!("{msg:?}");
        assert!(debug.contains("[REDACTED]"));
        assert!(!debug.contains("s3cr3t"));
    }

    #[test]
    fn outbound_error_classifies_retryable() {
        let error = OutboundError::from_hermes_error(&HermesError::Provider(
            "whatsapp returned HTTP 429: rate limited".to_owned(),
        ));
        assert!(error.retryable());
        assert_eq!(error.status(), Some(429));

        let error = OutboundError::from_hermes_error(&HermesError::Provider(
            "line returned HTTP 401: Unauthorized".to_owned(),
        ));
        assert!(!error.retryable());
        assert_eq!(error.status(), Some(401));

        let error = OutboundError::from_hermes_error(&HermesError::Timeout(
            "connection timeout".to_owned(),
        ));
        assert!(error.retryable());
        assert_eq!(error.status(), None);
    }

    #[test]
    fn outbound_error_extracts_status_from_reason_phrases() {
        let error = OutboundError::from_hermes_error(&HermesError::Provider(
            "provider error: whatsapp messages POST returned HTTP 401 Unauthorized: error"
                .to_owned(),
        ));
        assert_eq!(error.status(), Some(401));
        assert!(!error.retryable());
        assert_eq!(error.message(), "Unauthorized: error");

        let error = OutboundError::from_hermes_error(&HermesError::Provider(
            "provider error: line reply POST returned HTTP 503 Service Unavailable".to_owned(),
        ));
        assert_eq!(error.status(), Some(503));
        assert!(error.retryable());
        assert_eq!(error.message(), "Service Unavailable");
    }

    #[test]
    fn outbound_error_extracts_status_from_marker_variants() {
        let error = OutboundError::from_hermes_error(&HermesError::Provider(
            "upstream returned http 503".to_owned(),
        ));
        assert_eq!(error.status(), Some(503));

        let error = OutboundError::from_hermes_error(&HermesError::Provider(
            "upstream reported status 429 too many requests".to_owned(),
        ));
        assert_eq!(error.status(), Some(429));

        // Numbers that are not exactly three digits or fall outside
        // 100..=599 never masquerade as statuses.
        let error = OutboundError::from_hermes_error(&HermesError::Provider(
            "upstream returned HTTP 4012 for the batch".to_owned(),
        ));
        assert_eq!(error.status(), None);

        let error = OutboundError::from_hermes_error(&HermesError::Provider(
            "upstream returned HTTP 600 and status 42".to_owned(),
        ));
        assert_eq!(error.status(), None);
    }

    #[test]
    fn hermes_error_variants_fail_closed() {
        let validation = OutboundError::from_hermes_error(&HermesError::Validation(
            "invalid recipient".to_owned(),
        ));
        assert!(!validation.retryable());
        assert_eq!(validation.status(), None);

        for error in [
            HermesError::Config("missing token".to_owned()),
            HermesError::Security("ssrf refused".to_owned()),
            HermesError::NotFound("recipient".to_owned()),
            HermesError::Cancelled("shutdown".to_owned()),
        ] {
            assert!(
                !OutboundError::from_hermes_error(&error).retryable(),
                "variant should fail fast: {error:?}"
            );
        }

        assert!(
            !OutboundError::from_hermes_error(&HermesError::Provider("bad request".to_owned()))
                .retryable(),
            "unrecognized status-less provider failure must fail closed"
        );
        assert!(
            !OutboundError::from_hermes_error(&HermesError::Provider(
                "authentication failed".to_owned()
            ))
            .retryable(),
            "status-less authentication failure must fail fast"
        );
        assert!(
            OutboundError::from_hermes_error(&HermesError::Timeout("timed out".to_owned()))
                .retryable(),
            "timeouts should retry"
        );
    }

    #[test]
    fn client_status_4xx_is_never_retryable() {
        for status in [400, 401, 403, 404, 422] {
            let error = OutboundError::new(Some(status), true, "client error".to_owned());
            assert!(!error.is_retryable(), "status {status} must not retry");
            assert!(!error.retryable(), "status {status} must not retry");
            assert_eq!(error.status(), Some(status));
        }

        let request_timeout = OutboundError::new(Some(408), true, "request timeout".to_owned());
        assert!(request_timeout.is_retryable());
        assert!(request_timeout.retryable());

        let rate_limited = OutboundError::new(Some(429), true, "rate limited".to_owned());
        assert!(rate_limited.is_retryable());
    }

    #[test]
    fn http_408_is_retryable_but_other_4xx_stays_clamped() {
        let error = OutboundError::from_hermes_error(&HermesError::Provider(
            "line returned HTTP 408 Request Timeout".to_owned(),
        ));
        assert_eq!(error.status(), Some(408));
        assert!(error.retryable(), "status 408 must retry");

        for status in [400, 401, 403, 404, 422] {
            let error = OutboundError::from_hermes_error(&HermesError::Provider(format!(
                "provider returned HTTP {status} Client Error"
            )));
            assert_eq!(error.status(), Some(status));
            assert!(
                !error.retryable(),
                "status {status} must stay non-retryable"
            );
        }
    }

    #[test]
    fn status_less_provider_error_fails_closed() {
        let error =
            OutboundError::from_hermes_error(&HermesError::Provider("bad request".to_owned()));
        assert_eq!(error.status(), None);
        assert!(
            !error.retryable(),
            "unrecognized status-less provider error must fail closed"
        );
    }

    #[tokio::test]
    async fn outbox_never_retries_client_status_4xx_even_when_marked_retryable() {
        struct MisleadingTransport {
            calls: Arc<AtomicU32>,
        }

        #[async_trait]
        impl OutboundTransport for MisleadingTransport {
            #[allow(clippy::unnecessary_literal_bound)]
            fn platform(&self) -> &str {
                "test"
            }

            async fn deliver(
                &self,
                _msg: OutboundPlatformMessage,
            ) -> Result<Option<String>, OutboundError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Err(OutboundError::new(
                    Some(401),
                    true,
                    "unauthorized".to_owned(),
                ))
            }
        }

        let calls = Arc::new(AtomicU32::new(0));
        let transport = Arc::new(MisleadingTransport {
            calls: Arc::clone(&calls),
        });
        let outbox = PlatformOutbox::new(test_scope());
        let msg = OutboundPlatformMessage::new("test", "dest", "fail fast");
        let mut reply_tx = outbox.try_enqueue(msg, transport).unwrap();
        let receipt = reply_tx.recv().await;
        assert!(matches!(
            receipt,
            Some(OutboundDeliveryReceipt::Failed {
                status: Some(401),
                attempts: 1,
                ..
            })
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        outbox.shutdown().await;
    }

    #[tokio::test]
    async fn validation_error_fails_fast_in_one_attempt() {
        struct ValidationTransport {
            calls: Arc<AtomicU32>,
        }

        #[async_trait]
        impl OutboundTransport for ValidationTransport {
            #[allow(clippy::unnecessary_literal_bound)]
            fn platform(&self) -> &str {
                "test"
            }

            async fn deliver(
                &self,
                _msg: OutboundPlatformMessage,
            ) -> Result<Option<String>, OutboundError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Err(OutboundError::from_hermes_error(&HermesError::Validation(
                    "invalid recipient".to_owned(),
                )))
            }
        }

        let calls = Arc::new(AtomicU32::new(0));
        let transport = Arc::new(ValidationTransport {
            calls: Arc::clone(&calls),
        });
        let outbox = PlatformOutbox::new(test_scope());
        let msg = OutboundPlatformMessage::new("test", "dest", "bad");
        let mut reply_tx = outbox.try_enqueue(msg, transport).unwrap();
        let receipt = reply_tx.recv().await;
        assert!(matches!(
            receipt,
            Some(OutboundDeliveryReceipt::Failed {
                status: None,
                attempts: 1,
                ..
            })
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        outbox.shutdown().await;
    }

    #[tokio::test]
    async fn shutdown_timeout_aborts_and_joins_parked_worker() {
        struct DropFlag {
            dropped: Arc<AtomicBool>,
        }

        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        struct ParkedTransport {
            started: Arc<tokio::sync::Notify>,
            dropped: Arc<AtomicBool>,
        }

        #[async_trait]
        impl OutboundTransport for ParkedTransport {
            #[allow(clippy::unnecessary_literal_bound)]
            fn platform(&self) -> &str {
                "test"
            }

            async fn deliver(
                &self,
                _msg: OutboundPlatformMessage,
            ) -> Result<Option<String>, OutboundError> {
                let _guard = DropFlag {
                    dropped: Arc::clone(&self.dropped),
                };
                self.started.notify_one();
                std::future::pending::<()>().await;
                Ok(None)
            }
        }

        let started = Arc::new(tokio::sync::Notify::new());
        let dropped = Arc::new(AtomicBool::new(false));
        let transport = Arc::new(ParkedTransport {
            started: Arc::clone(&started),
            dropped: Arc::clone(&dropped),
        });
        let outbox = PlatformOutbox::new(test_scope());
        let msg = OutboundPlatformMessage::new("test", "dest", "parked");
        let _reply = outbox.try_enqueue(msg, transport).unwrap();
        started.notified().await;

        let drained = outbox
            .shutdown_with_timeout(Duration::from_millis(25))
            .await;
        assert!(!drained, "deadline should abort the parked worker");
        assert!(
            dropped.load(Ordering::SeqCst),
            "aborted worker must drop its in-flight delivery future"
        );
    }

    #[test]
    fn outbound_message_debug_never_leaks_text_secret() {
        let msg = OutboundPlatformMessage::new(
            "test",
            "dest",
            "value is super-secret-value and token=supersecretvalue123",
        )
        .with_reply_token("s3cr3t");
        let debug = format!("{msg:?}");
        assert!(!debug.contains("super-secret-value"), "{debug}");
        assert!(!debug.contains("supersecretvalue123"), "{debug}");
        assert!(!debug.contains("s3cr3t"), "{debug}");
        assert!(debug.contains("<redacted len="), "{debug}");
    }

    #[test]
    fn extract_http_status_and_message_scrubs_secrets() {
        let error = HermesError::Provider(
            "line returned HTTP 401 Unauthorized: token=supersecretvalue123".to_owned(),
        );
        let (status, message) = extract_http_status_and_message(&error);
        assert_eq!(status, Some(401));
        assert!(!message.contains("supersecretvalue123"), "{message}");
        assert!(message.contains("[REDACTED]"), "{message}");
    }

    #[test]
    fn oversized_message_text_is_truncated_on_a_char_boundary() {
        let ascii = "a".repeat(MAX_OUTBOUND_MESSAGE_BYTES + 32);
        let msg = OutboundPlatformMessage::new("test", "dest", ascii);
        assert_eq!(msg.text().len(), MAX_OUTBOUND_MESSAGE_BYTES);

        let multibyte = "\u{20ac}".repeat(MAX_OUTBOUND_MESSAGE_BYTES / 3 + 10);
        let msg = OutboundPlatformMessage::new("test", "dest", multibyte);
        assert!(msg.text().len() <= MAX_OUTBOUND_MESSAGE_BYTES);
        assert!(msg.text().chars().all(|ch| ch == '\u{20ac}'));
    }

    #[tokio::test]
    async fn outbox_worker_redacts_scoped_secret_and_caps_custom_transport_error() {
        struct OpaqueErrorTransport {
            payload: String,
        }

        #[async_trait]
        impl OutboundTransport for OpaqueErrorTransport {
            fn platform(&self) -> &'static str {
                "test"
            }

            async fn deliver(
                &self,
                _msg: OutboundPlatformMessage,
            ) -> Result<Option<String>, OutboundError> {
                Err(OutboundError::new(Some(400), false, self.payload.clone()))
            }
        }

        let opaque_val = "opaque-scoped-val-99887766";
        let secret_prefix = &opaque_val[..10];
        let mut scope = SecretScope::in_memory();
        scope.set("HERMES_TEST_OPAQUE", opaque_val).unwrap();
        let outbox = PlatformOutbox::new(scope);

        // Case 1: secret before padding.
        let leading_payload = format!(
            "upstream failed with {opaque_val} {}",
            "x".repeat(MAX_OUTBOUND_RESPONSE_BYTES + 128)
        );
        let transport: Arc<dyn OutboundTransport> = Arc::new(OpaqueErrorTransport {
            payload: leading_payload,
        });
        let mut rx = outbox
            .try_enqueue(
                OutboundPlatformMessage::new("test", "dest", "hello"),
                transport,
            )
            .unwrap();
        match rx.recv().await.unwrap() {
            OutboundDeliveryReceipt::Failed {
                status, message, ..
            } => {
                assert_eq!(status, Some(400));
                assert!(!message.contains(opaque_val), "{message}");
                assert!(message.contains("[REDACTED]"), "{message}");
                assert!(message.len() <= MAX_OUTBOUND_RESPONSE_BYTES);
            }
            other => panic!("expected Failed receipt, got {other:?}"),
        }

        // Case 2: secret straddling the 64 KiB response boundary must not leak a prefix.
        let straddle_64k = format!(
            "{}{opaque_val} tail",
            "x".repeat(MAX_OUTBOUND_RESPONSE_BYTES - 8)
        );
        let transport: Arc<dyn OutboundTransport> = Arc::new(OpaqueErrorTransport {
            payload: straddle_64k,
        });
        let mut rx = outbox
            .try_enqueue(
                OutboundPlatformMessage::new("test", "dest", "hello"),
                transport,
            )
            .unwrap();
        match rx.recv().await.unwrap() {
            OutboundDeliveryReceipt::Failed { message, .. } => {
                assert!(!message.contains(secret_prefix), "leaked 64KiB prefix");
                assert!(message.len() <= MAX_OUTBOUND_RESPONSE_BYTES);
            }
            other => panic!("expected Failed receipt, got {other:?}"),
        }

        // Case 3: secret straddling the 256 KiB outer cap must not leak a prefix either.
        let straddle_256k = format!(
            "{}{opaque_val} tail",
            "x".repeat(MAX_OUTBOUND_MESSAGE_BYTES - 8)
        );
        let transport: Arc<dyn OutboundTransport> = Arc::new(OpaqueErrorTransport {
            payload: straddle_256k,
        });
        let mut rx = outbox
            .try_enqueue(
                OutboundPlatformMessage::new("test", "dest", "hello"),
                transport,
            )
            .unwrap();
        match rx.recv().await.unwrap() {
            OutboundDeliveryReceipt::Failed { message, .. } => {
                assert!(!message.contains(secret_prefix), "leaked 256KiB prefix");
                assert!(message.len() <= MAX_OUTBOUND_RESPONSE_BYTES);
            }
            other => panic!("expected Failed receipt, got {other:?}"),
        }

        outbox.shutdown().await;
    }

    #[tokio::test]
    async fn outbox_worker_does_not_leak_scoped_secret_prefix_straddling_message_cap() {
        use std::sync::Mutex;

        struct CapturingTransport {
            delivered: Arc<Mutex<Vec<String>>>,
        }

        #[async_trait]
        impl OutboundTransport for CapturingTransport {
            fn platform(&self) -> &'static str {
                "test"
            }

            async fn deliver(
                &self,
                msg: OutboundPlatformMessage,
            ) -> Result<Option<String>, OutboundError> {
                self.delivered.lock().unwrap().push(msg.text().to_owned());
                Ok(Some("ok-id".to_owned()))
            }
        }

        let opaque_val = "opaque-msg-cap-val-44556677";
        let secret_prefix = &opaque_val[..10];
        let mut scope = SecretScope::in_memory();
        scope.set("HERMES_TEST_MSG_OPAQUE", opaque_val).unwrap();
        let outbox = PlatformOutbox::new(scope);
        let delivered = Arc::new(Mutex::new(Vec::new()));
        let transport: Arc<dyn OutboundTransport> = Arc::new(CapturingTransport {
            delivered: Arc::clone(&delivered),
        });

        let straddling = format!(
            "{}{opaque_val} suffix",
            "a".repeat(MAX_OUTBOUND_MESSAGE_BYTES - 8)
        );
        let mut rx = outbox
            .try_enqueue(
                OutboundPlatformMessage::new("test", "dest", straddling),
                transport,
            )
            .unwrap();
        let receipt = rx.recv().await.unwrap();
        outbox.shutdown().await;

        assert!(matches!(receipt, OutboundDeliveryReceipt::Sent { .. }));
        let sent = delivered.lock().unwrap();
        assert_eq!(sent.len(), 1);
        assert!(
            !sent[0].contains(secret_prefix),
            "straddling scoped secret prefix leaked at 256 KiB cap"
        );
        assert!(sent[0].len() <= MAX_OUTBOUND_MESSAGE_BYTES);
    }

    #[tokio::test]
    async fn outbox_and_error_pre_trim_straddling_secret_under_expanding_redaction() {
        use std::sync::Mutex;

        struct CapturingTransport {
            delivered: Arc<Mutex<Vec<String>>>,
        }

        #[async_trait]
        impl OutboundTransport for CapturingTransport {
            fn platform(&self) -> &'static str {
                "test"
            }

            async fn deliver(
                &self,
                msg: OutboundPlatformMessage,
            ) -> Result<Option<String>, OutboundError> {
                self.delivered.lock().unwrap().push(msg.text().to_owned());
                Ok(Some("ok-id".to_owned()))
            }
        }

        let short_secret = "abcdef";
        let prefix_marker = format!("PREFIXMARKER{}", "7".repeat(167));
        assert_eq!(prefix_marker.len(), 179);
        let long_secret = format!("{prefix_marker}{}Z", short_secret.repeat(120));
        assert_eq!(long_secret.len(), 900);
        let bulk_secret = format!("BULK{}", "9".repeat(496));
        assert_eq!(bulk_secret.len(), 500);

        let mut scope = SecretScope::in_memory();
        scope.set("HERMES_TEST_SHORT_EXP", short_secret).unwrap();
        scope
            .set("HERMES_TEST_LONG_STRADDLE", &long_secret)
            .unwrap();
        scope.set("HERMES_TEST_BULK_SHRINK", &bulk_secret).unwrap();

        // 1. OutboundPlatformMessage straddling 256 KiB with expanding redaction in the tail.
        let outbox = PlatformOutbox::new(scope.clone());
        let delivered = Arc::new(Mutex::new(Vec::new()));
        let transport: Arc<dyn OutboundTransport> = Arc::new(CapturingTransport {
            delivered: Arc::clone(&delivered),
        });
        let msg_payload = format!(
            "{}{long_secret}",
            "x".repeat(MAX_OUTBOUND_MESSAGE_BYTES - 899)
        );
        assert_eq!(msg_payload.len(), MAX_OUTBOUND_MESSAGE_BYTES + 1);
        let mut rx = outbox
            .try_enqueue(
                OutboundPlatformMessage::new("test", "dest", msg_payload),
                transport,
            )
            .unwrap();
        let receipt = rx.recv().await.unwrap();
        outbox.shutdown().await;
        assert!(matches!(receipt, OutboundDeliveryReceipt::Sent { .. }));
        let sent = delivered.lock().unwrap();
        assert_eq!(sent.len(), 1);
        assert!(
            !sent[0].contains("PREFIXMARKER"),
            "expanding redaction allowed straddling secret prefix to survive 256 KiB cap"
        );
        assert!(sent[0].len() <= MAX_OUTBOUND_MESSAGE_BYTES);

        // 2. OutboundError::scoped_message where leading bulk redactions shrink the output
        // well below 64 KiB so a post-redaction trim would have exposed PREFIXMARKER.
        let bulk_prefix_len = MAX_OUTBOUND_MESSAGE_BYTES - 899;
        let bulk_reps = bulk_prefix_len / bulk_secret.len();
        let bulk_rem = bulk_prefix_len % bulk_secret.len();
        let err_payload = format!(
            "{}{}{long_secret}",
            bulk_secret.repeat(bulk_reps),
            "y".repeat(bulk_rem),
        );
        assert_eq!(err_payload.len(), MAX_OUTBOUND_MESSAGE_BYTES + 1);
        let err = OutboundError::new(Some(500), true, err_payload);
        let rendered = err.scoped_message(&scope);
        assert!(
            !rendered.contains("PREFIXMARKER"),
            "expanding redaction allowed straddling secret prefix to survive OutboundError cap"
        );
        assert!(rendered.len() <= MAX_OUTBOUND_RESPONSE_BYTES);
    }
}
