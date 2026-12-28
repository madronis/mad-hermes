//! Durable outbound delivery queue for cron run results and reconnect reports.
//!
//! [`DeliveryQueue`] persists one JSON snapshot (atomically replaced through a
//! `0600` temp file and `rename`) inside a caller-supplied private `0700`
//! directory, loads it with a symlink-refusing `O_NOFOLLOW` bounded read, and
//! deduplicates enqueues by their deterministic `replay_marker` (upstream
//! `375fa55fd01`) scoped to the `(job_id, platform, target)` routing namespace
//! so replayed cron replies stay tagged and idempotent without dropping
//! deliveries that merely share a marker string.
//! Deliveries run through [`DeliverySink`] implementations with exponential
//! backoff, a bounded dead-letter list, and strict capacity limits: enqueue
//! admission reserves failure-metadata headroom below the hard snapshot
//! limit, and failure stamping sheds `last_error` metadata when needed, so a
//! near-limit snapshot can never permanently wedge delivery. Concurrency
//! is in-process: one [`std::sync::Mutex`] guards the state (never held across
//! `.await`) while an async gate serializes flushes.

#![forbid(unsafe_code)]

use std::collections::{HashSet, VecDeque};
use std::future::Future;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::Redactor;
use hermes_storage::StateStore;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::redelivery::{
    DeliveryFailureLedger, RedeliverySettlement, SettlementDeliverySink,
    StateStoreRedeliverySettlement,
};
use crate::scheduler::{
    MAX_CRON_PLATFORM_BYTES, MAX_CRON_SUMMARY_PRE_REDACT_BYTES, MAX_CRON_TARGET_BYTES,
    is_forbidden_format_char, sanitize_redacted_text, validate_platform_charset,
    validate_target_format,
};

/// Maximum number of items retained in the active pending queue; new
/// enqueues are rejected (fail-closed) once this many are pending so queued
/// deliveries are never silently lost.
pub const MAX_PENDING_DELIVERIES: usize = 1_024;

/// Maximum byte length of one delivery payload; larger payloads are rejected.
pub const MAX_DELIVERY_PAYLOAD_BYTES: usize = 64 * 1_024;

/// Maximum byte length of the persisted queue snapshot; larger state files
/// are refused on load (bounded `O_NOFOLLOW` read) and on write.
pub const MAX_DELIVERY_FILE_BYTES: usize = 16 * 1_024 * 1_024;

/// Default number of delivery attempts before an item is dead-lettered.
pub const DEFAULT_MAX_ATTEMPTS: u32 = 5;

/// Upper bound for `max_attempts` on any enqueued item.
pub const MAX_DELIVERY_ATTEMPTS: u32 = 20;

/// Maximum number of retained dead-lettered items; the oldest entry is
/// evicted (FIFO) once this many are recorded.
pub const MAX_DEAD_LETTERS: usize = 256;

/// Name of the JSON snapshot file inside the private queue directory.
const STATE_FILE_NAME: &str = "delivery-queue.json";

/// Snapshot schema version accepted on load.
const SNAPSHOT_VERSION: u32 = 1;

/// Maximum byte length of queue-assigned identity fields such as `id`,
/// `job_id`, `run_id`, and `replay_marker`.
const MAX_DELIVERY_ID_BYTES: usize = 256;

/// Maximum byte length of a sanitized `last_error`.
const MAX_DELIVERY_ERROR_BYTES: usize = 512;

/// Worst-case serialized growth failure and incomplete-delivery metadata can
/// add: one error and one global warning each require at most twice their byte
/// length after JSON escaping, plus field syntax and numeric growth across
/// every retained queue item.
pub const FAILURE_METADATA_HEADROOM_BYTES: usize =
    4 * MAX_DELIVERY_ERROR_BYTES + 256 + (MAX_PENDING_DELIVERIES + MAX_DEAD_LETTERS) * 24;

/// Maximum serialized snapshot size for which [`DeliveryQueue::enqueue`]
/// still admits a new item: the hard [`MAX_DELIVERY_FILE_BYTES`] limit minus
/// [`FAILURE_METADATA_HEADROOM_BYTES`], so stamping failure metadata on one
/// queued item can never push a snapshot admitted by `enqueue` past the
/// hard limit and wedge [`DeliveryQueue::flush_due`].
pub const MAX_ENQUEUE_SNAPSHOT_BYTES: usize =
    MAX_DELIVERY_FILE_BYTES - FAILURE_METADATA_HEADROOM_BYTES;

/// Base delay in seconds for the exponential retry backoff.
const RETRY_BACKOFF_BASE_SECS: u64 = 30;

/// Upper bound in seconds for the retry backoff delay.
const RETRY_BACKOFF_CAP_SECS: u64 = 3_600;

/// Declared presentation of one outbound delivery.
///
/// A producer's scheduled report is a notice, not a person's message. The
/// typed declaration keeps that distinction out of ad-hoc boolean flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryPresentation {
    /// A background report painted as a notice rather than a direct message.
    Notice,
}

/// One durable outbound delivery queued for a cron run or reconnect report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeliveryItem {
    /// Queue-assigned unique item identifier.
    pub id: String,
    /// Identifier of the cron job that produced this delivery.
    pub job_id: String,
    /// Identifier of the recorded run that produced this delivery. May be
    /// empty for reconnect reports, which are not tied to one run.
    pub run_id: String,
    /// Destination platform label (for example `telegram` or `cli`).
    pub platform: String,
    /// Platform-specific delivery target.
    pub target: String,
    /// Redacted and sanitized message body delivered to the target.
    pub payload: String,
    /// Deterministic marker identifying the upstream reply (upstream
    /// `375fa55fd01`); replays enqueue the same marker and are deduplicated.
    pub replay_marker: String,
    /// Number of delivery attempts made so far.
    pub attempts: u32,
    /// Maximum attempts before the item is moved to the dead-letter list.
    pub max_attempts: u32,
    /// Earliest UNIX timestamp (seconds) at which the next attempt may run.
    pub next_attempt_at_epoch_secs: i64,
    /// UNIX timestamp (seconds) when the item was created.
    pub created_at_epoch_secs: i64,
    /// Whether this item is a reconnect report instead of a cron run result.
    pub is_reconnect_report: bool,
    /// Sanitized error text from the most recent failed attempt.
    pub last_error: Option<String>,
    /// Declared presentation of this item, when it is a scheduled report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presentation: Option<DeliveryPresentation>,
    /// Whether this text alone accounts for the run's entire outbound delivery.
    /// Producers set this only for one destination with no dropped output or
    /// attachments; redelivery settlement stays conservative for every other item.
    #[serde(default)]
    pub completes_run_delivery: bool,
}

impl DeliveryItem {
    /// Build a fresh cron-run delivery with zero recorded attempts.
    ///
    /// Retry bookkeeping starts at the defaults: [`DEFAULT_MAX_ATTEMPTS`]
    /// attempts, the first attempt due immediately at `created_at_epoch_secs`,
    /// and no prior error.
    #[must_use]
    pub fn new_run_delivery(
        job_id: impl Into<String>,
        run_id: impl Into<String>,
        platform: impl Into<String>,
        target: impl Into<String>,
        payload: impl Into<String>,
        replay_marker: impl Into<String>,
        created_at_epoch_secs: i64,
    ) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            job_id: job_id.into(),
            run_id: run_id.into(),
            platform: platform.into(),
            target: target.into(),
            payload: payload.into(),
            replay_marker: replay_marker.into(),
            attempts: 0,
            max_attempts: DEFAULT_MAX_ATTEMPTS,
            next_attempt_at_epoch_secs: created_at_epoch_secs,
            created_at_epoch_secs,
            is_reconnect_report: false,
            last_error: None,
            presentation: None,
            completes_run_delivery: false,
        }
    }

    /// Declare how this delivery should be presented.
    #[must_use]
    pub fn with_presentation(mut self, presentation: DeliveryPresentation) -> Self {
        self.presentation = Some(presentation);
        self
    }

    /// Declare that this item is the run's entire outbound delivery.
    ///
    /// Only complete redelivery of an item with this mark may settle a failed
    /// run. Multi-destination, notice-only, partial, and attachment-bearing
    /// producers must leave the mark unset.
    #[must_use]
    pub const fn with_complete_run_delivery(mut self) -> Self {
        self.completes_run_delivery = true;
        self
    }
}

/// Attachment accounting for one accepted delivery.
///
/// A staging or container path can disappear after validation but before the
/// upload opens it. The message is still delivered, yet the send is reported
/// as incomplete instead of being marked fully complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeliveryAttachmentOutcome {
    /// Every requested attachment was sent with the message.
    Complete,
    /// The message was sent but one or more attachments could not be sent.
    Incomplete {
        /// Number of attachments that were lost or left unpinned.
        incomplete_attachments: usize,
        /// Sanitized explanation of the attachment loss.
        warning: String,
    },
}

impl DeliveryAttachmentOutcome {
    /// Account for a fully complete attachment send.
    #[must_use]
    pub const fn complete() -> Self {
        Self::Complete
    }

    /// Account for a send with `incomplete_attachments` lost attachments.
    ///
    /// The warning is redacted against `secret_scope` and sanitized before it
    /// can be logged or persisted. A zero count collapses to [`Self::Complete`]
    /// so callers cannot report an incomplete send that lost nothing.
    #[must_use]
    pub fn incomplete(
        incomplete_attachments: usize,
        warning: impl Into<String>,
        secret_scope: Option<&SecretScope>,
    ) -> Self {
        let warning = sanitize_persisted_error(&warning.into(), secret_scope);
        if incomplete_attachments == 0 {
            return Self::Complete;
        }
        Self::Incomplete {
            incomplete_attachments,
            warning,
        }
    }

    /// Whether every requested attachment was sent.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self, Self::Complete)
    }

    /// Number of attachments that could not be sent.
    #[must_use]
    pub const fn incomplete_attachments(&self) -> usize {
        match self {
            Self::Complete => 0,
            Self::Incomplete {
                incomplete_attachments,
                ..
            } => *incomplete_attachments,
        }
    }

    /// Sanitized warning describing an incomplete send, when any.
    #[must_use]
    pub fn warning(&self) -> Option<&str> {
        match self {
            Self::Complete => None,
            Self::Incomplete { warning, .. } => Some(warning),
        }
    }

    /// Convert the attachment accounting into a delivery outcome.
    #[must_use]
    pub fn into_delivery_outcome(self) -> DeliveryOutcome {
        match self {
            Self::Complete => DeliveryOutcome::Delivered,
            Self::Incomplete {
                incomplete_attachments,
                warning,
            } => DeliveryOutcome::DeliveredIncomplete {
                incomplete_attachments,
                warning,
            },
        }
    }
}

/// Outcome of one delivery attempt reported by a [`DeliverySink`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeliveryOutcome {
    /// The target accepted the delivery with every attachment.
    Delivered,
    /// The target accepted the message but one or more staged attachments
    /// could not be sent, so the send is deliberately not marked complete.
    DeliveredIncomplete {
        /// Number of attachments that were lost or left unpinned.
        incomplete_attachments: usize,
        /// Sanitized explanation of the attachment loss.
        warning: String,
    },
    /// A transient failure; the item stays queued and retries with
    /// exponential backoff.
    RetryableError(String),
    /// An unrecoverable failure; the item is moved to the dead-letter list.
    PermanentError(String),
}

impl DeliveryOutcome {
    /// Number of attachments that could not be sent with an accepted message.
    #[must_use]
    pub const fn incomplete_attachments(&self) -> usize {
        match self {
            Self::DeliveredIncomplete {
                incomplete_attachments,
                ..
            } => *incomplete_attachments,
            Self::Delivered | Self::RetryableError(_) | Self::PermanentError(_) => 0,
        }
    }

    /// Whether the accepted message carried every requested attachment.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self, Self::Delivered)
    }
}

/// Point-in-time counters describing the queue contents.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeliveryStatusSummary {
    /// Items currently waiting in the active pending queue.
    pub pending: usize,
    /// Pending items flagged as reconnect reports.
    pub pending_reconnect_reports: usize,
    /// Items moved out of the active queue after exhausting retries or a
    /// permanent failure.
    pub dead_lettered: usize,
    /// Items delivered completely, with no missing attachments.
    pub delivered: usize,
    /// Accepted items whose attachment set was incomplete.
    #[serde(default)]
    pub delivered_incomplete: usize,
    /// Redacted warning from the most recent incomplete delivery.
    #[serde(default)]
    pub last_warning: Option<String>,
}

/// Result of one [`DeliveryQueue::flush_due`] pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlushReport {
    /// Items delivered completely during this flush.
    pub delivered: usize,
    /// Items rescheduled with a later retry attempt.
    pub retried: usize,
    /// Items moved to the dead-letter list during this flush.
    pub dead_lettered: usize,
    /// Reconnect reports that were pending when the flush started, counted
    /// before any retry stamping (upstream `ae949fb7d81`).
    pub pending_reconnect_reports: usize,
    /// Items delivered with one or more missing attachments during this flush.
    #[serde(default)]
    pub incomplete_deliveries: usize,
    /// Attachments reported as missing across incomplete deliveries.
    #[serde(default)]
    pub incomplete_attachments: usize,
}

/// Future returned by a [`DeliverySink::deliver`] call.
pub type DeliveryFuture<'a> = Pin<Box<dyn Future<Output = DeliveryOutcome> + Send + 'a>>;

/// Outbound delivery interface consumed by [`DeliveryQueue::flush_due`].
///
/// Implementations return a boxed future so the crate needs no async-trait
/// dependency, mirroring [`crate::scheduler::JobExecutor`].
pub trait DeliverySink: Send + Sync {
    /// Attempt one delivery of `item` and report its outcome.
    fn deliver(&self, item: &DeliveryItem) -> DeliveryFuture<'_>;
}

impl<F> DeliverySink for F
where
    F: Fn(&DeliveryItem) -> DeliveryOutcome + Send + Sync,
{
    fn deliver(&self, item: &DeliveryItem) -> DeliveryFuture<'_> {
        Box::pin(std::future::ready(self(item)))
    }
}

/// On-disk snapshot persisted after every queue mutation.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct DeliverySnapshot {
    /// Snapshot schema version.
    version: u32,
    /// Active queue items in enqueue order.
    pending: Vec<DeliveryItem>,
    /// Dead-lettered items, oldest first.
    dead_letters: VecDeque<DeliveryItem>,
    /// Monotonic count of completely delivered items.
    #[serde(default)]
    delivered: usize,
    /// Monotonic count of accepted but incomplete deliveries.
    #[serde(default)]
    delivered_incomplete: usize,
    /// Sanitized warning from the most recent incomplete delivery.
    #[serde(default)]
    last_warning: Option<String>,
}

#[derive(Debug, Default, Clone)]
struct QueueState {
    pending: Vec<DeliveryItem>,
    dead_letters: VecDeque<DeliveryItem>,
    delivered: usize,
    delivered_incomplete: usize,
    last_warning: Option<String>,
}

impl QueueState {
    /// Whether any pending or dead-lettered item carries `replay_marker` in the
    /// same `(job_id, platform, target)` routing namespace.
    ///
    /// Scoping the marker prevents a colliding or pre-enqueued marker belonging
    /// to another job, platform, or target from silently suppressing a
    /// legitimate delivery.
    fn contains_marker(
        &self,
        job_id: &str,
        platform: &str,
        target: &str,
        replay_marker: &str,
    ) -> bool {
        self.pending
            .iter()
            .chain(self.dead_letters.iter())
            .any(|item| {
                item.replay_marker == replay_marker
                    && item.job_id == job_id
                    && item.platform == platform
                    && item.target == target
            })
    }
}

/// Optional durable settlement attached to a [`DeliveryQueue`].
#[derive(Default)]
struct DurableSettlement(Mutex<Option<Arc<dyn RedeliverySettlement>>>);

impl std::fmt::Debug for DurableSettlement {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let configured = self.0.lock().is_ok_and(|settlement| settlement.is_some());
        formatter
            .debug_struct("DurableSettlement")
            .field("configured", &configured)
            .finish()
    }
}

/// Settlement offered to both the in-memory ledger and an optional durable
/// callback.
struct CompositeSettlement<'a> {
    ledger: &'a DeliveryFailureLedger,
    durable: Option<Arc<dyn RedeliverySettlement>>,
}

impl RedeliverySettlement for CompositeSettlement<'_> {
    fn settle_redelivered(&self, obligation_id: &str, job_id: &str, run_id: &str) -> bool {
        let ledger = self
            .ledger
            .settle_redelivered(obligation_id, job_id, run_id);
        let Some(durable) = self.durable.as_deref() else {
            return ledger;
        };
        let settled = durable.settle_redelivered(obligation_id, job_id, run_id);
        if !settled {
            tracing::warn!(
                obligation_id = %obligation_id,
                job_id = %job_id,
                run_id = %run_id,
                "durable cron redelivery settlement was not recorded"
            );
        }
        settled
    }
}

/// Durable, file-backed outbound delivery queue for cron run results.
///
/// State lives in-process behind a [`std::sync::Mutex`] that is never held
/// across `.await`; every mutation is applied to a private draft and then
/// persisted atomically (temp file plus `rename`) before the live state is
/// swapped in, so a failed write never corrupts the in-memory queue.
#[derive(Debug)]
pub struct DeliveryQueue {
    state: Mutex<QueueState>,
    flush_gate: tokio::sync::Mutex<()>,
    state_path: PathBuf,
    secrets: Option<SecretScope>,
    delivery_failures: DeliveryFailureLedger,
    durable_settlement: DurableSettlement,
}

impl DeliveryQueue {
    /// Open (or create) the durable queue stored under `directory`.
    ///
    /// The directory is created with owner-only `0700` permissions when
    /// missing and must not traverse symlinks (see
    /// [`hermes_core::ensure_private_dir`]). An existing snapshot is loaded
    /// with a symlink-refusing bounded read; a missing snapshot starts an
    /// empty queue.
    pub fn open(directory: &Path) -> HermesResult<Self> {
        hermes_core::ensure_private_dir(directory)?;
        let state_path = directory.join(STATE_FILE_NAME);
        let state = load_state(&state_path)?;
        Ok(Self {
            state: Mutex::new(state),
            flush_gate: tokio::sync::Mutex::new(()),
            state_path,
            secrets: None,
            delivery_failures: DeliveryFailureLedger::default(),
            durable_settlement: DurableSettlement::default(),
        })
    }

    /// Attach a durable settlement callback to this queue.
    ///
    /// Every completely redelivered whole-run obligation is offered to this
    /// callback in addition to the in-memory failure ledger. Reattaching
    /// replaces the previous callback; settlement implementations must be
    /// idempotent.
    pub fn attach_delivery_settlement(&self, settlement: Arc<dyn RedeliverySettlement>) {
        *self
            .durable_settlement
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(settlement);
    }

    /// Attach durable settlement backed by `store`.
    ///
    /// This is the production wiring: a settled obligation is recorded in the
    /// store's settlement table before the queue drops the delivered item.
    pub fn attach_state_store_settlement(&self, store: Arc<StateStore>) {
        self.attach_delivery_settlement(Arc::new(StateStoreRedeliverySettlement::new(store)));
    }

    /// Add profile-scoped secrets used to redact delivery payloads and
    /// persisted delivery errors.
    #[must_use]
    pub fn with_secret_scope(mut self, secrets: SecretScope) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Enqueue `item` for durable delivery.
    ///
    /// Returns `Ok(false)` when an item with the same `replay_marker` is
    /// already pending or dead-lettered for the same `(job_id, platform,
    /// target)` routing namespace (idempotent replay, upstream
    /// `375fa55fd01`). A marker that only collides across a different job,
    /// platform, or target is admitted as a distinct delivery. Retry
    /// bookkeeping is normalized for fresh items: the queue assigns a new
    /// `id`, resets `attempts` and `last_error`, clamps `max_attempts` into
    /// `1..=[MAX_DELIVERY_ATTEMPTS]` (using [`DEFAULT_MAX_ATTEMPTS`] for
    /// zero), and schedules the first attempt at `created_at_epoch_secs`.
    /// The payload is redacted through [`Redactor::redact_text`] (built-in
    /// credential shapes always, plus profile-scoped secrets when configured)
    /// before and after control characters are stripped, and only then
    /// truncated, so credentials never reach the durable snapshot. Oversize
    /// payloads,
    /// invalid routing fields, and a full queue (see
    /// [`MAX_PENDING_DELIVERIES`]) are rejected with explicit errors instead
    /// of silently dropping pending deliveries. Snapshot admission also
    /// reserves [`FAILURE_METADATA_HEADROOM_BYTES`] below
    /// [`MAX_DELIVERY_FILE_BYTES`] (see [`MAX_ENQUEUE_SNAPSHOT_BYTES`]) so
    /// later failure metadata stamped on queued items cannot push the
    /// snapshot past the hard limit.
    pub fn enqueue(&self, item: DeliveryItem) -> HermesResult<bool> {
        validate_identity_field("job_id", &item.job_id, MAX_DELIVERY_ID_BYTES)?;
        validate_identity_field("platform", &item.platform, MAX_CRON_PLATFORM_BYTES)?;
        validate_identity_field("target", &item.target, MAX_CRON_TARGET_BYTES)?;
        validate_identity_field("replay_marker", &item.replay_marker, MAX_DELIVERY_ID_BYTES)?;
        validate_platform_charset("delivery", &item.platform)?;
        validate_target_format("delivery", &item.target)?;
        if item.is_reconnect_report {
            validate_bounded_text("run_id", &item.run_id, MAX_DELIVERY_ID_BYTES)?;
        } else {
            validate_identity_field("run_id", &item.run_id, MAX_DELIVERY_ID_BYTES)?;
        }
        if item.payload.len() > MAX_DELIVERY_PAYLOAD_BYTES {
            return Err(HermesError::Validation(format!(
                "delivery payload exceeds maximum length of {MAX_DELIVERY_PAYLOAD_BYTES} bytes"
            )));
        }
        // Redact before and after control/invisible stripping so a credential
        // split by a removed character cannot be reassembled into plaintext,
        // and only truncate after both passes. The payload is already bounded
        // above, so each pass sees the whole value.
        let redacted = Redactor::redact_text(&item.payload, self.secrets.as_ref());
        let cleaned = sanitize_delivery_text(&redacted, redacted.len());
        let redacted = Redactor::redact_text(&cleaned, self.secrets.as_ref());
        let payload = sanitize_delivery_text(&redacted, MAX_DELIVERY_PAYLOAD_BYTES);
        let created_at_epoch_secs = item.created_at_epoch_secs;
        let normalized = DeliveryItem {
            id: Uuid::new_v4().to_string(),
            payload,
            attempts: 0,
            max_attempts: normalize_max_attempts(item.max_attempts),
            next_attempt_at_epoch_secs: created_at_epoch_secs,
            last_error: None,
            ..item
        };
        let mut state = self.lock_state()?;
        if state.contains_marker(
            &normalized.job_id,
            &normalized.platform,
            &normalized.target,
            &normalized.replay_marker,
        ) {
            return Ok(false);
        }
        if state.pending.len() >= MAX_PENDING_DELIVERIES {
            return Err(HermesError::Validation(format!(
                "delivery queue is full; {MAX_PENDING_DELIVERIES} items already pending"
            )));
        }
        let mut draft = state.clone();
        draft.pending.push(normalized);
        let bytes = serialize_snapshot(&draft)?;
        if bytes.len() > MAX_ENQUEUE_SNAPSHOT_BYTES {
            return Err(HermesError::Validation(format!(
                "delivery queue snapshot of {} bytes would exceed the enqueue admit limit of \
                 {MAX_ENQUEUE_SNAPSHOT_BYTES} bytes ({FAILURE_METADATA_HEADROOM_BYTES} bytes of \
                 failure-metadata headroom are reserved below the {MAX_DELIVERY_FILE_BYTES}-byte \
                 limit)",
                bytes.len()
            )));
        }
        write_snapshot_atomic(&self.state_path, &bytes)?;
        *state = draft;
        Ok(true)
    }

    /// Summarize the current queue contents.
    pub fn status(&self) -> HermesResult<DeliveryStatusSummary> {
        let state = self.lock_state()?;
        Ok(DeliveryStatusSummary {
            pending: state.pending.len(),
            pending_reconnect_reports: state
                .pending
                .iter()
                .filter(|item| item.is_reconnect_report)
                .count(),
            dead_lettered: state.dead_letters.len(),
            delivered: state.delivered,
            delivered_incomplete: state.delivered_incomplete,
            last_warning: state.last_warning.clone(),
        })
    }

    /// Record an accepted delivery that did not pass through the pending queue.
    ///
    /// Complete and incomplete outcomes update the same durable counters used by
    /// [`DeliveryQueue::flush_due`]. Retryable and permanent failures have no
    /// pending item to transition and are rejected.
    pub fn record_direct_outcome(&self, outcome: &DeliveryOutcome) -> HermesResult<()> {
        match outcome {
            DeliveryOutcome::Delivered
            | DeliveryOutcome::DeliveredIncomplete {
                incomplete_attachments: 0,
                ..
            } => self.commit("direct-delivery", |draft| {
                draft.delivered = draft.delivered.saturating_add(1);
            }),
            DeliveryOutcome::DeliveredIncomplete { warning, .. } => {
                self.commit("direct-delivery", |draft| {
                    draft.delivered_incomplete = draft.delivered_incomplete.saturating_add(1);
                    draft.last_warning =
                        Some(sanitize_persisted_error(warning, self.secrets.as_ref()));
                })
            }
            DeliveryOutcome::RetryableError(_) | DeliveryOutcome::PermanentError(_) => {
                Err(HermesError::Validation(
                    "direct delivery recording requires an accepted outcome".to_owned(),
                ))
            }
        }
    }

    /// Snapshot the pending items in enqueue order.
    pub fn pending(&self) -> HermesResult<Vec<DeliveryItem>> {
        Ok(self.lock_state()?.pending.clone())
    }

    /// Snapshot the dead-lettered items, oldest first.
    pub fn dead_letters(&self) -> HermesResult<Vec<DeliveryItem>> {
        Ok(self.lock_state()?.dead_letters.iter().cloned().collect())
    }

    /// Deliver every pending item whose `next_attempt_at_epoch_secs` is due.
    ///
    /// Due items are attempted one at a time through `sink`.
    /// [`DeliveryOutcome::Delivered`] removes the item and increments the
    /// durable complete-delivery counter. [`DeliveryOutcome::DeliveredIncomplete`]
    /// increments the separate durable incomplete counter and stores its redacted
    /// warning; neither is folded into ordinary `delivered`.
    /// [`DeliveryOutcome::RetryableError`]
    /// increments `attempts`, records the sanitized error, and reschedules
    /// with exponential backoff (`30 s * 2^(attempts-1)` capped at `3_600 s`),
    /// moving the item to the bounded dead-letter list once `max_attempts` is
    /// reached; [`DeliveryOutcome::PermanentError`] dead-letters immediately.
    /// Concurrent flushes are serialized by an async gate and no state lock
    /// is held while awaiting the sink.
    ///
    /// Upstream `ae949fb7d81` invariant: [`FlushReport::pending_reconnect_reports`]
    /// is counted from the pending queue **before** this flush stamps any
    /// retry attempt or advances any `next_attempt_at_epoch_secs`, so the
    /// reconnect-report backlog is reported exactly once and never masked by
    /// in-flight retry stamping or same-flush deliveries.
    pub async fn flush_due(
        &self,
        now_epoch_secs: i64,
        sink: &dyn DeliverySink,
    ) -> HermesResult<FlushReport> {
        self.flush_due_matching(now_epoch_secs, sink, |_| true)
            .await
    }

    /// Deliver every due pending item for one of `platforms`.
    ///
    /// Platform names are compared ASCII case-insensitively and every other
    /// platform's pending items are left untouched, so independent delivery
    /// sinks can share one durable queue without dead-lettering each other's
    /// items.
    pub async fn flush_due_for_platforms(
        &self,
        now_epoch_secs: i64,
        sink: &dyn DeliverySink,
        platforms: &[&str],
    ) -> HermesResult<FlushReport> {
        self.flush_due_matching(now_epoch_secs, sink, |item| {
            platforms
                .iter()
                .any(|platform| item.platform.eq_ignore_ascii_case(platform))
        })
        .await
    }

    async fn flush_due_matching<F>(
        &self,
        now_epoch_secs: i64,
        sink: &dyn DeliverySink,
        include: F,
    ) -> HermesResult<FlushReport>
    where
        F: Fn(&DeliveryItem) -> bool,
    {
        let _flush_guard = self.flush_gate.lock().await;
        let (pending_reconnect_reports, due) = {
            let state = self.lock_state()?;
            let due: Vec<DeliveryItem> = state
                .pending
                .iter()
                .filter(|item| item.next_attempt_at_epoch_secs <= now_epoch_secs && include(item))
                .cloned()
                .collect();
            let reconnect_reports = state
                .pending
                .iter()
                .filter(|item| item.is_reconnect_report && include(item))
                .count();
            (reconnect_reports, due)
        };
        let mut report = FlushReport {
            delivered: 0,
            retried: 0,
            dead_lettered: 0,
            pending_reconnect_reports,
            incomplete_deliveries: 0,
            incomplete_attachments: 0,
        };
        let durable = match self.durable_settlement.0.lock() {
            Ok(settlement) => settlement.clone(),
            Err(_) => None,
        };
        let settlement = CompositeSettlement {
            ledger: &self.delivery_failures,
            durable,
        };
        let settling_sink = SettlementDeliverySink::new(sink, &settlement);
        // Backoff stamps are anchored to the caller-supplied `now_epoch_secs`
        // so deterministic callers and tests observe exact, reproducible
        // retry instants; ordinary callers pass the current time.
        for item in due {
            if item.last_error.is_some() {
                self.delivery_failures.record_failure(&item);
            }
            match settling_sink.deliver(&item).await {
                DeliveryOutcome::Delivered
                | DeliveryOutcome::DeliveredIncomplete {
                    incomplete_attachments: 0,
                    ..
                } => {
                    self.commit(&item.id, |draft| mark_delivered(draft, &item))?;
                    report.delivered += 1;
                }
                DeliveryOutcome::DeliveredIncomplete {
                    incomplete_attachments,
                    warning,
                } => {
                    self.commit(&item.id, |draft| {
                        mark_delivered_incomplete(draft, &item, &warning, self.secrets.as_ref());
                    })?;
                    self.delivery_failures.record_failure(&item);
                    report.incomplete_deliveries += 1;
                    report.incomplete_attachments = report
                        .incomplete_attachments
                        .saturating_add(incomplete_attachments);
                }
                DeliveryOutcome::RetryableError(error) => {
                    let dead_lettered = self.commit(&item.id, |draft| {
                        apply_retryable_failure(
                            draft,
                            &item,
                            &error,
                            now_epoch_secs,
                            self.secrets.as_ref(),
                        )
                    })?;
                    self.delivery_failures.record_failure(&item);
                    if dead_lettered {
                        report.dead_lettered += 1;
                    } else {
                        report.retried += 1;
                    }
                }
                DeliveryOutcome::PermanentError(error) => {
                    self.commit(&item.id, |draft| {
                        apply_permanent_failure(draft, &item, &error, self.secrets.as_ref());
                    })?;
                    self.delivery_failures.record_failure(&item);
                    report.dead_lettered += 1;
                }
            }
        }
        Ok(report)
    }

    fn lock_state(&self) -> HermesResult<MutexGuard<'_, QueueState>> {
        self.state
            .lock()
            .map_err(|_| HermesError::Storage("delivery queue state mutex is poisoned".to_owned()))
    }

    /// Apply `mutate` to a private draft of the queue state and persist it
    /// atomically; the live state is only swapped in after a successful
    /// write, so a failed write leaves the queue untouched.
    ///
    /// `mutated_id` identifies the item the mutation stamped. When the
    /// serialized draft would exceed [`MAX_DELIVERY_FILE_BYTES`], failure
    /// metadata (`last_error`) is omitted instead of failing the write (see
    /// [`shed_failure_metadata`]) so a near-limit snapshot still records its
    /// retry or dead-letter transition and [`DeliveryQueue::flush_due`]
    /// cannot wedge permanently.
    fn commit<T, F>(&self, mutated_id: &str, mutate: F) -> HermesResult<T>
    where
        F: FnOnce(&mut QueueState) -> T,
    {
        let mut state = self.lock_state()?;
        let mut draft = state.clone();
        let result = mutate(&mut draft);
        let bytes = serialize_snapshot(&draft)?;
        let bytes = shed_failure_metadata(&mut draft, mutated_id, bytes)?;
        write_snapshot_atomic(&self.state_path, &bytes)?;
        *state = draft;
        Ok(result)
    }
}

/// Remove `item` from the pending queue and increment the complete-delivery counter.
fn mark_delivered(state: &mut QueueState, item: &DeliveryItem) {
    state.pending.retain(|queued| queued.id != item.id);
    state.delivered = state.delivered.saturating_add(1);
}

/// Persist an accepted but incomplete delivery separately from full success.
fn mark_delivered_incomplete(
    state: &mut QueueState,
    item: &DeliveryItem,
    warning: &str,
    secrets: Option<&SecretScope>,
) {
    state.pending.retain(|queued| queued.id != item.id);
    state.delivered_incomplete = state.delivered_incomplete.saturating_add(1);
    state.last_warning = Some(sanitize_persisted_error(warning, secrets));
}

/// Stamp one retryable failure, dead-lettering the item once `max_attempts`
/// is reached; returns whether the item was dead-lettered.
fn apply_retryable_failure(
    state: &mut QueueState,
    item: &DeliveryItem,
    raw_error: &str,
    now_epoch_secs: i64,
    secrets: Option<&SecretScope>,
) -> bool {
    let Some(position) = state.pending.iter().position(|queued| queued.id == item.id) else {
        // The item left the queue before this outcome applied; nothing to stamp.
        return false;
    };
    let attempts = item.attempts.saturating_add(1);
    let dead_lettered = attempts >= normalize_max_attempts(item.max_attempts);
    let mut updated = item.clone();
    updated.attempts = attempts;
    updated.last_error = Some(sanitize_persisted_error(raw_error, secrets));
    updated.next_attempt_at_epoch_secs = if dead_lettered {
        now_epoch_secs
    } else {
        next_retry_epoch_secs(now_epoch_secs, attempts)
    };
    if dead_lettered {
        state.pending.remove(position);
        push_dead_letter(state, updated);
    } else {
        state.pending[position] = updated;
    }
    dead_lettered
}

/// Move `item` straight to the dead-letter list after a permanent failure.
fn apply_permanent_failure(
    state: &mut QueueState,
    item: &DeliveryItem,
    raw_error: &str,
    secrets: Option<&SecretScope>,
) {
    let Some(position) = state.pending.iter().position(|queued| queued.id == item.id) else {
        return;
    };
    let mut dead = item.clone();
    dead.last_error = Some(sanitize_persisted_error(raw_error, secrets));
    state.pending.remove(position);
    push_dead_letter(state, dead);
}

/// Append `item` to the bounded dead-letter list, evicting the oldest entry
/// once [`MAX_DEAD_LETTERS`] is reached (FIFO).
fn push_dead_letter(state: &mut QueueState, item: DeliveryItem) {
    if state.dead_letters.len() >= MAX_DEAD_LETTERS {
        state.dead_letters.pop_front();
    }
    state.dead_letters.push_back(item);
}

/// Earliest epoch second for retry number `attempts`: `30 s * 2^(attempts-1)`
/// capped at `3_600 s`, computed with saturating arithmetic.
fn next_retry_epoch_secs(now_epoch_secs: i64, attempts: u32) -> i64 {
    let exponent = attempts.saturating_sub(1);
    let delay_secs = RETRY_BACKOFF_BASE_SECS
        .saturating_mul(2_u64.saturating_pow(exponent))
        .min(RETRY_BACKOFF_CAP_SECS);
    now_epoch_secs.saturating_add(i64::try_from(delay_secs).unwrap_or(i64::MAX))
}

/// Clamp `max_attempts` into `1..=[MAX_DELIVERY_ATTEMPTS]`, substituting
/// [`DEFAULT_MAX_ATTEMPTS`] for zero.
fn normalize_max_attempts(max_attempts: u32) -> u32 {
    if max_attempts == 0 {
        DEFAULT_MAX_ATTEMPTS
    } else {
        max_attempts.min(MAX_DELIVERY_ATTEMPTS)
    }
}

/// Strip control and invisible characters (mapping `\r`, `\n`, and `\t` to
/// spaces) and truncate UTF-8-safely at `max_bytes`.
fn sanitize_delivery_text(raw: &str, max_bytes: usize) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(max_bytes));
    for character in raw.chars() {
        let mapped = match character {
            '\r' | '\n' | '\t' => ' ',
            other if other.is_control() || is_forbidden_format_char(other) => continue,
            other => other,
        };
        if cleaned.len() + mapped.len_utf8() > max_bytes {
            break;
        }
        cleaned.push(mapped);
    }
    cleaned
}

/// Bound a raw sink error, then sanitize and truncate it for persistence as
/// `last_error`. Redaction runs before and after control stripping, and final
/// truncation follows both passes, so neither a control-split credential nor
/// one straddling the byte bound survives as plaintext.
fn sanitize_persisted_error(raw_error: &str, secrets: Option<&SecretScope>) -> String {
    sanitize_redacted_text(
        raw_error,
        secrets,
        MAX_DELIVERY_ERROR_BYTES,
        MAX_CRON_SUMMARY_PRE_REDACT_BYTES,
    )
}

/// Validate that a required identity field is non-empty, control-character
/// free, and within its bound.
fn validate_identity_field(label: &str, value: &str, max_bytes: usize) -> HermesResult<()> {
    if value.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "delivery {label} must not be empty"
        )));
    }
    validate_bounded_text(label, value, max_bytes)
}

/// Validate that an optional identity field is control-character free and
/// within its bound (empty values are allowed).
fn validate_bounded_text(label: &str, value: &str, max_bytes: usize) -> HermesResult<()> {
    if value.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "delivery {label} exceeds maximum length of {max_bytes} bytes"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "delivery {label} must not contain control characters"
        )));
    }
    Ok(())
}

/// Validate one item loaded from a snapshot so tampered files fail closed.
fn validate_loaded_item(item: &DeliveryItem) -> HermesResult<()> {
    validate_identity_field("id", &item.id, MAX_DELIVERY_ID_BYTES)?;
    validate_identity_field("job_id", &item.job_id, MAX_DELIVERY_ID_BYTES)?;
    validate_identity_field("platform", &item.platform, MAX_CRON_PLATFORM_BYTES)?;
    validate_identity_field("target", &item.target, MAX_CRON_TARGET_BYTES)?;
    validate_identity_field("replay_marker", &item.replay_marker, MAX_DELIVERY_ID_BYTES)?;
    validate_platform_charset("delivery", &item.platform)?;
    validate_target_format("delivery", &item.target)?;
    if item.is_reconnect_report {
        validate_bounded_text("run_id", &item.run_id, MAX_DELIVERY_ID_BYTES)?;
    } else {
        validate_identity_field("run_id", &item.run_id, MAX_DELIVERY_ID_BYTES)?;
    }
    if item.max_attempts == 0 || item.max_attempts > MAX_DELIVERY_ATTEMPTS {
        return Err(HermesError::Security(format!(
            "delivery max_attempts ({}) for replay marker '{}' must be between 1 and \
             {MAX_DELIVERY_ATTEMPTS}",
            item.max_attempts, item.replay_marker
        )));
    }
    if item.payload.len() > MAX_DELIVERY_PAYLOAD_BYTES {
        return Err(HermesError::Security(format!(
            "delivery payload for replay marker '{}' exceeds \
             the {MAX_DELIVERY_PAYLOAD_BYTES}-byte limit",
            item.replay_marker
        )));
    }
    if item.payload.chars().any(char::is_control) {
        return Err(HermesError::Security(format!(
            "delivery payload for replay marker '{}' contains control characters",
            item.replay_marker
        )));
    }
    if let Some(error) = item.last_error.as_deref() {
        if error.len() > MAX_DELIVERY_ERROR_BYTES {
            return Err(HermesError::Security(format!(
                "delivery last_error for replay marker '{}' exceeds \
                 the {MAX_DELIVERY_ERROR_BYTES}-byte limit",
                item.replay_marker
            )));
        }
        if error.chars().any(char::is_control) {
            return Err(HermesError::Security(format!(
                "delivery last_error for replay marker '{}' contains control characters",
                item.replay_marker
            )));
        }
    }
    Ok(())
}

/// Reject malformed warnings loaded from disk before exposing them in status.
fn validate_persisted_warning(warning: &str) -> HermesResult<()> {
    if warning.len() > MAX_DELIVERY_ERROR_BYTES {
        return Err(HermesError::Security(
            "delivery last_warning exceeds the persisted warning limit".to_owned(),
        ));
    }
    if warning.chars().any(char::is_control) {
        return Err(HermesError::Security(
            "delivery last_warning contains control characters".to_owned(),
        ));
    }
    Ok(())
}

/// Load the queue state from `state_path`, returning an empty state when the
/// snapshot does not exist.
fn load_state(state_path: &Path) -> HermesResult<QueueState> {
    let Some((file, meta)) =
        hermes_core::open_regular_nofollow(state_path, "delivery queue state", false)?
    else {
        return Ok(QueueState::default());
    };
    let max_bytes_u64 = u64::try_from(MAX_DELIVERY_FILE_BYTES).unwrap_or(u64::MAX);
    if meta.len() > max_bytes_u64 {
        return Err(HermesError::Security(format!(
            "delivery queue state exceeds the {MAX_DELIVERY_FILE_BYTES}-byte limit: {}",
            state_path.display()
        )));
    }
    let mut bytes = Vec::new();
    file.take(max_bytes_u64.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_DELIVERY_FILE_BYTES {
        return Err(HermesError::Security(format!(
            "delivery queue state exceeds the {MAX_DELIVERY_FILE_BYTES}-byte limit: {}",
            state_path.display()
        )));
    }
    let snapshot: DeliverySnapshot = serde_json::from_slice(&bytes).map_err(|error| {
        HermesError::Serialization(format!(
            "invalid delivery queue state in {}: {error}",
            state_path.display()
        ))
    })?;
    queue_state_from_snapshot(snapshot, state_path)
}

/// Convert and validate a deserialized snapshot, rejecting unknown versions
/// and capacity or per-item violations.
fn queue_state_from_snapshot(
    snapshot: DeliverySnapshot,
    state_path: &Path,
) -> HermesResult<QueueState> {
    if snapshot.version != SNAPSHOT_VERSION {
        return Err(HermesError::Serialization(format!(
            "unsupported delivery queue snapshot version {} in {}",
            snapshot.version,
            state_path.display()
        )));
    }
    if snapshot.pending.len() > MAX_PENDING_DELIVERIES
        || snapshot.dead_letters.len() > MAX_DEAD_LETTERS
    {
        return Err(HermesError::Security(format!(
            "delivery queue state exceeds capacity limits: {}",
            state_path.display()
        )));
    }
    let total = snapshot
        .pending
        .len()
        .saturating_add(snapshot.dead_letters.len());
    let mut seen_ids: HashSet<&str> = HashSet::with_capacity(total);
    let mut seen_markers: HashSet<(&str, &str, &str, &str)> = HashSet::with_capacity(total);
    for item in snapshot.pending.iter().chain(snapshot.dead_letters.iter()) {
        validate_loaded_item(item)?;
        if !seen_ids.insert(item.id.as_str()) {
            return Err(HermesError::Security(format!(
                "duplicate delivery id '{}' in {}",
                item.id,
                state_path.display()
            )));
        }
        let marker_key = (
            item.job_id.as_str(),
            item.platform.as_str(),
            item.target.as_str(),
            item.replay_marker.as_str(),
        );
        if !seen_markers.insert(marker_key) {
            return Err(HermesError::Security(format!(
                "duplicate delivery replay_marker '{}' for job '{}', platform '{}', target '{}' in \
                 {}",
                item.replay_marker,
                item.job_id,
                item.platform,
                item.target,
                state_path.display()
            )));
        }
    }
    if let Some(warning) = snapshot.last_warning.as_deref() {
        validate_persisted_warning(warning)?;
    }
    Ok(QueueState {
        pending: snapshot.pending,
        dead_letters: snapshot.dead_letters,
        delivered: snapshot.delivered,
        delivered_incomplete: snapshot.delivered_incomplete,
        last_warning: snapshot.last_warning,
    })
}

/// Serialize `state` into its on-disk snapshot representation.
fn serialize_snapshot(state: &QueueState) -> HermesResult<Vec<u8>> {
    let snapshot = DeliverySnapshot {
        version: SNAPSHOT_VERSION,
        pending: state.pending.clone(),
        dead_letters: state.dead_letters.clone(),
        delivered: state.delivered,
        delivered_incomplete: state.delivered_incomplete,
        last_warning: state.last_warning.clone(),
    };
    serde_json::to_vec(&snapshot)
        .map_err(|error| HermesError::Serialization(format!("delivery queue snapshot: {error}")))
}

/// Omit optional error and warning metadata until the serialized draft fits
/// [`MAX_DELIVERY_FILE_BYTES`], preserving every delivery transition. A global
/// incomplete-delivery warning is shed first, followed by the freshly stamped
/// error on `mutated_id`, then any remaining errors. Counters continue to
/// distinguish complete and incomplete deliveries even without optional text.
fn shed_failure_metadata(
    draft: &mut QueueState,
    mutated_id: &str,
    mut bytes: Vec<u8>,
) -> HermesResult<Vec<u8>> {
    if bytes.len() <= MAX_DELIVERY_FILE_BYTES {
        return Ok(bytes);
    }
    if draft.last_warning.is_some() {
        draft.last_warning = None;
        bytes = serialize_snapshot(draft)?;
        if bytes.len() <= MAX_DELIVERY_FILE_BYTES {
            return Ok(bytes);
        }
    }
    for item in draft
        .pending
        .iter_mut()
        .chain(draft.dead_letters.iter_mut())
    {
        if item.id == mutated_id {
            item.last_error = None;
        }
    }
    bytes = serialize_snapshot(draft)?;
    if bytes.len() <= MAX_DELIVERY_FILE_BYTES {
        return Ok(bytes);
    }
    for item in draft
        .pending
        .iter_mut()
        .chain(draft.dead_letters.iter_mut())
    {
        item.last_error = None;
    }
    bytes = serialize_snapshot(draft)?;
    if bytes.len() > MAX_DELIVERY_FILE_BYTES {
        return Err(HermesError::Validation(format!(
            "delivery queue snapshot exceeds the {MAX_DELIVERY_FILE_BYTES}-byte limit even \
             after omitting failure metadata"
        )));
    }
    Ok(bytes)
}

/// Removes a newly created temporary file on drop unless disarmed after `rename`.
struct TempFileGuard<'a> {
    path: &'a Path,
    armed: bool,
}

impl<'a> TempFileGuard<'a> {
    const fn new(path: &'a Path) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(self.path);
        }
    }
}

/// Atomically replace `path` with `bytes` through a freshly created `0600`
/// temp file, `sync_all`, and `rename` in the same directory; the temp file is
/// removed whenever any step after creation fails.
fn write_snapshot_atomic(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write as _;

    let Some(file_name) = path.file_name().and_then(std::ffi::OsStr::to_str) else {
        return Err(HermesError::Validation(format!(
            "delivery state path has no file name: {}",
            path.display()
        )));
    };
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    hermes_core::ensure_private_dir(parent)?;
    let temp_path = parent.join(format!("{file_name}.tmp-{}", Uuid::new_v4()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp_path)?;
    // Arm cleanup strictly after `create_new` succeeds so a collision can
    // never remove a pre-existing file at `temp_path`.
    let mut guard = TempFileGuard::new(&temp_path);
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&temp_path, path)?;
    guard.disarm();
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use tempfile::tempdir;

    use crate::scheduler::truncate_char_boundary;

    use super::*;

    fn test_item(job_id: &str, replay_marker: &str, created_at_epoch_secs: i64) -> DeliveryItem {
        DeliveryItem::new_run_delivery(
            job_id,
            "run-1",
            "test",
            "sess-1",
            "hello",
            replay_marker,
            created_at_epoch_secs,
        )
    }

    fn retrying_sink() -> impl DeliverySink {
        |_item: &DeliveryItem| DeliveryOutcome::RetryableError("busy".to_owned())
    }

    fn delivering_sink() -> impl DeliverySink {
        |_item: &DeliveryItem| DeliveryOutcome::Delivered
    }

    fn permanently_failing_sink() -> impl DeliverySink {
        |_item: &DeliveryItem| DeliveryOutcome::PermanentError("gone".to_owned())
    }

    #[tokio::test]
    async fn enqueue_persists_and_reloads_roundtrip() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        let mut item = test_item("job-1", "cron:job-1:7", 1_000);
        item.payload = "line\nbreak\ttab\u{1b}drop".to_owned();
        assert!(queue.enqueue(item).unwrap());

        let reopened = DeliveryQueue::open(directory.path()).unwrap();
        let status = reopened.status().unwrap();
        assert_eq!(status.pending, 1);
        assert_eq!(status.pending_reconnect_reports, 0);
        let pending = reopened.pending().unwrap();
        assert_eq!(pending[0].replay_marker, "cron:job-1:7");
        assert_eq!(pending[0].job_id, "job-1");
        assert_eq!(pending[0].run_id, "run-1");
        assert_eq!(pending[0].platform, "test");
        assert_eq!(pending[0].target, "sess-1");
        // Control characters are sanitized: \n and \t become spaces, \x1b drops.
        assert_eq!(pending[0].payload, "line break tabdrop");
        assert_eq!(pending[0].attempts, 0);
        assert_eq!(pending[0].max_attempts, DEFAULT_MAX_ATTEMPTS);
        assert_eq!(pending[0].next_attempt_at_epoch_secs, 1_000);
        assert_eq!(pending[0].last_error, None);

        let report = reopened.flush_due(2_000, &delivering_sink()).await.unwrap();
        assert_eq!(report.delivered, 1);
        assert_eq!(report.pending_reconnect_reports, 0);
        let after_flush = DeliveryQueue::open(directory.path()).unwrap();
        let status = after_flush.status().unwrap();
        assert_eq!(status.pending, 0);
        assert_eq!(status.delivered, 1);
    }

    #[tokio::test]
    async fn production_flush_settles_a_failed_run_after_reopen_and_redelivery() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        let item = test_item("job-1", "cron:job-1:run-1", 0).with_complete_run_delivery();
        assert!(queue.enqueue(item).unwrap());
        let obligation_id = queue.pending().unwrap()[0].id.clone();

        let report = queue.flush_due(0, &retrying_sink()).await.unwrap();
        assert_eq!(report.retried, 1);
        assert!(queue.delivery_failures.contains(&obligation_id));
        drop(queue);

        let reopened = DeliveryQueue::open(directory.path()).unwrap();
        let report = reopened.flush_due(30, &delivering_sink()).await.unwrap();
        assert_eq!(report.delivered, 1);
        assert!(!reopened.delivery_failures.contains(&obligation_id));
        assert_eq!(reopened.status().unwrap().pending, 0);
    }

    #[tokio::test]
    async fn production_flush_records_durable_state_store_settlement() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("state.db");
        let store = Arc::new(hermes_storage::StateStore::open(&database).unwrap());
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        queue.attach_state_store_settlement(Arc::clone(&store));
        let item = test_item("job-1", "cron:job-1:run-durable", 0).with_complete_run_delivery();
        assert!(queue.enqueue(item).unwrap());
        let obligation_id = queue.pending().unwrap()[0].id.clone();

        assert!(
            !queue.delivery_failures.contains(&obligation_id),
            "a first-attempt success never enters the failure ledger"
        );
        assert!(!store.is_cron_redelivery_settled(&obligation_id).unwrap());

        let report = queue.flush_due(0, &delivering_sink()).await.unwrap();
        assert_eq!(report.delivered, 1);
        assert!(
            !queue.delivery_failures.contains(&obligation_id),
            "settlement must come from the durable store, not the failure map"
        );
        assert!(store.is_cron_redelivery_settled(&obligation_id).unwrap());
        drop(queue);
        drop(store);

        let reopened = hermes_storage::StateStore::open(&database).unwrap();
        assert!(
            reopened.is_cron_redelivery_settled(&obligation_id).unwrap(),
            "the settlement must survive reopening the store"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_rejects_symlinked_state_file() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        assert!(queue.enqueue(test_item("job-1", "marker-1", 0)).unwrap());
        let state_path = directory.path().join(STATE_FILE_NAME);
        let real_path = directory.path().join("real-state.json");
        std::fs::rename(&state_path, &real_path).unwrap();
        std::os::unix::fs::symlink(&real_path, &state_path).unwrap();

        let error = DeliveryQueue::open(directory.path()).unwrap_err();
        assert!(
            matches!(error, HermesError::Security(_)),
            "expected Security refusal, got {error:?}"
        );
    }

    #[tokio::test]
    async fn enqueue_deduplicates_only_within_the_routing_namespace() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        assert!(queue.enqueue(test_item("job-1", "marker-1", 0)).unwrap());
        #[cfg(unix)]
        let inode_before = {
            use std::os::unix::fs::MetadataExt as _;
            std::fs::symlink_metadata(directory.path().join(STATE_FILE_NAME))
                .unwrap()
                .ino()
        };
        // Same job, platform, and target: the replay marker deduplicates.
        let replay = test_item("job-1", "marker-1", 100);
        assert!(!queue.enqueue(replay).unwrap());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            let inode_after = std::fs::symlink_metadata(directory.path().join(STATE_FILE_NAME))
                .unwrap()
                .ino();
            assert_eq!(
                inode_before, inode_after,
                "duplicate enqueue must not rewrite snapshot"
            );
        }
        // The same marker from another job, platform, or target is a distinct
        // delivery and must not be silently dropped.
        assert!(queue.enqueue(test_item("job-2", "marker-1", 0)).unwrap());
        let mut other_platform = test_item("job-1", "marker-1", 0);
        other_platform.platform = "other".to_owned();
        assert!(queue.enqueue(other_platform).unwrap());
        let mut other_target = test_item("job-1", "marker-1", 0);
        other_target.target = "sess-2".to_owned();
        assert!(queue.enqueue(other_target).unwrap());
        assert!(queue.enqueue(test_item("job-3", "marker-3", 0)).unwrap());
        let status = queue.status().unwrap();
        assert_eq!(status.pending, 5);
        let pending = queue.pending().unwrap();
        assert_eq!(pending[0].job_id, "job-1");
        assert_eq!(pending[0].target, "sess-1");
        assert_eq!(pending[1].job_id, "job-2");
        assert_eq!(pending[2].platform, "other");
        assert_eq!(pending[3].target, "sess-2");
        assert_eq!(pending[4].job_id, "job-3");
    }

    #[tokio::test]
    async fn dead_lettered_markers_stay_scoped_to_the_routing_namespace() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        assert!(queue.enqueue(test_item("job-1", "marker-1", 0)).unwrap());
        let report = queue
            .flush_due(0, &permanently_failing_sink())
            .await
            .unwrap();
        assert_eq!(report.dead_lettered, 1);
        // A dead-lettered marker still deduplicates the same job/platform/target.
        assert!(!queue.enqueue(test_item("job-1", "marker-1", 50)).unwrap());
        // A different job using the same marker is a distinct delivery.
        assert!(queue.enqueue(test_item("job-2", "marker-1", 50)).unwrap());
        assert_eq!(queue.status().unwrap().pending, 1);
    }

    #[test]
    fn enqueue_rejects_new_items_once_pending_cap_reached() {
        let directory = tempdir().unwrap();
        hermes_core::ensure_private_dir(directory.path()).unwrap();
        let snapshot = DeliverySnapshot {
            version: SNAPSHOT_VERSION,
            pending: (0..MAX_PENDING_DELIVERIES)
                .map(|index| test_item(&format!("job-{index}"), &format!("marker-{index}"), 0))
                .collect(),
            dead_letters: VecDeque::new(),
            delivered: 0,
            delivered_incomplete: 0,
            last_warning: None,
        };
        let state_path = directory.path().join(STATE_FILE_NAME);
        std::fs::write(&state_path, serde_json::to_vec(&snapshot).unwrap()).unwrap();

        let queue = DeliveryQueue::open(directory.path()).unwrap();
        assert_eq!(queue.status().unwrap().pending, MAX_PENDING_DELIVERIES);
        let error = queue
            .enqueue(test_item("job-overflow", "marker-overflow", 1_000))
            .unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(ref message) if message.contains("delivery queue is full")),
            "unexpected error: {error:?}"
        );
        // Fail-closed rejection leaves every pending item in place.
        assert_eq!(queue.status().unwrap().pending, MAX_PENDING_DELIVERIES);
    }

    #[test]
    fn enqueue_rejects_oversized_payload() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        let mut item = test_item("job-1", "marker-1", 0);
        item.payload = "x".repeat(MAX_DELIVERY_PAYLOAD_BYTES + 1);
        let error = queue.enqueue(item).unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(ref message) if message.contains("payload")),
            "unexpected error: {error:?}"
        );
        assert_eq!(queue.status().unwrap().pending, 0);
    }

    #[tokio::test]
    async fn enqueue_redacts_builtin_credentials_without_secret_scope() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        let slack_token = concat!("xoxb-", "123456789-AbCdEfGhIjKlMnOp");
        let sk_token = concat!("sk-", "live-0123456789abcdef");
        let mut item = test_item("job-1", "marker-1", 0);
        item.payload =
            format!("slack {slack_token} bearer AbCdEfGhIjKlMnOpQrStUv api_key {sk_token}");

        assert!(queue.enqueue(item).unwrap());

        let pending = queue.pending().unwrap();
        let payload = &pending[0].payload;
        for credential in [slack_token, sk_token, "AbCdEfGhIjKlMnOpQrStUv"] {
            assert!(
                !payload.contains(credential),
                "credential survived enqueue redaction: {credential}"
            );
        }
        assert!(payload.contains("[REDACTED]"));
        let raw = std::fs::read_to_string(directory.path().join(STATE_FILE_NAME)).unwrap();
        for credential in [slack_token, sk_token, "AbCdEfGhIjKlMnOpQrStUv"] {
            assert!(
                !raw.contains(credential),
                "credential persisted to delivery-queue.json: {credential}"
            );
        }
    }

    #[tokio::test]
    async fn enqueue_redacts_profile_and_boundary_payload_secrets_before_persistence() {
        let directory = tempdir().unwrap();
        let custom_secret = "payload-profile-secret";
        let mut secrets = SecretScope::in_memory();
        secrets.set("PAYLOAD_SECRET", custom_secret).unwrap();
        let queue = DeliveryQueue::open(directory.path())
            .unwrap()
            .with_secret_scope(secrets);
        let gh_token = concat!("ghp_", "AbCdEfGhIjKlMnOpQrStUv");

        let mut custom_item = test_item("job-1", "marker-1", 0);
        custom_item.payload = format!("profile value {custom_secret} tail");
        assert!(queue.enqueue(custom_item).unwrap());

        // A credential ending exactly on the payload bound must be redacted
        // before truncation rather than persisted in plaintext.
        let mut boundary_item = test_item("job-2", "marker-2", 0);
        let mut boundary_payload = "x".repeat(MAX_DELIVERY_PAYLOAD_BYTES - gh_token.len());
        boundary_payload.push_str(gh_token);
        assert_eq!(boundary_payload.len(), MAX_DELIVERY_PAYLOAD_BYTES);
        boundary_item.payload = boundary_payload;
        assert!(queue.enqueue(boundary_item).unwrap());

        let pending = queue.pending().unwrap();
        assert_eq!(pending.len(), 2);
        assert!(!pending[0].payload.contains(custom_secret));
        assert!(pending[0].payload.contains("[REDACTED]"));
        assert!(!pending[1].payload.contains(gh_token));
        assert!(pending[1].payload.contains("[REDACTED]"));
        assert!(pending[1].payload.len() <= MAX_DELIVERY_PAYLOAD_BYTES);

        let raw = std::fs::read_to_string(directory.path().join(STATE_FILE_NAME)).unwrap();
        assert!(
            !raw.contains(custom_secret),
            "profile secret persisted to delivery-queue.json"
        );
        assert!(
            !raw.contains(gh_token),
            "boundary credential persisted to delivery-queue.json"
        );
    }

    #[tokio::test]
    async fn enqueue_redacts_secrets_split_by_removed_control_characters() {
        let directory = tempdir().unwrap();
        let custom_secret = "payload-profile-secret";
        let mut secrets = SecretScope::in_memory();
        secrets.set("PAYLOAD_SECRET", custom_secret).unwrap();
        let queue = DeliveryQueue::open(directory.path())
            .unwrap()
            .with_secret_scope(secrets);

        let mut profile_item = test_item("job-1", "marker-1", 0);
        profile_item.payload = "payload-profile-\0secret".to_owned();
        assert!(queue.enqueue(profile_item).unwrap());

        let mut builtin_item = test_item("job-2", "marker-2", 0);
        builtin_item.payload = concat!("sk-", "\0", "0123456789abcdef").to_owned();
        assert!(queue.enqueue(builtin_item).unwrap());

        let pending = queue.pending().unwrap();
        assert_eq!(pending.len(), 2);
        assert!(!pending[0].payload.contains(custom_secret));
        assert!(pending[0].payload.contains("[REDACTED]"));
        assert!(!pending[1].payload.contains("sk-"));
        assert!(!pending[1].payload.contains("0123456789abcdef"));
        assert!(pending[1].payload.contains("[REDACTED]"));

        let raw = std::fs::read_to_string(directory.path().join(STATE_FILE_NAME)).unwrap();
        assert!(!raw.contains(custom_secret));
        assert!(!raw.contains("sk-0123456789abcdef"));
    }

    #[test]
    fn enqueue_validates_identity_fields() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        let empty_job = test_item("", "marker-1", 0);
        let mut control_platform = test_item("job-1", "marker-2", 0);
        control_platform.platform = "bad\u{1b}platform".to_owned();
        let mut empty_target = test_item("job-1", "marker-3", 0);
        empty_target.target = String::new();
        let mut empty_marker = test_item("job-1", "", 0);
        empty_marker.replay_marker = "  ".to_owned();
        let mut control_marker = test_item("job-1", "marker-5", 0);
        control_marker.replay_marker = "marker\n5".to_owned();
        let mut empty_run = test_item("job-1", "marker-6", 0);
        empty_run.run_id = String::new();
        for bad in [
            empty_job,
            control_platform,
            empty_target,
            empty_marker,
            control_marker,
            empty_run,
        ] {
            let error = queue.enqueue(bad).unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "expected Validation, got {error:?}"
            );
        }
        assert_eq!(queue.status().unwrap().pending, 0);

        // Reconnect reports may carry an empty run_id.
        let mut reconnect = test_item("job-1", "marker-7", 0);
        reconnect.is_reconnect_report = true;
        reconnect.run_id = String::new();
        assert!(queue.enqueue(reconnect).unwrap());
    }

    #[tokio::test]
    async fn retry_backoff_is_exponential_and_capped() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        let mut item = test_item("job-1", "marker-1", 1_000);
        item.max_attempts = MAX_DELIVERY_ATTEMPTS;
        assert!(queue.enqueue(item).unwrap());
        let expected_backoffs = [30, 60, 120, 240, 480, 960, 1_920, 3_600];
        let mut now_epoch_secs = 1_000_i64;
        for (index, expected_backoff) in expected_backoffs.iter().enumerate() {
            let report = queue
                .flush_due(now_epoch_secs, &retrying_sink())
                .await
                .unwrap();
            assert_eq!(report.retried, 1, "attempt {}", index + 1);
            assert_eq!(report.dead_lettered, 0);
            let pending = queue.pending().unwrap();
            assert_eq!(pending.len(), 1);
            assert_eq!(pending[0].attempts, u32::try_from(index + 1).unwrap_or(0));
            assert_eq!(
                pending[0].next_attempt_at_epoch_secs,
                now_epoch_secs + *expected_backoff
            );
            now_epoch_secs += *expected_backoff;
        }
        let pending = queue.pending().unwrap();
        assert_eq!(pending[0].last_error.as_deref(), Some("busy"));
    }

    #[tokio::test]
    async fn permanent_error_dead_letters_immediately_with_sanitized_error() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        assert!(queue.enqueue(test_item("job-1", "marker-1", 0)).unwrap());
        let report = queue
            .flush_due(0, &permanently_failing_sink())
            .await
            .unwrap();
        assert_eq!(report.dead_lettered, 1);
        assert_eq!(report.delivered, 0);
        let status = queue.status().unwrap();
        assert_eq!(status.pending, 0);
        assert_eq!(status.dead_lettered, 1);
        let dead = queue.dead_letters().unwrap();
        assert_eq!(dead.len(), 1);
        assert_eq!(dead[0].last_error.as_deref(), Some("gone"));

        let noisy = |_item: &DeliveryItem| {
            DeliveryOutcome::PermanentError(format!("fail\u{1b}\n{}", "e".repeat(700)))
        };
        assert!(queue.enqueue(test_item("job-2", "marker-2", 0)).unwrap());
        queue.flush_due(0, &noisy).await.unwrap();
        let dead = queue.dead_letters().unwrap();
        assert_eq!(dead.len(), 2);
        let sanitized = dead[1].last_error.as_deref().unwrap();
        assert!(sanitized.len() <= MAX_DELIVERY_ERROR_BYTES);
        assert!(!sanitized.chars().any(char::is_control));
    }

    #[tokio::test]
    async fn exhausted_retries_move_item_to_dead_letters() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        let mut item = test_item("job-1", "marker-1", 0);
        item.max_attempts = 3;
        assert!(queue.enqueue(item).unwrap());
        let mut now_epoch_secs = 0_i64;
        for expected in [1_u32, 2, 3] {
            let report = queue
                .flush_due(now_epoch_secs, &retrying_sink())
                .await
                .unwrap();
            let pending = queue.pending().unwrap();
            if expected < 3 {
                assert_eq!(report.retried, 1);
                assert_eq!(pending.len(), 1);
                assert_eq!(pending[0].attempts, expected);
            } else {
                assert_eq!(report.retried, 0);
                assert_eq!(report.dead_lettered, 1);
                assert_eq!(pending.len(), 0);
            }
            now_epoch_secs += 60;
        }
        let status = queue.status().unwrap();
        assert_eq!(status.dead_lettered, 1);
        assert_eq!(status.delivered, 0);
        let dead = queue.dead_letters().unwrap();
        assert_eq!(dead[0].attempts, 3);
        assert_eq!(dead[0].last_error.as_deref(), Some("busy"));
    }

    #[tokio::test]
    async fn dead_letters_evict_oldest_beyond_cap() {
        let directory = tempdir().unwrap();
        hermes_core::ensure_private_dir(directory.path()).unwrap();
        let snapshot = DeliverySnapshot {
            version: SNAPSHOT_VERSION,
            pending: Vec::new(),
            dead_letters: (0..MAX_DEAD_LETTERS)
                .map(|index| {
                    let mut item = test_item("job-dead", &format!("marker-{index}"), 0);
                    item.id = format!("dead-{index}");
                    item
                })
                .collect(),
            delivered: 0,
            delivered_incomplete: 0,
            last_warning: None,
        };
        let state_path = directory.path().join(STATE_FILE_NAME);
        std::fs::write(&state_path, serde_json::to_vec(&snapshot).unwrap()).unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        assert_eq!(queue.status().unwrap().dead_lettered, MAX_DEAD_LETTERS);
        // Dead-lettered replay markers still deduplicate the same routing scope.
        assert!(!queue.enqueue(test_item("job-dead", "marker-0", 0)).unwrap());
        assert!(
            queue
                .enqueue(test_item("job-new", "marker-new", 0))
                .unwrap()
        );
        queue
            .flush_due(0, &permanently_failing_sink())
            .await
            .unwrap();
        let dead = queue.dead_letters().unwrap();
        assert_eq!(dead.len(), MAX_DEAD_LETTERS);
        assert!(
            dead.iter().all(|item| item.id != "dead-0"),
            "oldest not evicted"
        );
        assert!(dead.iter().any(|item| item.replay_marker == "marker-new"));
    }

    #[tokio::test]
    async fn reconnect_reports_are_counted_before_retry_stamping() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        let mut reconnect = test_item("job-r", "marker-r", 1_000);
        reconnect.is_reconnect_report = true;
        reconnect.run_id = String::new();
        assert!(queue.enqueue(reconnect).unwrap());
        assert!(
            queue
                .enqueue(test_item("job-n", "marker-n", 1_000))
                .unwrap()
        );

        // Both deliveries fail retryably: the flush must stamp attempts and
        // advance next_attempt, yet still report the reconnect backlog that
        // existed before any stamping (upstream ae949fb7d81).
        let report = queue.flush_due(1_000, &retrying_sink()).await.unwrap();
        assert_eq!(report.pending_reconnect_reports, 1);
        assert_eq!(report.retried, 2);
        assert_eq!(report.dead_lettered, 0);
        let status = queue.status().unwrap();
        assert_eq!(status.pending_reconnect_reports, 1);
        assert_eq!(status.pending, 2);
        for item in &queue.pending().unwrap() {
            assert_eq!(item.attempts, 1);
            assert_eq!(item.next_attempt_at_epoch_secs, 1_030);
        }

        // The pre-flush snapshot is still reported when the reconnect report
        // itself is delivered during the flush (not masked by delivery).
        let report = queue.flush_due(1_030, &delivering_sink()).await.unwrap();
        assert_eq!(report.pending_reconnect_reports, 1);
        assert_eq!(report.delivered, 2);

        // With nothing reconnect-related pending, the count drops to zero.
        let report = queue.flush_due(2_000, &delivering_sink()).await.unwrap();
        assert_eq!(report.pending_reconnect_reports, 0);
        assert_eq!(report.delivered, 0);
        assert_eq!(queue.status().unwrap().pending_reconnect_reports, 0);
    }

    #[tokio::test]
    async fn flush_skips_items_not_yet_due() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        assert!(
            queue
                .enqueue(test_item("job-1", "marker-1", 2_000))
                .unwrap()
        );
        let report = queue.flush_due(1_000, &delivering_sink()).await.unwrap();
        assert_eq!(report.delivered, 0);
        assert_eq!(queue.status().unwrap().pending, 1);
        let report = queue.flush_due(2_000, &delivering_sink()).await.unwrap();
        assert_eq!(report.delivered, 1);
        assert_eq!(queue.status().unwrap().pending, 0);
    }

    #[test]
    fn open_rejects_oversized_state_file() {
        let directory = tempdir().unwrap();
        hermes_core::ensure_private_dir(directory.path()).unwrap();
        let state_path = directory.path().join(STATE_FILE_NAME);
        std::fs::write(&state_path, vec![b' '; MAX_DELIVERY_FILE_BYTES + 1]).unwrap();
        let error = DeliveryQueue::open(directory.path()).unwrap_err();
        assert!(
            matches!(error, HermesError::Security(_)),
            "expected Security refusal, got {error:?}"
        );
    }

    #[test]
    fn open_rejects_unknown_snapshot_version() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        assert!(queue.enqueue(test_item("job-1", "marker-1", 0)).unwrap());
        drop(queue);
        let state_path = directory.path().join(STATE_FILE_NAME);
        let text = std::fs::read_to_string(&state_path).unwrap();
        let tampered = text.replace("\"version\":1", "\"version\":99");
        assert_ne!(tampered, text, "snapshot version field not found");
        std::fs::write(&state_path, tampered).unwrap();
        let error = DeliveryQueue::open(directory.path()).unwrap_err();
        assert!(
            matches!(error, HermesError::Serialization(_)),
            "expected Serialization refusal, got {error:?}"
        );
    }

    #[test]
    fn open_rejects_tampered_snapshot_items_and_duplicates() {
        let write_and_open = |pending: Vec<DeliveryItem>, dead_letters: Vec<DeliveryItem>| {
            let directory = tempdir().unwrap();
            hermes_core::ensure_private_dir(directory.path()).unwrap();
            let snapshot = DeliverySnapshot {
                version: SNAPSHOT_VERSION,
                pending,
                dead_letters: VecDeque::from(dead_letters),
                delivered: 0,
                delivered_incomplete: 0,
                last_warning: None,
            };
            let state_path = directory.path().join(STATE_FILE_NAME);
            std::fs::write(&state_path, serde_json::to_vec(&snapshot).unwrap()).unwrap();
            DeliveryQueue::open(directory.path())
        };

        let mut zero_attempts = test_item("job-1", "m-0", 0);
        zero_attempts.max_attempts = 0;
        let mut excess_attempts = test_item("job-1", "m-21", 0);
        excess_attempts.max_attempts = MAX_DELIVERY_ATTEMPTS + 1;
        let mut empty_id = test_item("job-1", "m-id", 0);
        empty_id.id = "   ".to_owned();
        let mut empty_run_id = test_item("job-1", "m-run", 0);
        empty_run_id.run_id = String::new();
        let mut ctrl_payload_esc = test_item("job-1", "m-pe", 0);
        ctrl_payload_esc.payload = "bad\u{1b}payload".to_owned();
        let mut ctrl_payload_nl = test_item("job-1", "m-pn", 0);
        ctrl_payload_nl.payload = "bad\npayload".to_owned();
        let mut ctrl_err_nul = test_item("job-1", "m-en", 0);
        ctrl_err_nul.last_error = Some("bad\0err".to_owned());
        let mut ctrl_err_tab = test_item("job-1", "m-et", 0);
        ctrl_err_tab.last_error = Some("bad\terr".to_owned());

        for bad in [
            zero_attempts,
            excess_attempts,
            empty_id,
            empty_run_id,
            ctrl_payload_esc,
            ctrl_payload_nl,
            ctrl_err_nul,
            ctrl_err_tab,
        ] {
            assert!(
                write_and_open(vec![bad.clone()], Vec::new()).is_err(),
                "expected tampered item to be rejected: {bad:?}"
            );
        }

        // Duplicate `id` across pending and dead_letters is rejected.
        let mut a = test_item("job-1", "m-a", 0);
        a.id = "dup-id".to_owned();
        let mut b = test_item("job-2", "m-b", 0);
        b.id = "dup-id".to_owned();
        assert!(matches!(
            write_and_open(vec![a], vec![b]),
            Err(HermesError::Security(_))
        ));

        // Duplicate `replay_marker` within one routing namespace is rejected.
        let c = test_item("job-1", "dup-marker", 0);
        let d = test_item("job-1", "dup-marker", 0);
        assert!(matches!(
            write_and_open(vec![c], vec![d]),
            Err(HermesError::Security(_))
        ));

        // The same marker under a different job/platform/target is a distinct
        // namespace and reloads cleanly instead of being treated as duplicate.
        let first_scoped = test_item("job-1", "dup-marker", 0);
        let second_scoped = test_item("job-2", "dup-marker", 0);
        assert!(write_and_open(vec![first_scoped], vec![second_scoped]).is_ok());

        // Reconnect reports with an empty `run_id` remain accepted on load.
        let mut reconnect = test_item("job-r", "m-r", 0);
        reconnect.is_reconnect_report = true;
        reconnect.run_id = String::new();
        assert!(write_and_open(vec![reconnect], Vec::new()).is_ok());
    }

    /// Due timestamp for snapshot-size tests (ten digits, like its first
    /// backoff and the not-yet-due filler timestamp, so retry stamps never
    /// change serialized digit widths).
    const DUE_AT_EPOCH_SECS: i64 = 1_000_000_000;

    /// Not-yet-due timestamp for filler items.
    const NOT_DUE_AT_EPOCH_SECS: i64 = 9_000_000_000;

    /// Payload size of the fixed-size filler items (below
    /// [`MAX_DELIVERY_PAYLOAD_BYTES`] so one adjustable item can always land
    /// the serialized snapshot on an exact byte target).
    const FILL_PAYLOAD_BYTES: usize = 60_000;

    /// Slack kept between the filler prefix and the target so the
    /// adjustable item always lands exactly on it.
    const SNAPSHOT_SLACK_BYTES: usize = 2_048;

    /// Craft one item for snapshot-size tests with a caller-chosen payload,
    /// due (or not yet due) at the fixed-width test timestamps.
    fn craft_sized_item(job: &str, index: usize, due: bool, payload: String) -> DeliveryItem {
        let mut item = DeliveryItem::new_run_delivery(
            job,
            "run-1",
            "test",
            "sess-1",
            payload,
            format!("marker-{index:04}"),
            DUE_AT_EPOCH_SECS,
        );
        if !due {
            item.next_attempt_at_epoch_secs = NOT_DUE_AT_EPOCH_SECS;
        }
        item
    }

    /// Build a pending queue whose serialized snapshot length is exactly
    /// `target_bytes`: the caller's leading items are followed by
    /// fixed-size not-yet-due fillers and one adjustable item whose payload
    /// pads the serialization onto the target (every extra `x` adds exactly
    /// one byte).
    fn sized_pending(leading: Vec<DeliveryItem>, target_bytes: usize) -> Vec<DeliveryItem> {
        let snapshot_len = |pending: &[DeliveryItem]| {
            serde_json::to_vec(&DeliverySnapshot {
                version: SNAPSHOT_VERSION,
                pending: pending.to_vec(),
                dead_letters: VecDeque::new(),
                delivered: 0,
                delivered_incomplete: 0,
                last_warning: None,
            })
            .unwrap()
            .len()
        };
        let mut pending = leading;
        let base_len = snapshot_len(&pending);
        // Every filler serializes to the same size because the labels have
        // fixed widths: one array comma plus the item JSON.
        let filler_bytes = serde_json::to_vec(&craft_sized_item(
            "job-f0000",
            9_990,
            false,
            "x".repeat(FILL_PAYLOAD_BYTES),
        ))
        .unwrap()
        .len()
            + 1;
        let fill_count =
            (target_bytes.saturating_sub(base_len + SNAPSHOT_SLACK_BYTES)) / filler_bytes;
        let mut next_index = 9_990_usize;
        for _ in 0..fill_count {
            pending.push(craft_sized_item(
                &format!("job-f{next_index:04}"),
                next_index,
                false,
                "x".repeat(FILL_PAYLOAD_BYTES),
            ));
            next_index += 1;
        }
        pending.push(craft_sized_item(
            &format!("job-z{next_index:04}"),
            next_index,
            false,
            String::new(),
        ));
        let padded_to = snapshot_len(&pending);
        assert!(padded_to <= target_bytes, "fillers overshot the target");
        let pad = target_bytes - padded_to;
        assert!(
            pad <= MAX_DELIVERY_PAYLOAD_BYTES,
            "padding {pad} exceeds one payload"
        );
        let last = pending.last_mut().unwrap();
        last.payload = "x".repeat(pad);
        assert_eq!(
            snapshot_len(&pending),
            target_bytes,
            "crafted snapshot must land exactly on the target"
        );
        pending
    }

    /// Persist `pending` as the on-disk snapshot and open it.
    fn open_queue_with_pending(pending: Vec<DeliveryItem>) -> (tempfile::TempDir, DeliveryQueue) {
        let directory = tempdir().unwrap();
        hermes_core::ensure_private_dir(directory.path()).unwrap();
        let state_path = directory.path().join(STATE_FILE_NAME);
        std::fs::write(
            &state_path,
            serde_json::to_vec(&DeliverySnapshot {
                version: SNAPSHOT_VERSION,
                pending,
                dead_letters: VecDeque::new(),
                delivered: 0,
                delivered_incomplete: 0,
                last_warning: None,
            })
            .unwrap(),
        )
        .unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        (directory, queue)
    }

    #[tokio::test]
    async fn flush_at_admit_limit_does_not_wedge_on_retryable_failure() {
        // The largest snapshot enqueue admits (exactly
        // MAX_ENQUEUE_SNAPSHOT_BYTES) with one due item among near-limit
        // payloads.
        let leading = vec![craft_sized_item(
            "job-retry",
            0,
            true,
            "x".repeat(MAX_DELIVERY_PAYLOAD_BYTES),
        )];
        let (directory, queue) =
            open_queue_with_pending(sized_pending(leading, MAX_ENQUEUE_SNAPSHOT_BYTES));
        let pending_count = queue.status().unwrap().pending;

        // One more item is rejected: enqueue reserves failure-metadata
        // headroom below the hard limit, where the previous admit rule
        // would have accepted it and let a stamped failure wedge the queue
        // forever.
        let error = queue
            .enqueue(test_item(
                "job-overflow",
                "marker-overflow",
                DUE_AT_EPOCH_SECS,
            ))
            .unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(ref message) if message.contains("failure-metadata headroom")),
            "unexpected error: {error:?}"
        );
        assert_eq!(queue.status().unwrap().pending, pending_count);

        // The due item fails with the longest, worst-escaped error (every
        // byte is a quote, doubling under JSON escaping): the reserved
        // headroom absorbs it, so the flush succeeds and keeps the error.
        let long_error = "\"".repeat(MAX_DELIVERY_ERROR_BYTES);
        let sink = |_item: &DeliveryItem| DeliveryOutcome::RetryableError(long_error.clone());
        let report = queue.flush_due(DUE_AT_EPOCH_SECS, &sink).await.unwrap();
        assert_eq!(report.retried, 1);
        let pending = queue.pending().unwrap();
        assert_eq!(pending[0].attempts, 1);
        assert_eq!(
            pending[0].next_attempt_at_epoch_secs,
            DUE_AT_EPOCH_SECS + 30
        );
        assert_eq!(pending[0].last_error.as_deref(), Some(long_error.as_str()));

        // The snapshot stayed within the hard limit and reloads from disk.
        let reloaded = DeliveryQueue::open(directory.path()).unwrap();
        assert_eq!(reloaded.status().unwrap().pending, pending_count);
        assert_eq!(
            reloaded.pending().unwrap()[0].last_error.as_deref(),
            Some(long_error.as_str())
        );

        // Subsequent due items still deliver once the retry comes due.
        let report = queue
            .flush_due(DUE_AT_EPOCH_SECS + 30, &delivering_sink())
            .await
            .unwrap();
        assert_eq!(report.delivered, 1);
        let status = queue.status().unwrap();
        assert_eq!(status.pending, pending_count - 1);
        assert_eq!(status.delivered, 1);
    }

    #[tokio::test]
    async fn flush_at_hard_limit_sheds_failure_metadata_instead_of_wedging() {
        // A snapshot at the exact hard limit (as legacy enqueues could
        // produce): the due items are a retryable failure whose attempts
        // digit grows on the stamp (9 -> 10), a permanent failure, and a
        // delivery; one not-yet-due item carries an old error.
        let mut retry_item =
            craft_sized_item("job-retry", 0, true, "x".repeat(MAX_DELIVERY_PAYLOAD_BYTES));
        retry_item.attempts = 9;
        retry_item.max_attempts = 20;
        let gone_item =
            craft_sized_item("job-gone", 1, true, "x".repeat(MAX_DELIVERY_PAYLOAD_BYTES));
        let ok_item = craft_sized_item("job-ok", 2, true, "x".repeat(MAX_DELIVERY_PAYLOAD_BYTES));
        let mut old_error_item =
            craft_sized_item("job-old", 3, false, "x".repeat(MAX_DELIVERY_PAYLOAD_BYTES));
        old_error_item.last_error = Some("old failure".to_owned());
        let leading = vec![retry_item, gone_item, ok_item, old_error_item];
        let (directory, queue) =
            open_queue_with_pending(sized_pending(leading, MAX_DELIVERY_FILE_BYTES));
        let pending_count = queue.status().unwrap().pending;

        // Without shedding, the first stamped error would push the snapshot
        // past the hard limit and fail every flush forever.
        let sink = |item: &DeliveryItem| {
            if item.job_id == "job-retry" {
                DeliveryOutcome::RetryableError("\"".repeat(MAX_DELIVERY_ERROR_BYTES))
            } else if item.job_id == "job-gone" {
                DeliveryOutcome::PermanentError("\"".repeat(MAX_DELIVERY_ERROR_BYTES))
            } else {
                DeliveryOutcome::Delivered
            }
        };
        let report = queue.flush_due(DUE_AT_EPOCH_SECS, &sink).await.unwrap();
        assert_eq!(report.retried, 1);
        assert_eq!(report.dead_lettered, 1);
        assert_eq!(report.delivered, 1);

        // Failure metadata was shed (both fresh errors and, because the
        // retry stamp also grows a digit, the old error), while every state
        // transition survived and later due items still delivered.
        let pending = queue.pending().unwrap();
        let retried = pending
            .iter()
            .find(|item| item.job_id == "job-retry")
            .unwrap();
        assert_eq!(retried.attempts, 10);
        assert_eq!(
            retried.next_attempt_at_epoch_secs,
            DUE_AT_EPOCH_SECS + 3_600
        );
        assert_eq!(retried.last_error, None);
        let old = pending
            .iter()
            .find(|item| item.job_id == "job-old")
            .unwrap();
        assert_eq!(old.last_error, None);
        let dead = queue.dead_letters().unwrap();
        assert_eq!(dead.len(), 1);
        assert_eq!(dead[0].job_id, "job-gone");
        assert_eq!(dead[0].last_error, None);
        let status = queue.status().unwrap();
        assert_eq!(status.pending, pending_count - 2);
        assert_eq!(status.dead_lettered, 1);
        assert_eq!(status.delivered, 1);

        // The shed snapshot reloads from disk and keeps delivering.
        let reloaded = DeliveryQueue::open(directory.path()).unwrap();
        assert_eq!(reloaded.status().unwrap().pending, pending_count - 2);
        let report = reloaded
            .flush_due(DUE_AT_EPOCH_SECS + 3_600, &delivering_sink())
            .await
            .unwrap();
        assert_eq!(report.delivered, 1);
        assert_eq!(reloaded.status().unwrap().pending, pending_count - 3);
    }

    #[tokio::test]
    async fn secret_scope_redacts_custom_literal_in_retry_and_dead_letter_errors() {
        let directory = tempdir().unwrap();
        let custom_secret = "profile-only [credential]+value?";
        let mut secrets = SecretScope::in_memory();
        secrets.set("PROFILE_CREDENTIAL", custom_secret).unwrap();
        let queue = DeliveryQueue::open(directory.path())
            .unwrap()
            .with_secret_scope(secrets.clone());
        assert!(
            queue
                .enqueue(test_item("job-retry", "marker-r", 0))
                .unwrap()
        );
        assert!(queue.enqueue(test_item("job-dead", "marker-d", 0)).unwrap());
        let sink = |item: &DeliveryItem| {
            if item.job_id == "job-retry" {
                DeliveryOutcome::RetryableError(format!("retry failed for {custom_secret}"))
            } else {
                DeliveryOutcome::PermanentError(format!("delivery failed for {custom_secret}"))
            }
        };

        let report = queue.flush_due(0, &sink).await.unwrap();
        assert_eq!(report.retried, 1);
        assert_eq!(report.dead_lettered, 1);
        assert_eq!(
            queue.pending().unwrap()[0].last_error.as_deref(),
            Some("retry failed for [REDACTED]")
        );
        assert_eq!(
            queue.dead_letters().unwrap()[0].last_error.as_deref(),
            Some("delivery failed for [REDACTED]")
        );

        let raw = std::fs::read_to_string(directory.path().join(STATE_FILE_NAME)).unwrap();
        assert!(!raw.contains(custom_secret));
        let reopened = DeliveryQueue::open(directory.path())
            .unwrap()
            .with_secret_scope(secrets);
        assert!(
            !reopened.pending().unwrap()[0]
                .last_error
                .as_deref()
                .unwrap()
                .contains(custom_secret)
        );
        assert!(
            !reopened.dead_letters().unwrap()[0]
                .last_error
                .as_deref()
                .unwrap()
                .contains(custom_secret)
        );
    }

    #[test]
    fn persisted_error_pretruncates_oversized_input_at_utf8_boundary() {
        let mut raw = "a".repeat(MAX_CRON_SUMMARY_PRE_REDACT_BYTES - 1);
        raw.push('é');
        raw.push_str(&"z".repeat(MAX_CRON_SUMMARY_PRE_REDACT_BYTES));
        assert!(raw.len() > MAX_CRON_SUMMARY_PRE_REDACT_BYTES);

        let bounded = truncate_char_boundary(&raw, MAX_CRON_SUMMARY_PRE_REDACT_BYTES);
        assert_eq!(bounded.len(), MAX_CRON_SUMMARY_PRE_REDACT_BYTES - 1);
        assert!(bounded.is_char_boundary(bounded.len()));
        assert!(!bounded.ends_with('é'));
        assert_eq!(
            sanitize_persisted_error(&raw, None),
            "a".repeat(MAX_DELIVERY_ERROR_BYTES)
        );
    }

    #[test]
    fn failure_headroom_covers_numeric_growth_across_queue_capacity() {
        let mut item = test_item("job", "marker", 0);
        item.attempts = 9;
        item.max_attempts = MAX_DELIVERY_ATTEMPTS;
        item.next_attempt_at_epoch_secs = 0;
        let before = serde_json::to_vec(&item).unwrap().len();
        item.attempts = 10;
        item.next_attempt_at_epoch_secs = i64::MAX;
        let after = serde_json::to_vec(&item).unwrap().len();
        let retained_items = MAX_PENDING_DELIVERIES + MAX_DEAD_LETTERS;
        let numeric_growth = after - before;

        assert!(numeric_growth <= 24);
        assert!(numeric_growth * retained_items <= retained_items * 24);
        assert_eq!(
            FAILURE_METADATA_HEADROOM_BYTES,
            4 * MAX_DELIVERY_ERROR_BYTES + 256 + retained_items * 24
        );
    }

    #[tokio::test]
    async fn persisted_last_error_redacts_credentials() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        assert!(queue.enqueue(test_item("job-1", "marker-1", 0)).unwrap());
        assert!(queue.enqueue(test_item("job-2", "marker-2", 0)).unwrap());
        assert!(queue.enqueue(test_item("job-3", "marker-3", 0)).unwrap());
        let sk_token = concat!("sk-", "live-0123456789abcdef");
        let slack_token = concat!("xoxb-", "123456789-AbCdEfGhIjKlMnOp");
        let gh_token = concat!("ghp_", "AbCdEfGhIjKlMnOpQrStUv");
        let leaky = |item: &DeliveryItem| {
            if item.job_id == "job-1" {
                DeliveryOutcome::RetryableError(format!(
                    "telegram send failed: bearer AbCdEfGhIjKlMnOpQrStUv password=hunter2-secret \
                     api_key={sk_token} {slack_token}"
                ))
            } else if item.job_id == "job-2" {
                DeliveryOutcome::PermanentError(format!("rejected {gh_token} for chat 42"))
            } else {
                // A bearer token straddling the truncation bound: redaction
                // must run before truncation.
                DeliveryOutcome::RetryableError(format!(
                    "{} bearer AbCdEfGhIjKlMnOpQrStUv trailing",
                    "y".repeat(494)
                ))
            }
        };
        let report = queue.flush_due(0, &leaky).await.unwrap();
        assert_eq!(report.retried, 2);
        assert_eq!(report.dead_lettered, 1);

        let pending = queue.pending().unwrap();
        let shapes = pending[0].last_error.as_deref().unwrap();
        for credential in [
            "AbCdEfGhIjKlMnOpQrStUv",
            "hunter2-secret",
            sk_token,
            slack_token,
        ] {
            assert!(
                !shapes.contains(credential),
                "credential survived redaction: {credential}"
            );
        }
        assert!(shapes.contains("[REDACTED]"));
        // Redaction precedes truncation: the straddling token is fully
        // replaced and the bound only trims the trailing text.
        assert_eq!(
            pending[1].last_error.as_deref(),
            Some(format!("{} bearer [REDACTED]", "y".repeat(494)).as_str())
        );
        let dead = queue.dead_letters().unwrap();
        assert_eq!(
            dead[0].last_error.as_deref(),
            Some("rejected [REDACTED] for chat 42")
        );

        // The on-disk snapshot carries no plaintext credential either.
        let raw = std::fs::read_to_string(directory.path().join(STATE_FILE_NAME)).unwrap();
        for credential in [
            "AbCdEfGhIjKlMnOpQrStUv",
            "hunter2-secret",
            sk_token,
            slack_token,
            gh_token,
        ] {
            assert!(
                !raw.contains(credential),
                "credential persisted to disk: {credential}"
            );
        }
    }

    #[test]
    fn attachment_outcome_accounts_for_incomplete_sends_and_redacts_warnings() {
        let complete = DeliveryAttachmentOutcome::complete();
        assert!(complete.is_complete());
        assert_eq!(complete.incomplete_attachments(), 0);
        assert_eq!(complete.warning(), None);
        assert_eq!(complete.into_delivery_outcome(), DeliveryOutcome::Delivered);

        let collapsed = DeliveryAttachmentOutcome::incomplete(0, "nothing lost", None);
        assert!(collapsed.is_complete());

        let custom_secret = "attachment-warning-secret";
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("ATTACHMENT_WARNING_SECRET", custom_secret)
            .unwrap();
        let incomplete = DeliveryAttachmentOutcome::incomplete(
            2,
            format!("2 attachment(s) failed while processing {custom_secret}"),
            Some(&secrets),
        );
        assert!(!incomplete.is_complete());
        assert_eq!(incomplete.incomplete_attachments(), 2);
        assert_eq!(
            incomplete.warning(),
            Some("2 attachment(s) failed while processing [REDACTED]")
        );
        assert_eq!(
            incomplete.into_delivery_outcome(),
            DeliveryOutcome::DeliveredIncomplete {
                incomplete_attachments: 2,
                warning: "2 attachment(s) failed while processing [REDACTED]".to_owned(),
            }
        );
    }

    #[tokio::test]
    async fn incomplete_attachment_send_persists_separate_status_and_redacted_warning() {
        let directory = tempdir().unwrap();
        let custom_secret = "durable-attachment-secret";
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("DURABLE_ATTACHMENT_SECRET", custom_secret)
            .unwrap();
        let queue = DeliveryQueue::open(directory.path())
            .unwrap()
            .with_secret_scope(secrets);
        assert!(queue.enqueue(test_item("job-1", "marker-1", 0)).unwrap());
        assert!(queue.enqueue(test_item("job-2", "marker-2", 0)).unwrap());

        let sink = |item: &DeliveryItem| {
            if item.job_id == "job-1" {
                DeliveryOutcome::DeliveredIncomplete {
                    incomplete_attachments: 2,
                    warning: format!("2 attachment(s) failed for {custom_secret}"),
                }
            } else {
                DeliveryOutcome::Delivered
            }
        };
        let report = queue.flush_due(0, &sink).await.unwrap();
        assert_eq!(report.delivered, 1);
        assert_eq!(report.incomplete_deliveries, 1);
        assert_eq!(report.incomplete_attachments, 2);
        assert_eq!(report.retried, 0);
        assert_eq!(report.dead_lettered, 0);

        let status = queue.status().unwrap();
        assert_eq!(status.pending, 0);
        assert_eq!(status.delivered, 1);
        assert_eq!(status.delivered_incomplete, 1);
        assert_eq!(
            status.last_warning.as_deref(),
            Some("2 attachment(s) failed for [REDACTED]")
        );

        let reopened = DeliveryQueue::open(directory.path()).unwrap();
        let durable = reopened.status().unwrap();
        assert_eq!(durable.delivered, 1);
        assert_eq!(durable.delivered_incomplete, 1);
        assert_eq!(
            durable.last_warning.as_deref(),
            Some("2 attachment(s) failed for [REDACTED]")
        );
        let raw = std::fs::read_to_string(directory.path().join(STATE_FILE_NAME)).unwrap();
        assert!(!raw.contains(custom_secret), "{raw}");
    }

    #[test]
    fn direct_incomplete_outcome_persists_redacted_warning_and_zero_counts_complete() {
        let directory = tempdir().unwrap();
        let custom_secret = "direct-delivery-warning-secret";
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("DIRECT_DELIVERY_SECRET", custom_secret)
            .unwrap();
        let queue = DeliveryQueue::open(directory.path())
            .unwrap()
            .with_secret_scope(secrets);
        queue
            .record_direct_outcome(&DeliveryOutcome::DeliveredIncomplete {
                incomplete_attachments: 2,
                warning: format!("two missing for {custom_secret}\ntransient\u{1b}detail"),
            })
            .unwrap();

        let reopened = DeliveryQueue::open(directory.path()).unwrap();
        let status = reopened.status().unwrap();
        assert_eq!(status.delivered_incomplete, 1);
        assert_eq!(status.delivered, 0);
        let warning = status.last_warning.as_deref().unwrap();
        assert!(warning.contains("[REDACTED]"), "{warning}");
        assert!(!warning.contains(custom_secret), "{warning}");
        assert!(!warning.chars().any(char::is_control), "{warning}");
        let persisted = std::fs::read_to_string(directory.path().join(STATE_FILE_NAME)).unwrap();
        assert!(!persisted.contains(custom_secret), "{persisted}");

        reopened
            .record_direct_outcome(&DeliveryOutcome::DeliveredIncomplete {
                incomplete_attachments: 0,
                warning: "nothing missing".to_owned(),
            })
            .unwrap();
        let status = reopened.status().unwrap();
        assert_eq!(status.delivered, 1);
        assert_eq!(status.delivered_incomplete, 1);
    }

    #[tokio::test]
    async fn flush_treats_zero_incomplete_attachments_as_complete() {
        let directory = tempdir().unwrap();
        let queue = DeliveryQueue::open(directory.path()).unwrap();
        queue.enqueue(test_item("job-1", "marker-1", 0)).unwrap();
        let sink = |_item: &DeliveryItem| DeliveryOutcome::DeliveredIncomplete {
            incomplete_attachments: 0,
            warning: "nothing missing".to_owned(),
        };
        let report = queue.flush_due(0, &sink).await.unwrap();
        assert_eq!(report.delivered, 1);
        assert_eq!(report.incomplete_deliveries, 0);
        assert_eq!(report.incomplete_attachments, 0);
        let status = queue.status().unwrap();
        assert_eq!(status.delivered, 1);
        assert_eq!(status.delivered_incomplete, 0);
        assert_eq!(status.last_warning, None);
    }

    #[test]
    fn persisted_warning_rejects_controls_and_excess_length() {
        assert!(validate_persisted_warning("ordinary warning").is_ok());
        assert!(validate_persisted_warning("bad\nwarning").is_err());
        assert!(validate_persisted_warning(&"x".repeat(MAX_DELIVERY_ERROR_BYTES + 1)).is_err());
    }

    #[test]
    fn oversized_snapshot_sheds_warning_without_losing_incomplete_counter() {
        let mut state = QueueState {
            delivered_incomplete: 1,
            last_warning: Some("missing attachment".to_owned()),
            ..QueueState::default()
        };
        let bytes = shed_failure_metadata(
            &mut state,
            "already-removed",
            vec![b' '; MAX_DELIVERY_FILE_BYTES + 1],
        )
        .unwrap();
        assert!(bytes.len() <= MAX_DELIVERY_FILE_BYTES);
        assert_eq!(state.delivered_incomplete, 1);
        assert_eq!(state.last_warning, None);
    }
}
