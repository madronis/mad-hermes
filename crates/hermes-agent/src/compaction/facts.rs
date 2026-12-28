//! Typed compaction facts shared by downstream display and transport surfaces.
//!
//! Measurements remain optional from construction through formatting. Outcome
//! notices are derived on demand, so changing a fact's measurements cannot
//! leave behind a cached notice from an earlier reading.

#![forbid(unsafe_code)]

use hermes_core::{HermesError, HermesResult};
use serde::{Deserialize, Serialize};

use crate::compaction::TriggerClass;

/// Terminal classification of one compaction attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionOutcomeKind {
    /// A replacement transcript was committed.
    Committed,
    /// Work was postponed without losing the transcript.
    Deferred,
    /// The attempt was intentionally skipped.
    Skipped,
    /// A retryable failure occurred.
    FailedTransient,
    /// A failure requiring caller action occurred.
    FailedFatal,
}

impl CompactionOutcomeKind {
    /// Whether this kind represents an error rather than a normal terminal edge.
    #[must_use]
    pub const fn is_error(self) -> bool {
        matches!(self, Self::FailedTransient | Self::FailedFatal)
    }

    /// Lifecycle event used to report this outcome.
    #[must_use]
    pub const fn event_kind(self) -> CompactionEventKind {
        match self {
            Self::Committed => CompactionEventKind::Compacted,
            Self::Deferred => CompactionEventKind::Deferred,
            Self::Skipped => CompactionEventKind::Skipped,
            Self::FailedTransient | Self::FailedFatal => CompactionEventKind::Failed,
        }
    }
}

/// Lifecycle edge emitted for one compaction attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionEventKind {
    /// Compaction is currently running.
    Compacting,
    /// A replacement transcript was committed.
    Compacted,
    /// Compaction was deferred.
    Deferred,
    /// Compaction was skipped.
    Skipped,
    /// Compaction failed.
    Failed,
}

/// Viewer-visible status edge for a compaction lifecycle event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionStatusKind {
    /// The viewer should show compaction in progress.
    Compacting,
    /// The viewer should clear any in-progress compaction state.
    Compacted,
}

/// What one compaction attempt left behind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionOutcomeFact {
    /// Terminal outcome classification.
    pub kind: CompactionOutcomeKind,
    /// Machine-readable reason supplied by the attempt.
    pub reason: String,
    /// Precise trigger supplied by the attempt, when one exists.
    pub trigger: Option<String>,
    /// Coarse trigger class supplied by the attempt, when one exists.
    pub trigger_class: Option<TriggerClass>,
    /// Measured token count before compaction, or `None` when unmeasured.
    pub before_tokens: Option<usize>,
    /// Measured token count after compaction, or `None` when unmeasured.
    pub after_tokens: Option<usize>,
    /// Measured compression count, or `None` when unmeasured.
    pub compression_count: Option<usize>,
}

impl CompactionOutcomeFact {
    /// Construct an outcome while preserving every unknown measurement.
    #[must_use]
    pub fn new(
        kind: CompactionOutcomeKind,
        reason: impl Into<String>,
        trigger: Option<String>,
        trigger_class: Option<TriggerClass>,
        before_tokens: Option<usize>,
        after_tokens: Option<usize>,
        compression_count: Option<usize>,
    ) -> Self {
        Self {
            kind,
            reason: reason.into(),
            trigger,
            trigger_class,
            before_tokens,
            after_tokens,
            compression_count,
        }
    }

    /// Whether this outcome is an error, derived solely from its kind.
    #[must_use]
    pub const fn is_error(&self) -> bool {
        self.kind.is_error()
    }

    /// Lifecycle event used to report this outcome.
    #[must_use]
    pub const fn event_kind(&self) -> CompactionEventKind {
        self.kind.event_kind()
    }

    /// Format the current user-facing notice from the fact's live fields.
    ///
    /// No notice is cached on the fact. In particular, changing token counts
    /// and calling this method again always produces an updated notice.
    #[must_use]
    pub fn notice(&self) -> String {
        let reason = nonempty_reason(&self.reason);
        match self.kind {
            CompactionOutcomeKind::Committed => {
                let route = self.committed_route();
                match (self.before_tokens, self.after_tokens) {
                    (Some(before), Some(after)) => {
                        format!("Compressed ({route}): ~{before} -> ~{after} tokens.")
                    }
                    _ => format!("Compressed ({route})."),
                }
            }
            CompactionOutcomeKind::Deferred => {
                format!("Compaction deferred{reason}. This is not a failure.")
            }
            CompactionOutcomeKind::Skipped => format!("Compaction skipped{reason}."),
            CompactionOutcomeKind::FailedTransient => {
                format!("Compaction failed temporarily{reason}. Retry with /compress.")
            }
            CompactionOutcomeKind::FailedFatal => {
                let lowered = self.reason.to_ascii_lowercase();
                if contains_any(&lowered, &["auth", "credential", "permission", "quota"]) {
                    format!(
                        "Compaction failed{reason}. Fix access or quota and retry with /compress."
                    )
                } else if contains_any(&lowered, &["empty transcript", "empty conversation"]) {
                    format!("Compaction failed{reason}. The conversation can continue.")
                } else {
                    format!("Compaction failed{reason}. Start a fresh conversation with /new.")
                }
            }
        }
    }

    fn committed_route(&self) -> &str {
        if self.trigger_class == Some(TriggerClass::Provider) {
            return "provider";
        }
        if let Some(trigger) = self.trigger.as_deref()
            && trigger != "unknown"
            && !trigger.trim().is_empty()
        {
            return trigger;
        }
        match self.trigger_class {
            Some(TriggerClass::Auto) => "auto",
            Some(TriggerClass::Manual) => "manual",
            Some(TriggerClass::Overflow) => "overflow",
            Some(TriggerClass::Provider) => "provider",
            Some(TriggerClass::Unknown) | None => "compaction",
        }
    }
}

/// One precise compaction lifecycle event for downstream consumers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionEventFact {
    /// Precise lifecycle edge.
    pub kind: CompactionEventKind,
    /// Compaction route or engine name.
    pub mode: String,
    /// Machine-readable reason for the edge.
    pub reason: String,
    /// Measured token count before the attempt, or `None` when unmeasured.
    pub before_tokens: Option<usize>,
    /// Measured token count after the attempt, or `None` when unmeasured.
    pub after_tokens: Option<usize>,
    /// Event timestamp in seconds, which must be finite and nonnegative.
    pub timestamp: f64,
}

impl CompactionEventFact {
    /// Construct a lifecycle event after validating its timestamp.
    ///
    /// # Errors
    ///
    /// Returns a validation error when `timestamp` is non-finite or negative.
    pub fn new(
        kind: CompactionEventKind,
        mode: impl Into<String>,
        reason: impl Into<String>,
        before_tokens: Option<usize>,
        after_tokens: Option<usize>,
        timestamp: f64,
    ) -> HermesResult<Self> {
        if !timestamp.is_finite() || timestamp < 0.0 {
            return Err(HermesError::Validation(
                "compaction event timestamp must be finite and nonnegative".to_owned(),
            ));
        }
        Ok(Self {
            kind,
            mode: mode.into(),
            reason: reason.into(),
            before_tokens,
            after_tokens,
            timestamp,
        })
    }

    /// Viewer status edge represented by this precise event.
    #[must_use]
    pub const fn status_kind(&self) -> CompactionStatusKind {
        if matches!(self.kind, CompactionEventKind::Compacting) {
            CompactionStatusKind::Compacting
        } else {
            CompactionStatusKind::Compacted
        }
    }

    /// Convert to the gateway status payload, rejecting text viewers would drop.
    ///
    /// # Errors
    ///
    /// Returns a validation error when `text` is empty or whitespace-only.
    pub fn status_update(&self, text: impl Into<String>) -> HermesResult<CompactionStatusUpdate> {
        let text = text.into();
        if text.trim().is_empty() {
            return Err(HermesError::Validation(
                "a compaction status update needs nonempty text".to_owned(),
            ));
        }
        Ok(CompactionStatusUpdate {
            kind: self.status_kind(),
            text,
        })
    }
}

/// Exact gateway status payload for one compaction event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionStatusUpdate {
    /// Viewer lifecycle state.
    pub kind: CompactionStatusKind,
    /// Nonempty status text.
    pub text: String,
}

/// Context-window occupancy at one reading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextSnapshotFact {
    /// Measured prompt tokens, or `None` when unavailable.
    pub prompt_tokens: Option<usize>,
    /// Route context window, or `None` when unknown.
    pub context_window: Option<usize>,
    /// Resolved compaction trigger, or `None` when the engine sets none.
    pub threshold_tokens: Option<usize>,
    /// Prompt tokens divided by context window, or `None` without measurements.
    /// The ratio is deliberately not clamped when a reading overshoots.
    pub usage_ratio: Option<f64>,
    /// Measured compression count, or `None` when unavailable.
    pub compression_count: Option<usize>,
    /// Compaction engine or strategy name shown by the surface.
    pub strategy: String,
}

impl ContextSnapshotFact {
    /// Construct a snapshot and compute its ratio from live measured fields.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn new(
        prompt_tokens: Option<usize>,
        context_window: Option<usize>,
        threshold_tokens: Option<usize>,
        compression_count: Option<usize>,
        strategy: impl Into<String>,
    ) -> Self {
        let usage_ratio = match (prompt_tokens, context_window) {
            (Some(prompt), Some(window)) if window > 0 => Some(prompt as f64 / window as f64),
            _ => None,
        };
        Self {
            prompt_tokens,
            context_window,
            threshold_tokens,
            usage_ratio,
            compression_count,
            strategy: strategy.into(),
        }
    }
}

fn nonempty_reason(reason: &str) -> String {
    let reason = reason.trim();
    if reason.is_empty() {
        String::new()
    } else {
        format!(": {reason}")
    }
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}
