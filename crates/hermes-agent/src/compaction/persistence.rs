//! Typed validation at the persisted compaction-state recovery boundary.

#![forbid(unsafe_code)]

use hermes_core::{HermesError, HermesResult};
use serde::{Deserialize, Serialize};

use crate::compaction::{CompactionPolicy, CompactionSession, GuardSnapshot};

/// Durable compaction state restored before a session admits new work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PersistedCompactionState {
    /// Automatic-admission guard latches.
    pub guard: GuardSnapshot,
    /// Last measured prompt size, absent when the previous process never measured one.
    pub last_prompt_tokens: Option<usize>,
    /// Last measured compaction count, absent on older state records.
    pub compaction_count: Option<usize>,
}

impl Default for PersistedCompactionState {
    fn default() -> Self {
        Self {
            guard: GuardSnapshot::default(),
            last_prompt_tokens: None,
            compaction_count: None,
        }
    }
}

impl PersistedCompactionState {
    /// Capture the live session without inventing measurements for missing fields.
    #[must_use]
    pub fn capture(session: &CompactionSession) -> Self {
        Self {
            guard: session.guard_snapshot,
            last_prompt_tokens: (session.last_prompt_tokens != 0)
                .then_some(session.last_prompt_tokens),
            compaction_count: (session.compaction_count != 0).then_some(session.compaction_count),
        }
    }

    /// Decode and validate one persisted JSON value.
    ///
    /// Unknown fields, malformed numbers, non-finite deadlines, negative
    /// deadlines, and a nonpositive recovery window are rejected rather than
    /// normalized into a different live session.
    ///
    /// # Errors
    ///
    /// Returns a validation error for malformed JSON, unknown fields, invalid
    /// numeric types, or state that fails [`PersistedCompactionState::validate`].
    pub fn from_json(raw: &str) -> HermesResult<Self> {
        let state: Self = serde_json::from_str(raw).map_err(|error| {
            HermesError::Validation(format!("invalid compaction state: {error}"))
        })?;
        state.validate()?;
        Ok(state)
    }

    /// Validate all persisted deadlines and counters.
    ///
    /// # Errors
    ///
    /// Returns a validation error for negative or non-finite deadlines and a
    /// nonpositive or non-finite recovery window.
    pub fn validate(&self) -> HermesResult<()> {
        for (name, value) in [
            (
                "summary_failure_cooldown_until",
                self.guard.summary_failure_cooldown_until,
            ),
            (
                "structural_no_op_backoff_until",
                self.guard.structural_no_op_backoff_until,
            ),
            (
                "anti_thrash_recovery_deadline",
                self.guard.anti_thrash_recovery_deadline,
            ),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(HermesError::Validation(format!(
                    "compaction state {name} must be finite and nonnegative"
                )));
            }
        }
        if !self.guard.anti_thrash_recovery_seconds.is_finite()
            || self.guard.anti_thrash_recovery_seconds <= 0.0
        {
            return Err(HermesError::Validation(
                "compaction state anti_thrash_recovery_seconds must be finite and positive"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Restore a validated state into a new live compaction session.
    ///
    /// # Errors
    ///
    /// Returns a validation error when any persisted guard value is invalid.
    pub fn recover(self, policy: CompactionPolicy) -> HermesResult<CompactionSession> {
        self.validate()?;
        let mut session = CompactionSession::new(policy);
        session.guard_snapshot = self.guard;
        if let Some(last_prompt_tokens) = self.last_prompt_tokens {
            session.last_prompt_tokens = last_prompt_tokens;
        }
        if let Some(compaction_count) = self.compaction_count {
            session.compaction_count = compaction_count;
        }
        Ok(session)
    }
}
