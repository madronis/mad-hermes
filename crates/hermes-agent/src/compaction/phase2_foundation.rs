//! Phase 2 compaction foundation contracts and canary release-channel reporting.
//!
//! This module ports the shared foundation contracts landed upstream in `712e72f6b8c`
//! and its review follow-ups in `263f9bc9d42`, together with the canary
//! release-channel reporting change from `e7fccdec2af`.
//!
//! The compaction half owns:
//!
//! - [`CompactionConfig`], a frozen, validated value whose defaults and bounds match the
//!   upstream compression config parser. A live edit builds a replacement through
//!   [`CompactionConfig::replace`].
//! - [`CompactionTurnState`], the per-agent attempt, overflow-deferral and cooldown-resend
//!   bookkeeping. Payload-bearing fields default to `None`, never `false`, and a session
//!   boundary resets the whole value.
//! - [`EngineSizingState`] and [`EngineSizingConfig`], the constructor's own normalization
//!   of the config-derived trigger knobs. Applying a config to a fresh state equals
//!   constructing with it, applying twice equals applying once, and route, window and
//!   session state stay untouched.
//! - The typed role boundaries used by agent-side compaction code: store, display,
//!   preflight, session-context and engine roles. Composite roles are unions of narrow
//!   capability traits, so a partial host keeps every capability it does implement.
//! - [`ReleaseChannel`] and its v4 shared-metrics contract values. Canary installs report
//!   their own `"canary"` channel instead of folding into main; packaged builds use their
//!   baked channel, source installs use their channel record, and an unswitched checkout
//!   reports its branch (`main` or `dev`).
//!
//! Everything here is pure: no I/O, no clocks, no ambient state, and no unsafe code.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;

use serde_json::Value;

use crate::compaction::policy::{
    SMALL_WINDOW, SMALL_WINDOW_RATIO, compute_tail_budget, compute_threshold,
};
use crate::compaction::skills::TAIL_MAX_CONTEXT_FRACTION;

/// Upper bound of `compression.max_attempts` enforced by the config parser.
pub const MAX_COMPRESSION_ATTEMPTS_CAP: usize = 10;

/// Accepted spellings of `codex_app_server_auto_compaction`.
pub const CODEX_APP_SERVER_AUTO_MODES: [&str; 3] = ["native", "hermes", "off"];

/// Minimum characters a proactively pruned tool result may keep.
pub const PRUNE_MIN_CHARS: usize = 200;

/// Ceiling of the derived summary token target.
const SUMMARY_TOKENS_CEILING: usize = 10_000;

/// Default proactive prune floor when the configured value is zero or absent.
const DEFAULT_PRUNE_MIN_RESULT_CHARS: i64 = 8_000;

/// Default threshold ratio used when a configured threshold is invalid.
const DEFAULT_THRESHOLD_PERCENT: f64 = 0.50;

/// Native Responses compaction mode: explicitly on, explicitly off, or `"auto"`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum NativeCompactionMode {
    /// Let the route select native compaction automatically.
    #[default]
    Auto,
    /// An explicit boolean setting.
    Boolean(bool),
}

impl From<bool> for NativeCompactionMode {
    fn from(value: bool) -> Self {
        Self::Boolean(value)
    }
}

impl NativeCompactionMode {
    /// Stable spelling for diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Boolean(true) => "true",
            Self::Boolean(false) => "false",
        }
    }

    /// Parse `"auto"` or an explicit boolean spelling, rejecting anything else.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "auto" => Some(Self::Auto),
            "true" => Some(Self::Boolean(true)),
            "false" => Some(Self::Boolean(false)),
            _ => None,
        }
    }
}

/// Codex app-server auto-compaction selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CodexAppServerAutoCompaction {
    /// Let the Codex app-server own compaction.
    #[default]
    Native,
    /// Use Hermes compaction.
    Hermes,
    /// Disable automatic compaction.
    Off,
}

impl CodexAppServerAutoCompaction {
    /// Every accepted value, in contract order.
    pub const ALL: [Self; 3] = [Self::Native, Self::Hermes, Self::Off];

    /// Stable configuration spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Hermes => "hermes",
            Self::Off => "off",
        }
    }

    /// Parse one configuration spelling exactly, without case folding.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == name)
    }
}

impl fmt::Display for CodexAppServerAutoCompaction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Why a [`CompactionConfig`] value was refused at construction or replacement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionConfigError {
    field: &'static str,
    value: String,
    rule: &'static str,
}

impl CompactionConfigError {
    fn new(field: &'static str, value: impl Into<String>, rule: &'static str) -> Self {
        Self {
            field,
            value: value.into(),
            rule,
        }
    }

    /// Name of the rejected field.
    #[must_use]
    pub const fn field(&self) -> &'static str {
        self.field
    }

    /// Rendered value that was rejected.
    #[must_use]
    pub fn value(&self) -> &str {
        &self.value
    }

    /// Rule the value violated.
    #[must_use]
    pub const fn rule(&self) -> &'static str {
        self.rule
    }
}

impl fmt::Display for CompactionConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let field = self.field;
        let value = self.value.as_str();
        let rule = self.rule;
        write!(formatter, "CompactionConfig.{field}={value}: {rule}")
    }
}

impl std::error::Error for CompactionConfigError {}

/// Partial update applied by [`CompactionConfig::new`] and [`CompactionConfig::replace`].
///
/// Every outer `None` leaves the field unchanged. For optional fields such as
/// `codex_responses_compact_threshold`, `Some(None)` clears the value and
/// `Some(Some(value))` sets it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CompactionConfigChanges {
    /// Whether compression is enabled.
    pub compression_enabled: Option<bool>,
    /// Whether compression edits the transcript in place.
    pub compression_in_place: Option<bool>,
    /// Whether a checkpoint is required before compression.
    pub compression_checkpoint_required: Option<bool>,
    /// Attempts allowed per turn, validated in `1..=MAX_COMPRESSION_ATTEMPTS_CAP`.
    pub max_compression_attempts: Option<i64>,
    /// Idle seconds before compaction, `>= 0`; zero disables idle compaction.
    pub compression_idle_compact_after_seconds: Option<i64>,
    /// Native Responses compaction mode.
    pub codex_responses_native_compaction: Option<NativeCompactionMode>,
    /// Optional positive native compaction threshold.
    pub codex_responses_compact_threshold: Option<Option<i64>>,
    /// Codex app-server auto-compaction selection.
    pub codex_app_server_auto_compaction: Option<CodexAppServerAutoCompaction>,
    /// Optional positive lock refresh interval.
    pub compression_lock_refresh_interval: Option<Option<f64>>,
    /// Positive finite activity heartbeat interval.
    pub compression_activity_heartbeat_interval: Option<f64>,
    /// Optional positive auxiliary compression context length.
    pub aux_compression_context_length_config: Option<Option<i64>>,
    /// Optional positive configured context length.
    pub config_context_length: Option<Option<i64>>,
    /// Whether persistence is disabled.
    pub persist_disabled: Option<bool>,
    /// Whether memory is enabled.
    pub memory_enabled: Option<bool>,
    /// Whether the user profile is enabled.
    pub user_profile_enabled: Option<bool>,
    /// Delegate nesting depth, `>= 0`.
    pub delegate_depth: Option<i64>,
}

/// Frozen, validated compaction flags with the parser's defaults and bounds.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionConfig {
    compression_enabled: bool,
    compression_in_place: bool,
    compression_checkpoint_required: bool,
    max_compression_attempts: usize,
    compression_idle_compact_after_seconds: u64,
    codex_responses_native_compaction: NativeCompactionMode,
    codex_responses_compact_threshold: Option<usize>,
    codex_app_server_auto_compaction: CodexAppServerAutoCompaction,
    compression_lock_refresh_interval: Option<f64>,
    compression_activity_heartbeat_interval: f64,
    aux_compression_context_length_config: Option<usize>,
    config_context_length: Option<usize>,
    persist_disabled: bool,
    memory_enabled: bool,
    user_profile_enabled: bool,
    delegate_depth: u32,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            compression_enabled: true,
            compression_in_place: true,
            compression_checkpoint_required: false,
            max_compression_attempts: 3,
            compression_idle_compact_after_seconds: 0,
            codex_responses_native_compaction: NativeCompactionMode::Auto,
            codex_responses_compact_threshold: None,
            codex_app_server_auto_compaction: CodexAppServerAutoCompaction::Native,
            compression_lock_refresh_interval: None,
            compression_activity_heartbeat_interval: 60.0,
            aux_compression_context_length_config: None,
            config_context_length: None,
            persist_disabled: false,
            memory_enabled: false,
            user_profile_enabled: false,
            delegate_depth: 0,
        }
    }
}

impl CompactionConfig {
    /// Build a config from defaults plus validated changes.
    ///
    /// # Errors
    ///
    /// Returns a [`CompactionConfigError`] when any changed field is out of range.
    pub fn new(changes: CompactionConfigChanges) -> Result<Self, CompactionConfigError> {
        Self::default().replace(&changes)
    }

    /// Validate every field of this config.
    ///
    /// # Errors
    ///
    /// Returns a [`CompactionConfigError`] for any field outside its declared bounds.
    pub fn validate(&self) -> Result<(), CompactionConfigError> {
        if !(1..=MAX_COMPRESSION_ATTEMPTS_CAP).contains(&self.max_compression_attempts) {
            return Err(CompactionConfigError::new(
                "max_compression_attempts",
                self.max_compression_attempts.to_string(),
                "must be an int in 1..10",
            ));
        }
        for (field, value) in [
            (
                "codex_responses_compact_threshold",
                self.codex_responses_compact_threshold,
            ),
            (
                "aux_compression_context_length_config",
                self.aux_compression_context_length_config,
            ),
            ("config_context_length", self.config_context_length),
        ] {
            if value == Some(0) {
                return Err(CompactionConfigError::new(
                    field,
                    "0",
                    "must be None or a positive int",
                ));
            }
        }
        if let Some(refresh) = self.compression_lock_refresh_interval {
            validate_positive_seconds("compression_lock_refresh_interval", refresh)?;
        }
        validate_positive_seconds(
            "compression_activity_heartbeat_interval",
            self.compression_activity_heartbeat_interval,
        )
    }

    /// Build a new value with `changes` applied and validated.
    ///
    /// # Errors
    ///
    /// Returns a [`CompactionConfigError`] when a changed field is out of range.
    pub fn replace(
        &self,
        changes: &CompactionConfigChanges,
    ) -> Result<Self, CompactionConfigError> {
        let mut next = self.clone();
        if let Some(value) = changes.compression_enabled {
            next.compression_enabled = value;
        }
        if let Some(value) = changes.compression_in_place {
            next.compression_in_place = value;
        }
        if let Some(value) = changes.compression_checkpoint_required {
            next.compression_checkpoint_required = value;
        }
        if let Some(value) = changes.max_compression_attempts {
            let converted = convert_attempts(value)?;
            next.max_compression_attempts = converted;
        }
        if let Some(value) = changes.compression_idle_compact_after_seconds {
            next.compression_idle_compact_after_seconds = convert_nonnegative_u64(
                "compression_idle_compact_after_seconds",
                value,
                "must be an int >= 0",
            )?;
        }
        if let Some(value) = changes.codex_responses_native_compaction {
            next.codex_responses_native_compaction = value;
        }
        if let Some(value) = changes.codex_responses_compact_threshold {
            next.codex_responses_compact_threshold =
                convert_optional_positive_usize("codex_responses_compact_threshold", value)?;
        }
        if let Some(value) = changes.codex_app_server_auto_compaction {
            next.codex_app_server_auto_compaction = value;
        }
        if let Some(value) = changes.compression_lock_refresh_interval {
            if let Some(seconds) = value {
                validate_positive_seconds("compression_lock_refresh_interval", seconds)?;
            }
            next.compression_lock_refresh_interval = value;
        }
        if let Some(value) = changes.compression_activity_heartbeat_interval {
            validate_positive_seconds("compression_activity_heartbeat_interval", value)?;
            next.compression_activity_heartbeat_interval = value;
        }
        if let Some(value) = changes.aux_compression_context_length_config {
            next.aux_compression_context_length_config =
                convert_optional_positive_usize("aux_compression_context_length_config", value)?;
        }
        if let Some(value) = changes.config_context_length {
            next.config_context_length =
                convert_optional_positive_usize("config_context_length", value)?;
        }
        if let Some(value) = changes.persist_disabled {
            next.persist_disabled = value;
        }
        if let Some(value) = changes.memory_enabled {
            next.memory_enabled = value;
        }
        if let Some(value) = changes.user_profile_enabled {
            next.user_profile_enabled = value;
        }
        if let Some(value) = changes.delegate_depth {
            next.delegate_depth = convert_delegate_depth(value)?;
        }
        next.validate()?;
        Ok(next)
    }

    /// Whether compression is enabled.
    #[must_use]
    pub const fn compression_enabled(&self) -> bool {
        self.compression_enabled
    }

    /// Whether compression edits the transcript in place.
    #[must_use]
    pub const fn compression_in_place(&self) -> bool {
        self.compression_in_place
    }

    /// Whether compression requires a checkpoint first.
    #[must_use]
    pub const fn compression_checkpoint_required(&self) -> bool {
        self.compression_checkpoint_required
    }

    /// Attempts allowed per turn.
    #[must_use]
    pub const fn max_compression_attempts(&self) -> usize {
        self.max_compression_attempts
    }

    /// Idle seconds before compaction; zero disables idle compaction.
    #[must_use]
    pub const fn compression_idle_compact_after_seconds(&self) -> u64 {
        self.compression_idle_compact_after_seconds
    }

    /// Native Responses compaction mode.
    #[must_use]
    pub const fn codex_responses_native_compaction(&self) -> NativeCompactionMode {
        self.codex_responses_native_compaction
    }

    /// Optional native compaction threshold.
    #[must_use]
    pub const fn codex_responses_compact_threshold(&self) -> Option<usize> {
        self.codex_responses_compact_threshold
    }

    /// Codex app-server auto-compaction selection.
    #[must_use]
    pub const fn codex_app_server_auto_compaction(&self) -> CodexAppServerAutoCompaction {
        self.codex_app_server_auto_compaction
    }

    /// Optional lock refresh interval in seconds.
    #[must_use]
    pub const fn compression_lock_refresh_interval(&self) -> Option<f64> {
        self.compression_lock_refresh_interval
    }

    /// Activity heartbeat interval in seconds.
    #[must_use]
    pub const fn compression_activity_heartbeat_interval(&self) -> f64 {
        self.compression_activity_heartbeat_interval
    }

    /// Optional auxiliary compression context length.
    #[must_use]
    pub const fn aux_compression_context_length_config(&self) -> Option<usize> {
        self.aux_compression_context_length_config
    }

    /// Optional configured context length.
    #[must_use]
    pub const fn config_context_length(&self) -> Option<usize> {
        self.config_context_length
    }

    /// Whether persistence is disabled.
    #[must_use]
    pub const fn persist_disabled(&self) -> bool {
        self.persist_disabled
    }

    /// Whether memory is enabled.
    #[must_use]
    pub const fn memory_enabled(&self) -> bool {
        self.memory_enabled
    }

    /// Whether the user profile is enabled.
    #[must_use]
    pub const fn user_profile_enabled(&self) -> bool {
        self.user_profile_enabled
    }

    /// Delegate nesting depth.
    #[must_use]
    pub const fn delegate_depth(&self) -> u32 {
        self.delegate_depth
    }

    /// Whether idle compaction is configured on.
    #[must_use]
    pub const fn idle_compaction_enabled(&self) -> bool {
        self.compression_idle_compact_after_seconds > 0
    }

    /// Whether this config runs inside a delegate.
    #[must_use]
    pub const fn is_delegate(&self) -> bool {
        self.delegate_depth > 0
    }

    /// Whether one more attempt fits the turn budget after `attempts_so_far`.
    #[must_use]
    pub fn admits_attempt(&self, attempts_so_far: i64) -> bool {
        let normalized = attempts_so_far.max(0);
        self.compression_enabled
            && i64::try_from(self.max_compression_attempts).is_ok_and(|limit| normalized < limit)
    }
}

fn validate_positive_seconds(field: &'static str, value: f64) -> Result<(), CompactionConfigError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(CompactionConfigError::new(
            field,
            value.to_string(),
            "must be a finite number of seconds > 0",
        ))
    }
}

fn convert_attempts(value: i64) -> Result<usize, CompactionConfigError> {
    let converted = usize::try_from(value).map_err(|_| {
        CompactionConfigError::new(
            "max_compression_attempts",
            value.to_string(),
            "must be an int in 1..10",
        )
    })?;
    if (1..=MAX_COMPRESSION_ATTEMPTS_CAP).contains(&converted) {
        Ok(converted)
    } else {
        Err(CompactionConfigError::new(
            "max_compression_attempts",
            value.to_string(),
            "must be an int in 1..10",
        ))
    }
}

fn convert_nonnegative_u64(
    field: &'static str,
    value: i64,
    rule: &'static str,
) -> Result<u64, CompactionConfigError> {
    if value < 0 {
        return Err(CompactionConfigError::new(field, value.to_string(), rule));
    }
    u64::try_from(value).map_err(|_| CompactionConfigError::new(field, value.to_string(), rule))
}

fn convert_optional_positive_usize(
    field: &'static str,
    value: Option<i64>,
) -> Result<Option<usize>, CompactionConfigError> {
    match value {
        None => Ok(None),
        Some(raw) if raw > 0 => usize::try_from(raw).map(Some).map_err(|_| {
            CompactionConfigError::new(field, raw.to_string(), "must be None or a positive int")
        }),
        Some(raw) => Err(CompactionConfigError::new(
            field,
            raw.to_string(),
            "must be None or a positive int",
        )),
    }
}

fn convert_delegate_depth(value: i64) -> Result<u32, CompactionConfigError> {
    if value < 0 {
        return Err(CompactionConfigError::new(
            "delegate_depth",
            value.to_string(),
            "must be an int >= 0",
        ));
    }
    u32::try_from(value).map_err(|_| {
        CompactionConfigError::new("delegate_depth", value.to_string(), "must be an int >= 0")
    })
}

/// The session and session-reset epoch compaction bookkeeping was recorded under.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SessionStamp {
    /// Session identifier.
    pub session_id: String,
    /// Number of session-state resets since the agent was created.
    pub reset_epoch: u64,
}

impl SessionStamp {
    /// Construct a stamp for `session_id` at `reset_epoch`.
    #[must_use]
    pub fn new(session_id: impl Into<String>, reset_epoch: u64) -> Self {
        Self {
            session_id: session_id.into(),
            reset_epoch,
        }
    }
}

/// Invalid turn-state construction or transition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnStateError {
    /// A cooldown resend was given a negative window.
    NegativeWindow {
        /// Raw window value that was refused.
        value: i64,
    },
}

impl fmt::Display for TurnStateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NegativeWindow { value } => write!(
                formatter,
                "CooldownResend.window={value}: must be an int >= 0"
            ),
        }
    }
}

impl std::error::Error for TurnStateError {}

/// A provider-rejected request resent during a summary cooldown on a local fit estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct CooldownResend {
    /// Session stamp the resend was recorded under.
    pub stamp: SessionStamp,
    /// Context window the resend was judged against.
    pub window: u64,
    /// Monotonic deadline at which the cooldown lapses.
    pub cooldown_until: f64,
}

impl CooldownResend {
    /// Construct a resend record from an already validated window.
    #[must_use]
    pub fn new(stamp: SessionStamp, window: u64, cooldown_until: f64) -> Self {
        Self {
            stamp,
            window,
            cooldown_until,
        }
    }

    /// Construct a resend record while validating a raw signed window.
    ///
    /// # Errors
    ///
    /// Returns [`TurnStateError::NegativeWindow`] when `window` is negative.
    pub fn try_new(
        stamp: SessionStamp,
        window: i64,
        cooldown_until: f64,
    ) -> Result<Self, TurnStateError> {
        if window < 0 {
            return Err(TurnStateError::NegativeWindow { value: window });
        }
        let window =
            u64::try_from(window).map_err(|_| TurnStateError::NegativeWindow { value: window })?;
        Ok(Self::new(stamp, window, cooldown_until))
    }

    /// Whether this record belongs to `stamp` and its cooldown still holds at `now_monotonic`.
    #[must_use]
    pub fn holds(&self, stamp: &SessionStamp, now_monotonic: f64) -> bool {
        self.stamp == *stamp && now_monotonic < self.cooldown_until
    }
}

/// Pending prepared pass deferred under a session: `(session_id, pending_pass_id)`.
pub type DeferredPreparedPass = (String, String);

/// Display route tuple: `(provider, base_url, model)`.
pub type DisplayRoute = (String, String, String);

/// Route-change offload checkpoint: `(prompt_cache_clock, display_route)`.
pub type RouteOffloadChecked = (f64, DisplayRoute);

/// Compaction bookkeeping one agent owns across the requests of its turns.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, PartialEq, Default)]
pub struct CompactionTurnState {
    /// Compaction attempts counted for the current turn budget.
    pub compression_attempts: u64,
    /// Consecutive overflow deferrals counted under `overflow_deferral_session`.
    pub overflow_deferral_streak: u64,
    /// Session stamp the deferral streak was counted under.
    pub overflow_deferral_session: Option<SessionStamp>,
    /// A request resent through a summary cooldown pending a second-rejection verdict.
    pub overflow_cooldown_resend: Option<CooldownResend>,
    /// Identifier of the active compression attempt, when one is running.
    pub compression_attempt_id: Option<String>,
    /// Whether the last pass was skipped because another path held the lock.
    pub compression_skipped_due_to_lock: bool,
    /// Why compaction is transiently blocked (for example `unread_rows` or a lock reason).
    pub compression_blocked_transient: Option<String>,
    /// Whether request pressure was anchored for the turn.
    pub request_pressure_anchored: bool,
    /// Prepared splice deferred under `(session_id, pending pass)`.
    pub deferred_prepared_pass: Option<DeferredPreparedPass>,
    /// Whether native compaction was rejected by the provider.
    pub native_compaction_rejected: bool,
    /// Last checked `(prompt-cache clock, display route)` for route-change offload.
    pub route_offload_checked: Option<RouteOffloadChecked>,
    /// Number of checkpoint-gate suppressions counted.
    pub checkpoint_gate_suppression_count: u64,
    /// Whether the last compression attempt timed out.
    pub last_compression_timed_out: bool,
    /// Opaque usage-anchor handle owned by the usage-anchor module.
    pub usage_anchor: Option<u64>,
    /// Opaque turn-base usage-anchor handle.
    pub turn_base_usage_anchor: Option<u64>,
    /// Opaque current-response usage-anchor handle.
    pub current_response_anchor: Option<u64>,
}

impl fmt::Debug for CompactionTurnState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CompactionTurnState")
            .field("compression_attempts", &self.compression_attempts)
            .field("overflow_deferral_streak", &self.overflow_deferral_streak)
            .field("overflow_deferral_session", &self.overflow_deferral_session)
            .field(
                "has_cooldown_resend",
                &self.overflow_cooldown_resend.is_some(),
            )
            .field("compression_attempt_id", &self.compression_attempt_id)
            .field(
                "compression_skipped_due_to_lock",
                &self.compression_skipped_due_to_lock,
            )
            .field(
                "compression_blocked_transient",
                &self.compression_blocked_transient,
            )
            .field("request_pressure_anchored", &self.request_pressure_anchored)
            .field(
                "has_deferred_prepared_pass",
                &self.deferred_prepared_pass.is_some(),
            )
            .field(
                "native_compaction_rejected",
                &self.native_compaction_rejected,
            )
            .field(
                "has_route_offload_checked",
                &self.route_offload_checked.is_some(),
            )
            .field(
                "checkpoint_gate_suppression_count",
                &self.checkpoint_gate_suppression_count,
            )
            .field(
                "last_compression_timed_out",
                &self.last_compression_timed_out,
            )
            .field("has_usage_anchor", &self.usage_anchor.is_some())
            .field(
                "has_turn_base_usage_anchor",
                &self.turn_base_usage_anchor.is_some(),
            )
            .field(
                "has_current_response_anchor",
                &self.current_response_anchor.is_some(),
            )
            .finish()
    }
}

impl CompactionTurnState {
    /// Construct a fresh turn state with every counter and payload cleared.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Count one compaction attempt and return the new total.
    pub fn count_attempt(&mut self) -> u64 {
        self.compression_attempts = self.compression_attempts.saturating_add(1);
        self.compression_attempts
    }

    /// Give back one attempt that proved nothing; never goes below zero.
    pub fn refund_attempt(&mut self) -> u64 {
        self.compression_attempts = self.compression_attempts.saturating_sub(1);
        self.compression_attempts
    }

    /// Attempts left in `max_attempts` after the counted total.
    #[must_use]
    pub fn attempts_remaining(&self, max_attempts: u64) -> u64 {
        max_attempts.saturating_sub(self.compression_attempts)
    }

    /// Consecutive overflow deferrals counted under `stamp`, zero for another session.
    #[must_use]
    pub fn deferral_streak(&self, stamp: &SessionStamp) -> u64 {
        if self.overflow_deferral_session.as_ref() == Some(stamp) {
            self.overflow_deferral_streak
        } else {
            0
        }
    }

    /// Record one benign overflow deferral under `stamp`.
    ///
    /// A storage block extends this session's streak; any other deferral resets it.
    pub fn note_overflow_deferral(&mut self, stamp: &SessionStamp, storage_block: bool) -> u64 {
        let streak = if storage_block {
            self.deferral_streak(stamp).saturating_add(1)
        } else {
            0
        };
        self.overflow_deferral_streak = streak;
        self.overflow_deferral_session = Some(stamp.clone());
        streak
    }

    /// The conversation moved forward: end the deferral streak and forget a cooldown resend.
    pub fn note_overflow_progress(&mut self) {
        self.overflow_deferral_streak = 0;
        self.overflow_cooldown_resend = None;
    }

    /// Record a cooldown resend, clamping a negative raw window to zero.
    pub fn record_cooldown_resend(
        &mut self,
        stamp: &SessionStamp,
        window: i64,
        cooldown_until: f64,
    ) -> CooldownResend {
        let clamped = u64::try_from(window.max(0)).unwrap_or(0);
        let record = CooldownResend::new(stamp.clone(), clamped, cooldown_until);
        let returned = record.clone();
        self.overflow_cooldown_resend = Some(record);
        returned
    }

    /// Consume the resend record, returning it only when it still holds for `stamp` now.
    pub fn take_cooldown_resend(
        &mut self,
        stamp: &SessionStamp,
        now_monotonic: f64,
    ) -> Option<CooldownResend> {
        let record = self.overflow_cooldown_resend.take();
        record.filter(|resend| resend.holds(stamp, now_monotonic))
    }

    /// Mark compaction transiently blocked for `reason`.
    pub fn set_transient_block(&mut self, reason: impl Into<String>) {
        self.compression_blocked_transient = Some(reason.into());
    }

    /// Clear the transient block.
    pub fn clear_transient_block(&mut self) {
        self.compression_blocked_transient = None;
    }

    /// Record a deferred prepared splice under its session and pending pass.
    pub fn defer_prepared_pass(
        &mut self,
        session_id: impl Into<String>,
        pending_pass: impl Into<String>,
    ) {
        self.deferred_prepared_pass = Some((session_id.into(), pending_pass.into()));
    }

    /// Clear the deferred prepared pass.
    pub fn clear_deferred_prepared_pass(&mut self) {
        self.deferred_prepared_pass = None;
    }

    /// Record the prompt-cache clock and display route of the last route-change offload check.
    pub fn mark_route_offload_checked(&mut self, clock: f64, route: DisplayRoute) {
        self.route_offload_checked = Some((clock, route));
    }

    /// Clear the route-change offload checkpoint.
    pub fn clear_route_offload_checked(&mut self) {
        self.route_offload_checked = None;
    }

    /// Forget everything (`/new`, `/resume`, `/branch`): a fresh value's state.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Tail policy applied when sizing an engine's retained window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CompactionTailMode {
    /// Small clamped tail plus the verbatim-user summary section.
    #[default]
    Lean,
    /// Historical count-based window sized as a share of the summary target.
    Legacy,
}

impl CompactionTailMode {
    /// Stable configuration spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lean => "lean",
            Self::Legacy => "legacy",
        }
    }

    /// Normalize a raw mode string; anything other than the two known values becomes
    /// [`Self::Lean`].
    #[must_use]
    pub fn from_raw(value: &str) -> Self {
        match value {
            "legacy" => Self::Legacy,
            _ => Self::Lean,
        }
    }
}

/// Config-derived knobs accepted by [`EngineSizingState::apply_config`].
///
/// These are the constructor's keyword arguments with their construction defaults, so
/// applying a default value restores what a fresh engine would hold.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineSizingConfig {
    /// Raw configured threshold ratio, before model overrides and the small-window floor.
    pub threshold_percent: f64,
    /// Optional per-model threshold overrides, keyed by substring or `provider:substring`.
    pub model_thresholds: Option<BTreeMap<String, f64>>,
    /// Raw threshold-token cap; zero and negative values coerce to `None`.
    pub threshold_tokens_cap: Option<i64>,
    /// Target summary share of the threshold, clamped to `0.10..=0.80`.
    pub summary_target_ratio: f64,
    /// Number of trailing messages protected verbatim.
    pub protect_last_n: usize,
    /// Minimum trailing user messages protected.
    pub min_tail_user_messages: usize,
    /// Proactive prune trigger in tokens; zero disables proactive pruning.
    pub proactive_prune_tokens: i64,
    /// Minimum result characters retained by a proactive prune.
    pub proactive_prune_min_result_chars: i64,
    /// Minimum reclaim batch for a proactive prune, clamped to at least zero.
    pub proactive_prune_min_reclaim_tokens: i64,
    /// Raw tail mode spelling; invalid values normalize to `"lean"`.
    pub tail_mode: String,
}

impl Default for EngineSizingConfig {
    fn default() -> Self {
        Self {
            threshold_percent: DEFAULT_THRESHOLD_PERCENT,
            model_thresholds: None,
            threshold_tokens_cap: None,
            summary_target_ratio: 0.20,
            protect_last_n: 20,
            min_tail_user_messages: 1,
            proactive_prune_tokens: 0,
            proactive_prune_min_result_chars: 8_000,
            proactive_prune_min_reclaim_tokens: 4_096,
            tail_mode: "lean".to_owned(),
        }
    }
}

impl EngineSizingConfig {
    /// Store an owned copy of `model_thresholds` on this config.
    #[must_use]
    pub fn with_model_thresholds(mut self, model_thresholds: BTreeMap<String, f64>) -> Self {
        self.model_thresholds = Some(model_thresholds);
        self
    }
}

/// Standalone engine sizing state with the constructor's config normalization.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, PartialEq)]
pub struct EngineSizingState {
    /// Main model identifier used for per-model threshold matching.
    pub model: String,
    /// Main provider identifier used for `provider:substring` threshold keys.
    pub provider: String,
    /// Live base URL, left untouched by [`Self::apply_config`].
    pub base_url: String,
    /// Live API key, left untouched by [`Self::apply_config`].
    pub api_key: Option<String>,
    /// Live API mode, left untouched by [`Self::apply_config`].
    pub api_mode: String,
    /// Normalized tail mode.
    pub tail_mode: CompactionTailMode,
    /// Owned copy of the per-model threshold overrides.
    pub model_thresholds: BTreeMap<String, f64>,
    /// Raw configured threshold ratio.
    pub config_threshold_percent: f64,
    /// Threshold ratio after model override and the small-window floor.
    pub base_threshold_percent: f64,
    /// Threshold ratio installed as the configured baseline.
    pub configured_threshold_percent: f64,
    /// Current effective threshold ratio.
    pub threshold_percent: f64,
    /// Normalized positive threshold-token cap.
    pub threshold_tokens_cap: Option<usize>,
    /// Number of trailing messages protected verbatim.
    pub protect_last_n: usize,
    /// Minimum trailing user messages protected.
    pub min_tail_user_messages: usize,
    /// Proactive prune trigger in tokens; zero disables proactive pruning.
    pub proactive_prune_tokens: i64,
    /// Minimum result characters retained by a proactive prune.
    pub proactive_prune_min_result_chars: usize,
    /// Minimum reclaim batch for a proactive prune.
    pub proactive_prune_min_reclaim_tokens: usize,
    /// Clamped summary target ratio.
    pub summary_target_ratio: f64,
    /// First messages protected verbatim, left untouched by [`Self::apply_config`].
    pub protect_first_n: usize,
    /// Resolved model context window, if known.
    pub resolved_context_length: Option<usize>,
    /// Configured context window override, left untouched by [`Self::apply_config`].
    pub config_context_length: Option<usize>,
    /// Auxiliary summariser window installed by a feasibility probe.
    pub aux_context_ceiling: Option<usize>,
    /// Output reservation in tokens.
    pub max_tokens: Option<usize>,
    /// Whether a failed summary aborts instead of falling back.
    pub abort_on_summary_failure: bool,
    /// Summary model override.
    pub summary_model: String,
    /// Completed compression count, left untouched by [`Self::apply_config`].
    pub compression_count: usize,
    /// Last displayed prompt token count; `-1` marks awaiting real usage.
    pub last_prompt_tokens: i64,
    /// Last real provider prompt token count.
    pub last_real_prompt_tokens: usize,
    /// Rough token count from the last compaction.
    pub last_compression_rough_tokens: usize,
    /// Cached trigger threshold for the resolved window.
    pub threshold_tokens_cache: Option<usize>,
    /// Cached tail budget for the resolved window.
    pub tail_token_budget_cache: Option<usize>,
    /// Cached summary token target for the resolved window.
    pub max_summary_tokens_cache: Option<usize>,
}

impl fmt::Debug for EngineSizingState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EngineSizingState")
            .field("model", &self.model)
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("api_mode", &self.api_mode)
            .field("tail_mode", &self.tail_mode)
            .field("model_thresholds", &self.model_thresholds)
            .field("config_threshold_percent", &self.config_threshold_percent)
            .field("base_threshold_percent", &self.base_threshold_percent)
            .field(
                "configured_threshold_percent",
                &self.configured_threshold_percent,
            )
            .field("threshold_percent", &self.threshold_percent)
            .field("threshold_tokens_cap", &self.threshold_tokens_cap)
            .field("protect_last_n", &self.protect_last_n)
            .field("min_tail_user_messages", &self.min_tail_user_messages)
            .field("proactive_prune_tokens", &self.proactive_prune_tokens)
            .field(
                "proactive_prune_min_result_chars",
                &self.proactive_prune_min_result_chars,
            )
            .field(
                "proactive_prune_min_reclaim_tokens",
                &self.proactive_prune_min_reclaim_tokens,
            )
            .field("summary_target_ratio", &self.summary_target_ratio)
            .field("protect_first_n", &self.protect_first_n)
            .field("resolved_context_length", &self.resolved_context_length)
            .field("config_context_length", &self.config_context_length)
            .field("aux_context_ceiling", &self.aux_context_ceiling)
            .field("max_tokens", &self.max_tokens)
            .field("abort_on_summary_failure", &self.abort_on_summary_failure)
            .field("summary_model", &self.summary_model)
            .field("compression_count", &self.compression_count)
            .field("last_prompt_tokens", &self.last_prompt_tokens)
            .field("last_real_prompt_tokens", &self.last_real_prompt_tokens)
            .field(
                "last_compression_rough_tokens",
                &self.last_compression_rough_tokens,
            )
            .field("threshold_tokens_cache", &self.threshold_tokens_cache)
            .field("tail_token_budget_cache", &self.tail_token_budget_cache)
            .field("max_summary_tokens_cache", &self.max_summary_tokens_cache)
            .finish()
    }
}

impl Default for EngineSizingState {
    fn default() -> Self {
        Self {
            model: String::new(),
            provider: String::new(),
            base_url: String::new(),
            api_key: None,
            api_mode: String::new(),
            tail_mode: CompactionTailMode::Lean,
            model_thresholds: BTreeMap::new(),
            config_threshold_percent: DEFAULT_THRESHOLD_PERCENT,
            base_threshold_percent: DEFAULT_THRESHOLD_PERCENT,
            configured_threshold_percent: DEFAULT_THRESHOLD_PERCENT,
            threshold_percent: DEFAULT_THRESHOLD_PERCENT,
            threshold_tokens_cap: None,
            protect_last_n: 20,
            min_tail_user_messages: 1,
            proactive_prune_tokens: 0,
            proactive_prune_min_result_chars: 8_000,
            proactive_prune_min_reclaim_tokens: 4_096,
            summary_target_ratio: 0.20,
            protect_first_n: 0,
            resolved_context_length: None,
            config_context_length: None,
            aux_context_ceiling: None,
            max_tokens: None,
            abort_on_summary_failure: false,
            summary_model: String::new(),
            compression_count: 0,
            last_prompt_tokens: 0,
            last_real_prompt_tokens: 0,
            last_compression_rough_tokens: 0,
            threshold_tokens_cache: None,
            tail_token_budget_cache: None,
            max_summary_tokens_cache: None,
        }
    }
}

impl EngineSizingState {
    /// Construct a fresh state for `model` and `provider` using default config knobs.
    #[must_use]
    pub fn new(model: impl Into<String>, provider: impl Into<String>) -> Self {
        let mut state = Self {
            model: model.into(),
            provider: provider.into(),
            ..Self::default()
        };
        state.apply_config(&EngineSizingConfig::default());
        state
    }

    /// Construct a fresh state with `config` applied through the constructor normalization.
    #[must_use]
    pub fn with_config(
        model: impl Into<String>,
        provider: impl Into<String>,
        config: &EngineSizingConfig,
    ) -> Self {
        let mut state = Self {
            model: model.into(),
            provider: provider.into(),
            ..Self::default()
        };
        state.apply_config(config);
        state
    }

    /// Install the config-derived knobs with the constructor's normalization.
    ///
    /// Route identity, resolved window, configuration window, session counters and the
    /// protected head count are left alone. The cached trigger and tail budget are dropped
    /// so the next read re-derives them.
    pub fn apply_config(&mut self, config: &EngineSizingConfig) {
        apply_engine_sizing_config(self, config);
    }

    /// Resolve or replace the model context window and re-apply the small-window floor.
    ///
    /// Re-assigning the same window is a no-op and preserves runtime corrections to cached
    /// budgets, matching the engine's context-length setter.
    pub fn set_resolved_context_length(&mut self, context_length: usize) {
        if self.resolved_context_length == Some(context_length) {
            return;
        }
        self.resolved_context_length = Some(context_length);
        self.threshold_percent =
            effective_threshold_percent(context_length, self.base_threshold_percent);
        self.threshold_tokens_cache = None;
        self.tail_token_budget_cache = None;
        self.max_summary_tokens_cache = None;
    }

    /// Effective threshold cap clamped to the context window, or `None` without a cap.
    #[must_use]
    pub fn effective_threshold_cap(&self, context_length: usize) -> Option<usize> {
        self.threshold_tokens_cap
            .filter(|cap| *cap > 0)
            .map(|cap| cap.min(context_length))
    }

    /// Effective input budget: the window minus output reservation when that leaves room.
    #[must_use]
    pub fn effective_input_window(context_length: usize, max_tokens: Option<usize>) -> usize {
        let reserved = max_tokens.map_or(0, |tokens| tokens.min(context_length));
        let effective = context_length.saturating_sub(reserved);
        if effective > 0 {
            effective
        } else {
            context_length
        }
    }

    /// Derive the trigger for `model`, `context_length` and `provider` without mutating state.
    #[must_use]
    pub fn preview_threshold_tokens(
        &self,
        model: &str,
        context_length: usize,
        provider: &str,
    ) -> usize {
        let base = resolve_model_threshold(
            model,
            &self.model_thresholds,
            self.config_threshold_percent,
            provider,
        );
        let effective = effective_threshold_percent(context_length, base);
        let input_window = Self::effective_input_window(context_length, self.max_tokens);
        let mut threshold = compute_threshold(input_window, effective);
        if let Some(cap) = self.effective_threshold_cap(context_length) {
            threshold = threshold.min(cap);
        }
        threshold
    }

    /// Cached trigger threshold for the resolved window, deriving it on first read.
    pub fn threshold_tokens(&mut self) -> Option<usize> {
        if let Some(cached) = self.threshold_tokens_cache {
            return Some(cached);
        }
        let context_length = self.resolved_context_length?;
        let input_window = Self::effective_input_window(context_length, self.max_tokens);
        let mut threshold = compute_threshold(input_window, self.threshold_percent);
        if let Some(cap) = self.effective_threshold_cap(context_length) {
            threshold = threshold.min(cap);
        }
        if let Some(ceiling) = self.aux_context_ceiling
            && ceiling > 0
            && ceiling < threshold
        {
            threshold = ceiling;
        }
        self.threshold_tokens_cache = Some(threshold);
        Some(threshold)
    }

    /// Cached tail budget for the resolved window, deriving it on first read.
    pub fn tail_token_budget(&mut self) -> Option<usize> {
        if let Some(cached) = self.tail_token_budget_cache {
            return Some(cached);
        }
        let context_length = self.resolved_context_length?;
        let threshold = self.threshold_tokens()?;
        let mut budget = match self.tail_mode {
            CompactionTailMode::Lean => compute_tail_budget(context_length, threshold),
            CompactionTailMode::Legacy => scaled_fraction(threshold, self.summary_target_ratio),
        };
        if context_length > 0 {
            let cap = scaled_fraction(context_length, TAIL_MAX_CONTEXT_FRACTION);
            budget = budget.min(cap);
        }
        let budget = budget.max(1);
        self.tail_token_budget_cache = Some(budget);
        Some(budget)
    }

    /// Cached summary token target for the resolved window, deriving it on first read.
    pub fn max_summary_tokens(&mut self) -> Option<usize> {
        if let Some(cached) = self.max_summary_tokens_cache {
            return Some(cached);
        }
        let context_length = self.resolved_context_length?;
        let target = context_length.saturating_mul(5) / 100;
        let target = target.min(SUMMARY_TOKENS_CEILING);
        self.max_summary_tokens_cache = Some(target);
        Some(target)
    }

    /// Display-only seed of `last_prompt_tokens` from the zero state.
    pub fn maybe_seed_preflight_display_tokens(&mut self, preflight_tokens: usize) {
        if self.last_prompt_tokens == 0 && preflight_tokens > 0 {
            self.last_prompt_tokens = i64::try_from(preflight_tokens).unwrap_or(i64::MAX);
        }
    }

    /// Capture the display token count before a speculative preflight seed.
    #[must_use]
    pub const fn snapshot_preflight_display_tokens(&self) -> i64 {
        self.last_prompt_tokens
    }

    /// Whether the proactive prune trigger is configured on and reached.
    #[must_use]
    pub fn would_proactively_prune(&self, current_tokens: Option<usize>) -> bool {
        if self.proactive_prune_tokens <= 0 {
            return false;
        }
        let trigger = saturating_usize_from_i64(self.proactive_prune_tokens);
        match current_tokens {
            Some(tokens) => tokens >= trigger,
            None => true,
        }
    }
}

/// Resolve a per-model threshold: longest matching key wins, provider-scoped ties win.
///
/// Unscoped keys match by substring in `model`; keys with a `:` split into
/// `scope:substring` and match only when the trimmed lowercase scope equals the
/// trimmed lowercase provider and the substring appears in `model`.
#[must_use]
pub fn resolve_model_threshold(
    model: &str,
    model_thresholds: &BTreeMap<String, f64>,
    default: f64,
    provider: &str,
) -> f64 {
    let default = sanitize_threshold_percent(default);
    if model_thresholds.is_empty() || model.is_empty() {
        return default;
    }
    let normalized_provider = provider.trim().to_lowercase();
    let mut best: Option<((usize, u8), &String)> = None;
    for key in model_thresholds.keys() {
        let Some(rank) = model_threshold_key_rank(key, model, &normalized_provider) else {
            continue;
        };
        let replace = match best {
            None => true,
            Some((best_rank, best_key)) => {
                rank > best_rank || (rank == best_rank && key > best_key)
            }
        };
        if replace {
            best = Some((rank, key));
        }
    }
    match best {
        Some((_, key)) => match model_thresholds.get(key) {
            Some(value) => sanitize_threshold_percent(*value),
            None => default,
        },
        None => default,
    }
}

fn model_threshold_key_rank(
    key: &str,
    model: &str,
    normalized_provider: &str,
) -> Option<(usize, u8)> {
    match key.split_once(':') {
        None => model.contains(key).then_some((key.len(), 0)),
        Some((scope, substring)) => (scope.trim().to_lowercase() == normalized_provider
            && model.contains(substring))
        .then_some((substring.len(), 1)),
    }
}

/// Raise-only small-context floor: windows under 512K trigger at least at 75%.
#[must_use]
pub fn effective_threshold_percent(context_length: usize, threshold_percent: f64) -> f64 {
    let threshold_percent = sanitize_threshold_percent(threshold_percent);
    if context_length != 0 && context_length < SMALL_WINDOW {
        threshold_percent.max(SMALL_WINDOW_RATIO)
    } else {
        threshold_percent
    }
}

fn sanitize_threshold_percent(value: f64) -> f64 {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        value
    } else {
        DEFAULT_THRESHOLD_PERCENT
    }
}

fn coerce_threshold_tokens_cap(raw: Option<i64>) -> Option<usize> {
    match raw {
        Some(value) if value > 0 => Some(saturating_usize_from_i64(value)),
        _ => None,
    }
}

fn saturating_usize_from_i64(value: i64) -> usize {
    if value <= 0 {
        return 0;
    }
    usize::try_from(value).unwrap_or(usize::MAX)
}

fn clamp_summary_target_ratio(value: f64) -> f64 {
    if value.is_nan() {
        0.10
    } else {
        value.clamp(0.10, 0.80)
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn scaled_fraction(tokens: usize, fraction: f64) -> usize {
    let scaled = (tokens as f64) * fraction;
    if scaled <= 0.0 || !scaled.is_finite() {
        0
    } else {
        scaled as usize
    }
}

/// Legacy session-store capability: read the raw compression failure cooldown row.
pub trait CooldownRowReader {
    /// Read the stored cooldown row for `session_id`, when present.
    fn get_compression_failure_cooldown_row(&self, session_id: &str) -> Option<Value>;
}

/// Legacy session-store capability: restore a previously captured cooldown row.
pub trait CooldownRowRestorer {
    /// Restore `snapshot` for `session_id`.
    fn restore_compression_failure_cooldown_row(&mut self, session_id: &str, snapshot: &Value);
}

/// Legacy session-store capability: record a compression failure cooldown.
pub trait CooldownRecorder {
    /// Persist `cooldown_until` and the last error text for `session_id`.
    fn record_compression_failure_cooldown(
        &mut self,
        session_id: &str,
        cooldown_until: f64,
        error: Option<&str>,
    );
}

/// Legacy session-store capability: clear a compression failure cooldown.
pub trait CooldownClearer {
    /// Clear the stored cooldown for `session_id`.
    fn clear_compression_failure_cooldown(&mut self, session_id: &str);
}

/// Legacy session-store capability: read a session row.
pub trait SessionRowReader {
    /// Read the session row for `session_id`.
    fn get_session(&self, session_id: &str) -> Option<Value>;
}

/// Legacy session-store capability: reopen an orphaned compression session.
pub trait OrphanReopener {
    /// Reopen an orphaned compression session for `session_id`, returning whether it changed.
    fn reopen_orphaned_compression_session(&mut self, session_id: &str) -> bool;
}

/// Legacy session-store capability: read the compression tip identifier.
pub trait CompressionTipReader {
    /// Read the compression tip for `session_id`.
    fn get_compression_tip(&self, session_id: &str) -> Option<String>;
}

/// Legacy session-store capability: load the conversation rows.
pub trait ConversationLoader {
    /// Load the messages of `session_id` as conversation rows.
    fn get_messages_as_conversation(&self, session_id: &str) -> Vec<Value>;
}

/// Legacy session-store capability: read the current compression lock holder.
pub trait LockHolderReader {
    /// Read the lock holder for `session_id`.
    fn get_compression_lock_holder(&self, session_id: &str) -> Option<String>;
}

/// Legacy session-store capability: read one message role.
pub trait MessageRoleReader {
    /// Read the role of `message_id` in `session_id`.
    fn get_message_role(&self, session_id: &str, message_id: i64) -> Option<String>;
}

/// Legacy session-store capability: read rewritten held row identifiers.
pub trait RewrittenRowReader {
    /// Return the rewritten held row identifiers for `messages`.
    fn rewritten_held_row_ids(&self, session_id: &str, messages: &[Value]) -> Value;
}

/// Legacy session-store capability: read the active compression failure cooldown.
pub trait CooldownReader {
    /// Read the active cooldown view for `session_id`.
    fn get_compression_failure_cooldown(&self, session_id: &str) -> Option<Value>;
}

/// Legacy session-store capability: read one session model-config value.
pub trait ModelConfigReader {
    /// Read `key` from the session model config, falling back to `default`.
    fn get_session_model_config_value(&self, session_id: &str, key: &str, default: Value) -> Value;
}

/// Legacy session-store capability: patch session model config.
pub trait ModelConfigPatcher {
    /// Apply `patch` to the session model config for `session_id`.
    fn patch_session_model_config(&mut self, session_id: &str, patch: &Value);
}

/// Legacy session-store capability: rewrite pruned rows.
pub trait PrunedRowRewriter {
    /// Rewrite pruned rows in `session_id` and return the updated result.
    fn rewrite_pruned_rows(&mut self, session_id: &str, changes: &Value, kwargs: &Value) -> Value;
}

/// Legacy session-store capability: archive and compact a session.
pub trait ArchiveCompactor {
    /// Archive and compact `compacted_messages` for `session_id`.
    fn archive_and_compact(
        &mut self,
        session_id: &str,
        compacted_messages: &[Value],
        kwargs: &Value,
    ) -> Value;
}

/// Legacy session-store capability: read the active message watermark.
pub trait MessageWatermarkReader {
    /// Read the active message watermark for `session_id`.
    fn get_active_message_watermark(&self, session_id: &str) -> i64;
}

/// Every session-store call compaction makes when no writer interface is bound.
///
/// The composite role is a union of single-capability traits, blanket-implemented for any
/// host that provides all of them.
pub trait CompactionStoreHost:
    CooldownRowReader
    + CooldownRowRestorer
    + CooldownRecorder
    + CooldownClearer
    + SessionRowReader
    + OrphanReopener
    + CompressionTipReader
    + ConversationLoader
    + LockHolderReader
    + MessageRoleReader
    + RewrittenRowReader
    + CooldownReader
    + ModelConfigReader
    + ModelConfigPatcher
    + PrunedRowRewriter
    + ArchiveCompactor
    + MessageWatermarkReader
{
}

impl<T: ?Sized> CompactionStoreHost for T where
    T: CooldownRowReader
        + CooldownRowRestorer
        + CooldownRecorder
        + CooldownClearer
        + SessionRowReader
        + OrphanReopener
        + CompressionTipReader
        + ConversationLoader
        + LockHolderReader
        + MessageRoleReader
        + RewrittenRowReader
        + CooldownReader
        + ModelConfigReader
        + ModelConfigPatcher
        + PrunedRowRewriter
        + ArchiveCompactor
        + MessageWatermarkReader
{
}

/// Display capability: stamp activity progress.
pub trait ActivitySink {
    /// Record an activity description with optional metadata.
    fn touch_activity(&mut self, desc: &str, kwargs: &Value);
}

/// Display capability: emit a warning line.
pub trait WarningSink {
    /// Emit a warning `message`.
    fn emit_warning(&mut self, message: &str);
}

/// Display capability: emit a status line.
pub trait StatusSink {
    /// Emit a status `message`.
    fn emit_status(&mut self, message: &str);
}

/// Callbacks and overflow-warning hooks compaction notices go through.
pub trait NoticeSink {
    /// Status callback slot.
    fn status_callback(&self) -> &Value;
    /// Event callback slot.
    fn event_callback(&self) -> &Value;
    /// Warn about uncompressed context overflow.
    fn warn_uncompressed_context_overflow(&mut self, args: &Value) -> Value;
    /// Clear the uncompressed context overflow warning.
    fn clear_context_overflow_warn(&mut self) -> Value;
}

/// Whether turn-start preflight should clear the uncompressed-overflow dedup.
///
/// A cheap raw-character gate handles string content alone. Any non-empty non-string content,
/// including a multimodal list, defeats that count, so the gate forces the route-aware estimator
/// before it can decide the session is back under the window.
pub fn should_rearm_uncompressed_overflow_warn<F>(
    messages: &[Value],
    context_length: usize,
    estimate_request_tokens: F,
) -> bool
where
    F: FnOnce() -> usize,
{
    if context_length == 0 {
        return false;
    }
    let mut raw_chars = 0_usize;
    for message in messages {
        let Some(object) = message.as_object() else {
            continue;
        };
        match object.get("content") {
            Some(Value::String(text)) => {
                raw_chars = raw_chars.saturating_add(text.chars().count());
            }
            Some(Value::Array(parts)) if parts.is_empty() => {}
            Some(Value::Object(map)) if map.is_empty() => {}
            Some(Value::Null) | None => {}
            Some(_) => {
                raw_chars = context_length.saturating_add(1);
                break;
            }
        }
    }
    if raw_chars <= context_length {
        return true;
    }
    estimate_request_tokens() <= context_length
}

/// Activity stamps, warnings, status lines and notices compaction emits through the agent.
pub trait DisplayHost: ActivitySink + WarningSink + StatusSink + NoticeSink {}

impl<T: ?Sized> DisplayHost for T where T: ActivitySink + WarningSink + StatusSink + NoticeSink {}

/// Agent capability: session identity and bound session store.
pub trait SessionBound {
    /// Current session identifier.
    fn session_id(&self) -> &str;
    /// Bound session store slot.
    fn session_db(&self) -> &Value;
}

/// Live main route: where a compaction request goes and what it may send.
pub trait RouteBound {
    /// Wire API mode.
    fn api_mode(&self) -> &str;
    /// Route base URL.
    fn base_url(&self) -> &str;
    /// Route credential slot.
    fn api_key(&self) -> &Value;
    /// Route client slot.
    fn client(&self) -> &Value;
    /// Route tools slot.
    fn tools(&self) -> &Value;
    /// Output reservation, when set.
    fn max_tokens(&self) -> Option<usize>;
    /// Runtime capabilities slot.
    fn runtime_capabilities(&self) -> &Value;
    /// Custom provider overrides slot.
    fn custom_providers(&self) -> &Value;
}

/// The route and budget a turn's preflight sizes compaction against.
pub trait PreflightHost: SessionBound + RouteBound {
    /// Main model identifier.
    fn model(&self) -> &str;
    /// Main provider identifier.
    fn provider(&self) -> &str;
    /// Platform label, when known.
    fn platform(&self) -> Option<&str>;
    /// Context compressor slot.
    fn context_compressor(&self) -> &Value;
}

/// Memory, cached prompt and gateway identity compaction reads off the agent.
pub trait SessionContextHost {
    /// Memory manager slot.
    fn memory_manager(&self) -> &Value;
    /// Memory store slot.
    fn memory_store(&self) -> &Value;
    /// Context-engine session database slot.
    fn context_engine_session_db(&self) -> &Value;
    /// Gateway session key, when bound.
    fn gateway_session_key(&self) -> Option<&str>;
    /// Session messages slot.
    fn session_messages(&self) -> &Value;
    /// Cached system prompt, when present.
    fn cached_system_prompt(&self) -> Option<&str>;
    /// Persisted user-message index, when set.
    fn persist_user_message_idx(&self) -> Option<usize>;
    /// Whether the seeded system prompt is retained.
    fn retain_seeded_system_prompt(&self) -> bool;
}

/// Summary-failure cooldowns, timeout strikes and structural no-op backoff of an engine.
pub trait CooldownEngine {
    /// Consecutive timeout failures.
    fn consecutive_timeout_failures(&self) -> u64;
    /// Consecutive fallback compression streak.
    fn fallback_compression_streak(&self) -> u64;
    /// Read the live compression-failure cooldown for the bound session.
    fn get_active_compression_failure_cooldown(&self, refresh: bool) -> Option<Value>;
    /// Record a summary-failure cooldown without shortening a longer live deadline.
    fn record_compression_failure_cooldown(&mut self, cooldown_seconds: f64, error: Option<&str>);
    /// Clear the compression-failure cooldown and timeout strikes.
    fn clear_compression_failure_cooldown(&mut self);
    /// Lift the structural no-op backoff if the transcript has grown.
    fn lift_structural_backoff_if_grown(&mut self, n_messages: usize);
    /// Record one timeout or stall failure.
    fn record_timeout_failure(&mut self, error: &str, failure_kind: &str);
    /// Record a structural no-op backoff verdict.
    fn record_structural_no_op(&mut self, reason: &str, n_messages: usize);
    /// Whether automatic compression is currently blocked.
    fn automatic_compression_blocked(&self, ignore_cooldown: bool) -> bool;
    /// Block reason label, when automatic compression is blocked.
    fn compression_block_reason(&self, ignore_cooldown: bool) -> Option<String>;
}

/// An engine that can plan a compaction window ahead of the turn that needs it.
pub trait PreparedEngine {
    /// Pending prepared-compaction slot.
    fn prepared_compaction(&self) -> &Value;
    /// Refill-watch slot.
    fn refill_watch(&self) -> &Value;
    /// Plan the compaction window over `messages`.
    fn plan_compaction_window(&mut self, messages: &[Value]) -> (Vec<Value>, usize, usize, usize);
    /// Adjust a trailing user-leading cut boundary.
    fn user_leading_tail_cut(
        &self,
        messages: &[Value],
        compress_start: usize,
        compress_end: usize,
    ) -> usize;
    /// Adopt the main agent credential on the prepared pass.
    fn adopt_main_credential(&mut self, agent: &Value);
}

/// The attempt generation, serial lock and cancel hook one attempt owns on its engine.
pub trait AttemptOwner {
    /// Attempt generation counter.
    fn compression_attempt_generation(&self) -> u64;
    /// Attempt serial lock slot.
    fn compression_attempt_serial_lock(&self) -> &Value;
    /// Working attempt generation, when set.
    fn compression_working_attempt_generation(&self) -> Option<u64>;
    /// Cooperative cancellation hook slot.
    fn compression_cancelled_check(&self) -> &Value;
    /// Owner generation of the cancellation hook, when set.
    fn compression_cancelled_check_owner(&self) -> Option<u64>;
    /// Persistence slot.
    fn persistence(&self) -> &Value;
    /// Session database slot.
    fn session_db(&self) -> &Value;
    /// Bound session identifier.
    fn session_id(&self) -> &str;
    /// Bind session state for the next attempt.
    fn bind_session_state(
        &mut self,
        session_db: Option<&Value>,
        session_id: &str,
        persistence: Option<&Value>,
    );
}

/// The knobs that size an engine's trigger, tail and summary, and the one call that reapplies them.
pub trait EngineSizing {
    /// Resolved model context window.
    fn resolved_context_length(&self) -> Option<usize>;
    /// Cached trigger threshold.
    fn threshold_tokens_cache(&self) -> Option<usize>;
    /// Configured context window override.
    fn config_context_length(&self) -> Option<usize>;
    /// Auxiliary summariser window ceiling.
    fn aux_context_ceiling(&self) -> Option<usize>;
    /// Normalized positive threshold-token cap.
    fn threshold_tokens_cap(&self) -> Option<usize>;
    /// Summary model override.
    fn summary_model(&self) -> &str;
    /// Clamped summary target ratio.
    fn summary_target_ratio(&self) -> f64;
    /// Normalized tail mode.
    fn tail_mode(&self) -> CompactionTailMode;
    /// Output reservation in tokens.
    fn max_tokens(&self) -> Option<usize>;
    /// Whether a failed summary aborts.
    fn abort_on_summary_failure(&self) -> bool;
    /// Minimum result characters retained by a proactive prune.
    fn proactive_prune_min_result_chars(&self) -> usize;
    /// Last real provider prompt token count.
    fn last_real_prompt_tokens(&self) -> usize;
    /// Rough token count from the last compaction.
    fn last_compression_rough_tokens(&self) -> usize;
    /// Effective threshold cap clamped to `context_length`.
    fn effective_threshold_cap(&self, context_length: usize) -> Option<usize>;
    /// Display-only seed of `last_prompt_tokens` from the zero state.
    fn maybe_seed_preflight_display_tokens(&mut self, preflight_tokens: usize);
    /// Capture the display token count before a speculative preflight seed.
    fn snapshot_preflight_display_tokens(&self) -> i64;
    /// Whether the proactive prune trigger is configured on and reached.
    fn would_proactively_prune(&self, current_tokens: Option<usize>) -> bool;
    /// Reapply the config-derived knobs through the constructor normalization.
    fn apply_config(&mut self, config: &EngineSizingConfig);
}

impl EngineSizing for EngineSizingState {
    fn resolved_context_length(&self) -> Option<usize> {
        self.resolved_context_length
    }

    fn threshold_tokens_cache(&self) -> Option<usize> {
        self.threshold_tokens_cache
    }

    fn config_context_length(&self) -> Option<usize> {
        self.config_context_length
    }

    fn aux_context_ceiling(&self) -> Option<usize> {
        self.aux_context_ceiling
    }

    fn threshold_tokens_cap(&self) -> Option<usize> {
        self.threshold_tokens_cap
    }

    fn summary_model(&self) -> &str {
        &self.summary_model
    }

    fn summary_target_ratio(&self) -> f64 {
        self.summary_target_ratio
    }

    fn tail_mode(&self) -> CompactionTailMode {
        self.tail_mode
    }

    fn max_tokens(&self) -> Option<usize> {
        self.max_tokens
    }

    fn abort_on_summary_failure(&self) -> bool {
        self.abort_on_summary_failure
    }

    fn proactive_prune_min_result_chars(&self) -> usize {
        self.proactive_prune_min_result_chars
    }

    fn last_real_prompt_tokens(&self) -> usize {
        self.last_real_prompt_tokens
    }

    fn last_compression_rough_tokens(&self) -> usize {
        self.last_compression_rough_tokens
    }

    fn effective_threshold_cap(&self, context_length: usize) -> Option<usize> {
        self.threshold_tokens_cap
            .filter(|cap| *cap > 0)
            .map(|cap| cap.min(context_length))
    }

    fn maybe_seed_preflight_display_tokens(&mut self, preflight_tokens: usize) {
        if self.last_prompt_tokens == 0 && preflight_tokens > 0 {
            self.last_prompt_tokens = i64::try_from(preflight_tokens).unwrap_or(i64::MAX);
        }
    }

    fn snapshot_preflight_display_tokens(&self) -> i64 {
        self.last_prompt_tokens
    }

    fn would_proactively_prune(&self, current_tokens: Option<usize>) -> bool {
        if self.proactive_prune_tokens <= 0 {
            return false;
        }
        let trigger = saturating_usize_from_i64(self.proactive_prune_tokens);
        match current_tokens {
            Some(tokens) => tokens >= trigger,
            None => true,
        }
    }

    fn apply_config(&mut self, config: &EngineSizingConfig) {
        apply_engine_sizing_config(self, config);
    }
}

fn apply_engine_sizing_config(state: &mut EngineSizingState, config: &EngineSizingConfig) {
    state.tail_mode = CompactionTailMode::from_raw(&config.tail_mode);
    state.model_thresholds = match &config.model_thresholds {
        Some(map) => map
            .iter()
            .map(|(key, value)| (key.clone(), sanitize_threshold_percent(*value)))
            .collect(),
        None => BTreeMap::new(),
    };
    let threshold_percent = sanitize_threshold_percent(config.threshold_percent);
    state.config_threshold_percent = threshold_percent;
    state.base_threshold_percent = resolve_model_threshold(
        &state.model,
        &state.model_thresholds,
        threshold_percent,
        &state.provider,
    );
    state.configured_threshold_percent = state.base_threshold_percent;
    state.threshold_percent = match state.resolved_context_length {
        Some(resolved) => effective_threshold_percent(resolved, state.base_threshold_percent),
        None => state.base_threshold_percent,
    };
    state.threshold_tokens_cap = coerce_threshold_tokens_cap(config.threshold_tokens_cap);
    state.protect_last_n = config.protect_last_n;
    state.proactive_prune_tokens = config.proactive_prune_tokens;
    let min_chars = if config.proactive_prune_min_result_chars == 0 {
        DEFAULT_PRUNE_MIN_RESULT_CHARS
    } else {
        config.proactive_prune_min_result_chars
    };
    let prune_floor = i64::try_from(PRUNE_MIN_CHARS).unwrap_or(i64::MAX);
    state.proactive_prune_min_result_chars = saturating_usize_from_i64(min_chars.max(prune_floor));
    state.proactive_prune_min_reclaim_tokens =
        saturating_usize_from_i64(config.proactive_prune_min_reclaim_tokens.max(0));
    state.min_tail_user_messages = config.min_tail_user_messages;
    state.summary_target_ratio = clamp_summary_target_ratio(config.summary_target_ratio);
    state.threshold_tokens_cache = None;
    state.tail_token_budget_cache = None;
}

/// Stable release-channel contract spelling.
pub const STABLE_CHANNEL: &str = "stable";
/// Canary release-channel contract spelling.
pub const CANARY_CHANNEL: &str = "canary";
/// Main-branch release-channel contract spelling.
pub const MAIN_CHANNEL: &str = "main";
/// Development-branch release-channel contract spelling.
pub const DEV_CHANNEL: &str = "dev";
/// Fallback release-channel contract spelling.
pub const UNKNOWN_CHANNEL: &str = "unknown";

/// Release channels in the v4 shared-metrics contract and JSON schema.
pub const RELEASE_CHANNELS: [&str; 5] = [
    CANARY_CHANNEL,
    DEV_CHANNEL,
    MAIN_CHANNEL,
    STABLE_CHANNEL,
    UNKNOWN_CHANNEL,
];

/// Release channel an install reports in the daily v4 snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ReleaseChannel {
    /// A packaged or opt-in canary install.
    Canary,
    /// A source checkout on a non-main branch.
    Dev,
    /// A packaged main build or a source checkout on main/master.
    Main,
    /// A stable install.
    Stable,
    /// Unknown or older-client vocabulary.
    #[default]
    Unknown,
}

impl ReleaseChannel {
    /// Every channel in the v4 schema enum order.
    pub const ALL: [Self; 5] = [
        Self::Canary,
        Self::Dev,
        Self::Main,
        Self::Stable,
        Self::Unknown,
    ];

    /// Stable contract spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Canary => CANARY_CHANNEL,
            Self::Dev => DEV_CHANNEL,
            Self::Main => MAIN_CHANNEL,
            Self::Stable => STABLE_CHANNEL,
            Self::Unknown => UNKNOWN_CHANNEL,
        }
    }

    /// Parse one contract spelling exactly, without case folding.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|channel| channel.as_str() == name)
    }

    /// Whether `name` is a v4 contract release channel.
    #[must_use]
    pub fn is_contract_value(name: &str) -> bool {
        Self::from_name(name).is_some()
    }
}

impl fmt::Display for ReleaseChannel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The v4 schema's `release_channel` enum, in sorted order.
#[must_use]
pub const fn v4_release_channel_enum() -> [&'static str; 5] {
    RELEASE_CHANNELS
}

/// Inputs to the shared-metrics install release-channel classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReleaseChannelFacts<'a> {
    /// Channel resolved from the package stamp or install channel record.
    pub resolved_update_channel: &'a str,
    /// Whether this install is a packaged build with a baked channel.
    pub packaged_build: bool,
    /// Checkout branch, read only for unswitched source installs.
    pub checkout_branch: Option<&'a str>,
}

impl ReleaseChannelFacts<'_> {
    /// Classify the install's v4 release channel.
    #[must_use]
    pub fn classify(&self) -> ReleaseChannel {
        classify_release_channel(
            self.resolved_update_channel,
            self.packaged_build,
            self.checkout_branch,
        )
    }
}

/// Map an update-channel name to its snapshot channel vocabulary.
///
/// Only `stable`, `main` and `canary` are known update channels; any other value
/// (including arbitrary channel names and `nightly`) fails closed to
/// [`ReleaseChannel::Unknown`].
#[must_use]
pub fn map_update_channel(resolved_update_channel: &str) -> ReleaseChannel {
    match resolved_update_channel {
        STABLE_CHANNEL => ReleaseChannel::Stable,
        CANARY_CHANNEL => ReleaseChannel::Canary,
        MAIN_CHANNEL => ReleaseChannel::Main,
        _ => ReleaseChannel::Unknown,
    }
}

/// Classify the snapshot release channel from the resolved update channel.
///
/// A non-`main` resolved channel or any packaged build returns its mapped update
/// channel. Otherwise this is an unswitched source install: its branch decides
/// between [`ReleaseChannel::Main`] (`main` or `master`), [`ReleaseChannel::Dev`]
/// (any other nonempty branch), and [`ReleaseChannel::Unknown`] (no branch).
#[must_use]
pub fn classify_release_channel(
    resolved_update_channel: &str,
    packaged_build: bool,
    checkout_branch: Option<&str>,
) -> ReleaseChannel {
    if resolved_update_channel != MAIN_CHANNEL || packaged_build {
        return map_update_channel(resolved_update_channel);
    }
    match checkout_branch {
        Some(branch) if !branch.is_empty() => {
            if matches!(branch, "main" | "master") {
                ReleaseChannel::Main
            } else {
                ReleaseChannel::Dev
            }
        }
        _ => ReleaseChannel::Unknown,
    }
}

/// Classify a packaged build from its baked release tag.
///
/// A canonical canary tag reports [`ReleaseChannel::Canary`]; every other
/// packaged build reports [`ReleaseChannel::Stable`], matching the bundle
/// channel default.
#[must_use]
pub fn packaged_release_channel(tag: Option<&str>) -> ReleaseChannel {
    if tag.is_some_and(is_canary_tag) {
        ReleaseChannel::Canary
    } else {
        ReleaseChannel::Stable
    }
}

/// Whether `tag` is a canonical canary tag: `canary.<UTC stamp>-v<SemVer>`.
#[must_use]
pub fn is_canary_tag(tag: &str) -> bool {
    let trimmed = tag.trim();
    let Some(rest) = trimmed.strip_prefix("canary.") else {
        return false;
    };
    let Some((stamp, version)) = rest.split_once("-v") else {
        return false;
    };
    is_canary_timestamp(stamp) && is_semver_core(version)
}

fn is_canary_timestamp(stamp: &str) -> bool {
    let bytes = stamp.as_bytes();
    if bytes.len() != 16 || !bytes.starts_with(b"20") || bytes[8] != b'T' || bytes[15] != b'Z' {
        return false;
    }
    let (Some(year), Some(month), Some(day), Some(hour), Some(minute), Some(second)) = (
        parse_decimal_digits(bytes, 0, 4),
        parse_decimal_digits(bytes, 4, 6),
        parse_decimal_digits(bytes, 6, 8),
        parse_decimal_digits(bytes, 9, 11),
        parse_decimal_digits(bytes, 11, 13),
        parse_decimal_digits(bytes, 13, 15),
    ) else {
        return false;
    };
    (1..=12).contains(&month)
        && day >= 1
        && day <= days_in_month(year, month)
        && hour <= 23
        && minute <= 59
        && second <= 59
}

fn parse_decimal_digits(bytes: &[u8], start: usize, end: usize) -> Option<u32> {
    let slice = bytes.get(start..end)?;
    let mut value = 0_u32;
    for &byte in slice {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u32::from(byte - b'0'))?;
    }
    Some(value)
}

const fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

const fn is_leap_year(year: u32) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

fn is_semver_core(version: &str) -> bool {
    let mut parts = version.split('.');
    let (Some(major), Some(minor), Some(patch), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    is_version_part(major, 3)
        && is_version_part(minor, usize::MAX)
        && is_version_part(patch, usize::MAX)
}

fn is_version_part(part: &str, max_digits: usize) -> bool {
    let bytes = part.as_bytes();
    if bytes.is_empty() || bytes.len() > max_digits || !bytes.iter().all(u8::is_ascii_digit) {
        return false;
    }
    bytes.len() == 1 || bytes[0] != b'0'
}

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json::{Value, json};

    fn assert_close(left: f64, right: f64) {
        assert!((left - right).abs() < 1e-12, "expected {right}, got {left}");
    }

    fn thresholds(entries: &[(&str, f64)]) -> BTreeMap<String, f64> {
        entries
            .iter()
            .map(|(key, value)| ((*key).to_owned(), *value))
            .collect()
    }

    #[test]
    fn compaction_config_defaults_match_the_parser() {
        let config = CompactionConfig::default();
        assert!(config.compression_enabled());
        assert!(config.compression_in_place());
        assert!(!config.compression_checkpoint_required());
        assert_eq!(config.max_compression_attempts(), 3);
        assert_eq!(config.compression_idle_compact_after_seconds(), 0);
        assert_eq!(
            config.codex_responses_native_compaction(),
            NativeCompactionMode::Auto
        );
        assert_eq!(config.codex_responses_compact_threshold(), None);
        assert_eq!(
            config.codex_app_server_auto_compaction(),
            CodexAppServerAutoCompaction::Native
        );
        assert_eq!(config.compression_lock_refresh_interval(), None);
        assert_close(config.compression_activity_heartbeat_interval(), 60.0);
        assert_eq!(config.aux_compression_context_length_config(), None);
        assert_eq!(config.config_context_length(), None);
        assert!(!config.persist_disabled());
        assert!(!config.memory_enabled());
        assert!(!config.user_profile_enabled());
        assert_eq!(config.delegate_depth(), 0);
        assert!(!config.idle_compaction_enabled());
        assert!(!config.is_delegate());
        assert!(config.validate().is_ok());
        assert!(config.admits_attempt(-5));
        assert!(config.admits_attempt(2));
        assert!(!config.admits_attempt(3));
    }

    #[test]
    fn compaction_config_valid_replace_copies_values() {
        let original = CompactionConfig::default();
        let changes = CompactionConfigChanges {
            compression_enabled: Some(false),
            compression_in_place: Some(false),
            compression_checkpoint_required: Some(true),
            max_compression_attempts: Some(10),
            compression_idle_compact_after_seconds: Some(300),
            codex_responses_native_compaction: Some(NativeCompactionMode::Boolean(true)),
            codex_responses_compact_threshold: Some(Some(12_000)),
            codex_app_server_auto_compaction: Some(CodexAppServerAutoCompaction::Hermes),
            compression_lock_refresh_interval: Some(Some(15.0)),
            compression_activity_heartbeat_interval: Some(30.0),
            aux_compression_context_length_config: Some(Some(32_000)),
            config_context_length: Some(Some(128_000)),
            persist_disabled: Some(true),
            memory_enabled: Some(true),
            user_profile_enabled: Some(true),
            delegate_depth: Some(2),
        };
        let updated = match original.replace(&changes) {
            Ok(value) => value,
            Err(error) => panic!("valid config refused: {error}"),
        };
        assert!(!updated.compression_enabled());
        assert!(!updated.compression_in_place());
        assert!(updated.compression_checkpoint_required());
        assert_eq!(
            updated.max_compression_attempts(),
            MAX_COMPRESSION_ATTEMPTS_CAP
        );
        assert_eq!(updated.compression_idle_compact_after_seconds(), 300);
        assert_eq!(
            updated.codex_responses_native_compaction(),
            NativeCompactionMode::Boolean(true)
        );
        assert_eq!(updated.codex_responses_compact_threshold(), Some(12_000));
        assert_eq!(
            updated.codex_app_server_auto_compaction(),
            CodexAppServerAutoCompaction::Hermes
        );
        match updated.compression_lock_refresh_interval() {
            Some(value) => assert_close(value, 15.0),
            None => panic!("lock refresh interval was not installed"),
        }
        assert_close(updated.compression_activity_heartbeat_interval(), 30.0);
        assert_eq!(
            updated.aux_compression_context_length_config(),
            Some(32_000)
        );
        assert_eq!(updated.config_context_length(), Some(128_000));
        assert!(updated.persist_disabled());
        assert!(updated.memory_enabled());
        assert!(updated.user_profile_enabled());
        assert_eq!(updated.delegate_depth(), 2);
        assert!(updated.idle_compaction_enabled());
        assert!(updated.is_delegate());
        assert!(!updated.admits_attempt(0));
        assert_eq!(original.max_compression_attempts(), 3);

        let restored = match updated.replace(&CompactionConfigChanges::default()) {
            Ok(value) => value,
            Err(error) => panic!("empty replacement refused: {error}"),
        };
        assert_eq!(restored, updated);
        let cleared = match updated.replace(&CompactionConfigChanges {
            codex_responses_compact_threshold: Some(None),
            compression_lock_refresh_interval: Some(None),
            aux_compression_context_length_config: Some(None),
            config_context_length: Some(None),
            ..CompactionConfigChanges::default()
        }) {
            Ok(value) => value,
            Err(error) => panic!("clearing optional fields refused: {error}"),
        };
        assert_eq!(cleared.codex_responses_compact_threshold(), None);
        assert_eq!(cleared.compression_lock_refresh_interval(), None);
        assert_eq!(cleared.aux_compression_context_length_config(), None);
        assert_eq!(cleared.config_context_length(), None);
        assert_eq!(cleared.compression_enabled(), updated.compression_enabled());
    }

    fn assert_invalid_config(changes: CompactionConfigChanges, field: &str) {
        match CompactionConfig::new(changes) {
            Ok(_) => panic!("expected {field} to be refused"),
            Err(error) => {
                assert_eq!(error.field(), field);
                assert!(error.to_string().contains(field));
                assert_ne!(error.value(), "");
                assert_ne!(error.rule(), "");
            }
        }
    }

    #[test]
    fn compaction_config_refuses_out_of_range_values() {
        for value in [-1, 0, 11] {
            assert_invalid_config(
                CompactionConfigChanges {
                    max_compression_attempts: Some(value),
                    ..CompactionConfigChanges::default()
                },
                "max_compression_attempts",
            );
        }
        assert_invalid_config(
            CompactionConfigChanges {
                compression_idle_compact_after_seconds: Some(-1),
                ..CompactionConfigChanges::default()
            },
            "compression_idle_compact_after_seconds",
        );
        for value in [0, -1] {
            assert_invalid_config(
                CompactionConfigChanges {
                    codex_responses_compact_threshold: Some(Some(value)),
                    ..CompactionConfigChanges::default()
                },
                "codex_responses_compact_threshold",
            );
            assert_invalid_config(
                CompactionConfigChanges {
                    aux_compression_context_length_config: Some(Some(value)),
                    ..CompactionConfigChanges::default()
                },
                "aux_compression_context_length_config",
            );
            assert_invalid_config(
                CompactionConfigChanges {
                    config_context_length: Some(Some(value)),
                    ..CompactionConfigChanges::default()
                },
                "config_context_length",
            );
        }
        for value in [0.0, f64::INFINITY, f64::NEG_INFINITY, -5.0, f64::NAN] {
            assert_invalid_config(
                CompactionConfigChanges {
                    compression_lock_refresh_interval: Some(Some(value)),
                    ..CompactionConfigChanges::default()
                },
                "compression_lock_refresh_interval",
            );
            assert_invalid_config(
                CompactionConfigChanges {
                    compression_activity_heartbeat_interval: Some(value),
                    ..CompactionConfigChanges::default()
                },
                "compression_activity_heartbeat_interval",
            );
        }
        assert_invalid_config(
            CompactionConfigChanges {
                delegate_depth: Some(-1),
                ..CompactionConfigChanges::default()
            },
            "delegate_depth",
        );
    }

    #[test]
    fn compaction_config_enums_round_trip_contract_names() {
        assert_eq!(CodexAppServerAutoCompaction::ALL.len(), 3);
        for mode in CodexAppServerAutoCompaction::ALL {
            assert_eq!(
                CodexAppServerAutoCompaction::from_name(mode.as_str()),
                Some(mode)
            );
            assert_eq!(mode.to_string(), mode.as_str());
        }
        assert_eq!(CodexAppServerAutoCompaction::from_name("NATIVE"), None);
        assert_eq!(
            NativeCompactionMode::from_name("auto"),
            Some(NativeCompactionMode::Auto)
        );
        assert_eq!(
            NativeCompactionMode::from_name("true"),
            Some(NativeCompactionMode::Boolean(true))
        );
        assert_eq!(
            NativeCompactionMode::from_name("false"),
            Some(NativeCompactionMode::Boolean(false))
        );
        assert_eq!(NativeCompactionMode::from_name("on"), None);
        assert_eq!(NativeCompactionMode::default(), NativeCompactionMode::Auto);
        assert_eq!(
            NativeCompactionMode::from(true),
            NativeCompactionMode::Boolean(true)
        );
    }

    #[test]
    fn turn_state_payload_fields_default_to_none_not_false() {
        let mut state = CompactionTurnState::default();
        assert_eq!(state.compression_blocked_transient, None);
        assert_eq!(state.deferred_prepared_pass, None);
        assert_eq!(state.route_offload_checked, None);
        assert!(!state.compression_skipped_due_to_lock);
        assert!(!state.request_pressure_anchored);
        assert!(!state.native_compaction_rejected);
        assert!(!state.last_compression_timed_out);
        assert_eq!(state.usage_anchor, None);

        state.set_transient_block("unread_rows");
        state.defer_prepared_pass("s1", "pending-pass");
        state.mark_route_offload_checked(
            12.5,
            (
                "openrouter".to_owned(),
                "https://example.invalid".to_owned(),
                "gpt-5.5".to_owned(),
            ),
        );
        assert_eq!(
            state.compression_blocked_transient.as_deref(),
            Some("unread_rows")
        );
        assert_eq!(
            state
                .deferred_prepared_pass
                .as_ref()
                .map(|(one, two)| (one.as_str(), two.as_str())),
            Some(("s1", "pending-pass"))
        );
        assert!(state.route_offload_checked.is_some());
        let rendered = format!("{state:?}");
        assert!(!rendered.contains("pending-pass"));
        assert!(!rendered.contains("https://example.invalid"));
        state.clear_transient_block();
        state.clear_deferred_prepared_pass();
        state.clear_route_offload_checked();
        assert_eq!(state.compression_blocked_transient, None);
        assert_eq!(state.deferred_prepared_pass, None);
        assert_eq!(state.route_offload_checked, None);
    }

    #[test]
    fn turn_state_attempt_counter_never_goes_negative() {
        let mut state = CompactionTurnState::default();
        assert_eq!(state.refund_attempt(), 0);
        assert_eq!(state.count_attempt(), 1);
        assert_eq!(state.count_attempt(), 2);
        assert_eq!(state.attempts_remaining(5), 3);
        assert_eq!(state.refund_attempt(), 1);
        assert_eq!(state.refund_attempt(), 0);
        assert_eq!(state.refund_attempt(), 0);
        assert_eq!(state.attempts_remaining(0), 0);
        assert_eq!(state.attempts_remaining(3), 3);
    }

    #[test]
    fn turn_state_deferral_streak_belongs_to_its_session_stamp() {
        let mut state = CompactionTurnState::default();
        let first = SessionStamp::new("s1", 0);
        let other_epoch = SessionStamp::new("s1", 1);
        let other_session = SessionStamp::new("s2", 0);
        assert_eq!(state.deferral_streak(&first), 0);
        assert_eq!(state.note_overflow_deferral(&first, true), 1);
        assert_eq!(state.note_overflow_deferral(&first, true), 2);
        assert_eq!(state.deferral_streak(&first), 2);
        assert_eq!(state.deferral_streak(&other_epoch), 0);
        assert_eq!(state.deferral_streak(&other_session), 0);
        assert_eq!(state.note_overflow_deferral(&first, false), 0);
        assert_eq!(state.deferral_streak(&first), 0);
        assert_eq!(state.note_overflow_deferral(&other_session, true), 1);
        assert_eq!(state.deferral_streak(&first), 0);
        assert_eq!(state.deferral_streak(&other_session), 1);
        state.record_cooldown_resend(&other_session, 10, 20.0);
        state.note_overflow_progress();
        assert_eq!(state.overflow_deferral_streak, 0);
        assert_eq!(state.overflow_cooldown_resend, None);
    }

    #[test]
    fn turn_state_cooldown_resend_is_consumed_and_validated() {
        let mut state = CompactionTurnState::default();
        let stamp = SessionStamp::new("s1", 0);
        let other = SessionStamp::new("s2", 0);
        let record = state.record_cooldown_resend(&stamp, 64_000, 100.0);
        assert_eq!(record.window, 64_000);
        assert_eq!(state.take_cooldown_resend(&other, 50.0), None);
        assert_eq!(state.overflow_cooldown_resend, None);
        let record = state.record_cooldown_resend(&stamp, -5, 100.0);
        assert_eq!(record.window, 0);
        let clamped = state.take_cooldown_resend(&stamp, 50.0);
        assert!(clamped.is_some_and(|resend| resend.window == 0));
        let record = state.record_cooldown_resend(&stamp, 9, 100.0);
        assert!(record.holds(&stamp, 99.0));
        let taken = state.take_cooldown_resend(&stamp, 99.0);
        assert!(taken.is_some());
        assert_eq!(state.take_cooldown_resend(&stamp, 99.0), None);
        let record = state.record_cooldown_resend(&stamp, 9, 100.0);
        assert_eq!(state.take_cooldown_resend(&stamp, 100.0), None);
        assert!(!record.holds(&stamp, 100.0));
        assert_eq!(state.overflow_cooldown_resend, None);
        match CooldownResend::try_new(stamp.clone(), -1, 0.0) {
            Err(TurnStateError::NegativeWindow { value: -1 }) => {}
            other_result => panic!("negative window was not refused: {other_result:?}"),
        }
        let valid = match CooldownResend::try_new(stamp.clone(), 5, 10.0) {
            Ok(value) => value,
            Err(error) => panic!("valid resend refused: {error}"),
        };
        assert_eq!(valid.window, 5);
        assert!(valid.holds(&stamp, 9.0));
    }

    #[test]
    fn turn_state_reset_returns_a_fresh_state() {
        let mut state = CompactionTurnState::default();
        let stamp = SessionStamp::new("s1", 2);
        state.count_attempt();
        state.note_overflow_deferral(&stamp, true);
        state.record_cooldown_resend(&stamp, 10, 50.0);
        state.compression_attempt_id = Some("attempt-1".to_owned());
        state.compression_skipped_due_to_lock = true;
        state.set_transient_block("unread_rows");
        state.request_pressure_anchored = true;
        state.defer_prepared_pass("s1", "pending");
        state.native_compaction_rejected = true;
        state.mark_route_offload_checked(1.0, ("p".to_owned(), "u".to_owned(), "m".to_owned()));
        state.checkpoint_gate_suppression_count = 4;
        state.last_compression_timed_out = true;
        state.usage_anchor = Some(1);
        state.turn_base_usage_anchor = Some(2);
        state.current_response_anchor = Some(3);
        assert_ne!(state, CompactionTurnState::default());
        state.reset();
        assert_eq!(state, CompactionTurnState::default());
    }

    #[test]
    fn engine_sizing_apply_config_matches_constructor_and_is_idempotent() {
        let config = EngineSizingConfig {
            threshold_percent: 0.65,
            model_thresholds: Some(thresholds(&[
                ("gpt", 0.60),
                ("gpt-5", 0.90),
                ("openrouter:claude", 0.80),
            ])),
            threshold_tokens_cap: Some(50_000),
            summary_target_ratio: 2.0,
            protect_last_n: 35,
            min_tail_user_messages: 3,
            proactive_prune_tokens: 120_000,
            proactive_prune_min_result_chars: 0,
            proactive_prune_min_reclaim_tokens: -7,
            tail_mode: "legacy".to_owned(),
        };
        let built = EngineSizingState::with_config("gpt-5.5", "openrouter", &config);
        let mut applied = EngineSizingState::new("gpt-5.5", "openrouter");
        applied.apply_config(&config);
        assert_eq!(applied, built);
        assert_eq!(applied.tail_mode, CompactionTailMode::Legacy);
        assert_close(applied.config_threshold_percent, 0.65);
        assert_close(applied.base_threshold_percent, 0.90);
        assert_close(applied.configured_threshold_percent, 0.90);
        assert_close(applied.threshold_percent, 0.90);
        assert_eq!(applied.threshold_tokens_cap, Some(50_000));
        assert_eq!(applied.protect_last_n, 35);
        assert_eq!(applied.min_tail_user_messages, 3);
        assert_eq!(applied.proactive_prune_tokens, 120_000);
        assert_eq!(applied.proactive_prune_min_result_chars, 8_000);
        assert_eq!(applied.proactive_prune_min_reclaim_tokens, 0);
        assert_close(applied.summary_target_ratio, 0.80);
        assert_eq!(applied.model_thresholds.len(), 3);

        let mut twice = applied.clone();
        twice.apply_config(&config);
        assert_eq!(twice, applied);

        let mut restored = applied.clone();
        restored.apply_config(&EngineSizingConfig::default());
        let fresh = EngineSizingState::new("gpt-5.5", "openrouter");
        assert_eq!(restored, fresh);
    }

    #[test]
    fn engine_sizing_apply_config_copies_mapping_and_bounds_knobs() {
        let mut config = EngineSizingConfig {
            tail_mode: "bogus".to_owned(),
            model_thresholds: Some(thresholds(&[("gpt", 0.70)])),
            summary_target_ratio: -1.0,
            proactive_prune_min_result_chars: -100,
            proactive_prune_min_reclaim_tokens: 0,
            threshold_tokens_cap: Some(-10),
            ..EngineSizingConfig::default()
        };
        let mut state = EngineSizingState::new("gpt-5.5", "openrouter");
        state.apply_config(&config);
        assert_eq!(state.tail_mode, CompactionTailMode::Lean);
        assert_close(state.summary_target_ratio, 0.10);
        assert_eq!(state.proactive_prune_min_result_chars, PRUNE_MIN_CHARS);
        assert_eq!(state.proactive_prune_min_reclaim_tokens, 0);
        assert_eq!(state.threshold_tokens_cap, None);
        if let Some(map) = config.model_thresholds.as_mut() {
            map.insert("gpt".to_owned(), 0.01);
        }
        match state.model_thresholds.get("gpt") {
            Some(value) => assert_close(*value, 0.70),
            None => panic!("copied threshold map lost its key"),
        }

        let nan_ratio = EngineSizingConfig {
            summary_target_ratio: f64::NAN,
            tail_mode: "LEAN".to_owned(),
            threshold_tokens_cap: Some(0),
            ..EngineSizingConfig::default()
        };
        state.apply_config(&nan_ratio);
        assert_close(state.summary_target_ratio, 0.10);
        assert_eq!(state.tail_mode, CompactionTailMode::Lean);
        assert_eq!(state.threshold_tokens_cap, None);

        for mode in ["lean", "legacy", "LEAN", "", "bogus"] {
            let mode_config = EngineSizingConfig {
                tail_mode: mode.to_owned(),
                ..EngineSizingConfig::default()
            };
            state.apply_config(&mode_config);
            let expected = if mode == "legacy" {
                CompactionTailMode::Legacy
            } else {
                CompactionTailMode::Lean
            };
            assert_eq!(state.tail_mode, expected);
        }
        for ratio in [-5.0_f64, 0.0, 0.10, 0.50, 0.80, 5.0] {
            let ratio_config = EngineSizingConfig {
                summary_target_ratio: ratio,
                ..EngineSizingConfig::default()
            };
            state.apply_config(&ratio_config);
            assert!((0.10..=0.80).contains(&state.summary_target_ratio));
        }
    }

    #[test]
    fn engine_sizing_state_debug_redacts_api_key() {
        let mut state = EngineSizingState::new("gpt-5.5", "openrouter");
        state.api_key = Some("redaction-fixture-value".to_owned());
        let rendered = format!("{state:?}");
        assert!(rendered.contains("api_key"));
        assert!(rendered.contains("<redacted>"));
        assert!(!rendered.contains("redaction-fixture-value"));
    }

    #[test]
    fn engine_sizing_sanitizes_invalid_threshold_ratios() {
        let invalid = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5, 2.0];
        for bad in invalid {
            let config = EngineSizingConfig {
                threshold_percent: bad,
                model_thresholds: Some(thresholds(&[("gpt", bad)])),
                ..EngineSizingConfig::default()
            };
            let mut state = EngineSizingState::with_config("gpt-5.5", "openrouter", &config);
            assert!(state.config_threshold_percent.is_finite());
            assert!((0.0..=1.0).contains(&state.config_threshold_percent));
            assert!(state.base_threshold_percent.is_finite());
            assert!((0.0..=1.0).contains(&state.base_threshold_percent));
            assert!(state.configured_threshold_percent.is_finite());
            assert!((0.0..=1.0).contains(&state.configured_threshold_percent));
            assert!(state.threshold_percent.is_finite());
            assert!((0.0..=1.0).contains(&state.threshold_percent));
            assert_close(state.config_threshold_percent, DEFAULT_THRESHOLD_PERCENT);
            assert_close(state.base_threshold_percent, DEFAULT_THRESHOLD_PERCENT);
            assert_close(
                state.configured_threshold_percent,
                DEFAULT_THRESHOLD_PERCENT,
            );
            assert_close(state.threshold_percent, DEFAULT_THRESHOLD_PERCENT);
            match state.model_thresholds.get("gpt") {
                Some(value) => {
                    assert!(value.is_finite());
                    assert!((0.0..=1.0).contains(value));
                    assert_close(*value, DEFAULT_THRESHOLD_PERCENT);
                }
                None => panic!("sanitized threshold map lost its key"),
            }
            state.set_resolved_context_length(600_000);
            assert!(state.threshold_percent.is_finite());
            assert!((0.0..=1.0).contains(&state.threshold_percent));
            assert_close(state.threshold_percent, DEFAULT_THRESHOLD_PERCENT);
            assert!(state.preview_threshold_tokens("gpt-5.5", 600_000, "openrouter") > 0);
        }
        for valid in [0.0, 0.25, 1.0] {
            let config = EngineSizingConfig {
                threshold_percent: valid,
                model_thresholds: Some(thresholds(&[("gpt", valid)])),
                ..EngineSizingConfig::default()
            };
            let state = EngineSizingState::with_config("gpt-5.5", "openrouter", &config);
            assert_close(state.config_threshold_percent, valid);
            assert_close(state.base_threshold_percent, valid);
            assert_close(state.threshold_percent, valid);
        }
    }

    #[test]
    fn engine_sizing_apply_config_leaves_route_window_and_session_alone() {
        let mut state = EngineSizingState::new("gpt-5.5", "openrouter");
        state.base_url = "https://example.invalid/v1".to_owned();
        state.api_key = Some("fixture-value".to_owned());
        state.api_mode = "chat_completions".to_owned();
        state.max_tokens = Some(4_096);
        state.protect_first_n = 3;
        state.config_context_length = Some(128_000);
        state.aux_context_ceiling = Some(90_000);
        state.summary_model = "summary-model".to_owned();
        state.abort_on_summary_failure = true;
        state.compression_count = 7;
        state.last_prompt_tokens = 1_234;
        state.last_real_prompt_tokens = 1_200;
        state.last_compression_rough_tokens = 900;
        state.set_resolved_context_length(200_000);
        let config = EngineSizingConfig {
            threshold_percent: 0.65,
            model_thresholds: Some(thresholds(&[("gpt", 0.70)])),
            threshold_tokens_cap: Some(80_000),
            summary_target_ratio: 0.35,
            protect_last_n: 12,
            min_tail_user_messages: 2,
            proactive_prune_tokens: 40_000,
            proactive_prune_min_result_chars: 4_000,
            proactive_prune_min_reclaim_tokens: 2_000,
            tail_mode: "legacy".to_owned(),
        };
        state.apply_config(&config);
        assert_eq!(state.model, "gpt-5.5");
        assert_eq!(state.provider, "openrouter");
        assert_eq!(state.base_url, "https://example.invalid/v1");
        assert_eq!(state.api_key.as_deref(), Some("fixture-value"));
        assert_eq!(state.api_mode, "chat_completions");
        assert_eq!(state.max_tokens, Some(4_096));
        assert_eq!(state.protect_first_n, 3);
        assert_eq!(state.config_context_length, Some(128_000));
        assert_eq!(state.aux_context_ceiling, Some(90_000));
        assert_eq!(state.summary_model, "summary-model");
        assert!(state.abort_on_summary_failure);
        assert_eq!(state.compression_count, 7);
        assert_eq!(state.last_prompt_tokens, 1_234);
        assert_eq!(state.last_real_prompt_tokens, 1_200);
        assert_eq!(state.last_compression_rough_tokens, 900);
        assert_eq!(state.resolved_context_length, Some(200_000));
        assert!(state.threshold_percent >= SMALL_WINDOW_RATIO);
        assert_close(state.base_threshold_percent, 0.70);
    }

    #[test]
    fn engine_sizing_resolves_windows_and_rederives_cached_budgets() {
        let config = EngineSizingConfig {
            threshold_percent: 0.50,
            threshold_tokens_cap: Some(50_000),
            ..EngineSizingConfig::default()
        };
        let mut state = EngineSizingState::with_config("gpt-5.5", "openrouter", &config);
        assert_eq!(state.threshold_tokens(), None);
        assert_eq!(state.tail_token_budget(), None);
        assert_eq!(state.max_summary_tokens(), None);
        state.set_resolved_context_length(200_000);
        assert!(state.threshold_percent >= SMALL_WINDOW_RATIO);
        let Some(threshold) = state.threshold_tokens() else {
            panic!("resolved window must derive a threshold");
        };
        assert!(threshold > 0);
        assert!(threshold <= 200_000);
        assert!(threshold <= 50_000);
        let Some(tail) = state.tail_token_budget() else {
            panic!("resolved window must derive a tail budget");
        };
        assert!(tail > 0);
        assert!(tail <= 200_000);
        assert_eq!(state.max_summary_tokens(), Some(10_000));
        assert_eq!(
            state.preview_threshold_tokens("gpt-5.5", 200_000, "openrouter"),
            threshold
        );

        state.apply_config(&config);
        assert_eq!(state.threshold_tokens_cache, None);
        assert_eq!(state.tail_token_budget_cache, None);
        assert_eq!(state.max_summary_tokens_cache, Some(10_000));
        let mut reference = EngineSizingState::with_config("gpt-5.5", "openrouter", &config);
        reference.set_resolved_context_length(200_000);
        assert_eq!(state.threshold_tokens(), reference.threshold_tokens());
        assert_eq!(state.tail_token_budget(), reference.tail_token_budget());

        let mut large = EngineSizingState::with_config("gpt-5.5", "openrouter", &config);
        large.set_resolved_context_length(600_000);
        assert_close(large.threshold_percent, 0.50);
        large.threshold_tokens_cache = Some(123);
        large.set_resolved_context_length(600_000);
        assert_eq!(large.threshold_tokens_cache, Some(123));
        let legacy = EngineSizingConfig {
            tail_mode: "legacy".to_owned(),
            summary_target_ratio: 0.20,
            ..EngineSizingConfig::default()
        };
        let mut legacy_state = EngineSizingState::with_config("gpt-5.5", "openrouter", &legacy);
        legacy_state.set_resolved_context_length(600_000);
        assert!(
            legacy_state
                .tail_token_budget()
                .is_some_and(|value| value > 0)
        );
        assert_close(effective_threshold_percent(0, 0.5), 0.5);
        assert_close(effective_threshold_percent(511_999, 0.5), 0.75);
        assert_close(effective_threshold_percent(512_000, 0.5), 0.5);
    }

    #[test]
    fn engine_sizing_model_threshold_ranking_prefers_longest_and_provider() {
        let map = thresholds(&[
            ("gpt", 0.60),
            ("gpt-5", 0.70),
            ("openrouter:gpt", 0.80),
            ("other:gpt-5.5", 0.90),
        ]);
        assert_close(
            resolve_model_threshold("gpt-5.5", &map, 0.50, "openrouter"),
            0.70,
        );
        assert_close(
            resolve_model_threshold("gpt-5.5", &map, 0.50, "other"),
            0.90,
        );
        assert_close(
            resolve_model_threshold("claude-sonnet", &map, 0.50, "openrouter"),
            0.50,
        );
        assert_close(resolve_model_threshold("", &map, 0.50, "openrouter"), 0.50);
        assert_close(
            resolve_model_threshold("gpt-5.5", &BTreeMap::new(), 0.50, "openrouter"),
            0.50,
        );

        let tied = thresholds(&[("gpt", 0.60), ("openrouter:gpt", 0.65)]);
        assert_close(
            resolve_model_threshold("gpt-5.5", &tied, 0.50, "  OpenRouter  "),
            0.65,
        );
        let scoped = thresholds(&[("openrouter:claude", 0.80)]);
        assert_close(
            resolve_model_threshold("claude-sonnet", &scoped, 0.50, "openrouter"),
            0.80,
        );
        assert_close(
            resolve_model_threshold("claude-sonnet", &scoped, 0.50, "bedrock"),
            0.50,
        );
    }

    #[test]
    fn engine_sizing_preflight_seed_and_proactive_prune_are_state_free() {
        let mut state = EngineSizingState::new("gpt-5.5", "openrouter");
        assert_eq!(state.snapshot_preflight_display_tokens(), 0);
        state.maybe_seed_preflight_display_tokens(512);
        assert_eq!(state.snapshot_preflight_display_tokens(), 512);
        state.maybe_seed_preflight_display_tokens(900);
        assert_eq!(state.snapshot_preflight_display_tokens(), 512);
        state.last_prompt_tokens = -1;
        state.maybe_seed_preflight_display_tokens(900);
        assert_eq!(state.snapshot_preflight_display_tokens(), -1);
        state.last_prompt_tokens = 0;
        state.maybe_seed_preflight_display_tokens(0);
        assert_eq!(state.snapshot_preflight_display_tokens(), 0);

        let mut config = EngineSizingConfig {
            proactive_prune_tokens: 5_000,
            ..EngineSizingConfig::default()
        };
        state.apply_config(&config);
        assert!(state.would_proactively_prune(None));
        assert!(!state.would_proactively_prune(Some(4_999)));
        assert!(state.would_proactively_prune(Some(5_000)));
        config.proactive_prune_tokens = 0;
        state.apply_config(&config);
        assert!(!state.would_proactively_prune(None));
        assert!(!state.would_proactively_prune(Some(10_000)));
    }

    #[test]
    fn engine_sizing_state_conforms_to_the_typed_engine_sizing_role() {
        fn accept_engine_sizing<T: EngineSizing>(state: &mut T, config: &EngineSizingConfig) {
            state.apply_config(config);
        }
        let mut state = EngineSizingState::new("gpt-5.5", "openrouter");
        let config = EngineSizingConfig {
            threshold_percent: 0.40,
            ..EngineSizingConfig::default()
        };
        let sizing: &mut dyn EngineSizing = &mut state;
        sizing.apply_config(&config);
        assert_close(sizing.summary_target_ratio(), 0.20);
        assert_eq!(sizing.tail_mode(), CompactionTailMode::Lean);
        assert_eq!(sizing.threshold_tokens_cache(), None);
        assert_eq!(sizing.config_context_length(), None);
        assert_eq!(sizing.aux_context_ceiling(), None);
        assert_eq!(sizing.threshold_tokens_cap(), None);
        assert_eq!(sizing.summary_model(), "");
        assert_eq!(sizing.max_tokens(), None);
        assert!(!sizing.abort_on_summary_failure());
        assert_eq!(sizing.proactive_prune_min_result_chars(), 8_000);
        assert_eq!(sizing.last_real_prompt_tokens(), 0);
        assert_eq!(sizing.last_compression_rough_tokens(), 0);
        assert_eq!(sizing.effective_threshold_cap(100_000), None);
        sizing.maybe_seed_preflight_display_tokens(77);
        assert_eq!(sizing.snapshot_preflight_display_tokens(), 77);
        assert!(!sizing.would_proactively_prune(None));
        accept_engine_sizing(&mut state, &EngineSizingConfig::default());
    }

    struct StoreDouble;

    impl CooldownRowReader for StoreDouble {
        fn get_compression_failure_cooldown_row(&self, _session_id: &str) -> Option<Value> {
            Some(Value::Null)
        }
    }
    impl CooldownRowRestorer for StoreDouble {
        fn restore_compression_failure_cooldown_row(
            &mut self,
            _session_id: &str,
            _snapshot: &Value,
        ) {
        }
    }
    impl CooldownRecorder for StoreDouble {
        fn record_compression_failure_cooldown(
            &mut self,
            _session_id: &str,
            _cooldown_until: f64,
            _error: Option<&str>,
        ) {
        }
    }
    impl CooldownClearer for StoreDouble {
        fn clear_compression_failure_cooldown(&mut self, _session_id: &str) {}
    }
    impl SessionRowReader for StoreDouble {
        fn get_session(&self, _session_id: &str) -> Option<Value> {
            None
        }
    }
    impl OrphanReopener for StoreDouble {
        fn reopen_orphaned_compression_session(&mut self, _session_id: &str) -> bool {
            false
        }
    }
    impl CompressionTipReader for StoreDouble {
        fn get_compression_tip(&self, _session_id: &str) -> Option<String> {
            Some("tip".to_owned())
        }
    }
    impl ConversationLoader for StoreDouble {
        fn get_messages_as_conversation(&self, _session_id: &str) -> Vec<Value> {
            Vec::new()
        }
    }
    impl LockHolderReader for StoreDouble {
        fn get_compression_lock_holder(&self, _session_id: &str) -> Option<String> {
            None
        }
    }
    impl MessageRoleReader for StoreDouble {
        fn get_message_role(&self, _session_id: &str, _message_id: i64) -> Option<String> {
            Some("user".to_owned())
        }
    }
    impl RewrittenRowReader for StoreDouble {
        fn rewritten_held_row_ids(&self, _session_id: &str, _messages: &[Value]) -> Value {
            Value::Null
        }
    }
    impl CooldownReader for StoreDouble {
        fn get_compression_failure_cooldown(&self, _session_id: &str) -> Option<Value> {
            None
        }
    }
    impl ModelConfigReader for StoreDouble {
        fn get_session_model_config_value(
            &self,
            _session_id: &str,
            _key: &str,
            default: Value,
        ) -> Value {
            default
        }
    }
    impl ModelConfigPatcher for StoreDouble {
        fn patch_session_model_config(&mut self, _session_id: &str, _patch: &Value) {}
    }
    impl PrunedRowRewriter for StoreDouble {
        fn rewrite_pruned_rows(
            &mut self,
            _session_id: &str,
            _changes: &Value,
            _kwargs: &Value,
        ) -> Value {
            Value::Null
        }
    }
    impl ArchiveCompactor for StoreDouble {
        fn archive_and_compact(
            &mut self,
            _session_id: &str,
            _compacted_messages: &[Value],
            _kwargs: &Value,
        ) -> Value {
            Value::Null
        }
    }
    impl MessageWatermarkReader for StoreDouble {
        fn get_active_message_watermark(&self, _session_id: &str) -> i64 {
            7
        }
    }

    struct ReaderOnly;

    impl CooldownReader for ReaderOnly {
        fn get_compression_failure_cooldown(&self, _session_id: &str) -> Option<Value> {
            Some(Value::Null)
        }
    }

    fn accept_store_host<T: CompactionStoreHost>(host: &T) -> Option<String> {
        host.get_compression_tip("s1")
    }

    fn accept_cooldown_reader<T: CooldownReader>(host: &T) -> Option<Value> {
        host.get_compression_failure_cooldown("s1")
    }

    #[test]
    fn store_roles_union_capabilities_without_requiring_partial_hosts_to_implement_all() {
        let mut store = StoreDouble;
        assert_eq!(accept_store_host(&store).as_deref(), Some("tip"));
        assert_eq!(store.get_active_message_watermark("s1"), 7);
        assert!(!store.reopen_orphaned_compression_session("s1"));
        assert!(store.get_compression_failure_cooldown_row("s1").is_some());
        let reader = ReaderOnly;
        assert!(accept_cooldown_reader(&reader).is_some());
    }

    struct DisplayDouble {
        status: Value,
        event: Value,
        warnings: Vec<String>,
        statuses: Vec<String>,
        activities: Vec<String>,
    }

    impl ActivitySink for DisplayDouble {
        fn touch_activity(&mut self, desc: &str, _kwargs: &Value) {
            self.activities.push(desc.to_owned());
        }
    }
    impl WarningSink for DisplayDouble {
        fn emit_warning(&mut self, message: &str) {
            self.warnings.push(message.to_owned());
        }
    }
    impl StatusSink for DisplayDouble {
        fn emit_status(&mut self, message: &str) {
            self.statuses.push(message.to_owned());
        }
    }
    impl NoticeSink for DisplayDouble {
        fn status_callback(&self) -> &Value {
            &self.status
        }
        fn event_callback(&self) -> &Value {
            &self.event
        }
        fn warn_uncompressed_context_overflow(&mut self, args: &Value) -> Value {
            args.clone()
        }
        fn clear_context_overflow_warn(&mut self) -> Value {
            Value::Bool(true)
        }
    }

    fn accept_display_host<T: DisplayHost>(host: &mut T) {
        host.touch_activity("working", &Value::Null);
        host.emit_warning("warn");
        host.emit_status("status");
        let echoed = host.warn_uncompressed_context_overflow(&Value::from(7));
        assert_eq!(echoed, Value::from(7));
        assert!(host.status_callback().is_null());
        assert!(host.event_callback().is_null());
        assert_eq!(host.clear_context_overflow_warn(), Value::Bool(true));
    }

    #[test]
    fn display_host_requires_the_notice_sink_beside_the_three_emitters() {
        let mut display = DisplayDouble {
            status: Value::Null,
            event: Value::Null,
            warnings: Vec::new(),
            statuses: Vec::new(),
            activities: Vec::new(),
        };
        accept_display_host(&mut display);
        assert_eq!(display.warnings, vec!["warn".to_owned()]);
        assert_eq!(display.statuses, vec!["status".to_owned()]);
        assert_eq!(display.activities, vec!["working".to_owned()]);
    }

    struct PreflightDouble {
        session_id: String,
        session_db: Value,
        api_mode: String,
        base_url: String,
        api_key: Value,
        client: Value,
        tools: Value,
        max_tokens: Option<usize>,
        runtime_capabilities: Value,
        custom_providers: Value,
        model: String,
        provider: String,
        platform: Option<String>,
        context_compressor: Value,
    }

    impl SessionBound for PreflightDouble {
        fn session_id(&self) -> &str {
            &self.session_id
        }
        fn session_db(&self) -> &Value {
            &self.session_db
        }
    }
    impl RouteBound for PreflightDouble {
        fn api_mode(&self) -> &str {
            &self.api_mode
        }
        fn base_url(&self) -> &str {
            &self.base_url
        }
        fn api_key(&self) -> &Value {
            &self.api_key
        }
        fn client(&self) -> &Value {
            &self.client
        }
        fn tools(&self) -> &Value {
            &self.tools
        }
        fn max_tokens(&self) -> Option<usize> {
            self.max_tokens
        }
        fn runtime_capabilities(&self) -> &Value {
            &self.runtime_capabilities
        }
        fn custom_providers(&self) -> &Value {
            &self.custom_providers
        }
    }
    impl PreflightHost for PreflightDouble {
        fn model(&self) -> &str {
            &self.model
        }
        fn provider(&self) -> &str {
            &self.provider
        }
        fn platform(&self) -> Option<&str> {
            self.platform.as_deref()
        }
        fn context_compressor(&self) -> &Value {
            &self.context_compressor
        }
    }

    #[test]
    fn preflight_host_is_session_bound_and_route_bound_together() {
        fn accept_preflight<T: PreflightHost>(host: &T) -> (String, String, Option<usize>) {
            (
                host.session_id().to_owned(),
                host.base_url().to_owned(),
                host.max_tokens(),
            )
        }
        let host = PreflightDouble {
            session_id: "s1".to_owned(),
            session_db: Value::Null,
            api_mode: "chat_completions".to_owned(),
            base_url: "https://example.invalid/v1".to_owned(),
            api_key: Value::Null,
            client: Value::Null,
            tools: Value::Null,
            max_tokens: Some(4_096),
            runtime_capabilities: Value::Null,
            custom_providers: Value::Null,
            model: "gpt-5.5".to_owned(),
            provider: "openrouter".to_owned(),
            platform: Some("cli".to_owned()),
            context_compressor: Value::Null,
        };
        assert_eq!(
            accept_preflight(&host),
            (
                "s1".to_owned(),
                "https://example.invalid/v1".to_owned(),
                Some(4_096)
            )
        );
        assert_eq!(host.model(), "gpt-5.5");
        assert_eq!(host.provider(), "openrouter");
        assert_eq!(host.platform(), Some("cli"));
        assert_eq!(host.api_mode(), "chat_completions");
        assert!(host.api_key().is_null());
        assert!(host.client().is_null());
        assert!(host.tools().is_null());
        assert!(host.runtime_capabilities().is_null());
        assert!(host.custom_providers().is_null());
        assert!(host.context_compressor().is_null());
    }

    struct ContextDouble {
        memory_manager: Value,
        memory_store: Value,
        session_db: Value,
        gateway_key: Option<String>,
        messages: Value,
        cached_prompt: Option<String>,
        persist_idx: Option<usize>,
        retain_seeded: bool,
    }

    impl SessionContextHost for ContextDouble {
        fn memory_manager(&self) -> &Value {
            &self.memory_manager
        }
        fn memory_store(&self) -> &Value {
            &self.memory_store
        }
        fn context_engine_session_db(&self) -> &Value {
            &self.session_db
        }
        fn gateway_session_key(&self) -> Option<&str> {
            self.gateway_key.as_deref()
        }
        fn session_messages(&self) -> &Value {
            &self.messages
        }
        fn cached_system_prompt(&self) -> Option<&str> {
            self.cached_prompt.as_deref()
        }
        fn persist_user_message_idx(&self) -> Option<usize> {
            self.persist_idx
        }
        fn retain_seeded_system_prompt(&self) -> bool {
            self.retain_seeded
        }
    }

    #[test]
    fn session_context_host_exposes_the_per_session_context_slots() {
        let context = ContextDouble {
            memory_manager: Value::Null,
            memory_store: Value::Null,
            session_db: Value::Null,
            gateway_key: Some("session-identity".to_owned()),
            messages: Value::Array(Vec::new()),
            cached_prompt: Some("system".to_owned()),
            persist_idx: Some(2),
            retain_seeded: true,
        };
        assert!(context.memory_manager().is_null());
        assert!(context.memory_store().is_null());
        assert!(context.context_engine_session_db().is_null());
        assert_eq!(context.gateway_session_key(), Some("session-identity"));
        assert!(context.session_messages().is_array());
        assert_eq!(context.cached_system_prompt(), Some("system"));
        assert_eq!(context.persist_user_message_idx(), Some(2));
        assert!(context.retain_seeded_system_prompt());
    }

    struct EngineDouble {
        prepared: Value,
        refill: Value,
        serial_lock: Value,
        cancelled_check: Value,
        persistence: Value,
        session_db: Value,
    }

    impl CooldownEngine for EngineDouble {
        fn consecutive_timeout_failures(&self) -> u64 {
            0
        }
        fn fallback_compression_streak(&self) -> u64 {
            0
        }
        fn get_active_compression_failure_cooldown(&self, _refresh: bool) -> Option<Value> {
            None
        }
        fn record_compression_failure_cooldown(
            &mut self,
            _cooldown_seconds: f64,
            _error: Option<&str>,
        ) {
        }
        fn clear_compression_failure_cooldown(&mut self) {}
        fn lift_structural_backoff_if_grown(&mut self, _n_messages: usize) {}
        fn record_timeout_failure(&mut self, _error: &str, _failure_kind: &str) {}
        fn record_structural_no_op(&mut self, _reason: &str, _n_messages: usize) {}
        fn automatic_compression_blocked(&self, _ignore_cooldown: bool) -> bool {
            false
        }
        fn compression_block_reason(&self, _ignore_cooldown: bool) -> Option<String> {
            None
        }
    }

    impl PreparedEngine for EngineDouble {
        fn prepared_compaction(&self) -> &Value {
            &self.prepared
        }
        fn refill_watch(&self) -> &Value {
            &self.refill
        }
        fn plan_compaction_window(
            &mut self,
            messages: &[Value],
        ) -> (Vec<Value>, usize, usize, usize) {
            (messages.to_vec(), 0, 0, 0)
        }
        fn user_leading_tail_cut(
            &self,
            _messages: &[Value],
            compress_start: usize,
            _compress_end: usize,
        ) -> usize {
            compress_start
        }
        fn adopt_main_credential(&mut self, _agent: &Value) {}
    }

    impl AttemptOwner for EngineDouble {
        fn compression_attempt_generation(&self) -> u64 {
            0
        }
        fn compression_attempt_serial_lock(&self) -> &Value {
            &self.serial_lock
        }
        fn compression_working_attempt_generation(&self) -> Option<u64> {
            None
        }
        fn compression_cancelled_check(&self) -> &Value {
            &self.cancelled_check
        }
        fn compression_cancelled_check_owner(&self) -> Option<u64> {
            None
        }
        fn persistence(&self) -> &Value {
            &self.persistence
        }
        fn session_db(&self) -> &Value {
            &self.session_db
        }
        fn session_id(&self) -> &'static str {
            "s1"
        }
        fn bind_session_state(
            &mut self,
            _session_db: Option<&Value>,
            _session_id: &str,
            _persistence: Option<&Value>,
        ) {
        }
    }

    fn exercise_cooldown_engine<T: CooldownEngine>(engine: &mut T) -> bool {
        assert_eq!(engine.consecutive_timeout_failures(), 0);
        assert_eq!(engine.fallback_compression_streak(), 0);
        assert!(
            engine
                .get_active_compression_failure_cooldown(false)
                .is_none()
        );
        engine.record_compression_failure_cooldown(60.0, Some("timeout"));
        engine.clear_compression_failure_cooldown();
        engine.lift_structural_backoff_if_grown(3);
        engine.record_timeout_failure("timeout", "timeout");
        engine.record_structural_no_op("empty", 0);
        !engine.automatic_compression_blocked(false)
            && engine.compression_block_reason(false).is_none()
    }

    fn exercise_prepared_engine<T: PreparedEngine>(engine: &mut T, message: Value) {
        assert!(engine.prepared_compaction().is_null());
        assert!(engine.refill_watch().is_null());
        let (planned, start, end, count) = engine.plan_compaction_window(&[message]);
        assert_eq!(planned.len(), 1);
        assert_eq!((start, end, count), (0, 0, 0));
        assert_eq!(engine.user_leading_tail_cut(&planned, 1, 2), 1);
        engine.adopt_main_credential(&Value::Null);
    }

    fn exercise_attempt_owner<T: AttemptOwner>(owner: &mut T) {
        assert_eq!(owner.compression_attempt_generation(), 0);
        assert!(owner.compression_attempt_serial_lock().is_null());
        assert_eq!(owner.compression_working_attempt_generation(), None);
        assert!(owner.compression_cancelled_check().is_null());
        assert_eq!(owner.compression_cancelled_check_owner(), None);
        assert!(owner.persistence().is_null());
        assert!(owner.session_db().is_null());
        assert_eq!(owner.session_id(), "s1");
        owner.bind_session_state(None, "s2", None);
    }

    #[test]
    fn engine_roles_are_independently_usable_typed_boundaries() {
        let mut engine = EngineDouble {
            prepared: Value::Null,
            refill: Value::Null,
            serial_lock: Value::Null,
            cancelled_check: Value::Null,
            persistence: Value::Null,
            session_db: Value::Null,
        };
        assert!(exercise_cooldown_engine(&mut engine));
        exercise_prepared_engine(&mut engine, Value::String("row".to_owned()));
        exercise_attempt_owner(&mut engine);
    }

    #[test]
    fn release_channel_contract_matches_the_v4_schema() {
        assert_eq!(
            RELEASE_CHANNELS,
            ["canary", "dev", "main", "stable", "unknown"]
        );
        assert_eq!(v4_release_channel_enum(), RELEASE_CHANNELS);
        let rendered: Vec<&str> = ReleaseChannel::ALL
            .into_iter()
            .map(ReleaseChannel::as_str)
            .collect();
        assert_eq!(rendered, RELEASE_CHANNELS.to_vec());
        for name in RELEASE_CHANNELS {
            let Some(channel) = ReleaseChannel::from_name(name) else {
                panic!("contract channel {name} did not parse");
            };
            assert_eq!(channel.to_string(), name);
            assert!(ReleaseChannel::is_contract_value(name));
        }
        assert_eq!(ReleaseChannel::from_name("nightly"), None);
        assert_eq!(ReleaseChannel::from_name("Canary"), None);
        assert_eq!(ReleaseChannel::default(), ReleaseChannel::Unknown);
        assert!(!ReleaseChannel::is_contract_value("nightly"));
    }

    #[test]
    fn release_channel_reporting_keeps_canary_distinct_from_every_other_channel() {
        let cases = [
            ("stable", false, Some("dev"), ReleaseChannel::Stable),
            ("canary", false, Some("main"), ReleaseChannel::Canary),
            ("canary", false, Some("feature"), ReleaseChannel::Canary),
            ("main", true, Some("dev"), ReleaseChannel::Main),
            ("canary", true, Some("main"), ReleaseChannel::Canary),
            ("stable", true, Some("main"), ReleaseChannel::Stable),
            ("main", false, Some("main"), ReleaseChannel::Main),
            ("main", false, Some("master"), ReleaseChannel::Main),
            ("main", false, Some("feature"), ReleaseChannel::Dev),
            ("main", false, Some(""), ReleaseChannel::Unknown),
            ("main", false, None, ReleaseChannel::Unknown),
            ("nightly", false, Some("main"), ReleaseChannel::Unknown),
            ("dev", false, Some("main"), ReleaseChannel::Unknown),
        ];
        for (resolved, packaged, branch, expected) in cases {
            let classified = classify_release_channel(resolved, packaged, branch);
            assert_eq!(classified, expected, "resolved={resolved}");
            let facts = ReleaseChannelFacts {
                resolved_update_channel: resolved,
                packaged_build: packaged,
                checkout_branch: branch,
            };
            assert_eq!(facts.classify(), expected);
        }
        assert_eq!(map_update_channel("canary"), ReleaseChannel::Canary);
        assert_eq!(map_update_channel("nightly"), ReleaseChannel::Unknown);
        assert_eq!(
            packaged_release_channel(Some("canary.20260927T120000Z-v0.13.0")),
            ReleaseChannel::Canary
        );
        assert_eq!(
            packaged_release_channel(Some("v0.13.0")),
            ReleaseChannel::Stable
        );
        assert_eq!(packaged_release_channel(None), ReleaseChannel::Stable);
    }

    #[test]
    fn canary_tag_parser_accepts_only_the_canonical_shape() {
        for tag in [
            "canary.20260927T120000Z-v0.13.0",
            "  canary.20260927T120000Z-v1.2.3  ",
            "canary.20240229T235959Z-v1.2.3",
            "canary.20000229T120000Z-v1.2.3",
            "canary.20991231T235959Z-v123.456.7890",
        ] {
            assert!(is_canary_tag(tag), "{tag}");
        }
        for tag in [
            "v0.13.0",
            "canary.20260927T120000Z-v0.13",
            "canary.20260927T120000Z-v01.13.0",
            "canary.20260927T120000Z-v0.013.0",
            "canary.19990927T120000Z-v0.13.0",
            "canary.2026092T120000Z-v0.13.0",
            "canary.20260927T12000Z-v0.13.0",
            "canary.20260927T120000-v0.13.0",
            "canary.20260927T120000Z-v2026.7.20",
            "v0.13.0+canary.20260927T120000Z",
            "canary.20260927T120000Z-v0.13.0-extra",
            "commit.20260927T120000Z-v0.13.0",
            "canary.20261340T256060Z-v1.2.3",
            "canary.20260229T120000Z-v1.2.3",
            "canary.20260010T120000Z-v1.2.3",
            "canary.20260100T120000Z-v1.2.3",
            "canary.20260431T120000Z-v1.2.3",
            "canary.20260101T240000Z-v1.2.3",
            "canary.20260101T126000Z-v1.2.3",
            "canary.20260101T120060Z-v1.2.3",
        ] {
            assert!(!is_canary_tag(tag), "{tag}");
        }
    }

    #[test]
    fn multimodal_content_forces_real_estimate_in_rearm_gate() {
        let window = 128_000_usize;
        let image = json!({
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AAAA"},
        });
        let small = vec![
            json!({
                "role": "user",
                "content": [{"type": "text", "text": "look at this"}, image.clone()],
            }),
            json!({"role": "assistant", "content": "looking"}),
            json!({"role": "user", "content": "and now?"}),
        ];
        let mut estimates = 0_usize;
        assert!(should_rearm_uncompressed_overflow_warn(
            &small,
            window,
            || {
                estimates = estimates.saturating_add(1);
                1_000
            }
        ));
        assert_eq!(
            estimates, 1,
            "list content must go through the real estimator"
        );

        let large = vec![
            json!({
                "role": "user",
                "content": [{"type": "text", "text": "x".repeat(window * 5)}, image],
            }),
            json!({"role": "assistant", "content": "looking"}),
            json!({"role": "user", "content": "and now?"}),
        ];
        let mut estimates = 0_usize;
        assert!(!should_rearm_uncompressed_overflow_warn(
            &large,
            window,
            || {
                estimates = estimates.saturating_add(1);
                window.saturating_add(1)
            }
        ));
        assert_eq!(estimates, 1);

        let mut estimated_plain = false;
        assert!(should_rearm_uncompressed_overflow_warn(
            &[json!({"role": "user", "content": "short plain text"})],
            window,
            || {
                estimated_plain = true;
                window.saturating_add(1)
            }
        ));
        assert!(
            !estimated_plain,
            "plain text under the cheap gate never needs the real estimator"
        );
    }
}
