//! Typed compaction facts, route plans, live host views, and manual outcomes.
//!
//! One immutable [`ContextSnapshot`] feeds status, context, status-bar, and
//! gateway views. A [`CompactionHost`] replaces its plan and snapshot together
//! during configuration reloads, while turn-scoped checkpoint tokens reject
//! late acknowledgements and overlapping compactions.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// The provenance of an occupancy reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextSource {
    /// Token usage reported by the provider.
    ProviderUsage,
    /// A local estimate from the current transcript.
    LocalEstimate,
    /// Provider usage adjusted with locally estimated additions.
    ProviderUsagePlusEstimate,
}

impl ContextSource {
    /// Stable wire name for this source.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProviderUsage => "provider_usage",
            Self::LocalEstimate => "local_estimate",
            Self::ProviderUsagePlusEstimate => "provider_usage_plus_estimate",
        }
    }

    /// Whether any local estimation contributed to the reading.
    #[must_use]
    pub const fn is_estimated(self) -> bool {
        !matches!(self, Self::ProviderUsage)
    }
}

/// Retention strategy used by local compaction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TailMode {
    /// Keep a compact, topic-preserving tail.
    #[default]
    Lean,
    /// Keep the older, larger compatibility tail.
    Legacy,
}

impl TailMode {
    /// Stable configuration name for this mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lean => "lean",
            Self::Legacy => "legacy",
        }
    }
}

/// Compaction features exposed by the selected provider route.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ProviderRouteCapability {
    /// Hermes owns and performs compaction locally.
    #[default]
    LocalOnly,
    /// A Codex app-server thread owns native compaction.
    NativeCodex,
    /// The provider can compact natively and Hermes keeps a local safety net.
    NativeApi,
    /// Native compaction was requested but a checkpoint keeps local compaction authoritative.
    NativeApiCheckpointRequired,
}

/// The one effective compaction mode selected for a route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionMode {
    /// Automatic compaction is disabled.
    Disabled,
    /// Hermes performs local compaction.
    Local,
    /// A Codex app-server thread performs native compaction.
    NativeCodex,
    /// Native compaction is used with a local safety net.
    NativeApi,
    /// Native compaction is gated on checkpoint creation.
    NativeApiCheckpointRequired,
}

impl CompactionMode {
    /// Stable wire name for this mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Local => "local",
            Self::NativeCodex => "native_codex",
            Self::NativeApi => "native_api",
            Self::NativeApiCheckpointRequired => "native_api_checkpoint_required",
        }
    }
}

/// The compaction strategy selected from the route's native and checkpoint facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionStrategy {
    /// Every automatic compaction path is disabled.
    Disabled,
    /// Hermes summarises locally.
    Local,
    /// A Codex app-server thread compacts itself.
    NativeCodex,
    /// The provider compacts natively with a local safety net.
    NativeApi,
}

impl CompactionStrategy {
    /// Stable wire name matching `route_plan.py`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Local => "local",
            Self::NativeCodex => "native_codex",
            Self::NativeApi => "native_api",
        }
    }
}

/// Complete live configuration supplied on every reload.
///
/// Reload is replacement, not a patch: constructing this value with
/// [`CompactionConfig::default`] restores every constructor default.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CompactionConfig {
    /// Maximum model context window in tokens, or zero when unknown.
    pub context_limit: u64,
    /// Explicit `model.context_length` pin used to label the effective window.
    pub config_context_length: Option<u64>,
    /// Fraction of the context window that triggers compaction.
    pub threshold_ratio: f64,
    /// Actual trigger carried by a resolved policy, when one is available.
    pub policy_threshold_tokens: Option<u64>,
    /// Optional hard token cap on the trigger.
    pub threshold_cap: Option<u64>,
    /// Fraction of the trigger targeted by a summary.
    pub target_ratio: f64,
    /// Actual policy target, when the engine publishes one.
    pub target_tokens: Option<u64>,
    /// Rows protected ahead of the summary.
    pub protect_first_n: u64,
    /// Rows protected at the end of the transcript.
    pub protect_last_n: u64,
    /// Context window minus any output reservation.
    pub input_window: Option<u64>,
    /// Tail retention strategy.
    pub tail_mode: TailMode,
    /// Whether automatic compression is enabled.
    pub compression_enabled: bool,
    /// Whether proactive background compaction is enabled.
    pub proactive_compaction: bool,
    /// Whether idle-session compaction is enabled.
    pub idle_compaction: bool,
    /// Whether a failed summary must abort instead of using a static fallback.
    pub abort_on_summary_failure: bool,
    /// Native compaction support of the provider route.
    pub provider_capability: ProviderRouteCapability,
    /// Configured summariser override, or `None` to use the auxiliary route.
    pub summary_model: Option<String>,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            context_limit: 128_000,
            config_context_length: None,
            threshold_ratio: 0.5,
            policy_threshold_tokens: None,
            threshold_cap: None,
            target_ratio: 0.20,
            target_tokens: None,
            protect_first_n: 3,
            protect_last_n: 20,
            input_window: None,
            tail_mode: TailMode::Lean,
            compression_enabled: true,
            proactive_compaction: false,
            idle_compaction: false,
            abort_on_summary_failure: false,
            provider_capability: ProviderRouteCapability::LocalOnly,
            summary_model: None,
        }
    }
}

/// Public knobs read back from a local or hosted compaction engine.
///
/// Every present value overrides its corresponding configuration value. The
/// whole structure is sampled by `apply_config`, including hosted engines whose
/// public fields are forwarded dynamically.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HostedCompactionKnobs {
    /// Hosted context limit, when published.
    pub context_limit: Option<u64>,
    /// Hosted effective threshold ratio, when published.
    pub threshold_ratio: Option<f64>,
    /// Actual policy trigger published by the engine.
    pub policy_threshold_tokens: Option<u64>,
    /// Hosted effective trigger cap, when published.
    pub threshold_cap: Option<u64>,
    /// Hosted summary target ratio, when published.
    pub target_ratio: Option<f64>,
    /// Actual policy target published by the engine.
    pub target_tokens: Option<u64>,
    /// Hosted leading-row protection count.
    pub protect_first_n: Option<u64>,
    /// Hosted trailing-row protection count.
    pub protect_last_n: Option<u64>,
    /// Hosted input window after the output reservation.
    pub input_window: Option<u64>,
    /// Hosted tail mode, when published.
    pub tail_mode: Option<TailMode>,
    /// Hosted proactive-compaction flag, when published.
    pub proactive_compaction: Option<bool>,
    /// Hosted idle-compaction flag, when published.
    pub idle_compaction: Option<bool>,
    /// Hosted abort-on-summary-failure flag, when published.
    pub abort_on_summary_failure: Option<bool>,
    /// Hosted provider capability, when published.
    pub provider_capability: Option<ProviderRouteCapability>,
    /// Hosted summariser override, when published.
    pub summary_model: Option<String>,
}

impl HostedCompactionKnobs {
    /// Construct an empty hosted view, leaving all values to configuration.
    #[must_use]
    pub const fn absent() -> Self {
        Self {
            context_limit: None,
            threshold_ratio: None,
            policy_threshold_tokens: None,
            threshold_cap: None,
            target_ratio: None,
            target_tokens: None,
            protect_first_n: None,
            protect_last_n: None,
            input_window: None,
            tail_mode: None,
            proactive_compaction: None,
            idle_compaction: None,
            abort_on_summary_failure: None,
            provider_capability: None,
            summary_model: None,
        }
    }

    /// Hosted summary floor derived from the effective trigger and target.
    #[must_use]
    pub fn summary_floor_tokens(&self, plan: &RouteCompactionPlan) -> u64 {
        self.target_ratio
            .map_or(0, |ratio| token_product(plan.threshold_tokens(), ratio))
    }
}

/// A configuration value failed validation.
#[derive(Debug, Clone, PartialEq)]
pub enum ConfigError {
    /// Threshold ratio must be finite and in `(0, 1]`.
    InvalidThresholdRatio(f64),
    /// Summary target ratio must be finite; finite values are clamped to `[0.1, 0.8]`.
    InvalidTargetRatio(f64),
}

impl Display for ConfigError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidThresholdRatio(value) => {
                write!(formatter, "invalid compaction threshold ratio: {value}")
            }
            Self::InvalidTargetRatio(value) => {
                write!(formatter, "invalid compaction target ratio: {value}")
            }
        }
    }
}

impl Error for ConfigError {}

#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
struct EffectiveKnobs {
    context_limit: u64,
    threshold_ratio: f64,
    policy_threshold_tokens: Option<u64>,
    threshold_cap: Option<u64>,
    target_ratio: f64,
    target_tokens: Option<u64>,
    protect_first_n: u64,
    protect_last_n: u64,
    input_window: Option<u64>,
    tail_mode: TailMode,
    compression_enabled: bool,
    proactive_compaction: bool,
    idle_compaction: bool,
    abort_on_summary_failure: bool,
    provider_capability: ProviderRouteCapability,
    summary_model: Option<String>,
}

impl EffectiveKnobs {
    fn resolve(
        config: &CompactionConfig,
        hosted: &HostedCompactionKnobs,
    ) -> Result<Self, ConfigError> {
        let raw_target_ratio = hosted.target_ratio.unwrap_or(config.target_ratio);
        let effective = Self {
            context_limit: hosted.context_limit.unwrap_or(config.context_limit),
            threshold_ratio: hosted.threshold_ratio.unwrap_or(config.threshold_ratio),
            policy_threshold_tokens: hosted
                .policy_threshold_tokens
                .or(config.policy_threshold_tokens),
            threshold_cap: hosted
                .threshold_cap
                .or(config.threshold_cap)
                .filter(|cap| *cap > 0),
            target_ratio: if raw_target_ratio.is_finite() {
                raw_target_ratio.clamp(0.1, 0.8)
            } else {
                raw_target_ratio
            },
            target_tokens: hosted.target_tokens.or(config.target_tokens),
            protect_first_n: hosted.protect_first_n.unwrap_or(config.protect_first_n),
            protect_last_n: hosted
                .protect_last_n
                .unwrap_or(config.protect_last_n)
                .max(1),
            input_window: hosted.input_window.or(config.input_window),
            tail_mode: hosted.tail_mode.unwrap_or(config.tail_mode),
            compression_enabled: config.compression_enabled,
            proactive_compaction: hosted
                .proactive_compaction
                .unwrap_or(config.proactive_compaction),
            idle_compaction: hosted.idle_compaction.unwrap_or(config.idle_compaction),
            abort_on_summary_failure: hosted
                .abort_on_summary_failure
                .unwrap_or(config.abort_on_summary_failure),
            provider_capability: hosted
                .provider_capability
                .unwrap_or(config.provider_capability),
            summary_model: hosted
                .summary_model
                .clone()
                .or_else(|| config.summary_model.clone()),
        };
        effective.validate()?;
        Ok(effective)
    }

    fn validate(&self) -> Result<(), ConfigError> {
        if self.threshold_ratio <= 0.0 || !(0.0..=1.0).contains(&self.threshold_ratio) {
            return Err(ConfigError::InvalidThresholdRatio(self.threshold_ratio));
        }
        if !self.target_ratio.is_finite() {
            return Err(ConfigError::InvalidTargetRatio(self.target_ratio));
        }
        Ok(())
    }

    const fn native_requested(&self) -> bool {
        matches!(
            self.provider_capability,
            ProviderRouteCapability::NativeApi
                | ProviderRouteCapability::NativeApiCheckpointRequired
        )
    }

    const fn strategy(&self) -> CompactionStrategy {
        if !self.compression_enabled {
            return CompactionStrategy::Disabled;
        }
        match self.provider_capability {
            ProviderRouteCapability::NativeCodex => CompactionStrategy::NativeCodex,
            ProviderRouteCapability::NativeApi => CompactionStrategy::NativeApi,
            ProviderRouteCapability::LocalOnly
            | ProviderRouteCapability::NativeApiCheckpointRequired => CompactionStrategy::Local,
        }
    }

    const fn mode(&self) -> CompactionMode {
        if !self.compression_enabled {
            return CompactionMode::Disabled;
        }
        match self.provider_capability {
            ProviderRouteCapability::LocalOnly => CompactionMode::Local,
            ProviderRouteCapability::NativeCodex => CompactionMode::NativeCodex,
            ProviderRouteCapability::NativeApi => CompactionMode::NativeApi,
            ProviderRouteCapability::NativeApiCheckpointRequired => {
                CompactionMode::NativeApiCheckpointRequired
            }
        }
    }
}

/// The single resolved route plan used by compaction and all status surfaces.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct RouteCompactionPlan {
    strategy: CompactionStrategy,
    context_limit: u64,
    config_context_length: Option<u64>,
    threshold_tokens: u64,
    threshold_ratio: f64,
    threshold_cap: Option<u64>,
    target_ratio: f64,
    target_tokens: u64,
    summary_floor_tokens: u64,
    protect_first_n: u64,
    protect_last_n: u64,
    prepared_enabled: bool,
    fallback_allowed: bool,
    summary_model: Option<String>,
    input_window: u64,
    native_requested: bool,
    tail_mode: TailMode,
    proactive_compaction: bool,
    idle_compaction: bool,
    provider_capability: ProviderRouteCapability,
    active_mode: CompactionMode,
}

impl RouteCompactionPlan {
    /// Resolve one plan from configuration and the current hosted knobs.
    pub fn from_config(
        config: &CompactionConfig,
        hosted: &HostedCompactionKnobs,
    ) -> Result<Self, ConfigError> {
        Self::resolve(config, hosted, None)
    }

    /// Resolve a route preview before a live engine exists.
    ///
    /// A previewed trigger is capped by the window. Without one, the ordinary
    /// ratio and cap calculation supplies the trigger.
    pub fn hypothetical(
        config: &CompactionConfig,
        previewed_threshold: Option<u64>,
    ) -> Result<Self, ConfigError> {
        Self::resolve(
            config,
            &HostedCompactionKnobs::absent(),
            previewed_threshold,
        )
    }

    fn resolve(
        config: &CompactionConfig,
        hosted: &HostedCompactionKnobs,
        previewed_threshold: Option<u64>,
    ) -> Result<Self, ConfigError> {
        let knobs = EffectiveKnobs::resolve(config, hosted)?;
        let ratio_trigger = token_product(knobs.context_limit, knobs.threshold_ratio);
        let policy_threshold = knobs.policy_threshold_tokens.unwrap_or(ratio_trigger);
        let policy_threshold = if knobs.context_limit > 0 {
            policy_threshold.min(knobs.context_limit)
        } else {
            policy_threshold
        };
        let effective_cap = knobs
            .threshold_cap
            .filter(|_| knobs.context_limit > 0)
            .map(|cap| cap.min(knobs.context_limit));
        let threshold_tokens = previewed_threshold.map_or(
            effective_cap.map_or(policy_threshold, |cap| policy_threshold.min(cap)),
            |previewed| {
                if knobs.context_limit > 0 {
                    previewed.min(knobs.context_limit)
                } else {
                    previewed
                }
            },
        );
        let threshold_cap = effective_cap.filter(|cap| *cap > 0 && *cap == threshold_tokens);
        let summary_floor_tokens = token_product(threshold_tokens, knobs.target_ratio);
        let target_tokens = if threshold_tokens == 0 {
            0
        } else {
            knobs
                .target_tokens
                .unwrap_or_else(|| default_target_tokens(knobs.context_limit, threshold_tokens))
                .clamp(1, threshold_tokens)
        };
        let input_window = knobs.input_window.unwrap_or(knobs.context_limit);
        let native_requested = knobs.native_requested();
        let strategy = knobs.strategy();
        Ok(Self {
            strategy,
            context_limit: knobs.context_limit,
            config_context_length: config.config_context_length.filter(|pin| *pin > 0),
            threshold_tokens,
            threshold_ratio: knobs.threshold_ratio,
            threshold_cap,
            target_ratio: knobs.target_ratio,
            target_tokens,
            summary_floor_tokens,
            protect_first_n: knobs.protect_first_n,
            protect_last_n: knobs.protect_last_n,
            prepared_enabled: knobs.compression_enabled
                && knobs.provider_capability != ProviderRouteCapability::NativeCodex
                && !native_requested,
            fallback_allowed: matches!(
                strategy,
                CompactionStrategy::Local | CompactionStrategy::NativeApi
            ) && !knobs.abort_on_summary_failure,
            summary_model: normalized_label(knobs.summary_model.as_deref()),
            input_window: if knobs.context_limit > 0 {
                input_window.min(knobs.context_limit)
            } else {
                input_window
            },
            native_requested,
            tail_mode: knobs.tail_mode,
            proactive_compaction: knobs.proactive_compaction,
            idle_compaction: knobs.idle_compaction,
            provider_capability: knobs.provider_capability,
            active_mode: knobs.mode(),
        })
    }

    /// Effective compaction strategy.
    #[must_use]
    pub const fn strategy(&self) -> CompactionStrategy {
        self.strategy
    }

    /// Effective model context limit.
    #[must_use]
    pub const fn context_limit(&self) -> u64 {
        self.context_limit
    }

    /// Explicit window pin, retained for every status surface.
    #[must_use]
    pub const fn config_context_length(&self) -> Option<u64> {
        self.config_context_length
    }

    /// Effective compaction trigger, never above a known context limit.
    #[must_use]
    pub const fn threshold_tokens(&self) -> u64 {
        self.threshold_tokens
    }

    /// Effective threshold ratio, including hosted overrides.
    #[must_use]
    pub const fn threshold_ratio(&self) -> f64 {
        self.threshold_ratio
    }

    /// Trigger cap only when the positive cap determined the effective trigger.
    #[must_use]
    pub const fn threshold_cap(&self) -> Option<u64> {
        self.threshold_cap
    }

    /// Whether a positive cap, rather than the ratio alone, set the trigger.
    #[must_use]
    pub const fn threshold_cap_applied(&self) -> bool {
        matches!(self.threshold_cap, Some(cap) if cap > 0 && cap == self.threshold_tokens)
    }

    /// Effective summary target ratio, including hosted overrides.
    #[must_use]
    pub const fn target_ratio(&self) -> f64 {
        self.target_ratio
    }

    /// Token target carried by the policy, clamped to its trigger.
    #[must_use]
    pub const fn target_tokens(&self) -> u64 {
        self.target_tokens
    }

    /// Smallest useful summary size implied by the effective knobs.
    #[must_use]
    pub const fn summary_floor_tokens(&self) -> u64 {
        self.summary_floor_tokens
    }

    /// Rows protected ahead of the summary.
    #[must_use]
    pub const fn protect_first_n(&self) -> u64 {
        self.protect_first_n
    }

    /// Rows protected at the end of the transcript.
    #[must_use]
    pub const fn protect_last_n(&self) -> u64 {
        self.protect_last_n
    }

    /// Whether Hermes may prepare a summary before the trigger.
    #[must_use]
    pub const fn prepared_enabled(&self) -> bool {
        self.prepared_enabled
    }

    /// Whether a failed summary may use a static fallback.
    #[must_use]
    pub const fn fallback_allowed(&self) -> bool {
        self.fallback_allowed
    }

    /// Configured summariser override.
    #[must_use]
    pub fn summary_model(&self) -> Option<&str> {
        self.summary_model.as_deref()
    }

    /// Input window after the output reservation.
    #[must_use]
    pub const fn input_window(&self) -> u64 {
        self.input_window
    }

    /// Whether native compaction was requested, even when a checkpoint suppresses it.
    #[must_use]
    pub const fn native_requested(&self) -> bool {
        self.native_requested
    }

    /// Whether this strategy can run the local compressor.
    #[must_use]
    pub const fn compacts_locally(&self) -> bool {
        matches!(
            self.strategy,
            CompactionStrategy::Local | CompactionStrategy::NativeApi
        )
    }

    /// Effective tail retention mode.
    #[must_use]
    pub const fn tail_mode(&self) -> TailMode {
        self.tail_mode
    }

    /// Whether proactive background compaction is enabled.
    #[must_use]
    pub const fn proactive_compaction(&self) -> bool {
        self.proactive_compaction
    }

    /// Whether idle-session compaction is enabled.
    #[must_use]
    pub const fn idle_compaction(&self) -> bool {
        self.idle_compaction
    }

    /// Provider capabilities used to resolve this plan.
    #[must_use]
    pub const fn provider_capability(&self) -> ProviderRouteCapability {
        self.provider_capability
    }

    /// Effective route compaction mode.
    #[must_use]
    pub const fn active_mode(&self) -> CompactionMode {
        self.active_mode
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn token_product(tokens: u64, ratio: f64) -> u64 {
    if tokens == 0 || !ratio.is_finite() || ratio <= 0.0 {
        return 0;
    }
    (tokens as f64 * ratio).floor().clamp(0.0, tokens as f64) as u64
}

fn default_target_tokens(context_limit: u64, threshold_tokens: u64) -> u64 {
    let window_term = token_product(context_limit, 0.025).min(25_000);
    let half_threshold = threshold_tokens / 2;
    let tail_budget = if context_limit == 0 {
        10_000
    } else if threshold_tokens == 0 {
        window_term.max(10_000)
    } else {
        let floor_limit = half_threshold.min(10_000);
        let window_limit = if threshold_tokens <= 2_000 {
            window_term
        } else {
            window_term.min(half_threshold)
        };
        floor_limit.max(window_limit)
    };
    let max_summary_tokens = token_product(context_limit, 0.05).min(10_000);
    threshold_tokens
        .min(tail_budget.saturating_add(max_summary_tokens))
        .max(1)
}

/// Per-category post-compaction context accounting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContextBreakdown {
    /// Stable and volatile system prompt tokens.
    pub system_prompt: u64,
    /// Context rules and project instruction tokens.
    pub rules: u64,
    /// Skill prompt tokens.
    pub skills: u64,
    /// Tool schema tokens.
    pub tools: u64,
    /// Memory and user-profile tokens.
    pub memory: u64,
    /// Transcript message tokens.
    pub messages: u64,
}

impl ContextBreakdown {
    /// Construct a category breakdown from current transcript accounting.
    #[must_use]
    pub const fn new(
        system_prompt: u64,
        rules: u64,
        skills: u64,
        tools: u64,
        memory: u64,
        messages: u64,
    ) -> Self {
        Self {
            system_prompt,
            rules,
            skills,
            tools,
            memory,
            messages,
        }
    }

    /// Sum every category without overflow.
    #[must_use]
    pub const fn total(self) -> u64 {
        self.system_prompt
            .saturating_add(self.rules)
            .saturating_add(self.skills)
            .saturating_add(self.tools)
            .saturating_add(self.memory)
            .saturating_add(self.messages)
    }
}

/// Accounting paired with the compaction facts to build one snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextAccounting {
    /// Current category breakdown, including a newly saved summary.
    pub breakdown: ContextBreakdown,
    /// Provenance of the current occupancy reading.
    pub source: ContextSource,
}

impl ContextAccounting {
    /// Construct accounting for one current transcript generation.
    #[must_use]
    pub const fn new(breakdown: ContextBreakdown, source: ContextSource) -> Self {
        Self { breakdown, source }
    }
}

impl Default for ContextAccounting {
    fn default() -> Self {
        Self::new(ContextBreakdown::default(), ContextSource::ProviderUsage)
    }
}

/// Typed live facts supplied by the compaction engine.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionFacts {
    /// Latest known prompt occupancy; ignored while awaiting fresh usage.
    pub context_tokens: u64,
    /// Number of committed compactions in this session.
    pub compression_count: u64,
    /// Whether the ledger still describes the pre-compaction prompt.
    pub awaiting_real_usage: bool,
    /// Live model name retained by `/context` after compaction.
    pub model: String,
    /// Whether the effective context window is a fallback rather than a known limit.
    pub context_window_fallback: bool,
    /// Fallback model or strategy label from the last compaction.
    pub fallback_label: Option<String>,
    /// Closing outcome of the last manual compaction.
    pub last_outcome: ManualCompressionOutcome,
    /// Percentage saved by the last committed compaction, when measured.
    pub last_savings_pct: Option<f64>,
}

impl CompactionFacts {
    /// Construct facts for a model and its latest occupancy reading.
    #[must_use]
    pub fn new(model: impl Into<String>, context_tokens: u64) -> Self {
        Self {
            context_tokens,
            compression_count: 0,
            awaiting_real_usage: false,
            model: model.into(),
            context_window_fallback: false,
            fallback_label: None,
            last_outcome: ManualCompressionOutcome::noop(ManualNoopReason::NotRequested),
            last_savings_pct: None,
        }
    }

    /// Attach a measured savings percentage from the latest compaction.
    #[must_use]
    pub fn with_savings(mut self, percent: f64) -> Self {
        self.last_savings_pct = Some(percent);
        self
    }
}

/// Immutable context accounting shared by every surface.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextSnapshot {
    prompt_tokens: u64,
    context_limit: u64,
    config_context_length: Option<u64>,
    context_window_fallback: bool,
    threshold_tokens: u64,
    threshold_ratio: f64,
    fill_pct: f64,
    compression_count: u64,
    strategy: CompactionStrategy,
    active_mode: CompactionMode,
    model: String,
    fallback_label: Option<String>,
    last_outcome: ManualCompressionOutcome,
    source: ContextSource,
    awaiting_real_usage: bool,
    last_savings_pct: Option<f64>,
    breakdown: ContextBreakdown,
}

impl ContextSnapshot {
    /// Build the one snapshot for this fact and route-plan generation.
    ///
    /// The awaiting flag is sampled after the token value. Once set, the stale
    /// token value is cleared rather than allowing a pre-compaction gauge.
    #[must_use]
    pub fn from_facts(
        facts: &CompactionFacts,
        accounting: &ContextAccounting,
        plan: &RouteCompactionPlan,
    ) -> Self {
        let mut prompt_tokens = facts.context_tokens;
        let awaiting_real_usage = facts.awaiting_real_usage;
        if awaiting_real_usage {
            prompt_tokens = 0;
        }
        let context_limit = plan.context_limit;
        let source = if prompt_tokens > 0 {
            accounting.source
        } else {
            ContextSource::ProviderUsage
        };
        let last_savings_pct = if facts.compression_count > 0 {
            facts
                .last_savings_pct
                .filter(|percent| percent.is_finite() && *percent >= 0.0)
        } else {
            None
        };
        Self {
            prompt_tokens,
            context_limit,
            config_context_length: plan.config_context_length,
            context_window_fallback: facts.context_window_fallback,
            threshold_tokens: plan.threshold_tokens,
            threshold_ratio: plan.threshold_ratio,
            fill_pct: token_ratio(prompt_tokens, context_limit),
            compression_count: facts.compression_count,
            strategy: plan.strategy,
            active_mode: plan.active_mode,
            model: facts.model.clone(),
            fallback_label: normalized_label(facts.fallback_label.as_deref()),
            last_outcome: facts.last_outcome.clone(),
            source,
            awaiting_real_usage,
            last_savings_pct,
            breakdown: accounting.breakdown,
        }
    }

    /// Raw current prompt tokens, always zero while awaiting fresh usage.
    #[must_use]
    pub const fn prompt_tokens(&self) -> u64 {
        self.prompt_tokens
    }

    /// Context limit copied from the same route-plan generation.
    #[must_use]
    pub const fn context_limit(&self) -> u64 {
        self.context_limit
    }

    /// Explicit configured context pin, when one exists.
    #[must_use]
    pub const fn config_context_length(&self) -> Option<u64> {
        self.config_context_length
    }

    /// Whether this window is explicitly pinned, a fallback, or an ordinary detected limit.
    #[must_use]
    pub const fn agent_context_marker(&self) -> &'static str {
        if matches!(self.config_context_length, Some(pin) if pin > 0 && pin == self.context_limit) {
            "pinned"
        } else if self.context_window_fallback {
            "fallback"
        } else {
            ""
        }
    }

    /// Display suffix for the window marker.
    #[must_use]
    pub fn agent_context_suffix(&self) -> &'static str {
        match self.agent_context_marker() {
            "pinned" => " (pinned)",
            "fallback" => " (fallback)",
            _ => "",
        }
    }

    /// Effective compaction trigger.
    #[must_use]
    pub const fn threshold_tokens(&self) -> u64 {
        self.threshold_tokens
    }

    /// Effective compaction threshold ratio.
    #[must_use]
    pub const fn threshold_ratio(&self) -> f64 {
        self.threshold_ratio
    }

    /// Unclamped occupancy ratio used for telemetry.
    #[must_use]
    pub const fn fill_pct(&self) -> f64 {
        self.fill_pct
    }

    /// Session compaction count retained without a current reading.
    #[must_use]
    pub const fn compression_count(&self) -> u64 {
        self.compression_count
    }

    /// Effective route strategy.
    #[must_use]
    pub const fn strategy(&self) -> CompactionStrategy {
        self.strategy
    }

    /// Effective active compaction mode.
    #[must_use]
    pub const fn active_mode(&self) -> CompactionMode {
        self.active_mode
    }

    /// Live model name.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Effective fallback label, if a fallback was used.
    #[must_use]
    pub fn fallback_label(&self) -> Option<&str> {
        self.fallback_label.as_deref()
    }

    /// Last manual compression outcome.
    #[must_use]
    pub const fn last_outcome(&self) -> &ManualCompressionOutcome {
        &self.last_outcome
    }

    /// Provenance of the current occupancy reading.
    #[must_use]
    pub const fn source(&self) -> ContextSource {
        self.source
    }

    /// Whether a checkpoint invalidated the provider usage ledger.
    #[must_use]
    pub const fn awaiting_real_usage(&self) -> bool {
        self.awaiting_real_usage
    }

    /// Last measured savings percentage, present only after a committed compaction.
    #[must_use]
    pub const fn last_savings_pct(&self) -> Option<f64> {
        self.last_savings_pct
    }

    /// Current category accounting, including while awaiting fresh usage.
    #[must_use]
    pub const fn breakdown(&self) -> &ContextBreakdown {
        &self.breakdown
    }

    /// Whether a current occupancy figure exists against a known window.
    #[must_use]
    pub const fn has_reading(&self) -> bool {
        self.prompt_tokens > 0 && self.context_limit > 0 && !self.awaiting_real_usage
    }

    /// Occupancy drawn by meters, clamped for estimate drift above the window.
    #[must_use]
    pub fn used_tokens(&self) -> u64 {
        if self.context_limit > 0 {
            self.prompt_tokens.min(self.context_limit)
        } else {
            self.prompt_tokens
        }
    }

    /// Whole display percent clamped to `0..=100`, using round-half-to-even.
    #[must_use]
    pub fn percent(&self) -> u8 {
        if self.context_limit == 0 {
            return 0;
        }
        let percent = round_ratio_half_even(
            u128::from(self.used_tokens()) * 100,
            u128::from(self.context_limit),
        )
        .min(100);
        u8::try_from(percent).unwrap_or(100)
    }

    /// Whether local estimation contributed to the reading.
    #[must_use]
    pub const fn estimated(&self) -> bool {
        self.source.is_estimated()
    }

    /// Tokens left before the trigger, or zero at or past the trigger.
    #[must_use]
    pub fn headroom_tokens(&self) -> u64 {
        if self.threshold_tokens > 0 {
            self.threshold_tokens.saturating_sub(self.used_tokens())
        } else {
            0
        }
    }

    /// Typed usage fields, omitted entirely without a current reading.
    #[must_use]
    pub fn usage_fields(&self) -> Option<ContextUsage> {
        if !self.has_reading() {
            return None;
        }
        Some(ContextUsage {
            used_tokens: self.used_tokens(),
            context_limit: self.context_limit,
            percent: self.percent(),
            source: self.source,
            estimated: self.estimated(),
        })
    }
}

#[allow(clippy::cast_precision_loss)]
fn token_ratio(tokens: u64, limit: u64) -> f64 {
    if limit == 0 {
        0.0
    } else {
        tokens as f64 / limit as f64
    }
}

fn round_ratio_half_even(numerator: u128, denominator: u128) -> u128 {
    let quotient = numerator / denominator;
    let doubled_remainder = (numerator % denominator) * 2;
    if doubled_remainder > denominator || (doubled_remainder == denominator && quotient % 2 == 1) {
        quotient + 1
    } else {
        quotient
    }
}

fn normalized_label(label: Option<&str>) -> Option<String> {
    label
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

/// The common usage payload sent by status and gateway session views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextUsage {
    /// Clamped current occupancy.
    pub used_tokens: u64,
    /// Context window size.
    pub context_limit: u64,
    /// Whole occupancy percent.
    pub percent: u8,
    /// Occupancy provenance.
    pub source: ContextSource,
    /// Whether local estimation contributed.
    pub estimated: bool,
}

/// Surface on which a [`ContextSnapshot`] is displayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextSurface {
    /// The `/status` response.
    Status,
    /// The full `/context` response.
    Context,
    /// The CLI status bar.
    StatusBar,
    /// TUI and messaging gateway session information.
    GatewaySession,
}

/// One formatted view over the shared immutable snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceView {
    surface: ContextSurface,
    snapshot: Arc<ContextSnapshot>,
}

impl SurfaceView {
    fn new(surface: ContextSurface, snapshot: Arc<ContextSnapshot>) -> Self {
        Self { surface, snapshot }
    }

    /// Surface this view was built for.
    #[must_use]
    pub const fn surface(&self) -> ContextSurface {
        self.surface
    }

    /// Shared snapshot backing this view.
    #[must_use]
    pub fn snapshot(&self) -> &ContextSnapshot {
        &self.snapshot
    }

    /// Current usage, absent while the post-compaction reading is awaited.
    #[must_use]
    pub fn usage(&self) -> Option<ContextUsage> {
        self.snapshot.usage_fields()
    }

    /// Post-compaction category breakdown retained without a gauge.
    #[must_use]
    pub fn breakdown(&self) -> &ContextBreakdown {
        self.snapshot.breakdown()
    }

    /// Render deterministic text with the same facts on every surface.
    #[must_use]
    pub fn render(&self) -> String {
        let snapshot = self.snapshot();
        let mut lines = vec![match self.usage() {
            Some(usage) => format!(
                "Context: {} / {} ({}%{})",
                usage.used_tokens,
                usage.context_limit,
                usage.percent,
                if usage.estimated { ", estimated" } else { "" }
            ),
            None if snapshot.awaiting_real_usage() => {
                "Context: awaiting provider usage after compaction".to_owned()
            }
            None => "Context: no current usage reading".to_owned(),
        }];
        lines.push(format!("Model: {}", snapshot.model()));
        lines.push(format!(
            "Window: {} tokens{}",
            snapshot.context_limit(),
            snapshot.agent_context_suffix()
        ));
        lines.push(format!("Compressions: {}", snapshot.compression_count()));
        if snapshot.compression_count() > 0
            && let Some(percent) = snapshot.last_savings_pct()
        {
            lines.push(format!("Last savings: {percent:.1}%"));
        }
        if let Some(label) = snapshot.fallback_label() {
            lines.push(format!("Fallback: {label}"));
        }
        self.push_surface_details(&mut lines);
        lines.join("\n")
    }

    fn push_surface_details(&self, lines: &mut Vec<String>) {
        let snapshot = self.snapshot();
        if self.surface == ContextSurface::StatusBar {
            lines.push(format!("Mode: {}", snapshot.strategy().as_str()));
            return;
        }
        if self.surface != ContextSurface::Context {
            return;
        }
        if !snapshot.awaiting_real_usage() {
            lines.push(format!(
                "Estimated context: {} tokens",
                self.breakdown().total()
            ));
        }
        lines.push(format!(
            "Breakdown: system {}, rules {}, skills {}, tools {}, memory {}, messages {}",
            self.breakdown().system_prompt,
            self.breakdown().rules,
            self.breakdown().skills,
            self.breakdown().tools,
            self.breakdown().memory,
            self.breakdown().messages
        ));
        if !snapshot.awaiting_real_usage() && snapshot.threshold_tokens() > 0 {
            lines.push(format!(
                "Auto-compresses at {} tokens ({}%): {} tokens headroom",
                snapshot.threshold_tokens(),
                format_threshold_percent(snapshot.threshold_ratio()),
                snapshot.headroom_tokens()
            ));
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn format_threshold_percent(ratio: f64) -> u64 {
    (ratio * 100.0).round_ties_even().clamp(0.0, 100.0) as u64
}

/// Coherent plan and snapshot generation read from a [`CompactionHost`].
#[derive(Debug, Clone)]
pub struct HostViews {
    plan: Arc<RouteCompactionPlan>,
    snapshot: Arc<ContextSnapshot>,
}

impl HostViews {
    fn new(plan: Arc<RouteCompactionPlan>, snapshot: Arc<ContextSnapshot>) -> Self {
        Self { plan, snapshot }
    }

    /// Plan handle for this generation.
    #[must_use]
    pub fn plan_handle(&self) -> Arc<RouteCompactionPlan> {
        Arc::clone(&self.plan)
    }

    /// Snapshot handle shared by all four view builders.
    #[must_use]
    pub fn snapshot_handle(&self) -> Arc<ContextSnapshot> {
        Arc::clone(&self.snapshot)
    }

    /// Effective route plan.
    #[must_use]
    pub fn plan(&self) -> &RouteCompactionPlan {
        &self.plan
    }

    /// Effective immutable context snapshot.
    #[must_use]
    pub fn snapshot(&self) -> &ContextSnapshot {
        &self.snapshot
    }

    /// Build `/status` from the shared snapshot.
    #[must_use]
    pub fn status(&self) -> SurfaceView {
        SurfaceView::new(ContextSurface::Status, self.snapshot_handle())
    }

    /// Build full `/context` from the shared snapshot.
    #[must_use]
    pub fn context(&self) -> SurfaceView {
        SurfaceView::new(ContextSurface::Context, self.snapshot_handle())
    }

    /// Build the status bar from the shared snapshot.
    #[must_use]
    pub fn status_bar(&self) -> SurfaceView {
        SurfaceView::new(ContextSurface::StatusBar, self.snapshot_handle())
    }

    /// Build gateway session information from the shared snapshot.
    #[must_use]
    pub fn gateway_session(&self) -> SurfaceView {
        SurfaceView::new(ContextSurface::GatewaySession, self.snapshot_handle())
    }
}

/// Checkpoint token binding one attempt to one session, turn, and sequence.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointToken {
    session_id: String,
    turn_id: u64,
    checkpoint_id: u64,
}

impl CheckpointToken {
    /// Session whose post-checkpoint usage this token authorizes.
    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Monotonic turn identifier captured at checkpoint start.
    #[must_use]
    pub const fn turn_id(&self) -> u64 {
        self.turn_id
    }

    /// Monotonic checkpoint identifier captured at checkpoint start.
    #[must_use]
    pub const fn checkpoint_id(&self) -> u64 {
        self.checkpoint_id
    }
}

/// A checkpoint transition could not be admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointError {
    /// Another checkpoint is still running in this turn.
    InProgress,
    /// The token is late, belongs to another turn, or was already settled.
    Stale,
    /// Monotonic turn or checkpoint identifiers were exhausted.
    Exhausted,
}

impl Display for CheckpointError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InProgress => {
                formatter.write_str("a compaction checkpoint is already in progress")
            }
            Self::Stale => {
                formatter.write_str("the compaction checkpoint acknowledgement is stale")
            }
            Self::Exhausted => {
                formatter.write_str("compaction checkpoint identifiers are exhausted")
            }
        }
    }
}

impl Error for CheckpointError {}

/// Turn-scoped guard against concurrent checkpoints and late acknowledgements.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CheckpointGuard {
    turn_id: u64,
    checkpoint_id: u64,
    active: Option<CheckpointToken>,
}

impl CheckpointGuard {
    /// Construct a guard with initial turn zero and no active checkpoint.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            turn_id: 0,
            checkpoint_id: 0,
            active: None,
        }
    }

    /// Advance to a new turn, invalidating every older checkpoint token.
    pub fn start_turn(&mut self) -> Result<u64, CheckpointError> {
        self.turn_id = self
            .turn_id
            .checked_add(1)
            .ok_or(CheckpointError::Exhausted)?;
        self.active = None;
        Ok(self.turn_id)
    }

    /// Begin one checkpoint, refusing overlap in the current turn.
    pub fn start_checkpoint(
        &mut self,
        session_id: impl Into<String>,
    ) -> Result<CheckpointToken, CheckpointError> {
        if self.active.is_some() {
            return Err(CheckpointError::InProgress);
        }
        self.checkpoint_id = self
            .checkpoint_id
            .checked_add(1)
            .ok_or(CheckpointError::Exhausted)?;
        let token = CheckpointToken {
            session_id: session_id.into(),
            turn_id: self.turn_id,
            checkpoint_id: self.checkpoint_id,
        };
        self.active = Some(token.clone());
        Ok(token)
    }

    /// Settle only the exact active token; all other tokens are stale.
    pub fn complete(&mut self, token: &CheckpointToken) -> Result<(), CheckpointError> {
        if self.active.as_ref() != Some(token) {
            return Err(CheckpointError::Stale);
        }
        self.active = None;
        Ok(())
    }

    /// Whether a checkpoint is currently active.
    #[must_use]
    pub const fn in_progress(&self) -> bool {
        self.active.is_some()
    }

    /// Current monotonic turn identifier.
    #[must_use]
    pub const fn turn_id(&self) -> u64 {
        self.turn_id
    }
}

#[derive(Debug)]
struct HostState {
    plan: Arc<RouteCompactionPlan>,
    snapshot: Arc<ContextSnapshot>,
    facts: CompactionFacts,
    accounting: ContextAccounting,
    checkpoints: CheckpointGuard,
    current_session_id: Option<String>,
    usage_checkpoint: Option<CheckpointToken>,
}

/// Atomic owner of route configuration, compaction facts, and checkpoints.
#[derive(Debug)]
pub struct CompactionHost {
    state: RwLock<HostState>,
}

impl CompactionHost {
    /// Construct a host with no hosted knob overrides.
    pub fn new(
        config: &CompactionConfig,
        facts: CompactionFacts,
        accounting: ContextAccounting,
    ) -> Result<Self, ConfigError> {
        Self::with_hosted_knobs(config, &HostedCompactionKnobs::absent(), facts, accounting)
    }

    /// Construct a host from one coherent configuration and hosted-knob read.
    pub fn with_hosted_knobs(
        config: &CompactionConfig,
        hosted: &HostedCompactionKnobs,
        facts: CompactionFacts,
        accounting: ContextAccounting,
    ) -> Result<Self, ConfigError> {
        let plan = Arc::new(RouteCompactionPlan::from_config(config, hosted)?);
        let snapshot = Arc::new(ContextSnapshot::from_facts(&facts, &accounting, &plan));
        Ok(Self {
            state: RwLock::new(HostState {
                plan,
                snapshot,
                facts,
                accounting,
                checkpoints: CheckpointGuard::new(),
                current_session_id: None,
                usage_checkpoint: None,
            }),
        })
    }

    /// Read one coherent plan and snapshot generation.
    #[must_use]
    pub fn host_views(&self) -> HostViews {
        let state = read_state(&self.state);
        HostViews::new(Arc::clone(&state.plan), Arc::clone(&state.snapshot))
    }

    /// Atomically replace all live configuration and hosted knobs.
    ///
    /// There is no threshold, summary-floor, or mode cache outside this state.
    /// Validation failure leaves the previous generation untouched.
    pub fn apply_config(
        &self,
        config: &CompactionConfig,
        hosted: &HostedCompactionKnobs,
    ) -> Result<HostViews, ConfigError> {
        let mut state = write_state(&self.state);
        let plan = Arc::new(RouteCompactionPlan::from_config(config, hosted)?);
        let snapshot = Arc::new(ContextSnapshot::from_facts(
            &state.facts,
            &state.accounting,
            &plan,
        ));
        state.plan = plan;
        state.snapshot = snapshot;
        Ok(HostViews::new(
            Arc::clone(&state.plan),
            Arc::clone(&state.snapshot),
        ))
    }

    /// Install provider usage only for the latest completed checkpoint generation.
    pub fn record_provider_usage(
        &self,
        token: &CheckpointToken,
        tokens: u64,
        breakdown: ContextBreakdown,
    ) -> Result<HostViews, CheckpointError> {
        let mut state = write_state(&self.state);
        if state.usage_checkpoint.as_ref() != Some(token) {
            return Err(CheckpointError::Stale);
        }
        state.facts.context_tokens = tokens;
        state.facts.awaiting_real_usage = false;
        state.accounting = ContextAccounting::new(breakdown, ContextSource::ProviderUsage);
        state.snapshot = Arc::new(ContextSnapshot::from_facts(
            &state.facts,
            &state.accounting,
            &state.plan,
        ));
        Ok(HostViews::new(
            Arc::clone(&state.plan),
            Arc::clone(&state.snapshot),
        ))
    }

    /// Install provider usage identified by the current session and turn.
    ///
    /// This recovery path never accepts a checkpoint token, so advancing the turn
    /// permanently invalidates late token-based acknowledgements.
    pub fn record_turn_provider_usage(
        &self,
        session_id: &str,
        turn_id: u64,
        context_tokens: u64,
        breakdown: ContextBreakdown,
    ) -> Result<HostViews, CheckpointError> {
        let mut state = write_state(&self.state);
        if state.current_session_id.as_deref() != Some(session_id)
            || state.checkpoints.turn_id() != turn_id
        {
            return Err(CheckpointError::Stale);
        }
        state.facts.context_tokens = context_tokens;
        state.facts.awaiting_real_usage = false;
        state.usage_checkpoint = None;
        state.accounting = ContextAccounting::new(breakdown, ContextSource::ProviderUsage);
        state.snapshot = Arc::new(ContextSnapshot::from_facts(
            &state.facts,
            &state.accounting,
            &state.plan,
        ));
        Ok(HostViews::new(
            Arc::clone(&state.plan),
            Arc::clone(&state.snapshot),
        ))
    }

    /// Advance the turn guarded by this host.
    pub fn start_turn(&self) -> Result<u64, CheckpointError> {
        let mut state = write_state(&self.state);
        let turn = state.checkpoints.start_turn()?;
        state.usage_checkpoint = None;
        Ok(turn)
    }

    /// Discard a pending usage wait without accepting a checkpoint acknowledgement.
    ///
    /// Zero context tokens represent no current reading, and no old checkpoint can
    /// subsequently authorize provider usage.
    #[must_use]
    pub fn discard_pending_awaiting_usage(&self) -> HostViews {
        let mut state = write_state(&self.state);
        state.facts.awaiting_real_usage = false;
        state.facts.context_tokens = 0;
        state.usage_checkpoint = None;
        state.snapshot = Arc::new(ContextSnapshot::from_facts(
            &state.facts,
            &state.accounting,
            &state.plan,
        ));
        HostViews::new(Arc::clone(&state.plan), Arc::clone(&state.snapshot))
    }

    /// Start a guarded checkpoint in the current turn and session.
    ///
    /// Usage authorization remains cleared until `complete_checkpoint` commits. If
    /// a later `start_turn` invalidates that token, `record_turn_provider_usage`
    /// restores liveness only for the retained session and current turn, while
    /// `record_provider_usage` continues rejecting every old `CheckpointToken`.
    pub fn start_checkpoint(
        &self,
        session_id: impl Into<String>,
    ) -> Result<CheckpointToken, CheckpointError> {
        let mut state = write_state(&self.state);
        let session_id = session_id.into();
        let token = state.checkpoints.start_checkpoint(session_id.clone())?;
        state.current_session_id = Some(session_id);
        state.usage_checkpoint = None;
        Ok(token)
    }

    /// Commit post-compaction facts only for the current checkpoint token.
    ///
    /// A late or overlapping acknowledgement cannot replace newer turn state.
    pub fn complete_checkpoint(
        &self,
        token: &CheckpointToken,
        mut facts: CompactionFacts,
        accounting: ContextAccounting,
    ) -> Result<HostViews, CheckpointError> {
        let mut state = write_state(&self.state);
        state.checkpoints.complete(token)?;
        facts.awaiting_real_usage = true;
        state.facts = facts;
        state.accounting = accounting;
        state.usage_checkpoint = Some(token.clone());
        state.snapshot = Arc::new(ContextSnapshot::from_facts(
            &state.facts,
            &state.accounting,
            &state.plan,
        ));
        Ok(HostViews::new(
            Arc::clone(&state.plan),
            Arc::clone(&state.snapshot),
        ))
    }
}

fn read_state<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    match lock.read() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn write_state<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    match lock.write() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Machine-readable kind of a manual `/compress` result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManualCompressionKind {
    /// A local or provider-native compaction committed.
    Compressed,
    /// Current usage has not reached the configured trigger.
    BelowThreshold,
    /// Another manual or automatic compaction owns the session.
    InProgress,
    /// Policy or feasibility refused the candidate.
    Refused,
    /// Nothing changed, including an ordinary abort.
    Noop,
    /// A retryable compression failure occurred.
    FailedTransient,
    /// A permanent compression failure occurred.
    FailedFatal,
}

/// Reason manual compression was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManualRefusalReason {
    /// The candidate would use more tokens than it replaced.
    WouldGrow,
    /// Data policy prevents this compaction route.
    DataPolicy,
    /// The route requires a checkpoint first.
    CheckpointRequired,
    /// Compression is disabled on this route.
    Disabled,
}

impl ManualRefusalReason {
    /// Stable reason code shared by CLI and gateways.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WouldGrow => "summary would grow the context",
            Self::DataPolicy => "provider data policy",
            Self::CheckpointRequired => "checkpoint required",
            Self::Disabled => "compression disabled",
        }
    }
}

/// Reason a manual compression made no change.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ManualNoopReason {
    /// No manual attempt has run yet.
    #[default]
    NotRequested,
    /// Before and after transcripts were identical.
    Unchanged,
    /// The compressor aborted without committing a candidate.
    Aborted,
}

/// Gateway lifecycle status for a manual attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManualStatusKind {
    /// Work is currently running.
    Compacting,
    /// One terminal edge closes the lifecycle.
    Compacted,
}

impl ManualStatusKind {
    /// Stable `status.update` kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compacting => "compacting",
            Self::Compacted => "compacted",
        }
    }
}

/// One precise compaction lifecycle edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionEventKind {
    /// Work is currently running.
    Compacting,
    /// A compaction committed.
    Compacted,
    /// Work was deferred.
    Deferred,
    /// Nothing was committed.
    Skipped,
    /// The attempt failed.
    Failed,
}

impl CompactionEventKind {
    /// Stable event name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compacting => "compacting",
            Self::Compacted => "compacted",
            Self::Deferred => "deferred",
            Self::Skipped => "skipped",
            Self::Failed => "failed",
        }
    }

    /// Viewer lifecycle status; every terminal event closes as `compacted`.
    #[must_use]
    pub const fn status_kind(self) -> ManualStatusKind {
        if matches!(self, Self::Compacting) {
            ManualStatusKind::Compacting
        } else {
            ManualStatusKind::Compacted
        }
    }
}

/// One lifecycle event, including its precise token accounting and timestamp.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionEvent {
    /// Precise event kind.
    pub kind: CompactionEventKind,
    /// Compression route or trigger mode.
    pub mode: String,
    /// Machine- or provider-supplied reason, before UI redaction.
    pub reason: String,
    /// Tokens before a measured commit.
    pub before_tokens: Option<u64>,
    /// Tokens after a measured commit.
    pub after_tokens: Option<u64>,
    /// Event timestamp in seconds.
    pub timestamp: f64,
}

impl CompactionEvent {
    /// Build the viewer status payload for this edge.
    #[must_use]
    pub fn status_kind(&self) -> ManualStatusKind {
        self.kind.status_kind()
    }

    /// Build the exact two-field `status.update` payload.
    #[must_use]
    pub fn status_update(&self, text: impl Into<String>) -> ManualStatusPayload {
        ManualStatusPayload {
            kind: self.status_kind(),
            text: text.into(),
        }
    }
}

/// Exact payload accepted by manual-status viewers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManualStatusPayload {
    /// Viewer lifecycle kind.
    pub kind: ManualStatusKind,
    /// Nonempty status text.
    pub text: String,
}

/// One closing manual-compression outcome shared by every frontend.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct ManualCompressionOutcome {
    kind: ManualCompressionKind,
    before_tokens: Option<u64>,
    after_tokens: Option<u64>,
    compression_count: Option<u64>,
    native: bool,
    refusal: Option<ManualRefusalReason>,
    noop_reason: Option<ManualNoopReason>,
    fallback_used: bool,
    dropped_count: Option<u64>,
    aborted: bool,
    refused_would_grow: bool,
    aux_fallback_model: Option<String>,
    aux_fallback_error: Option<String>,
    failure_text: Option<String>,
}

impl ManualCompressionOutcome {
    fn new(kind: ManualCompressionKind) -> Self {
        Self {
            kind,
            before_tokens: None,
            after_tokens: None,
            compression_count: None,
            native: false,
            refusal: None,
            noop_reason: None,
            fallback_used: false,
            dropped_count: None,
            aborted: false,
            refused_would_grow: false,
            aux_fallback_model: None,
            aux_fallback_error: None,
            failure_text: None,
        }
    }

    /// Construct a committed local compaction with optional token accounting.
    #[must_use]
    pub const fn compressed(before_tokens: Option<u64>, after_tokens: Option<u64>) -> Self {
        Self {
            kind: ManualCompressionKind::Compressed,
            before_tokens,
            after_tokens,
            compression_count: None,
            native: false,
            refusal: None,
            noop_reason: None,
            fallback_used: false,
            dropped_count: None,
            aborted: false,
            refused_would_grow: false,
            aux_fallback_model: None,
            aux_fallback_error: None,
            failure_text: None,
        }
    }

    /// Construct a provider-native commit without quoting local token savings.
    #[must_use]
    pub fn native_compressed() -> Self {
        Self {
            native: true,
            ..Self::compressed(None, None)
        }
    }

    /// Construct a below-threshold refusal to start work.
    #[must_use]
    pub fn below_threshold() -> Self {
        Self::new(ManualCompressionKind::BelowThreshold)
    }

    /// Construct feedback for an already-running compaction.
    #[must_use]
    pub fn in_progress() -> Self {
        Self::new(ManualCompressionKind::InProgress)
    }

    /// Construct a policy or feasibility refusal.
    #[must_use]
    pub fn refused(reason: ManualRefusalReason) -> Self {
        Self {
            refused_would_grow: reason == ManualRefusalReason::WouldGrow,
            refusal: Some(reason),
            ..Self::new(ManualCompressionKind::Refused)
        }
    }

    /// Construct a no-change result.
    #[must_use]
    pub fn noop(reason: ManualNoopReason) -> Self {
        Self {
            aborted: reason == ManualNoopReason::Aborted,
            noop_reason: Some(reason),
            ..Self::new(ManualCompressionKind::Noop)
        }
    }

    /// Construct the transient failure produced by a rolled-back history save.
    #[must_use]
    pub fn save_failed() -> Self {
        Self::failed(
            ManualCompressionKind::FailedTransient,
            "could not save history",
        )
    }

    /// Construct a transient or fatal failure with its unredacted provider detail.
    #[must_use]
    pub fn failed(kind: ManualCompressionKind, detail: impl Into<String>) -> Self {
        let normalized_kind = match kind {
            ManualCompressionKind::FailedFatal => ManualCompressionKind::FailedFatal,
            _ => ManualCompressionKind::FailedTransient,
        };
        let detail = detail.into();
        Self {
            failure_text: normalized_label(Some(&detail)),
            ..Self::new(normalized_kind)
        }
    }

    fn with_attempt_metadata(mut self, summary: &ManualAttemptSummary) -> Self {
        self.compression_count = summary.count_after;
        self.fallback_used = summary.fallback_used;
        self.dropped_count = summary.dropped_count;
        self.aux_fallback_model = normalized_label(summary.aux_fallback_model.as_deref());
        self.aux_fallback_error = normalized_label(summary.aux_fallback_error.as_deref());
        if self.failure_text.is_none() {
            self.failure_text = normalized_label(summary.failure.as_deref());
        }
        self
    }

    /// Machine-readable outcome kind.
    #[must_use]
    pub const fn kind(&self) -> ManualCompressionKind {
        self.kind
    }

    /// Before-token count, present only for measured local commits.
    #[must_use]
    pub const fn before_tokens(&self) -> Option<u64> {
        self.before_tokens
    }

    /// After-token count, present only for measured local commits.
    #[must_use]
    pub const fn after_tokens(&self) -> Option<u64> {
        self.after_tokens
    }

    /// Engine compression count after this attempt, when measured.
    #[must_use]
    pub const fn compression_count(&self) -> Option<u64> {
        self.compression_count
    }

    /// Whether the provider committed natively.
    #[must_use]
    pub const fn native(&self) -> bool {
        self.native
    }

    /// Refusal reason when the kind is [`ManualCompressionKind::Refused`].
    #[must_use]
    pub const fn refusal(&self) -> Option<ManualRefusalReason> {
        self.refusal
    }

    /// Whether a static fallback replaced a failed summary.
    #[must_use]
    pub const fn fallback_used(&self) -> bool {
        self.fallback_used
    }

    /// Rows removed by the fallback, when measured.
    #[must_use]
    pub const fn dropped_count(&self) -> Option<u64> {
        self.dropped_count
    }

    /// Whether the compressor aborted without committing its candidate.
    #[must_use]
    pub const fn aborted(&self) -> bool {
        self.aborted
    }

    /// Whether the anti-growth guard refused the candidate.
    #[must_use]
    pub const fn refused_would_grow(&self) -> bool {
        self.refused_would_grow
    }

    /// Auxiliary model that failed before fallback to the main model.
    #[must_use]
    pub fn aux_fallback_model(&self) -> Option<&str> {
        self.aux_fallback_model.as_deref()
    }

    /// Auxiliary model failure as recorded, before UI redaction.
    #[must_use]
    pub fn aux_fallback_error(&self) -> Option<&str> {
        self.aux_fallback_error.as_deref()
    }

    /// Provider failure as recorded, before UI redaction.
    #[must_use]
    pub fn failure_text(&self) -> Option<&str> {
        self.failure_text.as_deref()
    }

    /// Whether this outcome represents a failure.
    #[must_use]
    pub const fn is_error(&self) -> bool {
        matches!(
            self.kind,
            ManualCompressionKind::FailedTransient | ManualCompressionKind::FailedFatal
        )
    }

    /// Terminal event kind for this outcome.
    #[must_use]
    pub const fn event_kind(&self) -> CompactionEventKind {
        match self.kind {
            ManualCompressionKind::Compressed => CompactionEventKind::Compacted,
            ManualCompressionKind::BelowThreshold
            | ManualCompressionKind::InProgress
            | ManualCompressionKind::Refused
            | ManualCompressionKind::Noop => CompactionEventKind::Skipped,
            ManualCompressionKind::FailedTransient | ManualCompressionKind::FailedFatal => {
                CompactionEventKind::Failed
            }
        }
    }

    /// Lifecycle status emitted for this outcome; lock skips are terminal too.
    #[must_use]
    pub const fn status_kind(&self) -> ManualStatusKind {
        self.event_kind().status_kind()
    }

    /// One canonical user-facing notice with provider text forcibly redacted.
    #[must_use]
    pub fn notice(&self) -> String {
        let mut notice = match self.kind {
            ManualCompressionKind::Compressed if self.native => {
                "Compressed on the provider; local token savings are unavailable".to_owned()
            }
            ManualCompressionKind::Compressed => match (self.before_tokens, self.after_tokens) {
                (Some(before), Some(after)) => {
                    format!("Compressed context: {before} -> {after} tokens")
                }
                _ => "Compressed context".to_owned(),
            },
            ManualCompressionKind::BelowThreshold => {
                "Compression not needed: context is below the threshold".to_owned()
            }
            ManualCompressionKind::InProgress => "Compression is already in progress".to_owned(),
            ManualCompressionKind::Refused => format!(
                "Compression refused: {}",
                self.refusal
                    .map_or("candidate not accepted", ManualRefusalReason::as_str)
            ),
            ManualCompressionKind::Noop => match self.noop_reason {
                Some(ManualNoopReason::Aborted) => "Compression aborted without changes".to_owned(),
                _ => "Compression made no changes".to_owned(),
            },
            ManualCompressionKind::FailedTransient
                if self.failure_text.as_deref() == Some("could not save history") =>
            {
                "Compression failed: could not save history".to_owned()
            }
            ManualCompressionKind::FailedTransient => {
                format_failure("Compression failed temporarily", self.failure_text())
            }
            ManualCompressionKind::FailedFatal => {
                format_failure("Compression failed", self.failure_text())
            }
        };
        let mut notes = Vec::new();
        if !self.is_error()
            && let Some(detail) = self.failure_text()
        {
            notes.push(format!(" Reason: {}", redact_failure_text(detail)));
        }
        if self.fallback_used
            && let Some(count) = self.dropped_count
        {
            notes.push(format!(" Static fallback dropped {count} messages."));
        }
        if let Some(model) = self.aux_fallback_model() {
            notes.push(format!(
                " Auxiliary model {model} failed; used the main model."
            ));
        }
        if let Some(error) = self.aux_fallback_error() {
            notes.push(format!(
                " Auxiliary model error: {}.",
                redact_failure_text(error)
            ));
        }
        notice.push_str(&notes.concat());
        notice
    }

    /// CLI notice, identical to every other frontend.
    #[must_use]
    pub fn cli_notice(&self) -> String {
        self.notice()
    }

    /// TUI gateway notice, identical to every other frontend.
    #[must_use]
    pub fn tui_gateway_notice(&self) -> String {
        self.notice()
    }

    /// Messaging gateway notice, identical to every other frontend.
    #[must_use]
    pub fn messaging_gateway_notice(&self) -> String {
        self.notice()
    }
}

impl Default for ManualCompressionOutcome {
    fn default() -> Self {
        Self::noop(ManualNoopReason::NotRequested)
    }
}

fn format_failure(prefix: &str, detail: Option<&str>) -> String {
    detail.map_or_else(
        || prefix.to_owned(),
        |reason| format!("{prefix}: {}", redact_failure_text(reason)),
    )
}

fn starts_with_ascii_case_insensitive(text: &str, prefix: &str) -> bool {
    text.get(..prefix.len())
        .is_some_and(|candidate| candidate.eq_ignore_ascii_case(prefix))
}

fn contains_ascii_case_insensitive(text: &str, needle: &str) -> bool {
    text.as_bytes()
        .windows(needle.len())
        .any(|candidate| candidate.eq_ignore_ascii_case(needle.as_bytes()))
}

fn secret_token_len(text: &str) -> usize {
    text.bytes()
        .take_while(|byte| {
            !byte.is_ascii_whitespace() && !matches!(byte, b'\'' | b'"' | b',' | b';' | b')' | b']')
        })
        .count()
}

fn secret_value_len(text: &str, through_line_end: bool) -> usize {
    if through_line_end {
        return text
            .bytes()
            .take_while(|byte| !matches!(byte, b'\r' | b'\n'))
            .count();
    }
    let Some(quote) = text.as_bytes().first().copied() else {
        return 0;
    };
    if matches!(quote, b'\'' | b'"') {
        return text.as_bytes()[1..]
            .iter()
            .position(|byte| *byte == quote)
            .map_or(text.len(), |index| index + 2);
    }
    secret_token_len(text)
}

fn auth_scheme_prefix_len(text: &str, scheme: &str) -> Option<usize> {
    if !starts_with_ascii_case_insensitive(text, scheme) {
        return None;
    }
    let whitespace = text
        .get(scheme.len()..)?
        .bytes()
        .take_while(u8::is_ascii_whitespace)
        .count();
    (whitespace > 0).then_some(scheme.len() + whitespace)
}

fn authorization_prefix_len(text: &str) -> Option<usize> {
    const HEADER: &str = "authorization";
    if !starts_with_ascii_case_insensitive(text, HEADER) {
        return None;
    }
    let space_len = text
        .get(HEADER.len()..)?
        .bytes()
        .take_while(u8::is_ascii_whitespace)
        .count();
    let separator = HEADER.len() + space_len;
    if text.as_bytes().get(separator) != Some(&b':') {
        return None;
    }
    let value_space_len = text
        .get(separator + 1..)?
        .bytes()
        .take_while(u8::is_ascii_whitespace)
        .count();
    let value_start = separator + 1 + value_space_len;
    let value = text.get(value_start..)?;
    let scheme_len = ["bearer", "basic"]
        .into_iter()
        .find_map(|scheme| auth_scheme_prefix_len(value, scheme))?;
    Some(value_start + scheme_len)
}

fn is_sensitive_key(key: &str) -> bool {
    const SENSITIVE_PARTS: [&str; 10] = [
        "password",
        "passphrase",
        "secret",
        "token",
        "credential",
        "cookie",
        "api_key",
        "api-key",
        "x-api-key",
        "access_key",
    ];
    SENSITIVE_PARTS
        .into_iter()
        .any(|part| contains_ascii_case_insensitive(key, part))
}

fn sensitive_assignment(text: &str) -> Option<(usize, bool)> {
    let key_len = text
        .bytes()
        .take_while(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        .count();
    let key = text.get(..key_len)?;
    if key_len == 0 || !is_sensitive_key(key) {
        return None;
    }
    let after_key = text.get(key_len..)?;
    let space_len = after_key
        .bytes()
        .take_while(u8::is_ascii_whitespace)
        .count();
    let separator = key_len + space_len;
    if !matches!(text.as_bytes().get(separator), Some(b'=' | b':')) {
        return None;
    }
    let value_space_len = text
        .get(separator + 1..)?
        .bytes()
        .take_while(u8::is_ascii_whitespace)
        .count();
    Some((
        separator + 1 + value_space_len,
        contains_ascii_case_insensitive(key, "cookie"),
    ))
}

fn url_userinfo_end(text: &str) -> Option<usize> {
    let remainder = text.get(3..)?;
    let authority_len = remainder
        .bytes()
        .take_while(|byte| !matches!(byte, b'/' | b'?' | b'#'))
        .count();
    let authority = remainder.get(..authority_len)?;
    let at = authority.rfind('@')?;
    authority.get(..at)?.contains(':').then_some(3 + at + 1)
}

fn redact_failure_text(text: &str) -> String {
    let mut redacted = String::with_capacity(text.len());
    let mut index = 0;
    while index < text.len() {
        let remaining = &text[index..];
        if starts_with_ascii_case_insensitive(remaining, "://")
            && let Some(end) = url_userinfo_end(remaining)
        {
            redacted.push_str("://[REDACTED]@");
            index += end;
            continue;
        }
        let auth_prefix_len = authorization_prefix_len(remaining)
            .or_else(|| auth_scheme_prefix_len(remaining, "bearer"))
            .or_else(|| auth_scheme_prefix_len(remaining, "basic"));
        if let Some(prefix_len) = auth_prefix_len {
            let token_len = secret_value_len(&remaining[prefix_len..], false);
            if token_len > 0 {
                redacted.push_str(&remaining[..prefix_len]);
                redacted.push_str("[REDACTED]");
                index += prefix_len + token_len;
                continue;
            }
        }
        if starts_with_ascii_case_insensitive(remaining, "sk-") {
            let token_len = secret_token_len(remaining);
            redacted.push_str("[REDACTED]");
            index += token_len;
            continue;
        }
        if let Some((prefix_len, through_line_end)) = sensitive_assignment(remaining) {
            let token_len = secret_value_len(&remaining[prefix_len..], through_line_end);
            if token_len > 0 {
                redacted.push_str(&remaining[..prefix_len]);
                redacted.push_str("[REDACTED]");
                index += prefix_len + token_len;
                continue;
            }
        }
        match remaining.chars().next() {
            Some(character) => {
                redacted.push(character);
                index += character.len_utf8();
            }
            None => break,
        }
    }
    redacted
}

/// Closing summary of an in-process or compute-host manual attempt.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct ManualAttemptSummary {
    /// History save failed and the candidate was rolled back.
    pub commit_failed: bool,
    /// Local before and after transcripts were unchanged.
    pub noop: bool,
    /// Compression aborted without a commit.
    pub aborted: bool,
    /// Engine compression count before the attempt.
    pub count_before: Option<u64>,
    /// Engine compression count after the attempt.
    pub count_after: Option<u64>,
    /// Local transcript tokens before the attempt.
    pub before_tokens: Option<u64>,
    /// Local transcript tokens after the attempt.
    pub after_tokens: Option<u64>,
    /// Explicit refusal reported by the compressor.
    pub refusal: Option<ManualRefusalReason>,
    /// Unredacted provider failure retained by the typed outcome.
    pub failure: Option<String>,
    /// Whether a static fallback replaced a failed summary.
    pub fallback_used: bool,
    /// Rows removed by the static fallback, when measured.
    pub dropped_count: Option<u64>,
    /// Auxiliary model that failed before using the main model.
    pub aux_fallback_model: Option<String>,
    /// Unredacted auxiliary model failure.
    pub aux_fallback_error: Option<String>,
    /// Whether the failure is permanent rather than retryable.
    pub fatal: bool,
}

/// Close one manual attempt with the same precedence on local and hosted paths.
#[must_use]
pub fn manual_compress_outcome(summary: &ManualAttemptSummary) -> ManualCompressionOutcome {
    let outcome = if summary.commit_failed {
        ManualCompressionOutcome::save_failed()
    } else if let Some(reason) = summary.refusal {
        ManualCompressionOutcome::refused(reason)
    } else if summary.aborted {
        ManualCompressionOutcome::noop(ManualNoopReason::Aborted)
    } else {
        let native = summary.noop
            && matches!(
                (summary.count_before, summary.count_after),
                (Some(before), Some(after)) if after > before
            );
        if native {
            ManualCompressionOutcome::native_compressed()
        } else if summary.noop {
            ManualCompressionOutcome::noop(ManualNoopReason::Unchanged)
        } else if let Some(detail) = summary
            .failure
            .as_deref()
            .filter(|_| !summary.fallback_used)
        {
            let kind = if summary.fatal {
                ManualCompressionKind::FailedFatal
            } else {
                ManualCompressionKind::FailedTransient
            };
            ManualCompressionOutcome::failed(kind, detail)
        } else {
            ManualCompressionOutcome::compressed(summary.before_tokens, summary.after_tokens)
        }
    };
    outcome.with_attempt_metadata(summary)
}

/// Build the terminal event for one outcome.
#[must_use]
pub fn compaction_event(
    outcome: &ManualCompressionOutcome,
    mode: impl Into<String>,
    timestamp: f64,
) -> CompactionEvent {
    let reason = outcome.failure_text().map_or_else(
        || {
            outcome.refusal().map_or_else(
                || {
                    if outcome.aborted() {
                        "aborted".to_owned()
                    } else {
                        String::new()
                    }
                },
                |reason| reason.as_str().to_owned(),
            )
        },
        str::to_owned,
    );
    CompactionEvent {
        kind: outcome.event_kind(),
        mode: mode.into(),
        reason,
        before_tokens: outcome.before_tokens(),
        after_tokens: outcome.after_tokens(),
        timestamp,
    }
}

/// Build the `compacting` status payload emitted on manual entry.
#[must_use]
pub fn manual_compacting_status(message_count: u64, timestamp: f64) -> ManualStatusPayload {
    let event = CompactionEvent {
        kind: CompactionEventKind::Compacting,
        mode: "manual".to_owned(),
        reason: String::new(),
        before_tokens: None,
        after_tokens: None,
        timestamp,
    };
    event.status_update(format!("⠋ compressing {message_count} messages…"))
}

/// Build the terminal `compacted` status payload for every manual outcome.
#[must_use]
pub fn manual_compaction_done_status(
    outcome: &ManualCompressionOutcome,
    timestamp: f64,
) -> ManualStatusPayload {
    compaction_event(outcome, "manual", timestamp).status_update(outcome.notice())
}

/// Admission decision for a manual `/compress` request.
#[derive(Debug)]
pub enum ManualCompressionStart {
    /// The caller owns this session until the RAII guard is dropped or finished.
    Ready(ManualCompressionGuard),
    /// Work did not start; deliver this outcome immediately.
    Rejected(ManualCompressionOutcome),
}

#[derive(Debug, Default)]
struct ManualCompressionGateInner {
    sessions: Mutex<BTreeSet<String>>,
}

fn lock_sessions<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    match lock.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Process-wide gate with independent busy state for each session.
#[derive(Debug, Clone, Default)]
pub struct ManualCompressionGate {
    inner: Arc<ManualCompressionGateInner>,
}

/// RAII ownership of one admitted session.
#[derive(Debug)]
pub struct ManualCompressionGuard {
    inner: Arc<ManualCompressionGateInner>,
    session_id: String,
}

impl ManualCompressionGuard {
    /// Session released by this guard.
    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Return the canonical outcome; dropping `self` releases the session.
    #[must_use]
    pub fn finish(self, summary: &ManualAttemptSummary) -> ManualCompressionOutcome {
        manual_compress_outcome(summary)
    }
}

impl Drop for ManualCompressionGuard {
    fn drop(&mut self) {
        let _ = lock_sessions(&self.inner.sessions).remove(&self.session_id);
    }
}

impl ManualCompressionGate {
    /// Construct an idle manual-compression gate.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Admit explicit forced work without a threshold check; gate only automatic checks.
    pub fn begin(
        &self,
        session_id: &str,
        snapshot: &ContextSnapshot,
        force: bool,
    ) -> ManualCompressionStart {
        let mut sessions = lock_sessions(&self.inner.sessions);
        if sessions.contains(session_id) {
            return ManualCompressionStart::Rejected(ManualCompressionOutcome::in_progress());
        }
        if !force {
            let usage = snapshot.usage_fields();
            let below_threshold = usage.is_none_or(|reading| {
                snapshot.threshold_tokens() == 0
                    || reading.used_tokens < snapshot.threshold_tokens()
            });
            if below_threshold {
                return ManualCompressionStart::Rejected(
                    ManualCompressionOutcome::below_threshold(),
                );
            }
        }
        let _ = sessions.insert(session_id.to_owned());
        drop(sessions);
        ManualCompressionStart::Ready(ManualCompressionGuard {
            inner: Arc::clone(&self.inner),
            session_id: session_id.to_owned(),
        })
    }

    /// Whether this session currently owns an active attempt.
    #[must_use]
    pub fn in_progress(&self, session_id: &str) -> bool {
        lock_sessions(&self.inner.sessions).contains(session_id)
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;

    use super::*;

    fn ok<T, E: Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("unexpected error: {error:?}"),
        }
    }

    fn test_plan(config: &CompactionConfig) -> RouteCompactionPlan {
        ok(RouteCompactionPlan::from_config(
            config,
            &HostedCompactionKnobs::absent(),
        ))
    }

    fn test_snapshot(
        facts: &CompactionFacts,
        accounting: &ContextAccounting,
        config: &CompactionConfig,
    ) -> ContextSnapshot {
        ContextSnapshot::from_facts(facts, accounting, &test_plan(config))
    }

    fn close_to(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 0.000_001,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn snapshot_is_the_single_source_for_all_surfaces() {
        let config = CompactionConfig {
            context_limit: 100_000,
            threshold_ratio: 0.5,
            ..CompactionConfig::default()
        };
        let mut facts = CompactionFacts::new("gpt-test", 75_000);
        facts.compression_count = 2;
        facts.fallback_label = Some("main-model".to_owned());
        facts.last_outcome = ManualCompressionOutcome::compressed(Some(90_000), Some(20_000));
        let accounting = ContextAccounting::new(
            ContextBreakdown::new(1_000, 200, 300, 400, 500, 73_600),
            ContextSource::LocalEstimate,
        );
        let host = ok(CompactionHost::new(&config, facts, accounting));
        let views = host.host_views();

        let status = views.status();
        let context = views.context();
        let status_bar = views.status_bar();
        let gateway = views.gateway_session();
        for surface in [&status, &context, &status_bar, &gateway] {
            let usage = surface.usage();
            assert!(usage.is_some());
            let Some(reading) = usage else { unreachable!() };
            assert_eq!(reading.used_tokens, 75_000);
            assert_eq!(reading.context_limit, 100_000);
            assert_eq!(reading.percent, 75);
            assert!(reading.estimated);
            assert_eq!(reading.source.as_str(), "local_estimate");
            assert_eq!(surface.snapshot().compression_count(), 2);
            assert_eq!(surface.snapshot().fallback_label(), Some("main-model"));
            assert_eq!(
                surface.snapshot().last_outcome().kind(),
                ManualCompressionKind::Compressed
            );
        }
        assert!(Arc::ptr_eq(&views.plan_handle(), &views.plan_handle()));
        assert_eq!(views.snapshot().used_tokens(), 75_000);
        assert_eq!(views.snapshot().headroom_tokens(), 0);
        close_to(views.snapshot().fill_pct(), 0.75);
        assert!(context.render().contains("Auto-compresses at 50000 tokens"));
    }

    #[test]
    fn snapshot_clamps_display_but_preserves_fill_ratio() {
        let config = CompactionConfig {
            context_limit: 100_000,
            ..CompactionConfig::default()
        };
        let snapshot = test_snapshot(
            &CompactionFacts::new("gpt-test", 150_000),
            &ContextAccounting::default(),
            &config,
        );
        assert_eq!(snapshot.prompt_tokens(), 150_000);
        assert_eq!(snapshot.used_tokens(), 100_000);
        assert_eq!(snapshot.percent(), 100);
        close_to(snapshot.fill_pct(), 1.5);
    }

    #[test]
    fn awaiting_usage_never_reconstructs_a_stale_gauge() {
        let config = CompactionConfig {
            context_limit: 200_000,
            ..CompactionConfig::default()
        };
        let mut facts = CompactionFacts::new("gpt-live", 180_000).with_savings(62.5);
        facts.awaiting_real_usage = true;
        facts.compression_count = 2;
        facts.fallback_label = Some("fallback-model".to_owned());
        let previous = ContextBreakdown::new(80_000, 20_000, 10_000, 30_000, 5_000, 35_000);
        let after = ContextBreakdown::new(200, 100, 150, 250, 50, 450);
        assert_eq!(previous.total(), 180_000);
        assert_eq!(after.total(), 1_200);
        let accounting = ContextAccounting::new(after, ContextSource::LocalEstimate);
        let host = ok(CompactionHost::new(&config, facts, accounting));
        let context = host.host_views().context();
        let snapshot = context.snapshot();

        assert!(snapshot.awaiting_real_usage());
        assert_eq!(snapshot.prompt_tokens(), 0);
        assert!(!snapshot.has_reading());
        assert!(snapshot.usage_fields().is_none());
        assert_eq!(snapshot.compression_count(), 2);
        assert_eq!(snapshot.context_limit(), 200_000);
        assert_eq!(snapshot.breakdown(), &after);
        let rendered = context.render();
        assert!(rendered.contains("awaiting provider usage after compaction"));
        assert!(rendered.contains("Model: gpt-live"));
        assert!(rendered.contains("Window: 200000 tokens"));
        assert!(rendered.contains("Compressions: 2"));
        assert!(rendered.contains("Last savings: 62.5%"));
        assert!(rendered.contains("Fallback: fallback-model"));
        assert!(!rendered.contains("Estimated context"));
        assert!(rendered.contains("Breakdown:"));
        assert!(!rendered.contains("180000"));
        assert!(!rendered.contains("Auto-compresses at"));
    }

    #[test]
    fn first_real_usage_after_checkpoint_restores_every_surface() {
        let config = CompactionConfig {
            context_limit: 200_000,
            ..CompactionConfig::default()
        };
        let host = ok(CompactionHost::new(
            &config,
            CompactionFacts::new("gpt-live", 180_000),
            ContextAccounting::default(),
        ));
        assert_eq!(ok(host.start_turn()), 1);
        let token = ok(host.start_checkpoint("session-a"));
        let mut facts = CompactionFacts::new("gpt-live", 0);
        facts.compression_count = 1;
        let committed = ok(host.complete_checkpoint(&token, facts, ContextAccounting::default()));
        assert!(committed.snapshot().awaiting_real_usage());
        let views = ok(host.record_provider_usage(
            &token,
            61_000,
            ContextBreakdown::new(100, 0, 0, 0, 0, 60_900),
        ));
        let snapshot = views.snapshot();
        assert!(!snapshot.awaiting_real_usage());
        assert_eq!(snapshot.prompt_tokens(), 61_000);
        assert_eq!(snapshot.headroom_tokens(), 39_000);
        assert_eq!(views.status().usage(), views.gateway_session().usage());
        let rendered = views.context().render();
        assert!(rendered.contains("Context: 61000 / 200000 (30%)"));
        assert!(rendered.contains("39000 tokens headroom"));
        assert_eq!(format_threshold_percent(1.0 / 8.0), 12);
    }

    #[test]
    fn current_turn_usage_recovers_liveness_without_reviving_old_tokens() {
        let config = CompactionConfig {
            context_limit: 200_000,
            ..CompactionConfig::default()
        };
        let host = ok(CompactionHost::new(
            &config,
            CompactionFacts::new("gpt-live", 180_000),
            ContextAccounting::default(),
        ));
        assert_eq!(ok(host.start_turn()), 1);
        let old_token = ok(host.start_checkpoint("session-a"));
        let mut facts = CompactionFacts::new("gpt-live", 0);
        facts.compression_count = 1;
        let committed =
            ok(host.complete_checkpoint(&old_token, facts, ContextAccounting::default()));
        assert!(committed.snapshot().awaiting_real_usage());
        assert_eq!(ok(host.start_turn()), 2);

        let stale =
            host.record_provider_usage(&old_token, 1, ContextBreakdown::new(1, 0, 0, 0, 0, 0));
        assert!(matches!(stale, Err(CheckpointError::Stale)));
        assert!(host.host_views().snapshot().awaiting_real_usage());
        assert!(matches!(
            host.record_turn_provider_usage("other-session", 2, 1, ContextBreakdown::default(),),
            Err(CheckpointError::Stale)
        ));
        assert!(matches!(
            host.record_turn_provider_usage("session-a", 1, 1, ContextBreakdown::default(),),
            Err(CheckpointError::Stale)
        ));

        let views = ok(host.record_turn_provider_usage(
            "session-a",
            2,
            61_000,
            ContextBreakdown::new(100, 0, 0, 0, 0, 60_900),
        ));
        let surfaces = [
            views.status(),
            views.context(),
            views.status_bar(),
            views.gateway_session(),
        ];
        for surface in &surfaces {
            assert!(surface.snapshot().has_reading());
            assert!(!surface.snapshot().awaiting_real_usage());
            assert_eq!(surface.snapshot().prompt_tokens(), 61_000);
            assert!(surface.render().contains("Context: 61000 / 200000 (30%)"));
        }
        assert!(matches!(
            host.record_provider_usage(&old_token, 1, ContextBreakdown::default()),
            Err(CheckpointError::Stale)
        ));
    }

    #[test]
    fn discard_pending_usage_clears_the_latch_and_checkpoint() {
        let host = ok(CompactionHost::new(
            &CompactionConfig::default(),
            CompactionFacts::new("gpt-live", 80_000),
            ContextAccounting::default(),
        ));
        assert_eq!(ok(host.start_turn()), 1);
        let token = ok(host.start_checkpoint("session-a"));
        let committed = ok(host.complete_checkpoint(
            &token,
            CompactionFacts::new("gpt-live", 80_000),
            ContextAccounting::default(),
        ));
        assert!(committed.snapshot().awaiting_real_usage());

        let discarded = host.discard_pending_awaiting_usage();
        assert!(!discarded.snapshot().awaiting_real_usage());
        assert_eq!(discarded.snapshot().prompt_tokens(), 0);
        assert_eq!(discarded.snapshot().usage_fields(), None);
        assert!(matches!(
            host.record_provider_usage(&token, 61_000, ContextBreakdown::default()),
            Err(CheckpointError::Stale)
        ));
    }

    #[test]
    fn route_plan_names_only_the_cap_that_set_the_trigger() {
        let config = CompactionConfig {
            context_limit: 200_000,
            threshold_ratio: 0.8,
            threshold_cap: Some(100_000),
            target_ratio: 0.4,
            ..CompactionConfig::default()
        };
        let plan = test_plan(&config);
        assert_eq!(plan.threshold_tokens(), 100_000);
        assert_eq!(plan.threshold_cap(), Some(100_000));
        assert!(plan.threshold_cap_applied());
        assert_eq!(plan.summary_floor_tokens(), 40_000);

        let below_cap = CompactionConfig {
            threshold_cap: Some(190_000),
            ..config
        };
        let plan = test_plan(&below_cap);
        assert_eq!(plan.threshold_tokens(), 160_000);
        assert_eq!(plan.threshold_cap(), None);
        assert!(!plan.threshold_cap_applied());
    }

    #[test]
    fn hypothetical_plan_never_exceeds_the_route_window() {
        let config = CompactionConfig {
            context_limit: 50_000,
            threshold_ratio: 0.8,
            threshold_cap: Some(45_000),
            ..CompactionConfig::default()
        };
        assert_eq!(test_plan(&config).threshold_tokens(), 40_000);
        let from_ratio = ok(RouteCompactionPlan::hypothetical(&config, None));
        let previewed = ok(RouteCompactionPlan::hypothetical(&config, Some(90_000)));
        assert_eq!(from_ratio.threshold_tokens(), 40_000);
        assert_eq!(previewed.threshold_tokens(), 50_000);
        assert!(previewed.threshold_tokens() <= previewed.context_limit());
    }

    #[test]
    fn hosted_knobs_propagate_through_one_route_plan() {
        let config = CompactionConfig {
            context_limit: 180_000,
            threshold_ratio: 0.5,
            target_ratio: 0.25,
            ..CompactionConfig::default()
        };
        let hosted = HostedCompactionKnobs {
            context_limit: Some(200_000),
            threshold_ratio: Some(0.8),
            policy_threshold_tokens: Some(150_000),
            threshold_cap: Some(100_000),
            target_ratio: Some(0.4),
            target_tokens: Some(50_000),
            protect_first_n: Some(4),
            protect_last_n: Some(8),
            input_window: Some(180_000),
            tail_mode: Some(TailMode::Legacy),
            proactive_compaction: Some(true),
            idle_compaction: Some(true),
            provider_capability: Some(ProviderRouteCapability::NativeApiCheckpointRequired),
            summary_model: Some("summary-test".to_owned()),
            ..HostedCompactionKnobs::absent()
        };
        let plan = ok(RouteCompactionPlan::from_config(&config, &hosted));
        assert_eq!(plan.context_limit(), 200_000);
        assert_eq!(plan.threshold_tokens(), 100_000);
        close_to(plan.threshold_ratio(), 0.8);
        close_to(plan.target_ratio(), 0.4);
        assert_eq!(plan.tail_mode().as_str(), "legacy");
        assert!(plan.proactive_compaction());
        assert!(plan.idle_compaction());
        assert_eq!(
            plan.active_mode(),
            CompactionMode::NativeApiCheckpointRequired
        );
        assert_eq!(plan.strategy(), CompactionStrategy::Local);
        assert!(plan.native_requested());
        assert!(!plan.prepared_enabled());
        assert!(plan.fallback_allowed());
        assert!(plan.compacts_locally());
        assert_eq!(plan.target_tokens(), 50_000);
        assert_eq!(plan.protect_first_n(), 4);
        assert_eq!(plan.protect_last_n(), 8);
        assert_eq!(plan.input_window(), 180_000);
        assert_eq!(plan.summary_model(), Some("summary-test"));
        assert_eq!(plan.summary_floor_tokens(), 40_000);
        assert_eq!(hosted.summary_floor_tokens(&plan), 40_000);
        assert_eq!(
            HostedCompactionKnobs::absent().summary_floor_tokens(&plan),
            0
        );
    }

    #[test]
    fn apply_config_replaces_every_knob_and_rebuilds_the_snapshot() {
        let initial = CompactionConfig::default();
        let facts = CompactionFacts::new("gpt-live", 90_000);
        let host = ok(CompactionHost::new(
            &initial,
            facts,
            ContextAccounting::default(),
        ));
        let edited = CompactionConfig {
            context_limit: 300_000,
            threshold_ratio: 0.75,
            target_ratio: 0.5,
            tail_mode: TailMode::Legacy,
            proactive_compaction: true,
            idle_compaction: true,
            provider_capability: ProviderRouteCapability::NativeApi,
            ..initial.clone()
        };
        let views = ok(host.apply_config(&edited, &HostedCompactionKnobs::absent()));
        assert_eq!(views.plan(), &test_plan(&edited));
        assert_eq!(views.snapshot().context_limit(), 300_000);
        assert_eq!(views.snapshot().threshold_tokens(), 225_000);
        assert_eq!(views.snapshot().active_mode(), CompactionMode::NativeApi);

        let restored = ok(host.apply_config(&initial, &HostedCompactionKnobs::absent()));
        assert_eq!(restored.plan(), &test_plan(&initial));
        assert_eq!(restored.snapshot().threshold_tokens(), 64_000);
        assert_eq!(restored.snapshot().active_mode(), CompactionMode::Local);
        assert!(!restored.plan().proactive_compaction());
        assert!(!restored.plan().idle_compaction());
    }

    #[test]
    fn invalid_reload_leaves_the_previous_generation_untouched() {
        let initial = CompactionConfig::default();
        let host = ok(CompactionHost::new(
            &initial,
            CompactionFacts::new("gpt-live", 10_000),
            ContextAccounting::default(),
        ));
        let before = host.host_views();
        let invalid = CompactionConfig {
            threshold_ratio: f64::NAN,
            ..initial
        };
        assert!(matches!(
            host.apply_config(&invalid, &HostedCompactionKnobs::absent()),
            Err(ConfigError::InvalidThresholdRatio(value)) if value.is_nan()
        ));
        let after = host.host_views();
        assert!(Arc::ptr_eq(&before.plan_handle(), &after.plan_handle()));
        assert!(Arc::ptr_eq(
            &before.snapshot_handle(),
            &after.snapshot_handle()
        ));
    }

    #[test]
    fn checkpoint_guard_rejects_overlap_late_ack_and_duplicate_ack() {
        let mut guard = CheckpointGuard::new();
        assert_eq!(ok(guard.start_turn()), 1);
        let first = ok(guard.start_checkpoint("session-a"));
        assert_eq!(
            guard.start_checkpoint("session-a"),
            Err(CheckpointError::InProgress)
        );
        assert_eq!(ok(guard.start_turn()), 2);
        let second = ok(guard.start_checkpoint("session-a"));
        assert_eq!(guard.complete(&first), Err(CheckpointError::Stale));
        assert!(guard.in_progress());
        assert_eq!(guard.complete(&second), Ok(()));
        assert_eq!(guard.complete(&second), Err(CheckpointError::Stale));
        assert!(!guard.in_progress());
        assert_eq!(first.turn_id(), 1);
        assert_eq!(second.turn_id(), 2);
        assert_eq!(second.session_id(), "session-a");
        assert!(second.checkpoint_id() > first.checkpoint_id());
    }

    #[test]
    fn late_checkpoint_ack_and_usage_cannot_clobber_newer_host_turn_state() {
        let host = ok(CompactionHost::new(
            &CompactionConfig::default(),
            CompactionFacts::new("initial", 80_000),
            ContextAccounting::default(),
        ));
        assert_eq!(ok(host.start_turn()), 1);
        let stale = ok(host.start_checkpoint("session-a"));
        assert_eq!(
            host.start_checkpoint("session-a"),
            Err(CheckpointError::InProgress)
        );
        assert_eq!(ok(host.start_turn()), 2);
        let current = ok(host.start_checkpoint("session-a"));
        let mut latest = CompactionFacts::new("newest-turn", 70_000);
        latest.compression_count = 3;
        let accounting = ContextAccounting::new(
            ContextBreakdown::new(10, 20, 30, 40, 50, 150),
            ContextSource::LocalEstimate,
        );
        let committed = ok(host.complete_checkpoint(&current, latest, accounting));
        assert_eq!(committed.snapshot().model(), "newest-turn");
        assert_eq!(committed.snapshot().compression_count(), 3);
        assert!(committed.snapshot().awaiting_real_usage());

        let stale_result = host.complete_checkpoint(
            &stale,
            CompactionFacts::new("stale-writer", 1),
            ContextAccounting::default(),
        );
        assert!(matches!(stale_result, Err(CheckpointError::Stale)));
        let stale_usage = host.record_provider_usage(&stale, 1, ContextBreakdown::default());
        assert!(matches!(stale_usage, Err(CheckpointError::Stale)));
        let still_awaiting = host.host_views();
        assert!(still_awaiting.snapshot().awaiting_real_usage());
        assert_eq!(still_awaiting.snapshot().model(), "newest-turn");

        let accepted = ok(host.record_provider_usage(&current, 42, ContextBreakdown::default()));
        assert!(!accepted.snapshot().awaiting_real_usage());
        assert_eq!(accepted.snapshot().prompt_tokens(), 42);
        assert_eq!(accepted.snapshot().compression_count(), 3);
    }

    #[test]
    fn native_compaction_commits_without_claiming_local_savings() {
        let outcome = manual_compress_outcome(&ManualAttemptSummary {
            noop: true,
            count_before: Some(4),
            count_after: Some(5),
            before_tokens: Some(90_000),
            after_tokens: Some(90_000),
            ..ManualAttemptSummary::default()
        });
        assert_eq!(outcome.kind(), ManualCompressionKind::Compressed);
        assert!(outcome.native());
        assert_eq!(outcome.before_tokens(), None);
        assert_eq!(outcome.after_tokens(), None);
        assert!(outcome.notice().contains("savings are unavailable"));
        assert_eq!(outcome.status_kind(), ManualStatusKind::Compacted);
    }

    #[test]
    fn unchanged_transcript_without_a_count_advance_is_a_noop() {
        let noop = manual_compress_outcome(&ManualAttemptSummary {
            noop: true,
            count_before: Some(4),
            count_after: Some(4),
            ..ManualAttemptSummary::default()
        });
        let aborted = manual_compress_outcome(&ManualAttemptSummary {
            aborted: true,
            ..ManualAttemptSummary::default()
        });
        assert_eq!(noop.kind(), ManualCompressionKind::Noop);
        assert_eq!(aborted.kind(), ManualCompressionKind::Noop);
        assert!(!aborted.is_error());
        assert_eq!(aborted.notice(), "Compression aborted without changes");
    }

    #[test]
    fn rolled_back_save_has_priority_over_abort_and_noop() {
        let outcome = manual_compress_outcome(&ManualAttemptSummary {
            commit_failed: true,
            noop: true,
            aborted: true,
            refusal: Some(ManualRefusalReason::WouldGrow),
            failure: Some("unrelated failure".to_owned()),
            ..ManualAttemptSummary::default()
        });
        assert_eq!(outcome.kind(), ManualCompressionKind::FailedTransient);
        assert_eq!(outcome.failure_text(), Some("could not save history"));
        assert!(outcome.is_error());
        assert_eq!(
            outcome.notice(),
            "Compression failed: could not save history"
        );
        assert_eq!(outcome.status_kind(), ManualStatusKind::Compacted);
    }

    #[test]
    fn manual_refusal_and_local_commit_are_explicit() {
        let refusal = manual_compress_outcome(&ManualAttemptSummary {
            refusal: Some(ManualRefusalReason::WouldGrow),
            ..ManualAttemptSummary::default()
        });
        let local = manual_compress_outcome(&ManualAttemptSummary {
            before_tokens: Some(9_000),
            after_tokens: Some(3_000),
            ..ManualAttemptSummary::default()
        });
        assert_eq!(refusal.kind(), ManualCompressionKind::Refused);
        assert_eq!(refusal.refusal(), Some(ManualRefusalReason::WouldGrow));
        assert!(refusal.notice().contains("would grow"));
        assert_eq!(local.kind(), ManualCompressionKind::Compressed);
        assert!(!local.native());
        assert_eq!(local.notice(), "Compressed context: 9000 -> 3000 tokens");
    }

    #[test]
    fn failure_feedback_preserves_transient_and_fatal_kinds() {
        let transient = ManualCompressionOutcome::failed(
            ManualCompressionKind::FailedTransient,
            "provider timed out",
        );
        let fatal = ManualCompressionOutcome::failed(
            ManualCompressionKind::FailedFatal,
            "unsupported checkpoint",
        );
        assert!(transient.is_error());
        assert!(fatal.is_error());
        assert_eq!(
            transient.notice(),
            "Compression failed temporarily: provider timed out"
        );
        assert_eq!(fatal.notice(), "Compression failed: unsupported checkpoint");
    }

    #[test]
    fn manual_gate_force_per_session_and_raii_semantics() {
        let config = CompactionConfig {
            context_limit: 100_000,
            threshold_ratio: 0.5,
            ..CompactionConfig::default()
        };
        let below = test_snapshot(
            &CompactionFacts::new("gpt-test", 20_000),
            &ContextAccounting::default(),
            &config,
        );
        let gate = ManualCompressionGate::new();
        assert!(matches!(
            gate.begin("session-a", &below, false),
            ManualCompressionStart::Rejected(ref outcome)
                if outcome.kind() == ManualCompressionKind::BelowThreshold
        ));
        let first = match gate.begin("session-a", &below, true) {
            ManualCompressionStart::Ready(guard) => guard,
            ManualCompressionStart::Rejected(outcome) => {
                panic!("forced compression rejected: {}", outcome.notice())
            }
        };
        assert!(gate.in_progress("session-a"));
        assert!(!gate.in_progress("session-b"));
        assert!(matches!(
            gate.begin("session-a", &below, true),
            ManualCompressionStart::Rejected(ref outcome)
                if outcome.kind() == ManualCompressionKind::InProgress
        ));
        let second = match gate.begin("session-b", &below, true) {
            ManualCompressionStart::Ready(guard) => {
                assert_eq!(guard.session_id(), "session-b");
                guard
            }
            ManualCompressionStart::Rejected(_) => unreachable!(),
        };
        drop(second);
        assert!(!gate.in_progress("session-b"));
        let done = first.finish(&ManualAttemptSummary::default());
        assert_eq!(done.kind(), ManualCompressionKind::Compressed);
        assert!(!gate.in_progress("session-a"));

        let mut missing_facts = CompactionFacts::new("gpt-test", 90_000);
        missing_facts.awaiting_real_usage = true;
        let missing = test_snapshot(&missing_facts, &ContextAccounting::default(), &config);
        assert!(matches!(
            gate.begin("session-missing", &missing, false),
            ManualCompressionStart::Rejected(ref outcome)
                if outcome.kind() == ManualCompressionKind::BelowThreshold
        ));
        assert!(matches!(
            gate.begin("session-missing", &missing, true),
            ManualCompressionStart::Ready(_)
        ));
        assert!(!gate.in_progress("session-missing"));

        let unwinding_gate = gate.clone();
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = match unwinding_gate.begin("session-unwind", &below, true) {
                ManualCompressionStart::Ready(guard) => guard,
                ManualCompressionStart::Rejected(_) => unreachable!(),
            };
            panic!("exercise RAII release during unwind");
        }));
        assert!(unwound.is_err());
        assert!(!gate.in_progress("session-unwind"));
    }

    #[test]
    fn all_manual_frontends_share_identical_feedback() {
        let running = manual_compacting_status(12, 1.0);
        assert_eq!(running.kind, ManualStatusKind::Compacting);
        assert_eq!(running.kind.as_str(), "compacting");
        assert_eq!(running.text, "⠋ compressing 12 messages…");
        let outcomes = [
            ManualCompressionOutcome::compressed(Some(10), Some(4)),
            ManualCompressionOutcome::native_compressed(),
            ManualCompressionOutcome::below_threshold(),
            ManualCompressionOutcome::in_progress(),
            ManualCompressionOutcome::refused(ManualRefusalReason::DataPolicy),
            ManualCompressionOutcome::noop(ManualNoopReason::Unchanged),
            ManualCompressionOutcome::save_failed(),
            ManualCompressionOutcome::failed(ManualCompressionKind::FailedTransient, "retry"),
            ManualCompressionOutcome::failed(ManualCompressionKind::FailedFatal, "fatal"),
        ];
        for outcome in outcomes {
            assert_ne!(outcome.notice().trim(), "");
            assert_eq!(outcome.cli_notice(), outcome.tui_gateway_notice());
            assert_eq!(outcome.cli_notice(), outcome.messaging_gateway_notice());
            assert_eq!(outcome.status_kind(), ManualStatusKind::Compacted);
            let status = manual_compaction_done_status(&outcome, 2.0);
            assert_eq!(status.kind, ManualStatusKind::Compacted);
            assert_eq!(status.kind.as_str(), "compacted");
            assert_eq!(status.text, outcome.notice());
        }
    }

    #[test]
    fn default_floor_native_codex_and_config_normalization_match_policy() {
        let initial = CompactionConfig::default();
        let plan = test_plan(&initial);
        close_to(plan.target_ratio(), 0.20);
        assert_eq!(plan.summary_floor_tokens(), 12_800);
        assert_eq!(plan.target_tokens(), 16_400);
        assert_eq!(plan.protect_first_n(), 3);
        assert_eq!(plan.protect_last_n(), 20);
        assert_eq!(plan.input_window(), 128_000);
        assert!(plan.prepared_enabled());
        assert!(plan.fallback_allowed());

        let codex = CompactionConfig {
            provider_capability: ProviderRouteCapability::NativeCodex,
            ..initial.clone()
        };
        let codex_plan = test_plan(&codex);
        assert_eq!(codex_plan.strategy(), CompactionStrategy::NativeCodex);
        assert_eq!(codex_plan.strategy().as_str(), "native_codex");
        assert!(!codex_plan.prepared_enabled());
        assert!(!codex_plan.fallback_allowed());
        assert!(!codex_plan.compacts_locally());

        let host = ok(CompactionHost::new(
            &initial,
            CompactionFacts::new("gpt-live", 10_000),
            ContextAccounting::default(),
        ));
        let low = CompactionConfig {
            target_ratio: -2.0,
            threshold_cap: Some(0),
            ..initial.clone()
        };
        let low_views = ok(host.apply_config(&low, &HostedCompactionKnobs::absent()));
        close_to(low_views.plan().target_ratio(), 0.1);
        assert_eq!(low_views.plan().threshold_cap(), None);
        assert!(!low_views.plan().threshold_cap_applied());

        let high = CompactionConfig {
            target_ratio: 2.0,
            ..initial.clone()
        };
        let high_views = ok(host.apply_config(&high, &HostedCompactionKnobs::absent()));
        close_to(high_views.plan().target_ratio(), 0.8);
        let non_finite = CompactionConfig {
            target_ratio: f64::INFINITY,
            ..initial
        };
        assert!(matches!(
            host.apply_config(&non_finite, &HostedCompactionKnobs::absent()),
            Err(ConfigError::InvalidTargetRatio(value)) if value.is_infinite()
        ));

        let unknown_window = CompactionConfig {
            context_limit: 0,
            threshold_cap: Some(0),
            ..CompactionConfig::default()
        };
        let unknown_plan = test_plan(&unknown_window);
        assert_eq!(unknown_plan.threshold_tokens(), 0);
        assert_eq!(unknown_plan.threshold_cap(), None);
        assert!(!unknown_plan.threshold_cap_applied());
    }

    #[test]
    fn pinned_fallback_markers_and_savings_require_their_provenance() {
        let config = CompactionConfig {
            context_limit: 100_000,
            config_context_length: Some(100_000),
            ..CompactionConfig::default()
        };
        let mut facts = CompactionFacts::new("gpt-live", 40_000).with_savings(25.0);
        let pinned = test_snapshot(&facts, &ContextAccounting::default(), &config);
        assert_eq!(pinned.config_context_length(), Some(100_000));
        assert_eq!(pinned.agent_context_marker(), "pinned");
        assert_eq!(pinned.agent_context_suffix(), " (pinned)");
        assert_eq!(pinned.last_savings_pct(), None);
        let host = ok(CompactionHost::new(
            &config,
            facts.clone(),
            ContextAccounting::default(),
        ));
        let rendered = host.host_views().context().render();
        assert!(rendered.contains("Window: 100000 tokens (pinned)"));
        assert!(!rendered.contains("Last savings"));

        facts.compression_count = 1;
        let with_history = test_snapshot(&facts, &ContextAccounting::default(), &config);
        let Some(savings) = with_history.last_savings_pct() else {
            unreachable!()
        };
        close_to(savings, 25.0);
        let host = ok(CompactionHost::new(
            &config,
            facts,
            ContextAccounting::default(),
        ));
        assert!(
            host.host_views()
                .context()
                .render()
                .contains("Last savings: 25.0%")
        );

        let mut fallback_facts = CompactionFacts::new("gpt-live", 40_000);
        fallback_facts.context_window_fallback = true;
        let fallback = test_snapshot(
            &fallback_facts,
            &ContextAccounting::default(),
            &CompactionConfig::default(),
        );
        assert_eq!(fallback.agent_context_marker(), "fallback");
        assert_eq!(fallback.agent_context_suffix(), " (fallback)");
    }

    #[test]
    fn full_attempt_metadata_is_retained_and_failure_text_is_redacted() {
        let fake_secret = format!("sk-proj-{}", "X".repeat(40));
        let failure = format!(
            concat!(
                "provider rejected OPENAI_API_KEY={fake_secret}; Bearer bearer-secret; ",
                "api_key=key-secret; password=hunter2; token: abc123; secret = s3cr3t; ",
                "Authorization: Basic dXNlcjpwYXNz; Authorization: Basic ",
                "\"quoted-basic-secret\"; Cookie: session=deadbeef; other=cafebabe\n",
                "api_key=\"hunter2\"; password=\"p@ss\"; token=\"abc\"; ",
                "Authorization: Bearer \"tok123\"; Authorization: Bearer ",
                "unquoted-header-secret; https://alice:topsecret@proxy.example/v1"
            ),
            fake_secret = fake_secret
        );
        let outcome = manual_compress_outcome(&ManualAttemptSummary {
            before_tokens: Some(120_000),
            after_tokens: Some(40_000),
            count_after: Some(3),
            fallback_used: true,
            dropped_count: Some(8),
            aux_fallback_model: Some("aux-model".to_owned()),
            aux_fallback_error: Some("Bearer aux-secret".to_owned()),
            failure: Some(failure.clone()),
            ..ManualAttemptSummary::default()
        });
        assert_eq!(outcome.kind(), ManualCompressionKind::Compressed);
        assert_eq!(outcome.compression_count(), Some(3));
        assert!(outcome.fallback_used());
        assert_eq!(outcome.dropped_count(), Some(8));
        assert!(!outcome.aborted());
        assert!(!outcome.refused_would_grow());
        assert_eq!(outcome.aux_fallback_model(), Some("aux-model"));
        assert_eq!(outcome.aux_fallback_error(), Some("Bearer aux-secret"));
        assert_eq!(outcome.failure_text(), Some(failure.as_str()));

        let notice = outcome.notice();
        for secret in [
            fake_secret.as_str(),
            "bearer-secret",
            "key-secret",
            "aux-secret",
            "hunter2",
            "abc123",
            "s3cr3t",
            "dXNlcjpwYXNz",
            "quoted-basic-secret",
            "deadbeef",
            "cafebabe",
            "p@ss",
            "abc",
            "tok123",
            "unquoted-header-secret",
            "alice",
            "topsecret",
        ] {
            assert!(!notice.contains(secret));
        }
        for redacted in [
            "OPENAI_API_KEY=[REDACTED]",
            "Bearer [REDACTED]",
            "Basic [REDACTED]",
            "password=[REDACTED]",
            "token: [REDACTED]",
            "token=[REDACTED]",
            "secret = [REDACTED]",
            "Cookie: [REDACTED]",
            "api_key=[REDACTED]",
            "https://[REDACTED]@proxy.example/v1",
        ] {
            assert!(notice.contains(redacted));
        }
        assert!(notice.contains("8 messages"));
        assert!(notice.contains("aux-model"));
        let event = compaction_event(&outcome, "manual", 3.0);
        assert_eq!(event.kind, CompactionEventKind::Compacted);
        assert_eq!(event.mode, "manual");
        assert_eq!(event.before_tokens, Some(120_000));
        assert_eq!(event.after_tokens, Some(40_000));
        assert_eq!(event.status_kind(), ManualStatusKind::Compacted);
    }

    #[test]
    fn abort_and_would_grow_flags_are_not_collapsed_into_kind() {
        let aborted = manual_compress_outcome(&ManualAttemptSummary {
            aborted: true,
            ..ManualAttemptSummary::default()
        });
        assert_eq!(aborted.kind(), ManualCompressionKind::Noop);
        assert!(aborted.aborted());
        assert!(!aborted.is_error());

        let refused = manual_compress_outcome(&ManualAttemptSummary {
            refusal: Some(ManualRefusalReason::WouldGrow),
            ..ManualAttemptSummary::default()
        });
        assert_eq!(refused.kind(), ManualCompressionKind::Refused);
        assert!(refused.refused_would_grow());
        assert!(!refused.aborted());
    }
}
