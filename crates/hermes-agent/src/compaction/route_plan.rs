//! One immutable compaction plan for a bound model route.
//!
//! The resolver is the single owner of strategy selection and budget capping.
//! A zero policy threshold remains `None`, which means the engine deliberately
//! supplied no automatic trigger rather than a synthetic one-token trigger.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::compaction::{CompactionPolicy, compute_threshold};

/// Codex app-server API mode whose thread may own compaction.
pub const CODEX_APP_SERVER_API_MODE: &str = "codex_app_server";

/// Compaction strategy selected for one route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionStrategy {
    /// Hermes owns the complete summary pass.
    Local,
    /// The Codex app-server compacts its own thread.
    NativeCodex,
    /// The Responses API compacts remotely with a local safety net.
    NativeApi,
    /// Compaction is disabled.
    Disabled,
}

impl CompactionStrategy {
    /// Stable strategy label used by display and telemetry surfaces.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::NativeCodex => "native_codex",
            Self::NativeApi => "native_api",
            Self::Disabled => "disabled",
        }
    }
}

/// Route facts that are not part of the numeric compaction policy.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteCompactionFacts {
    /// Master switch supplied by the host configuration.
    pub compression_enabled: bool,
    /// Live provider wire dialect.
    pub api_mode: String,
    /// Codex app-server ownership preference.
    pub codex_app_server_auto: String,
    /// Whether native Responses compaction was requested.
    pub native_requested: bool,
    /// Whether checkpoint-aware local compaction must remain authoritative.
    pub checkpoint_required: bool,
    /// Whether background prepared passes were configured.
    pub prepare_ahead: bool,
    /// Optional summarizer model override.
    pub summary_model: Option<String>,
}

impl Default for RouteCompactionFacts {
    fn default() -> Self {
        Self {
            compression_enabled: true,
            api_mode: String::new(),
            codex_app_server_auto: "native".to_owned(),
            native_requested: false,
            checkpoint_required: false,
            prepare_ahead: false,
            summary_model: None,
        }
    }
}

/// Frozen resolution of trigger, window, strategy, and compaction eligibility.
///
/// Fields are private so consumers resolve a fresh plan when route facts change
/// rather than editing individual budgets into an inconsistent plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteCompactionPlan {
    strategy: CompactionStrategy,
    context_window: usize,
    threshold_tokens: Option<usize>,
    target_tokens: Option<usize>,
    protect_first_n: usize,
    protect_last_n: usize,
    prepared_enabled: bool,
    fallback_allowed: bool,
    summary_model: Option<String>,
    input_window: usize,
    native_requested: bool,
}

impl RouteCompactionPlan {
    /// Strategy every consumer must use for this route.
    #[must_use]
    pub const fn strategy(&self) -> CompactionStrategy {
        self.strategy
    }

    /// Full provider context window, or zero when unknown.
    #[must_use]
    pub const fn context_window(&self) -> usize {
        self.context_window
    }

    /// Trigger capped to the route window, or `None` when no trigger was set.
    #[must_use]
    pub const fn threshold_tokens(&self) -> Option<usize> {
        self.threshold_tokens
    }

    /// Post-compaction target, or `None` when no trigger was set.
    #[must_use]
    pub const fn target_tokens(&self) -> Option<usize> {
        self.target_tokens
    }

    /// Rows protected ahead of the summary.
    #[must_use]
    pub const fn protect_first_n(&self) -> usize {
        self.protect_first_n
    }

    /// Rows protected after the summary.
    #[must_use]
    pub const fn protect_last_n(&self) -> usize {
        self.protect_last_n
    }

    /// Whether a background prepared pass is eligible on this route.
    #[must_use]
    pub const fn prepared_enabled(&self) -> bool {
        self.prepared_enabled
    }

    /// Whether deterministic fallback may replace a failed model summary.
    #[must_use]
    pub const fn fallback_allowed(&self) -> bool {
        self.fallback_allowed
    }

    /// Optional summary-model override.
    #[must_use]
    pub fn summary_model(&self) -> Option<&str> {
        self.summary_model.as_deref()
    }

    /// Context window minus the output reservation.
    #[must_use]
    pub const fn input_window(&self) -> usize {
        self.input_window
    }

    /// Whether native compaction was requested, even if a checkpoint suppressed it.
    #[must_use]
    pub const fn native_requested(&self) -> bool {
        self.native_requested
    }

    /// Whether local compaction owns the pass or acts as the native safety net.
    #[must_use]
    pub const fn compacts_locally(&self) -> bool {
        matches!(
            self.strategy,
            CompactionStrategy::Local | CompactionStrategy::NativeApi
        )
    }

    /// Whether this plan fires at `request_tokens` using its resolved trigger.
    #[must_use]
    pub const fn should_fire(&self, request_tokens: usize) -> bool {
        match self.threshold_tokens {
            Some(threshold) => {
                !matches!(self.strategy, CompactionStrategy::Disabled)
                    && request_tokens >= threshold
            }
            None => false,
        }
    }

    /// Return the threshold an over-window plugin engine must adopt.
    ///
    /// Unset, ordinary, and unknown-window engine triggers are returned
    /// unchanged. A caller with a read-only trigger can simply ignore the
    /// returned value; this pure helper never writes the built-in compressor.
    #[must_use]
    pub const fn adopt_plan_trigger(&self, engine_threshold: Option<usize>) -> Option<usize> {
        match engine_threshold {
            Some(threshold) if self.context_window > 0 && threshold > self.context_window => {
                self.threshold_tokens
            }
            _ => engine_threshold,
        }
    }

    /// Clone an over-window plugin policy with the plan's reachable trigger.
    #[must_use]
    pub fn adopt_over_window_policy(&self, policy: &CompactionPolicy) -> CompactionPolicy {
        let mut adopted = policy.clone();
        adopted.threshold = self.adopt_plan_trigger(Some(policy.threshold)).unwrap_or(0);
        adopted
    }
}

/// Input window and trigger remaining after a provider confirms a smaller window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfirmedWindowBudget {
    /// Confirmed context window minus the existing output reservation.
    pub input_window: usize,
    /// Existing trigger capped by the recomputed confirmed-window trigger.
    pub threshold: usize,
}

/// Resolve all compaction decisions for one route from a policy and route facts.
#[must_use]
pub fn resolve_route_compaction_plan(
    policy: &CompactionPolicy,
    facts: &RouteCompactionFacts,
) -> RouteCompactionPlan {
    let window = policy.context_length;
    let input_window = if window > 0 {
        policy.input_window.min(window)
    } else {
        policy.input_window
    };
    let threshold_tokens = (policy.threshold > 0).then(|| {
        if window > 0 {
            policy.threshold.min(window)
        } else {
            policy.threshold
        }
    });
    let target_tokens = threshold_tokens.map(|threshold| {
        threshold
            .min(
                policy
                    .tail_budget
                    .saturating_add(policy.max_summary_tokens()),
            )
            .max(1)
    });
    let enabled = facts.compression_enabled && policy.enabled;
    let codex_owns = facts.api_mode == CODEX_APP_SERVER_API_MODE
        && codex_app_server_mode(&facts.codex_app_server_auto) != "hermes";
    let strategy = if !enabled {
        CompactionStrategy::Disabled
    } else if codex_owns {
        CompactionStrategy::NativeCodex
    } else if facts.native_requested && !facts.checkpoint_required {
        CompactionStrategy::NativeApi
    } else {
        CompactionStrategy::Local
    };
    RouteCompactionPlan {
        strategy,
        context_window: window,
        threshold_tokens,
        target_tokens,
        protect_first_n: policy.protect_first_n,
        protect_last_n: policy.protect_last_n,
        prepared_enabled: enabled
            && facts.prepare_ahead
            && facts.api_mode != CODEX_APP_SERVER_API_MODE
            && !facts.native_requested,
        fallback_allowed: matches!(
            strategy,
            CompactionStrategy::Local | CompactionStrategy::NativeApi
        ) && !policy.abort_on_failure,
        summary_model: facts
            .summary_model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .map(str::to_owned),
        input_window,
        native_requested: facts.native_requested,
    }
}

/// Normalize Codex app-server mode, treating unknown values as native ownership.
#[must_use]
pub fn codex_app_server_mode(value: &str) -> &'static str {
    match value.trim().to_ascii_lowercase().as_str() {
        "hermes" => "hermes",
        "off" => "off",
        _ => "native",
    }
}

/// Apply the same confirmed-window clamp used by overflow recovery.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn confirmed_window_budget(
    policy: &CompactionPolicy,
    confirmed: usize,
) -> ConfirmedWindowBudget {
    let reserve = policy.context_length.saturating_sub(policy.input_window);
    let reduced = confirmed.saturating_sub(reserve);
    let input_window = if reduced > 0 { reduced } else { confirmed };
    let ratio = if policy.input_window > 0 {
        policy.threshold as f64 / policy.input_window as f64
    } else {
        0.5
    };
    ConfirmedWindowBudget {
        input_window,
        threshold: policy.threshold.min(compute_threshold(input_window, ratio)),
    }
}
