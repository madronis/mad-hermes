#![forbid(unsafe_code)]

//! Standalone parity contracts for credit-hold recovery, terminal turn outcomes,
//! and offline login previews. Public names are deliberately distinct from the
//! `hermes-agent` and `hermes-gateway` crate types while mirroring upstream contracts.
//!
//! The planners in this module are pure and own no I/O handles. HTTP metadata
//! selects credit recovery, typed turn results drive presentation and judging,
//! and cloned login rows provide the same startup decisions without changing
//! storage or probing an endpoint.

use std::collections::{BTreeMap, BTreeSet};

/// Metadata reason used for a temporary in-flight credit hold.
pub const IN_FLIGHT_CREDIT_HOLD_REASON: &str = "in_flight_budget_exhausted";

/// Alternate metadata marker used for a temporary in-flight credit hold.
pub const IN_FLIGHT_CREDIT_LIMIT_SOURCE: &str = "openrouter_in_flight_budget";

/// Explanation attached to a wait for in-flight requests to settle.
pub const CREDIT_HOLD_WAIT_REASON: &str =
    "OpenRouter is holding your credit for requests still in progress";

/// Structured HTTP facts used by credit classification and retry planning.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ProviderHttpError {
    /// HTTP response status.
    pub status_code: u16,
    /// Provider metadata reason, when present.
    pub metadata_reason: Option<String>,
    /// Provider metadata limit source, when present.
    pub metadata_limit_source: Option<String>,
    /// Positive retry delay from the HTTP response header.
    pub response_retry_after_seconds: Option<f64>,
    /// Retry delay from the top-level or nested response body.
    pub body_retry_after_seconds: Option<f64>,
    /// Retry delay repeated in credit-hold metadata headers.
    pub metadata_retry_after_seconds: Option<f64>,
    /// Whether response prose identifies a periodic usage window.
    pub periodic_usage_limit: bool,
    /// Whether that usage-window prose identifies a transient reset.
    pub transient_usage_limit: bool,
}

impl ProviderHttpError {
    /// Create HTTP error facts with no optional metadata.
    #[must_use]
    pub fn new(status_code: u16) -> Self {
        Self {
            status_code,
            ..Self::default()
        }
    }

    /// Whether the body identifies the one hold that waiting can clear.
    #[must_use]
    pub fn is_in_flight_credit_hold(&self) -> bool {
        self.metadata_reason.as_deref() == Some(IN_FLIGHT_CREDIT_HOLD_REASON)
            || self.metadata_limit_source.as_deref() == Some(IN_FLIGHT_CREDIT_LIMIT_SOURCE)
    }

    /// Select the first positive finite delay in header, body, then hold order.
    #[must_use]
    pub fn retry_after_seconds(&self) -> Option<f64> {
        let ordinary = [
            self.response_retry_after_seconds,
            self.body_retry_after_seconds,
        ]
        .into_iter()
        .flatten()
        .find_map(positive_seconds);
        if ordinary.is_some() || !self.is_in_flight_credit_hold() {
            return ordinary;
        }
        self.metadata_retry_after_seconds.and_then(positive_seconds)
    }
}

fn positive_seconds(seconds: f64) -> Option<f64> {
    (seconds.is_finite() && seconds > 0.0).then_some(seconds)
}

/// Provider failure classes relevant to credit and billing recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderFailureClass {
    /// Credit is temporarily reserved by requests still in progress.
    InFlightCreditHold,
    /// A periodic usage window will reset.
    RateLimit,
    /// The account lacks usable credit or a permanent billing allowance.
    Billing,
    /// The status is outside these credit-specific rules.
    Other,
}

/// Classify a provider failure without treating every HTTP 402 as billing.
#[must_use]
pub fn classify_provider_failure(error: &ProviderHttpError) -> ProviderFailureClass {
    if error.status_code == 429 {
        return ProviderFailureClass::RateLimit;
    }
    if error.status_code != 402 {
        return ProviderFailureClass::Other;
    }
    if error.is_in_flight_credit_hold() {
        ProviderFailureClass::InFlightCreditHold
    } else if error.periodic_usage_limit && error.transient_usage_limit {
        ProviderFailureClass::RateLimit
    } else {
        ProviderFailureClass::Billing
    }
}

/// Credential-pool state recorded after a provider failure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CredentialBench {
    /// Effective status to persist; a credit hold becomes HTTP 429.
    pub status_code: u16,
    /// Whether the credential is throttled or out of billing allowance.
    pub rate_limited: bool,
    /// Cooldown to persist, when the provider supplied a usable delay.
    pub reset_after_seconds: Option<f64>,
}

/// Bench throttled and held credentials without erasing a named reset.
#[must_use]
pub fn credential_bench_for_http_402(error: &ProviderHttpError) -> CredentialBench {
    let class = classify_provider_failure(error);
    let throttled = matches!(
        class,
        ProviderFailureClass::InFlightCreditHold | ProviderFailureClass::RateLimit
    );
    CredentialBench {
        status_code: if class == ProviderFailureClass::InFlightCreditHold {
            429
        } else {
            error.status_code
        },
        rate_limited: throttled,
        reset_after_seconds: if throttled {
            error.retry_after_seconds()
        } else {
            None
        },
    }
}

/// Recovery selected for a provider failure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CreditRecovery {
    /// Resend after the ordinary bounded retry wait.
    Wait {
        /// Provider-declared component of that wait, when present.
        retry_after_seconds: Option<f64>,
    },
    /// Use an idle sibling credential immediately, even for a short hold.
    SwitchToIdleCredential,
    /// End as a non-retryable billing failure.
    BillingFailure,
    /// Preserve a failure unrelated to credit recovery.
    NotCreditRelated,
}

/// Wait out a sole credential's hold or rotate to an idle second credential.
#[must_use]
pub fn plan_credit_recovery(
    error: &ProviderHttpError,
    idle_sibling_available: bool,
) -> CreditRecovery {
    match classify_provider_failure(error) {
        ProviderFailureClass::InFlightCreditHold if idle_sibling_available => {
            CreditRecovery::SwitchToIdleCredential
        }
        ProviderFailureClass::InFlightCreditHold | ProviderFailureClass::RateLimit => {
            CreditRecovery::Wait {
                retry_after_seconds: error.retry_after_seconds(),
            }
        }
        ProviderFailureClass::Billing => CreditRecovery::BillingFailure,
        ProviderFailureClass::Other => CreditRecovery::NotCreditRelated,
    }
}

/// Apply first-throttle rotation while retaining a sole credential for its wait.
#[must_use]
pub fn first_failure_rotates(
    error: &ProviderHttpError,
    usage_allowance_spent: bool,
    reset_outlasts_live_wait: bool,
    idle_sibling_available: bool,
) -> bool {
    usage_allowance_spent
        || (idle_sibling_available
            && (error.is_in_flight_credit_hold() || reset_outlasts_live_wait))
}

/// One centrally classified terminal turn state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluatedTurnOutcome {
    /// A person or lifecycle event stopped the turn.
    Interrupted,
    /// The iteration budget ended with a resumable answer summary.
    BudgetHandoff,
    /// Failure, truncation, missing output, or another incomplete ending.
    Unfinished,
    /// A complete answer.
    Complete,
}

/// Why a failed turn was stamped before presentation or persistence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StampedFailureReason {
    /// A link to the remote service failed.
    GatewayConnection,
    /// Input exceeded the usable context.
    ContextOverflow,
    /// The request was malformed.
    FormatError,
    /// A content policy rejected the request.
    ContentPolicyBlocked,
    /// Output ended before the response was complete.
    Truncated,
    /// The provider returned no response content.
    EmptyResponse,
    /// The provider returned content that could not be interpreted.
    InvalidResponse,
    /// The agent loop failed internally.
    LoopError,
    /// The interpreter shut down before the turn completed.
    InterpreterShutdown,
    /// Another turn already owns the session.
    SessionBusy,
    /// The host failed outside the provider protocol.
    HostError,
    /// Repeated tool calls carried malformed arguments.
    MalformedToolCall,
    /// No more specific classification was available.
    Unknown,
}

impl StampedFailureReason {
    /// Exact stable spelling used on the result wire.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GatewayConnection => "gateway_connection",
            Self::ContextOverflow => "context_overflow",
            Self::FormatError => "format_error",
            Self::ContentPolicyBlocked => "content_policy_blocked",
            Self::Truncated => "truncated",
            Self::EmptyResponse => "empty_response",
            Self::InvalidResponse => "invalid_response",
            Self::LoopError => "loop_error",
            Self::InterpreterShutdown => "interpreter_shutdown",
            Self::SessionBusy => "session_busy",
            Self::HostError => "host_error",
            Self::MalformedToolCall => "malformed_tool_call",
            Self::Unknown => "unknown",
        }
    }
}

/// Failure classification carried by a turn result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnFailureStamp {
    /// Stable failure category.
    pub reason: StampedFailureReason,
    /// Whether another attempt may succeed.
    pub retryable: bool,
}

/// Whether context compression can still recover a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TurnCompressionState {
    /// Compression has not exhausted its recovery attempts.
    #[default]
    Available,
    /// Repeated compression failed to make the request fit.
    Exhausted,
}

/// Typed fields that decide the terminal outcome of one turn.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProxyTurnResult {
    /// Response text, including a partial fragment or a failure notice.
    pub final_response: Option<String>,
    /// Whether the turn was interrupted.
    pub interrupted: bool,
    /// Whether the turn failed.
    pub failed: bool,
    /// Whether incomplete response text was retained.
    pub partial: bool,
    /// Explicit completion value; absent means an ordinary complete result.
    pub completed: Option<bool>,
    /// Failure or cut-off description.
    pub error: Option<String>,
    /// Internal reason the turn loop exited.
    pub turn_exit_reason: Option<String>,
    /// Producer declaration that response text contains a retained answer.
    pub answer_kept: Option<bool>,
    /// Failure classification supplied before downstream processing.
    pub failure: Option<TurnFailureStamp>,
    /// Whether compression still has recovery attempts available.
    pub compression: TurnCompressionState,
}

/// Whether a non-failed iteration-limit result contains a resumable summary.
#[must_use]
pub fn is_max_iteration_handoff(result: &ProxyTurnResult) -> bool {
    !result.failed
        && !result.interrupted
        && result.completed == Some(false)
        && result
            .turn_exit_reason
            .as_deref()
            .is_some_and(|reason| reason.starts_with("max_iterations_reached("))
        && result
            .final_response
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty())
}

/// Classify every consumer's view of a turn through one ordered decision.
#[must_use]
pub fn classify_turn_outcome(result: Option<&ProxyTurnResult>) -> EvaluatedTurnOutcome {
    let Some(result) = result else {
        return EvaluatedTurnOutcome::Unfinished;
    };
    if result.interrupted {
        return EvaluatedTurnOutcome::Interrupted;
    }
    if is_max_iteration_handoff(result) {
        return EvaluatedTurnOutcome::BudgetHandoff;
    }
    if result.failed
        || result
            .error
            .as_deref()
            .is_some_and(|error| !error.is_empty())
        || result.partial
        || result.completed == Some(false)
    {
        EvaluatedTurnOutcome::Unfinished
    } else {
        EvaluatedTurnOutcome::Complete
    }
}

/// Whether completed work or a budget-handoff summary may be judged as evidence.
#[must_use]
pub fn is_goal_evidence_turn(result: Option<&ProxyTurnResult>) -> bool {
    matches!(
        classify_turn_outcome(result),
        EvaluatedTurnOutcome::Complete | EvaluatedTurnOutcome::BudgetHandoff
    )
}

fn kept_answer_parts(
    final_response: Option<&str>,
    error: Option<&str>,
    failed: bool,
    partial: bool,
    answer_kept: Option<bool>,
) -> bool {
    let Some(text) = final_response.filter(|text| !text.trim().is_empty()) else {
        return false;
    };
    if let Some(kept) = answer_kept {
        return kept;
    }
    (partial || !failed) && text.trim() != error.unwrap_or_default().trim()
}

/// Whether an unfinished turn retained answer text rather than only a notice.
#[must_use]
pub fn kept_answer_text(result: &ProxyTurnResult) -> bool {
    kept_answer_parts(
        result.final_response.as_deref(),
        result.error.as_deref(),
        result.failed,
        result.partial,
        result.answer_kept,
    )
}

/// Construct a typed incomplete result, stamping any known failure before persistence.
#[must_use]
pub fn partial_result(
    final_response: &str,
    error: Option<&str>,
    failed: bool,
    answer_kept: bool,
    failure: Option<TurnFailureStamp>,
) -> ProxyTurnResult {
    ProxyTurnResult {
        final_response: Some(final_response.to_owned()),
        failed,
        partial: !failed,
        completed: Some(false),
        error: Some(error.unwrap_or(final_response).to_owned()),
        answer_kept: Some(answer_kept),
        failure,
        ..ProxyTurnResult::default()
    }
}

/// Terminal notification state for a settled turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProgramOutcome {
    /// An interrupted turn returns to idle.
    Idle,
    /// Complete or displayable retained text reports done without copying it.
    Done,
    /// An unfinished turn without retained text reports its error.
    Error(String),
}

/// Map a turn to terminal status, with no status for an absent running result.
#[must_use]
pub fn program_outcome(result: Option<&ProxyTurnResult>) -> Option<ProgramOutcome> {
    let result = result?;
    match classify_turn_outcome(Some(result)) {
        EvaluatedTurnOutcome::Interrupted => Some(ProgramOutcome::Idle),
        EvaluatedTurnOutcome::Unfinished if !kept_answer_text(result) => Some(
            ProgramOutcome::Error(result.error.clone().unwrap_or_default()),
        ),
        EvaluatedTurnOutcome::BudgetHandoff
        | EvaluatedTurnOutcome::Complete
        | EvaluatedTurnOutcome::Unfinished => Some(ProgramOutcome::Done),
    }
}

/// Compute finalization at or below the iteration cap.
#[must_use]
pub fn turn_completed_at_iteration_cap(
    final_response: Option<&str>,
    failed: bool,
    interrupted: bool,
    api_call_count: usize,
    max_iterations: usize,
    turn_exit_reason: &str,
) -> bool {
    final_response.is_some()
        && !failed
        && !interrupted
        && (api_call_count < max_iterations
            || turn_exit_reason.starts_with("text_response(")
            || (turn_exit_reason == "fallback_prior_turn_content"
                && final_response.is_some_and(|text| !text.trim().is_empty())))
}

/// Receipt fields forwarded from a raw result to terminal presentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliTurnReceipt {
    /// Projected terminal result, including `answer_kept` and its exit reason.
    pub turn: ProxyTurnResult,
    /// Original response text before display transformation.
    pub pre_transform_response: Option<String>,
    /// Billing descriptor attached to the raw result.
    pub billing_block: Option<String>,
    /// Last reasoning content attached to the raw result.
    pub last_reasoning: Option<String>,
    /// Whether a response preview was already shown.
    pub response_previewed: bool,
    /// Whether response text was transformed for display.
    pub response_transformed: bool,
}

/// Project a result into the receipt without dropping retained-answer metadata.
#[must_use]
pub fn project_cli_turn_receipt(
    raw: &ProxyTurnResult,
    response_previewed: bool,
    response_transformed: bool,
    pre_transform_response: Option<&str>,
    billing_block: Option<&str>,
    last_reasoning: Option<&str>,
) -> CliTurnReceipt {
    CliTurnReceipt {
        turn: raw.clone(),
        pre_transform_response: pre_transform_response.map(str::to_owned),
        billing_block: billing_block.map(str::to_owned),
        last_reasoning: last_reasoning.map(str::to_owned),
        response_previewed,
        response_transformed,
    }
}

/// Resolve terminal presentation from a projected receipt.
#[must_use]
pub fn receipt_program_outcome(receipt: &CliTurnReceipt) -> Option<ProgramOutcome> {
    program_outcome(Some(&receipt.turn))
}

/// Construct a failed proxy result stamped before persistence.
#[must_use]
pub fn proxy_error_result(notice: &str, retryable: bool) -> ProxyTurnResult {
    ProxyTurnResult {
        final_response: Some(notice.to_owned()),
        failed: true,
        completed: Some(false),
        error: Some(notice.to_owned()),
        failure: Some(TurnFailureStamp {
            reason: StampedFailureReason::GatewayConnection,
            retryable,
        }),
        ..ProxyTurnResult::default()
    }
}

/// Whether an HTTP proxy failure is worth retrying.
#[must_use]
pub fn proxy_http_status_retryable(status_code: u16) -> bool {
    matches!(status_code, 408 | 429) || status_code >= 500
}

/// Construct a failed HTTP proxy result with status-aware retry metadata.
#[must_use]
pub fn proxy_http_error_result(status_code: u16, notice: &str) -> ProxyTurnResult {
    proxy_error_result(notice, proxy_http_status_retryable(status_code))
}

/// Settle a proxy stream, respecting its completion marker over later close errors.
#[must_use]
pub fn proxy_stream_result(
    response: &str,
    saw_done: bool,
    connection_error_notice: Option<&str>,
    early_eof_notice: &str,
) -> ProxyTurnResult {
    if saw_done {
        return ProxyTurnResult {
            final_response: Some(response.to_owned()),
            ..ProxyTurnResult::default()
        };
    }
    let notice = connection_error_notice.unwrap_or(early_eof_notice);
    if response.is_empty() {
        proxy_error_result(notice, true)
    } else {
        partial_result(response, Some(notice), false, true, None)
    }
}

const CONTEXT_OVERFLOW_PHRASES: [&str; 12] = [
    "context length",
    "context size",
    "context window",
    "maximum context",
    "token limit",
    "too many tokens",
    "reduce the length",
    "exceeds the limit",
    "request entity too large",
    "prompt is too long",
    "payload too large",
    "input is too long",
];

/// Decide context overflow centrally before persistence or response rewriting.
#[must_use]
pub fn is_context_overflow_failure_result(result: &ProxyTurnResult, history_len: usize) -> bool {
    if !result.failed {
        return false;
    }
    if result.compression == TurnCompressionState::Exhausted {
        return true;
    }
    let reason = result.failure.as_ref().map(|failure| failure.reason);
    if reason == Some(StampedFailureReason::ContextOverflow) {
        return true;
    }
    if reason.is_some_and(|reason| {
        !matches!(
            reason,
            StampedFailureReason::FormatError | StampedFailureReason::Unknown
        )
    }) {
        return false;
    }
    let error = result.error.as_deref().unwrap_or_default().to_lowercase();
    if CONTEXT_OVERFLOW_PHRASES
        .iter()
        .any(|phrase| error.contains(phrase))
    {
        return true;
    }
    reason.is_none() && error.contains("400") && history_len > 50
}

/// How transcript persistence treats a terminal result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersistenceDisposition {
    /// Keep the question and its visible failed-turn notice.
    FailureNotice,
    /// Apply context-overflow persistence and recovery instead.
    ContextOverflow,
    /// Persist an ordinary non-failed turn.
    Ordinary,
}

/// Classify persistence from the stamped result, not misleading response prose.
#[must_use]
pub fn persistence_disposition(
    result: &ProxyTurnResult,
    history_len: usize,
) -> PersistenceDisposition {
    if !result.failed {
        PersistenceDisposition::Ordinary
    } else if is_context_overflow_failure_result(result, history_len) {
        PersistenceDisposition::ContextOverflow
    } else {
        PersistenceDisposition::FailureNotice
    }
}

/// Bedrock endpoint selected for a region and response style.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BedrockEndpoint {
    /// Resolved runtime region.
    pub region: String,
    /// OpenAI-compatible Mantle or native runtime base URL.
    pub base_url: String,
}

const MANTLE_RESPONSE_MODEL_IDS: [&str; 10] = [
    "openai.gpt-6-astra",
    "openai.gpt-6.1-sol",
    "openai.gpt-6.1-terra",
    "openai.gpt-6-sol",
    "openai.gpt-6-luna",
    "openai.gpt-5.5",
    "openai.gpt-5.6-sol",
    "openai.gpt-5.6-terra",
    "openai.gpt-5.6-luna",
    "openai.gpt-5.4",
];

/// Whether a bare in-region identifier uses Mantle instead of native runtime.
#[must_use]
pub fn bedrock_openai_uses_mantle(model: &str) -> bool {
    let model = model.trim().to_ascii_lowercase();
    MANTLE_RESPONSE_MODEL_IDS.contains(&model.as_str())
}

/// Offline environment and SDK configuration used for Bedrock region selection.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BedrockRegionCandidates {
    /// Value of `AWS_REGION`, when configured.
    pub aws_region: Option<String>,
    /// Value of `AWS_DEFAULT_REGION`, when configured.
    pub aws_default_region: Option<String>,
    /// Region already resolved from SDK configuration, without I/O here.
    pub botocore_region: Option<String>,
}

/// Resolve Bedrock's runtime region in config, environment, SDK, default order.
#[must_use]
pub fn resolve_bedrock_runtime_region(
    configured_region: Option<&str>,
    candidates: &BedrockRegionCandidates,
) -> String {
    [
        configured_region,
        candidates.aws_region.as_deref(),
        candidates.aws_default_region.as_deref(),
        candidates.botocore_region.as_deref(),
    ]
    .into_iter()
    .flatten()
    .map(str::trim)
    .find(|region| !region.is_empty())
    .unwrap_or("us-east-1")
    .to_owned()
}

/// Resolve the regional endpoint with no configured or SDK region candidates.
#[must_use]
pub fn bedrock_endpoint(configured_region: Option<&str>, model: &str) -> BedrockEndpoint {
    bedrock_endpoint_with_region_candidates(
        configured_region,
        &BedrockRegionCandidates::default(),
        model,
    )
}

/// Resolve the regional endpoint used by startup and alias checks.
#[must_use]
pub fn bedrock_endpoint_with_region_candidates(
    configured_region: Option<&str>,
    candidates: &BedrockRegionCandidates,
    model: &str,
) -> BedrockEndpoint {
    let region = resolve_bedrock_runtime_region(configured_region, candidates);
    let base_url = if bedrock_openai_uses_mantle(model) {
        format!("https://bedrock-mantle.{region}.api.aws/openai/v1")
    } else {
        format!("https://bedrock-runtime.{region}.amazonaws.com")
    };
    BedrockEndpoint { region, base_url }
}

/// Credential material available to a saved login after hydration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginSecretState {
    /// A real credential is available.
    Usable,
    /// A placeholder defers to normal environment and configuration selection.
    Placeholder,
    /// No credential is available.
    Missing,
}

/// Whether a saved login participates in selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredLoginStatus {
    /// The login can be selected.
    Ready,
    /// The login is skipped until fresh environment material revives it.
    Dead,
}

/// Expiry handling used for an OAuth login.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuthRefreshPolicy {
    /// Compare a row expiry timestamp with the two-minute rotation window.
    ExpiryStamped,
    /// Compare decoded access-token expiry with its supplied proactive window.
    AccessToken,
    /// Refresh happens only when runtime credentials are actually resolved.
    Deferred,
}

/// Offline facts needed to apply startup OAuth refresh selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OAuthStartupFacts {
    /// Provider-specific expiry interpretation.
    pub refresh_policy: OAuthRefreshPolicy,
    /// Expiry decoded or read without I/O.
    pub expires_at_seconds: Option<i64>,
    /// Seconds before expiry at which selection rotates the credential.
    pub refresh_skew_seconds: i64,
    /// Whether a refresh token is available for an actual later pick.
    pub has_refresh_token: bool,
}

/// The selection scope of a model-specific cooldown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelCooldownKind {
    /// A rate window blocks an unscoped route and its named model.
    RateWindow,
    /// An entitlement failure blocks only its named model.
    Entitlement,
}

/// Absolute model-specific cooldown state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCooldown {
    /// Exclusive end of the cooldown.
    pub until_seconds: i64,
    /// Selection scope of the cooldown.
    pub kind: ModelCooldownKind,
}

/// Authentication and endpoint state of one saved login.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredLogin {
    /// Stable row identifier.
    pub id: String,
    /// Source such as `manual`, `oauth`, or `env:NAME`.
    pub source: String,
    /// Selection priority inherited from disk.
    pub priority: i64,
    /// Saved or hydrated endpoint.
    pub base_url: String,
    /// Availability of credential material.
    pub secret_state: LoginSecretState,
    /// Selection health inherited from disk.
    pub status: StoredLoginStatus,
    /// Fingerprint of environment material, never the material itself.
    pub secret_fingerprint: Option<String>,
    /// OAuth facts; absent for an API-key row.
    pub oauth: Option<OAuthStartupFacts>,
    /// Exclusive end of an active credential-wide exhaustion.
    pub exhausted_until_seconds: Option<i64>,
    /// Active cooldowns keyed by model.
    pub model_cooldowns: BTreeMap<String, ModelCooldown>,
}

/// Live singleton material available without modifying its backing store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderSingletonSeed {
    /// Source shared with its saved row, such as `hermes_pkce` or `device_code`.
    pub source: String,
    /// Endpoint currently associated with the singleton.
    pub base_url: String,
    /// Fingerprint of the singleton credential.
    pub secret_fingerprint: String,
    /// OAuth expiry and refresh facts, when applicable.
    pub oauth: Option<OAuthStartupFacts>,
}

/// How many eligible saved logins one startup may pick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginPoolStrategy {
    /// Only the first eligible row can be picked.
    FillFirst,
    /// Rotation can pick any eligible row.
    Rotation,
}

/// Cached endpoint facts keyed by credential fingerprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZaiCachedEndpoint {
    /// Credential fingerprint to which this answer belongs.
    pub key_fingerprint: String,
    /// Previously selected endpoint.
    pub base_url: String,
    /// Stable endpoint identifier.
    pub endpoint_id: String,
    /// Whether the endpoint priority order still matches startup.
    pub probe_order_current: bool,
    /// Time after which this answer should be checked again.
    pub recheck_after_seconds: Option<i64>,
}

/// Cached and unpersisted endpoint answers available to an offline preview.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ZaiStartupFacts {
    /// Persisted answer, which may be stale or belong to an old credential.
    pub cached: Option<ZaiCachedEndpoint>,
    /// Successful in-memory answer used when no current persisted answer exists.
    pub unpersisted_base_url: Option<String>,
}

fn normalized_secret_fingerprint(fingerprint: &str) -> &str {
    fingerprint
        .trim()
        .strip_prefix("sha256:")
        .unwrap_or(fingerprint.trim())
}

/// Resolve Z.AI's no-probe URL, including startup's failure fallback.
#[must_use]
pub fn offline_zai_base_url(
    key_fingerprint: &str,
    default_base_url: &str,
    facts: Option<&ZaiStartupFacts>,
    now_seconds: i64,
) -> String {
    let Some(facts) = facts else {
        return default_base_url.to_owned();
    };
    let known = facts
        .cached
        .as_ref()
        .filter(|cached| {
            normalized_secret_fingerprint(&cached.key_fingerprint)
                == normalized_secret_fingerprint(key_fingerprint)
        })
        .map_or_default(|cached| cached.base_url.as_str());
    if !known.is_empty()
        && facts.cached.as_ref().is_some_and(|cached| {
            cached.probe_order_current
                || cached.endpoint_id.starts_with("coding-")
                || cached
                    .recheck_after_seconds
                    .is_some_and(|recheck| recheck > now_seconds)
        })
    {
        return known.to_owned();
    }
    if let Some(unpersisted) = facts
        .unpersisted_base_url
        .as_deref()
        .filter(|url| !url.is_empty())
    {
        return unpersisted.to_owned();
    }
    if known.is_empty() {
        default_base_url.to_owned()
    } else {
        known.to_owned()
    }
}

/// Fresh environment material used to hydrate a row entirely in memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvironmentLogin {
    /// Environment source shared with its saved row.
    pub source: String,
    /// Fingerprint of the current secret value.
    pub secret_fingerprint: String,
    /// Explicit endpoint override, if still configured.
    pub endpoint_override: Option<String>,
    /// Registry default used when derivation has no cached answer.
    pub default_base_url: String,
    /// Whether this environment source is suppressed.
    pub suppressed: bool,
    /// Offline Z.AI cache facts; absent for an ordinary fixed endpoint.
    pub zai_facts: Option<ZaiStartupFacts>,
}

/// Provider-specific material consulted by offline hydration and selection.
#[derive(Debug, Clone, Copy)]
pub struct OfflineLoginFacts<'a> {
    /// Canonical provider whose rows are being prepared.
    pub provider: &'a str,
    /// Every current environment credential, including suppressed sources.
    pub environments: &'a [EnvironmentLogin],
    /// Current provider-owned singleton credentials.
    pub singleton_seeds: &'a [ProviderSingletonSeed],
    /// Model whose scoped cooldowns selection must honor.
    pub model: Option<&'a str>,
}

fn manual_login_source(source: &str) -> bool {
    let source = source.trim().to_ascii_lowercase();
    source == "manual" || source.starts_with("manual:")
}

fn borrowed_login_source(provider: &str, source: &str) -> bool {
    !matches!(
        (provider, source),
        ("anthropic", "hermes_pkce")
            | ("minimax-oauth", "oauth")
            | ("nous" | "openai-codex" | "xai-oauth", "device_code")
    )
}

fn prunable_login_source(provider: &str, source: &str) -> bool {
    source == "hermes_pkce"
        || (provider == "minimax-oauth" && source == "oauth")
        || borrowed_login_source(provider, source)
}

fn upsert_login_row(
    rows: &mut Vec<StoredLogin>,
    source: &str,
    base_url: String,
    secret_fingerprint: &str,
    oauth: Option<OAuthStartupFacts>,
) {
    let matching: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter_map(|(index, row)| (row.source == source).then_some(index))
        .collect();
    if let Some((&first, duplicates)) = matching.split_first() {
        for index in duplicates.iter().rev() {
            rows.remove(*index);
        }
        let row = &mut rows[first];
        let token_changed = row.secret_fingerprint.as_deref() != Some(secret_fingerprint);
        row.base_url = base_url;
        row.secret_state = LoginSecretState::Usable;
        row.secret_fingerprint = Some(secret_fingerprint.to_owned());
        row.oauth = oauth;
        if token_changed {
            row.status = StoredLoginStatus::Ready;
            row.exhausted_until_seconds = None;
            row.model_cooldowns.clear();
        }
        return;
    }
    let priority = rows
        .iter()
        .map(|row| row.priority)
        .max()
        .map_or(0, |priority| priority.saturating_add(1));
    rows.push(StoredLogin {
        id: source.to_owned(),
        source: source.to_owned(),
        priority,
        base_url,
        secret_state: LoginSecretState::Usable,
        status: StoredLoginStatus::Ready,
        secret_fingerprint: Some(secret_fingerprint.to_owned()),
        oauth,
        exhausted_until_seconds: None,
        model_cooldowns: BTreeMap::new(),
    });
}

fn anthropic_source_rank(source: &str) -> usize {
    match source {
        "env:ANTHROPIC_TOKEN" => 0,
        "env:CLAUDE_CODE_OAUTH_TOKEN" => 1,
        "hermes_pkce" => 2,
        "claude_code" => 3,
        "env:ANTHROPIC_API_KEY" => 4,
        _ => 5,
    }
}

fn normalize_pool_priorities(provider: &str, rows: &mut [StoredLogin]) {
    if provider != "anthropic" {
        return;
    }
    let mut manual: Vec<usize> = (0..rows.len())
        .filter(|index| manual_login_source(&rows[*index].source))
        .collect();
    manual.sort_by_key(|index| (rows[*index].priority, *index));
    let mut seeded: Vec<usize> = (0..rows.len())
        .filter(|index| !manual_login_source(&rows[*index].source))
        .collect();
    seeded.sort_by(|left, right| {
        let left_row = &rows[*left];
        let right_row = &rows[*right];
        (
            anthropic_source_rank(&left_row.source),
            left_row.priority,
            &left_row.source,
            *left,
        )
            .cmp(&(
                anthropic_source_rank(&right_row.source),
                right_row.priority,
                &right_row.source,
                *right,
            ))
    });
    manual.extend(seeded);
    for (priority, index) in manual.into_iter().enumerate() {
        rows[index].priority = i64::try_from(priority).unwrap_or(i64::MAX);
    }
}

/// Clone rows and apply every fresh singleton and environment fact in memory.
#[must_use]
pub fn hydrate_login_rows_offline(
    stored: &[StoredLogin],
    facts: &OfflineLoginFacts<'_>,
    now_seconds: i64,
) -> Vec<StoredLogin> {
    let mut rows = stored.to_vec();
    let mut active_sources = BTreeSet::new();
    for seed in facts.singleton_seeds {
        active_sources.insert(seed.source.as_str());
        upsert_login_row(
            &mut rows,
            &seed.source,
            seed.base_url.clone(),
            &seed.secret_fingerprint,
            seed.oauth,
        );
    }
    for environment in facts.environments {
        if environment.suppressed {
            continue;
        }
        active_sources.insert(environment.source.as_str());
        let base_url = environment
            .endpoint_override
            .as_deref()
            .map(str::trim)
            .filter(|url| !url.is_empty())
            .map_or_else(
                || {
                    offline_zai_base_url(
                        &environment.secret_fingerprint,
                        &environment.default_base_url,
                        environment.zai_facts.as_ref(),
                        now_seconds,
                    )
                },
                str::to_owned,
            );
        upsert_login_row(
            &mut rows,
            &environment.source,
            base_url,
            &environment.secret_fingerprint,
            None,
        );
    }
    rows.retain(|row| {
        manual_login_source(&row.source)
            || row.source.starts_with("env:")
            || active_sources.contains(row.source.as_str())
            || !prunable_login_source(facts.provider, &row.source)
    });
    normalize_pool_priorities(facts.provider, &mut rows);
    rows
}

/// Whether startup would refresh an OAuth login before handing it out.
#[must_use]
pub fn oauth_entry_needs_refresh(login: &StoredLogin, now_seconds: i64) -> bool {
    let Some(oauth) = login.oauth else {
        return false;
    };
    if oauth.refresh_policy == OAuthRefreshPolicy::Deferred {
        return false;
    }
    oauth.expires_at_seconds.is_some_and(|expires_at| {
        expires_at <= now_seconds.saturating_add(oauth.refresh_skew_seconds)
    })
}

/// Whether a pick skips a due login instead of attempting a network refresh.
#[must_use]
pub fn pick_skips_unrefreshable(login: &StoredLogin, now_seconds: i64) -> bool {
    login.oauth.is_some_and(|oauth| !oauth.has_refresh_token)
        && oauth_entry_needs_refresh(login, now_seconds)
}

fn valid_authority_port(authority: &str) -> bool {
    if let Some(bracketed) = authority.strip_prefix('[') {
        let Some((address, remainder)) = bracketed.split_once(']') else {
            return false;
        };
        return !address.is_empty()
            && (remainder.is_empty()
                || remainder.strip_prefix(':').is_some_and(|port| {
                    !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit())
                }));
    }
    if authority.contains(['[', ']']) {
        return false;
    }
    match authority.rsplit_once(':') {
        Some((_host, port)) => !port.is_empty() && port.bytes().all(|byte| byte.is_ascii_digit()),
        None => true,
    }
}

/// Validate and normalize an HTTP login endpoint for startup comparisons.
#[must_use]
pub fn normalized_login_url(url: &str) -> Option<String> {
    let url = url.trim();
    if url.is_empty() || url.chars().any(char::is_whitespace) {
        return None;
    }
    let (remainder, scheme) = if let Some(remainder) = url.strip_prefix("https://") {
        (remainder, "https://")
    } else {
        (url.strip_prefix("http://")?, "http://")
    };
    let authority = remainder.split('/').next().unwrap_or_default();
    if authority.is_empty()
        || authority.contains('@')
        || authority.contains(['?', '#'])
        || !valid_authority_port(authority)
    {
        return None;
    }
    let suffix = remainder[authority.len()..].trim_end_matches('/');
    Some(format!(
        "{scheme}{}{suffix}",
        authority.to_ascii_lowercase()
    ))
}

fn versionless_login_url(url: &str) -> Option<String> {
    normalized_login_url(url).map(|url| {
        url.strip_suffix("/v1")
            .map_or_else(|| url.clone(), str::to_owned)
    })
}

/// Observable, side-effect-free result of one login preview.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoginPreview {
    /// Normalized endpoints startup may pick; `None` represents a placeholder.
    pub pickable_urls: BTreeSet<Option<String>>,
    /// Cloned rows after offline hydration.
    pub hydrated_rows: Vec<StoredLogin>,
    /// Network probes attempted; always zero for this offline planner.
    pub network_probes: usize,
    /// Persistent writes attempted; always zero for this preview planner.
    pub persisted_writes: usize,
}

fn has_active_model_cooldown(row: &StoredLogin, model: Option<&str>, now_seconds: i64) -> bool {
    if let Some(model) = model {
        return row
            .model_cooldowns
            .get(model)
            .is_some_and(|cooldown| cooldown.until_seconds > now_seconds);
    }
    row.model_cooldowns.values().any(|cooldown| {
        cooldown.kind == ModelCooldownKind::RateWindow && cooldown.until_seconds > now_seconds
    })
}

/// Filter hydrated rows exactly for read-only startup selection.
#[must_use]
pub fn eligible_pool_entries<'a>(
    rows: &'a [StoredLogin],
    model: Option<&str>,
    now_seconds: i64,
) -> Vec<&'a StoredLogin> {
    rows.iter()
        .filter(|row| row.status == StoredLoginStatus::Ready)
        .filter(|row| row.secret_state != LoginSecretState::Missing)
        .filter(|row| {
            row.exhausted_until_seconds
                .is_none_or(|until| until <= now_seconds)
        })
        .filter(|row| !has_active_model_cooldown(row, model, now_seconds))
        .collect()
}

/// Hydrate, filter, and select login URLs exactly as startup can, without I/O.
#[must_use]
pub fn preview_logins_offline(
    stored: &[StoredLogin],
    facts: &OfflineLoginFacts<'_>,
    strategy: LoginPoolStrategy,
    profile_seeds_pool: bool,
    login_store_readable: bool,
    now_seconds: i64,
) -> LoginPreview {
    if profile_seeds_pool || !login_store_readable {
        return LoginPreview {
            pickable_urls: BTreeSet::new(),
            hydrated_rows: stored.to_vec(),
            network_probes: 0,
            persisted_writes: 0,
        };
    }
    let mut preview = LoginPreview {
        pickable_urls: BTreeSet::new(),
        hydrated_rows: hydrate_login_rows_offline(stored, facts, now_seconds),
        network_probes: 0,
        persisted_writes: 0,
    };
    let mut eligible = eligible_pool_entries(&preview.hydrated_rows, facts.model, now_seconds);
    eligible.retain(|row| !pick_skips_unrefreshable(row, now_seconds));
    eligible.sort_by_key(|row| row.priority);
    if strategy == LoginPoolStrategy::FillFirst {
        eligible.truncate(1);
    }
    for row in eligible {
        match row.secret_state {
            LoginSecretState::Missing => {}
            LoginSecretState::Placeholder => {
                preview.pickable_urls.insert(None);
            }
            LoginSecretState::Usable => {
                if let Some(url) = normalized_login_url(&row.base_url) {
                    preview.pickable_urls.insert(Some(url));
                }
            }
        }
    }
    preview
}

/// Regional Bedrock startup configuration relevant to identity resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BedrockStartup {
    /// Configured region; absent uses environment and SDK resolution.
    pub region: Option<String>,
    /// Whether the configuration section has the mapping shape startup requires.
    pub section_is_mapping: bool,
}

/// Startup modes that change how saved login rows participate in identity checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupRouteModes {
    /// Whether a named custom route already claims the requested spelling.
    pub named_custom_claim: bool,
    /// Whether this provider bypasses stored-login selection.
    pub external_process: bool,
    /// Whether provider-specific seeding must be left to actual startup.
    pub profile_seeds_pool: bool,
}

/// Provider and startup facts consulted by a provider-alias identity check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupRouteFacts {
    /// Canonical provider selected by startup.
    pub provider: String,
    /// Startup's routing and pool modes.
    pub modes: StartupRouteModes,
    /// Saved login rows for this provider.
    pub stored_logins: Vec<StoredLogin>,
    /// Every fresh environment row fact.
    pub environments: Vec<EnvironmentLogin>,
    /// Current provider-owned singleton rows.
    pub singleton_seeds: Vec<ProviderSingletonSeed>,
    /// Selection strategy configured for the pool.
    pub pool_strategy: LoginPoolStrategy,
    /// Whether saved rows could be read.
    pub login_store_readable: bool,
    /// Whether OpenRouter's special environment-key selection found a usable key.
    pub openrouter_env_key_available: bool,
    /// Provider spellings whose configuration explicitly disables them.
    pub disabled_providers: BTreeSet<String>,
    /// Timestamp used for cache and OAuth decisions.
    pub now_seconds: i64,
    /// Explicit configuration, environment, and default endpoint candidates.
    pub configured_urls: Vec<String>,
    /// Regional Bedrock configuration, for that provider only.
    pub bedrock: Option<BedrockStartup>,
    /// Offline environment and SDK region candidates for Bedrock.
    pub bedrock_regions: BedrockRegionCandidates,
}

/// Built-in provider identity accepted at a live startup endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupProviderIdentity {
    /// Canonical built-in provider name.
    pub provider: String,
}

fn canonical_provider_name(name: &str) -> &str {
    match name {
        "glm" | "z-ai" | "z.ai" | "zhipu" => "zai",
        "google" | "google-gemini" | "google-ai-studio" => "gemini",
        "x-ai" | "x.ai" | "grok" => "xai",
        "grok-oauth" | "x-ai-oauth" | "xai-grok-oauth" => "xai-oauth",
        "kimi" | "kimi-for-coding" | "moonshot" => "kimi-coding",
        "kimi-cn" | "moonshot-cn" => "kimi-coding-cn",
        "step" | "stepfun-coding-plan" => "stepfun",
        "arcee-ai" | "arceeai" => "arcee",
        "gmi-cloud" | "gmicloud" => "gmi",
        "actual-computer" | "actualcomputer" | "aci" => "actual",
        "minimax-china" | "minimax_cn" => "minimax-cn",
        "minimax-portal" | "minimax-global" | "minimax_oauth" => "minimax-oauth",
        "alibaba_coding" | "alibaba-coding" | "alibaba_coding_plan" => "alibaba-coding-plan",
        "claude" | "claude-code" => "anthropic",
        "aigateway" | "vercel" | "vercel-ai-gateway" => "ai-gateway",
        "opencode" | "zen" => "opencode-zen",
        "qwen-portal" | "qwen-cli" => "qwen-oauth",
        "hf" | "hugging-face" | "huggingface-hub" => "huggingface",
        "mimo" | "xiaomi-mimo" => "xiaomi",
        "tencent" | "tokenhub" | "tencent-cloud" | "tencentmaas" => "tencent-tokenhub",
        "tokenplan" | "tencent-lkeap" => "tencent-tokenplan",
        "aws" | "aws-bedrock" | "amazon-bedrock" | "amazon" => "bedrock",
        "go" | "opencode-go-sub" => "opencode-go",
        "kilo" | "kilo-code" | "kilo-gateway" => "kilocode",
        "lm-studio" | "lm_studio" => "lmstudio",
        "chatgpt" | "chatgpt-codex" => "openai-codex",
        "or" | "open-router" | "openai" => "openrouter",
        "ollama_cloud" => "ollama-cloud",
        "local" | "ollama" | "vllm" | "llamacpp" | "llama.cpp" | "llama-cpp" => "custom",
        other => other,
    }
}

fn provider_identity(provider: &str) -> StartupProviderIdentity {
    StartupProviderIdentity {
        provider: provider.to_owned(),
    }
}

/// Resolve a provider alias from stored-login and regional startup endpoints.
#[must_use]
pub fn resolve_startup_provider_identity(
    facts: &StartupRouteFacts,
    requested: &str,
    base_url: &str,
    model: &str,
) -> Option<StartupProviderIdentity> {
    let requested = requested.trim().to_ascii_lowercase();
    if requested.is_empty()
        || matches!(
            requested.as_str(),
            "auto" | "custom" | "local" | "localhost"
        )
        || requested.starts_with("custom:")
        || facts.modes.named_custom_claim
    {
        return None;
    }
    let configured_provider = facts.provider.trim().to_ascii_lowercase();
    let provider = canonical_provider_name(&configured_provider);
    if provider == "custom" || canonical_provider_name(&requested) != provider {
        return None;
    }
    if facts.disabled_providers.iter().any(|disabled| {
        let disabled = disabled.trim().to_ascii_lowercase();
        disabled == requested || canonical_provider_name(&disabled) == provider
    }) {
        return None;
    }
    if provider == "openrouter" {
        let live = versionless_login_url(base_url)?;
        let matches = !facts.configured_urls.is_empty()
            && facts
                .configured_urls
                .iter()
                .all(|url| versionless_login_url(url).as_ref() == Some(&live))
            && (requested == "openrouter" || facts.openrouter_env_key_available);
        return matches.then(|| provider_identity(provider));
    }
    if provider != "bedrock" {
        let live = versionless_login_url(base_url)?;
        if !facts.modes.external_process {
            let offline = OfflineLoginFacts {
                provider,
                environments: &facts.environments,
                singleton_seeds: &facts.singleton_seeds,
                model: Some(model),
            };
            let preview = preview_logins_offline(
                &facts.stored_logins,
                &offline,
                facts.pool_strategy,
                facts.modes.profile_seeds_pool,
                facts.login_store_readable,
                facts.now_seconds,
            );
            if preview
                .pickable_urls
                .iter()
                .flatten()
                .any(|url| versionless_login_url(url).as_ref() == Some(&live))
            {
                return Some(provider_identity(provider));
            }
            if !preview.pickable_urls.is_empty() && !preview.pickable_urls.contains(&None) {
                return None;
            }
        }
        let matches = !facts.configured_urls.is_empty()
            && facts
                .configured_urls
                .iter()
                .all(|url| versionless_login_url(url).as_ref() == Some(&live));
        return matches.then(|| provider_identity(provider));
    }
    if facts
        .bedrock
        .as_ref()
        .is_some_and(|bedrock| !bedrock.section_is_mapping)
    {
        return None;
    }
    let configured_region = facts
        .bedrock
        .as_ref()
        .and_then(|bedrock| bedrock.region.as_deref());
    let endpoint =
        bedrock_endpoint_with_region_candidates(configured_region, &facts.bedrock_regions, model);
    let live = normalized_login_url(base_url)?;
    (normalized_login_url(&endpoint.base_url) == Some(live)).then(|| provider_identity(provider))
}

#[cfg(test)]
#[allow(clippy::float_cmp, clippy::too_many_lines)]
mod tests {
    use super::*;

    const LOCAL: &str = "http://127.0.0.1:9/local/v1";
    const MOVED: &str = "http://127.0.0.1:9/moved/v1";
    const GENERIC: &str = "https://api.z.ai/api/paas/v4";
    const CODING: &str = "https://api.z.ai/api/coding/paas/v4";
    const CHINA: &str = "https://open.bigmodel.cn/api/paas/v4";

    fn hold(retry_after_seconds: Option<f64>) -> ProviderHttpError {
        ProviderHttpError {
            status_code: 402,
            metadata_reason: Some(IN_FLIGHT_CREDIT_HOLD_REASON.to_owned()),
            metadata_limit_source: Some(IN_FLIGHT_CREDIT_LIMIT_SOURCE.to_owned()),
            metadata_retry_after_seconds: retry_after_seconds,
            ..ProviderHttpError::default()
        }
    }

    fn complete(text: &str) -> ProxyTurnResult {
        ProxyTurnResult {
            final_response: Some(text.to_owned()),
            completed: Some(true),
            ..ProxyTurnResult::default()
        }
    }

    fn login(priority: i64, base_url: &str) -> StoredLogin {
        StoredLogin {
            id: format!("row-{priority}"),
            source: "manual".to_owned(),
            priority,
            base_url: base_url.to_owned(),
            secret_state: LoginSecretState::Usable,
            status: StoredLoginStatus::Ready,
            secret_fingerprint: None,
            oauth: None,
            exhausted_until_seconds: None,
            model_cooldowns: BTreeMap::new(),
        }
    }

    fn offline<'a>(
        provider: &'a str,
        environments: &'a [EnvironmentLogin],
    ) -> OfflineLoginFacts<'a> {
        OfflineLoginFacts {
            provider,
            environments,
            singleton_seeds: &[],
            model: None,
        }
    }

    fn route_facts(provider: &str, rows: Vec<StoredLogin>) -> StartupRouteFacts {
        StartupRouteFacts {
            provider: provider.to_owned(),
            modes: StartupRouteModes {
                named_custom_claim: false,
                external_process: false,
                profile_seeds_pool: false,
            },
            stored_logins: rows,
            environments: Vec::new(),
            singleton_seeds: Vec::new(),
            pool_strategy: LoginPoolStrategy::FillFirst,
            login_store_readable: true,
            openrouter_env_key_available: false,
            disabled_providers: BTreeSet::new(),
            now_seconds: 2_000,
            configured_urls: Vec::new(),
            bedrock: None,
            bedrock_regions: BedrockRegionCandidates::default(),
        }
    }

    fn environment(source: &str, fingerprint: &str, url: &str) -> EnvironmentLogin {
        EnvironmentLogin {
            source: source.to_owned(),
            secret_fingerprint: fingerprint.to_owned(),
            endpoint_override: Some(url.to_owned()),
            default_base_url: GENERIC.to_owned(),
            suppressed: false,
            zai_facts: None,
        }
    }

    fn singleton(source: &str, fingerprint: &str, url: &str) -> ProviderSingletonSeed {
        ProviderSingletonSeed {
            source: source.to_owned(),
            base_url: url.to_owned(),
            secret_fingerprint: fingerprint.to_owned(),
            oauth: None,
        }
    }

    fn identity(facts: &StartupRouteFacts, requested: &str, url: &str) -> Option<String> {
        resolve_startup_provider_identity(facts, requested, url, "m")
            .map(|identity| identity.provider)
    }

    #[test]
    fn only_the_marked_402_is_a_waitable_credit_hold() {
        assert_eq!(
            classify_provider_failure(&hold(Some(120.0))),
            ProviderFailureClass::InFlightCreditHold
        );
        let other = ProviderHttpError {
            status_code: 402,
            metadata_reason: Some("weight_exceeds_budget".to_owned()),
            metadata_limit_source: Some("openrouter_credits".to_owned()),
            response_retry_after_seconds: Some(120.0),
            ..ProviderHttpError::default()
        };
        assert_eq!(
            classify_provider_failure(&other),
            ProviderFailureClass::Billing
        );
        assert_eq!(
            plan_credit_recovery(&other, true),
            CreditRecovery::BillingFailure
        );
        let usage_window = ProviderHttpError {
            status_code: 402,
            periodic_usage_limit: true,
            transient_usage_limit: true,
            response_retry_after_seconds: Some(12.0),
            ..ProviderHttpError::default()
        };
        assert_eq!(
            classify_provider_failure(&usage_window),
            ProviderFailureClass::RateLimit
        );
        let bench = credential_bench_for_http_402(&usage_window);
        assert!(bench.rate_limited);
        assert_eq!(bench.reset_after_seconds, Some(12.0));
        let throttled = ProviderHttpError::new(429);
        assert_eq!(
            classify_provider_failure(&throttled),
            ProviderFailureClass::RateLimit
        );
        assert_eq!(
            plan_credit_recovery(&throttled, false),
            CreditRecovery::Wait {
                retry_after_seconds: None
            }
        );
        assert_eq!(
            plan_credit_recovery(&ProviderHttpError::new(500), true),
            CreditRecovery::NotCreditRelated
        );
    }

    #[test]
    fn credit_retry_delay_obeys_source_order_and_rejects_hot_loop_values() {
        let mut error = hold(Some(120.0));
        error.body_retry_after_seconds = Some(4.0);
        error.response_retry_after_seconds = Some(2.0);
        assert_eq!(error.retry_after_seconds(), Some(2.0));
        error.response_retry_after_seconds = Some(0.0);
        assert_eq!(error.retry_after_seconds(), Some(4.0));
        error.body_retry_after_seconds = Some(f64::NAN);
        assert_eq!(error.retry_after_seconds(), Some(120.0));
        error.metadata_retry_after_seconds = Some(-1.0);
        assert_eq!(error.retry_after_seconds(), None);
    }

    #[test]
    fn an_idle_sibling_takes_any_hold_while_a_sole_key_waits() {
        for seconds in [2.0, 120.0] {
            let error = hold(Some(seconds));
            assert_eq!(
                plan_credit_recovery(&error, true),
                CreditRecovery::SwitchToIdleCredential
            );
            assert_eq!(
                plan_credit_recovery(&error, false),
                CreditRecovery::Wait {
                    retry_after_seconds: Some(seconds)
                }
            );
            assert!(first_failure_rotates(&error, false, false, true));
            assert!(!first_failure_rotates(&error, false, false, false));
        }
        let bench = credential_bench_for_http_402(&hold(Some(120.0)));
        assert_eq!(bench.status_code, 429);
        assert!(bench.rate_limited);
        assert_eq!(bench.reset_after_seconds, Some(120.0));
        assert!(CREDIT_HOLD_WAIT_REASON.contains("in progress"));
    }

    #[test]
    fn one_outcome_decides_goal_evidence_for_complete_cut_off_and_stopped_turns() {
        assert_eq!(
            classify_turn_outcome(None),
            EvaluatedTurnOutcome::Unfinished
        );
        assert!(!is_goal_evidence_turn(None));
        assert_eq!(
            classify_turn_outcome(Some(&complete("answer"))),
            EvaluatedTurnOutcome::Complete
        );
        let cut = partial_result("half", Some("cut off"), false, true, None);
        assert_eq!(
            classify_turn_outcome(Some(&cut)),
            EvaluatedTurnOutcome::Unfinished
        );
        assert!(!is_goal_evidence_turn(Some(&cut)));
        let stopped = ProxyTurnResult {
            interrupted: true,
            completed: Some(false),
            ..complete("half")
        };
        assert_eq!(
            classify_turn_outcome(Some(&stopped)),
            EvaluatedTurnOutcome::Interrupted
        );
        assert!(!is_goal_evidence_turn(Some(&stopped)));
        let handoff = ProxyTurnResult {
            final_response: Some("did 3 of 5".to_owned()),
            completed: Some(false),
            turn_exit_reason: Some("max_iterations_reached(3/3)".to_owned()),
            ..ProxyTurnResult::default()
        };
        assert_eq!(
            classify_turn_outcome(Some(&handoff)),
            EvaluatedTurnOutcome::BudgetHandoff
        );
        assert!(is_goal_evidence_turn(Some(&handoff)));
    }

    #[test]
    fn kept_answer_and_notice_rules_drive_terminal_status() {
        assert_eq!(program_outcome(None), None);
        let notice = partial_result("cut off", None, false, false, None);
        assert!(!kept_answer_text(&notice));
        assert_eq!(
            program_outcome(Some(&notice)),
            Some(ProgramOutcome::Error("cut off".to_owned()))
        );
        let fragment = partial_result("half", Some("cut off"), false, true, None);
        assert!(kept_answer_text(&fragment));
        assert_eq!(program_outcome(Some(&fragment)), Some(ProgramOutcome::Done));
        let overridden = ProxyTurnResult {
            answer_kept: Some(false),
            ..fragment
        };
        assert!(!kept_answer_text(&overridden));
        let failed_copy = ProxyTurnResult {
            final_response: Some("refused".to_owned()),
            error: Some("different copy".to_owned()),
            failed: true,
            ..ProxyTurnResult::default()
        };
        assert!(!kept_answer_text(&failed_copy));
        assert_eq!(
            program_outcome(Some(&ProxyTurnResult {
                interrupted: true,
                ..ProxyTurnResult::default()
            })),
            Some(ProgramOutcome::Idle)
        );
    }

    #[test]
    fn recovered_same_turn_text_completes_at_the_iteration_cap() {
        for cap in [2, 3] {
            assert!(turn_completed_at_iteration_cap(
                Some("answer"),
                false,
                false,
                cap,
                cap,
                "fallback_prior_turn_content"
            ));
        }
        assert!(!turn_completed_at_iteration_cap(
            Some(""),
            false,
            false,
            2,
            2,
            "fallback_prior_turn_content"
        ));
        assert!(turn_completed_at_iteration_cap(
            Some("answer"),
            false,
            false,
            1,
            2,
            "other"
        ));
        assert!(turn_completed_at_iteration_cap(
            Some("answer"),
            false,
            false,
            2,
            2,
            "text_response(done)"
        ));
    }

    #[test]
    fn receipt_preserves_answer_and_cli_passthrough_fields() {
        for raw in [
            partial_result("notice only", Some("internal notice"), false, false, None),
            partial_result("half\n\nnotice", Some("no room"), false, true, None),
        ] {
            let receipt = project_cli_turn_receipt(
                &raw,
                false,
                true,
                Some("before"),
                Some("billing"),
                Some("reasoning"),
            );
            assert_eq!(receipt.turn.answer_kept, raw.answer_kept);
            assert_eq!(receipt.turn.turn_exit_reason, raw.turn_exit_reason);
            assert_eq!(receipt.pre_transform_response.as_deref(), Some("before"));
            assert_eq!(receipt.billing_block.as_deref(), Some("billing"));
            assert_eq!(receipt.last_reasoning.as_deref(), Some("reasoning"));
            assert!(receipt.response_transformed);
            assert!(!receipt.response_previewed);
            assert_eq!(
                receipt_program_outcome(&receipt),
                program_outcome(Some(&raw))
            );
        }
    }

    #[test]
    fn proxy_completion_survives_close_errors_but_early_drops_are_partial() {
        let clean = proxy_stream_result("answer", true, None, "closed early");
        let close_error = proxy_stream_result("answer", true, Some("reset"), "closed early");
        assert_eq!(clean, close_error);
        assert!(is_goal_evidence_turn(Some(&close_error)));
        assert_eq!(
            classify_turn_outcome(Some(&clean)),
            EvaluatedTurnOutcome::Complete
        );
        let empty_done = proxy_stream_result("", true, Some("reset"), "closed early");
        assert_eq!(
            empty_done,
            proxy_stream_result("", true, None, "closed early")
        );
        let partial = proxy_stream_result("half", false, Some("reset"), "closed early");
        assert_eq!(
            classify_turn_outcome(Some(&partial)),
            EvaluatedTurnOutcome::Unfinished
        );
        assert!(kept_answer_text(&partial));
        assert!(!is_goal_evidence_turn(Some(&partial)));
        let empty = proxy_stream_result("", false, None, "closed early");
        assert!(empty.failed);
        assert!(!kept_answer_text(&empty));
        assert_eq!(empty.failure.map(|failure| failure.retryable), Some(true));
    }

    #[test]
    fn proxy_failures_are_stamped_before_overflow_persistence() {
        for (status, retryable) in [(400, false), (408, true), (429, true), (500, true)] {
            let result =
                proxy_http_error_result(status, "HTTP 400: context length must be integer");
            assert_eq!(
                result.failure.map(|failure| failure.retryable),
                Some(retryable)
            );
            for history_len in [2, 100] {
                assert!(!is_context_overflow_failure_result(&result, history_len));
                assert_eq!(
                    persistence_disposition(&result, history_len),
                    PersistenceDisposition::FailureNotice
                );
                assert_eq!(result.final_response.as_deref(), result.error.as_deref());
            }
        }
        let legacy_long = ProxyTurnResult {
            failed: true,
            error: Some("HTTP 400: bad request".to_owned()),
            ..ProxyTurnResult::default()
        };
        assert!(is_context_overflow_failure_result(&legacy_long, 100));
        assert!(!is_context_overflow_failure_result(&legacy_long, 2));
        let stamped = ProxyTurnResult {
            failed: true,
            error: Some("prompt is too long".to_owned()),
            failure: Some(TurnFailureStamp {
                reason: StampedFailureReason::ContextOverflow,
                retryable: false,
            }),
            ..ProxyTurnResult::default()
        };
        assert!(is_context_overflow_failure_result(&stamped, 2));
        let compressed = ProxyTurnResult {
            failed: true,
            compression: TurnCompressionState::Exhausted,
            ..ProxyTurnResult::default()
        };
        assert!(is_context_overflow_failure_result(&compressed, 2));
    }

    #[test]
    fn complete_failure_wire_codes_and_truncation_stamp_precede_persistence() {
        let cases = [
            (
                StampedFailureReason::GatewayConnection,
                "gateway_connection",
            ),
            (StampedFailureReason::ContextOverflow, "context_overflow"),
            (StampedFailureReason::FormatError, "format_error"),
            (
                StampedFailureReason::ContentPolicyBlocked,
                "content_policy_blocked",
            ),
            (StampedFailureReason::Truncated, "truncated"),
            (StampedFailureReason::EmptyResponse, "empty_response"),
            (StampedFailureReason::InvalidResponse, "invalid_response"),
            (StampedFailureReason::LoopError, "loop_error"),
            (
                StampedFailureReason::InterpreterShutdown,
                "interpreter_shutdown",
            ),
            (StampedFailureReason::SessionBusy, "session_busy"),
            (StampedFailureReason::HostError, "host_error"),
            (
                StampedFailureReason::MalformedToolCall,
                "malformed_tool_call",
            ),
            (StampedFailureReason::Unknown, "unknown"),
        ];
        for (reason, wire) in cases {
            assert_eq!(reason.as_str(), wire);
        }
        let truncated = partial_result(
            "partial answer",
            Some("prompt is too long but actually truncated"),
            true,
            true,
            Some(TurnFailureStamp {
                reason: StampedFailureReason::Truncated,
                retryable: true,
            }),
        );
        assert_eq!(
            truncated.failure.map(|failure| failure.reason),
            Some(StampedFailureReason::Truncated)
        );
        assert!(!is_context_overflow_failure_result(&truncated, 100));
        assert_eq!(
            persistence_disposition(&truncated, 100),
            PersistenceDisposition::FailureNotice
        );
    }

    #[test]
    fn bedrock_aliases_use_the_configured_region_and_model_endpoint() {
        let mut facts = route_facts("bedrock", Vec::<StoredLogin>::new());
        facts.bedrock = Some(BedrockStartup {
            region: Some("us-west-2".to_owned()),
            section_is_mapping: true,
        });
        let url = "https://bedrock-runtime.us-west-2.amazonaws.com";
        for alias in ["bedrock", "aws", "Amazon-Bedrock"] {
            assert_eq!(identity(&facts, alias, url).as_deref(), Some("bedrock"));
        }
        assert_eq!(identity(&facts, "custom:aws", url), None);
        assert_eq!(
            identity(
                &facts,
                "aws",
                "https://bedrock-runtime.us-east-1.amazonaws.com"
            ),
            None
        );
        let mantle = bedrock_endpoint(Some("us-west-2"), "openai.gpt-5.4");
        assert_eq!(
            mantle.base_url,
            "https://bedrock-mantle.us-west-2.api.aws/openai/v1"
        );
        assert!(!bedrock_openai_uses_mantle("us.openai.gpt-5.4"));
        facts.bedrock = Some(BedrockStartup {
            region: Some("us-west-2".to_owned()),
            section_is_mapping: false,
        });
        assert_eq!(identity(&facts, "aws", url), None);
    }

    #[test]
    fn stored_login_aliases_follow_the_same_pick_strategy_as_startup() {
        let rows = vec![login(0, MOVED), login(1, LOCAL)];
        let facts = route_facts("zai", rows);
        for alias in ["glm", "Z.AI", "zai"] {
            assert_eq!(identity(&facts, alias, MOVED).as_deref(), Some("zai"));
            assert_eq!(identity(&facts, alias, LOCAL), None);
        }
        let mut rotating = route_facts("zai", facts.stored_logins);
        rotating.pool_strategy = LoginPoolStrategy::Rotation;
        assert_eq!(identity(&rotating, "glm", MOVED).as_deref(), Some("zai"));
        assert_eq!(identity(&rotating, "glm", LOCAL).as_deref(), Some("zai"));
        assert_eq!(identity(&rotating, "kimi", LOCAL), None);
        let mut dead_first = rotating;
        dead_first.stored_logins[0].status = StoredLoginStatus::Dead;
        dead_first.pool_strategy = LoginPoolStrategy::FillFirst;
        assert_eq!(identity(&dead_first, "glm", LOCAL).as_deref(), Some("zai"));
        assert_eq!(identity(&dead_first, "glm", MOVED), None);
    }

    #[test]
    fn malformed_rows_and_placeholders_fall_back_without_leaking_other_urls() {
        let rows = vec![login(0, "http://[invalid/zen/v1"), login(1, MOVED)];
        let mut rotating = route_facts("zai", rows.clone());
        rotating.pool_strategy = LoginPoolStrategy::Rotation;
        assert_eq!(identity(&rotating, "glm", MOVED).as_deref(), Some("zai"));
        let fill_first = route_facts("zai", rows);
        assert_eq!(identity(&fill_first, "glm", MOVED), None);
        let mut configured = fill_first;
        configured.configured_urls = vec![GENERIC.to_owned()];
        assert_eq!(
            identity(&configured, "glm", GENERIC).as_deref(),
            Some("zai")
        );
        let mut placeholder = route_facts("zai", vec![login(0, MOVED), login(1, LOCAL)]);
        placeholder.stored_logins[0].secret_state = LoginSecretState::Placeholder;
        placeholder.configured_urls = vec![LOCAL.to_owned()];
        assert_eq!(identity(&placeholder, "glm", LOCAL).as_deref(), Some("zai"));
        let mut unreadable = placeholder;
        unreadable.login_store_readable = false;
        unreadable.stored_logins[0].secret_state = LoginSecretState::Usable;
        assert_eq!(identity(&unreadable, "glm", MOVED), None);
        assert_eq!(identity(&unreadable, "glm", LOCAL).as_deref(), Some("zai"));
    }

    #[test]
    fn environment_hydration_revives_and_adds_rows_without_disk_reordering() {
        let mut saved = login(0, LOCAL);
        saved.source = "env:GLM_API_KEY".to_owned();
        saved.secret_state = LoginSecretState::Missing;
        saved.secret_fingerprint = Some("old".to_owned());
        saved.status = StoredLoginStatus::Dead;
        let spare = login(1, MOVED);
        let stored = vec![saved, spare];
        let environment = EnvironmentLogin {
            source: "env:GLM_API_KEY".to_owned(),
            secret_fingerprint: "new".to_owned(),
            endpoint_override: Some(LOCAL.to_owned()),
            default_base_url: GENERIC.to_owned(),
            suppressed: false,
            zai_facts: None,
        };
        let preview = preview_logins_offline(
            &stored,
            &offline("zai", std::slice::from_ref(&environment)),
            LoginPoolStrategy::Rotation,
            false,
            true,
            2_000,
        );
        assert_eq!(stored[0].status, StoredLoginStatus::Dead);
        assert_eq!(stored[0].base_url, LOCAL);
        assert_eq!(preview.hydrated_rows[0].status, StoredLoginStatus::Ready);
        assert_eq!(preview.hydrated_rows[0].priority, 0);
        assert_eq!(preview.hydrated_rows[1].priority, 1);
        assert_eq!(preview.network_probes, 0);
        assert_eq!(preview.persisted_writes, 0);
        assert!(preview.pickable_urls.contains(&normalized_login_url(LOCAL)));
        assert!(preview.pickable_urls.contains(&normalized_login_url(MOVED)));
    }

    #[test]
    fn zai_offline_fallback_uses_startup_facts_not_the_removed_saved_url() {
        let current = ZaiCachedEndpoint {
            key_fingerprint: "current".to_owned(),
            base_url: CODING.to_owned(),
            endpoint_id: "coding-global".to_owned(),
            probe_order_current: true,
            recheck_after_seconds: None,
        };
        let facts = ZaiStartupFacts {
            cached: Some(current),
            unpersisted_base_url: None,
        };
        assert_eq!(
            offline_zai_base_url("current", GENERIC, Some(&facts), 2_000),
            CODING
        );
        assert_eq!(
            offline_zai_base_url("rotated", GENERIC, Some(&facts), 2_000),
            GENERIC
        );
        assert_eq!(
            offline_zai_base_url("current", GENERIC, None, 2_000),
            GENERIC
        );
        let stale = ZaiStartupFacts {
            cached: Some(ZaiCachedEndpoint {
                key_fingerprint: "current".to_owned(),
                base_url: CHINA.to_owned(),
                endpoint_id: "cn".to_owned(),
                probe_order_current: false,
                recheck_after_seconds: Some(1),
            }),
            unpersisted_base_url: None,
        };
        assert_eq!(
            offline_zai_base_url("current", GENERIC, Some(&stale), 2_000),
            CHINA
        );
        let uncached = EnvironmentLogin {
            source: "env:GLM_API_KEY".to_owned(),
            secret_fingerprint: "uncached".to_owned(),
            endpoint_override: None,
            default_base_url: GENERIC.to_owned(),
            suppressed: false,
            zai_facts: Some(ZaiStartupFacts::default()),
        };
        let preview = preview_logins_offline(
            &[],
            &offline("zai", std::slice::from_ref(&uncached)),
            LoginPoolStrategy::FillFirst,
            false,
            true,
            2_000,
        );
        assert!(
            preview
                .pickable_urls
                .contains(&normalized_login_url(GENERIC))
        );
        assert!(!preview.pickable_urls.contains(&normalized_login_url(CHINA)));
        assert_eq!(preview.network_probes, 0);
    }

    #[test]
    fn due_oauth_without_refresh_yields_to_the_next_login() {
        for policy in [
            OAuthRefreshPolicy::ExpiryStamped,
            OAuthRefreshPolicy::AccessToken,
        ] {
            for expired in [false, true] {
                let mut first = login(0, MOVED);
                first.oauth = Some(OAuthStartupFacts {
                    refresh_policy: policy,
                    expires_at_seconds: Some(if expired { 1_000 } else { 90_000 }),
                    refresh_skew_seconds: 120,
                    has_refresh_token: false,
                });
                let facts = route_facts("anthropic", vec![first, login(1, LOCAL)]);
                let expected = if expired { LOCAL } else { MOVED };
                let refused = if expired { MOVED } else { LOCAL };
                assert_eq!(
                    identity(&facts, "claude", expected).as_deref(),
                    Some("anthropic")
                );
                assert_eq!(identity(&facts, "claude", refused), None);
            }
        }
        let mut deferred = login(0, MOVED);
        deferred.oauth = Some(OAuthStartupFacts {
            refresh_policy: OAuthRefreshPolicy::Deferred,
            expires_at_seconds: None,
            refresh_skew_seconds: 120,
            has_refresh_token: false,
        });
        assert!(!oauth_entry_needs_refresh(&deferred, 2_000));
        assert!(!pick_skips_unrefreshable(&deferred, 2_000));
    }

    #[test]
    fn provider_owned_seeding_and_custom_claims_fail_closed_for_previews() {
        let mut profile_owned = route_facts("zai", vec![login(0, MOVED)]);
        profile_owned.modes.profile_seeds_pool = true;
        profile_owned.configured_urls = vec![GENERIC.to_owned()];
        assert_eq!(identity(&profile_owned, "glm", MOVED), None);
        assert_eq!(
            identity(&profile_owned, "glm", GENERIC).as_deref(),
            Some("zai")
        );
        let mut custom = route_facts("bedrock", Vec::<StoredLogin>::new());
        custom.modes.named_custom_claim = true;
        custom.bedrock = Some(BedrockStartup {
            region: None,
            section_is_mapping: true,
        });
        assert_eq!(
            identity(
                &custom,
                "aws",
                "https://bedrock-runtime.us-east-1.amazonaws.com"
            ),
            None
        );
    }

    #[test]
    fn every_configured_url_candidate_must_agree() {
        let mut facts = route_facts("zai", Vec::new());
        facts.configured_urls = vec![LOCAL.to_owned(), MOVED.to_owned()];
        assert_eq!(identity(&facts, "glm", LOCAL), None);
        assert_eq!(identity(&facts, "glm", MOVED), None);
        facts.configured_urls = vec![LOCAL.to_owned(), LOCAL.to_owned()];
        assert_eq!(identity(&facts, "glm", LOCAL).as_deref(), Some("zai"));
        facts.configured_urls.clear();
        assert_eq!(identity(&facts, "glm", LOCAL), None);
    }

    #[test]
    fn missing_first_key_is_skipped_before_fill_first() {
        let mut missing = login(0, MOVED);
        missing.secret_state = LoginSecretState::Missing;
        let facts = route_facts("zai", vec![missing, login(1, LOCAL)]);
        assert_eq!(identity(&facts, "glm", LOCAL).as_deref(), Some("zai"));
        assert_eq!(identity(&facts, "glm", MOVED), None);
        let preview = preview_logins_offline(
            &facts.stored_logins,
            &offline("zai", &[]),
            LoginPoolStrategy::FillFirst,
            false,
            true,
            facts.now_seconds,
        );
        assert!(!preview.pickable_urls.contains(&None));
        assert!(!preview.pickable_urls.contains(&normalized_login_url(MOVED)));
    }

    #[test]
    fn environment_revival_requires_a_changed_fingerprint() {
        let mut unchanged = login(0, LOCAL);
        unchanged.source = "env:FIRST".to_owned();
        unchanged.secret_fingerprint = Some("same".to_owned());
        unchanged.status = StoredLoginStatus::Dead;
        unchanged.exhausted_until_seconds = Some(3_000);
        unchanged.model_cooldowns.insert(
            "m".to_owned(),
            ModelCooldown {
                until_seconds: 3_000,
                kind: ModelCooldownKind::RateWindow,
            },
        );
        let mut changed = login(1, LOCAL);
        changed.source = "env:SECOND".to_owned();
        changed.secret_fingerprint = Some("old".to_owned());
        changed.status = StoredLoginStatus::Dead;
        changed.exhausted_until_seconds = Some(3_000);
        let environments = [
            environment("env:FIRST", "same", MOVED),
            environment("env:SECOND", "new", MOVED),
        ];
        let rows = hydrate_login_rows_offline(
            &[unchanged, changed],
            &offline("zai", &environments),
            2_000,
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].status, StoredLoginStatus::Dead);
        assert_eq!(rows[0].exhausted_until_seconds, Some(3_000));
        assert_eq!(rows[0].model_cooldowns.len(), 1);
        assert_eq!(rows[0].base_url, MOVED);
        assert_eq!(rows[1].status, StoredLoginStatus::Ready);
        assert_eq!(rows[1].exhausted_until_seconds, None);
        assert!(rows[1].model_cooldowns.is_empty());
    }

    #[test]
    fn absent_oauth_expiry_never_requires_offline_refresh() {
        for policy in [
            OAuthRefreshPolicy::ExpiryStamped,
            OAuthRefreshPolicy::AccessToken,
            OAuthRefreshPolicy::Deferred,
        ] {
            let mut row = login(0, LOCAL);
            row.oauth = Some(OAuthStartupFacts {
                refresh_policy: policy,
                expires_at_seconds: None,
                refresh_skew_seconds: 120,
                has_refresh_token: false,
            });
            assert!(!oauth_entry_needs_refresh(&row, 2_000));
            assert!(!pick_skips_unrefreshable(&row, 2_000));
        }
    }

    #[test]
    fn zai_cache_compares_bare_and_prefixed_secret_fingerprints() {
        for (cached, live) in [
            ("0123456789abcdef", "sha256:0123456789abcdef"),
            ("sha256:0123456789abcdef", "0123456789abcdef"),
            ("sha256:0123456789abcdef", "sha256:0123456789abcdef"),
        ] {
            let facts = ZaiStartupFacts {
                cached: Some(ZaiCachedEndpoint {
                    key_fingerprint: cached.to_owned(),
                    base_url: CODING.to_owned(),
                    endpoint_id: "coding-global".to_owned(),
                    probe_order_current: true,
                    recheck_after_seconds: None,
                }),
                unpersisted_base_url: None,
            };
            assert_eq!(
                offline_zai_base_url(live, GENERIC, Some(&facts), 2_000),
                CODING
            );
        }
    }

    #[test]
    fn full_aliases_disabled_providers_and_openrouter_env_gate_fail_closed() {
        for (alias, provider) in [
            ("z-ai", "zai"),
            ("zhipu", "zai"),
            ("claude-code", "anthropic"),
            ("chatgpt-codex", "openai-codex"),
            ("x-ai-oauth", "xai-oauth"),
            ("xai-grok-oauth", "xai-oauth"),
            ("kimi", "kimi-coding"),
            ("kimi-for-coding", "kimi-coding"),
            ("minimax-global", "minimax-oauth"),
            ("minimax_oauth", "minimax-oauth"),
            ("ollama_cloud", "ollama-cloud"),
        ] {
            let facts = route_facts(provider, vec![login(0, LOCAL)]);
            assert_eq!(identity(&facts, alias, LOCAL).as_deref(), Some(provider));
        }
        let mut ollama_cloud = route_facts("ollama-cloud", vec![login(0, LOCAL)]);
        ollama_cloud
            .disabled_providers
            .insert("ollama_cloud".to_owned());
        assert_eq!(identity(&ollama_cloud, "ollama_cloud", LOCAL), None);
        assert_eq!(identity(&ollama_cloud, "ollama-cloud", LOCAL), None);
        let mut openrouter = route_facts("openrouter", Vec::new());
        openrouter.configured_urls = vec![LOCAL.to_owned()];
        for alias in ["or", "openai"] {
            assert_eq!(identity(&openrouter, alias, LOCAL), None);
            openrouter.openrouter_env_key_available = true;
            assert_eq!(
                identity(&openrouter, alias, LOCAL).as_deref(),
                Some("openrouter")
            );
            openrouter.openrouter_env_key_available = false;
        }
        assert_eq!(
            identity(&openrouter, "openrouter", LOCAL).as_deref(),
            Some("openrouter")
        );
        openrouter.disabled_providers.insert("openai".to_owned());
        openrouter.openrouter_env_key_available = true;
        assert_eq!(identity(&openrouter, "openai", LOCAL), None);
        assert_eq!(identity(&openrouter, "or", LOCAL), None);
    }

    #[test]
    fn bedrock_absent_section_uses_region_priority_and_keeps_v1_significant() {
        let candidates = BedrockRegionCandidates {
            aws_region: Some("env-primary".to_owned()),
            aws_default_region: Some("env-default".to_owned()),
            botocore_region: Some("sdk-region".to_owned()),
        };
        assert_eq!(
            resolve_bedrock_runtime_region(Some("config-region"), &candidates),
            "config-region"
        );
        assert_eq!(
            resolve_bedrock_runtime_region(None, &candidates),
            "env-primary"
        );
        let without_primary = BedrockRegionCandidates {
            aws_region: None,
            ..candidates.clone()
        };
        assert_eq!(
            resolve_bedrock_runtime_region(None, &without_primary),
            "env-default"
        );
        let sdk_only = BedrockRegionCandidates {
            aws_region: None,
            aws_default_region: None,
            ..candidates
        };
        assert_eq!(
            resolve_bedrock_runtime_region(None, &sdk_only),
            "sdk-region"
        );
        assert_eq!(
            resolve_bedrock_runtime_region(None, &BedrockRegionCandidates::default()),
            "us-east-1"
        );
        let mut facts = route_facts("bedrock", Vec::new());
        facts.bedrock = None;
        facts.bedrock_regions = sdk_only;
        let url = "https://bedrock-runtime.sdk-region.amazonaws.com";
        assert_eq!(
            identity(&facts, "aws-bedrock", url).as_deref(),
            Some("bedrock")
        );
        assert_eq!(identity(&facts, "aws", &format!("{url}/v1")), None);
        let mantle = "https://bedrock-mantle.us-east-1.api.aws/openai/v1";
        assert_eq!(
            resolve_startup_provider_identity(
                &route_facts("bedrock", Vec::new()),
                "aws",
                mantle,
                "openai.gpt-5.4",
            )
            .map(|identity| identity.provider)
            .as_deref(),
            Some("bedrock")
        );
        assert_eq!(
            resolve_startup_provider_identity(
                &route_facts("bedrock", Vec::new()),
                "aws",
                "https://bedrock-mantle.us-east-1.api.aws/openai",
                "openai.gpt-5.4",
            ),
            None
        );
    }

    #[test]
    fn route_normalization_lowercases_only_scheme_and_authority() {
        assert_eq!(
            normalized_login_url("https://EXAMPLE.COM/CaseSensitive/v1/").as_deref(),
            Some("https://example.com/CaseSensitive/v1")
        );
        let facts = route_facts(
            "zai",
            vec![login(0, "https://EXAMPLE.COM/CaseSensitive/v1")],
        );
        assert_eq!(
            identity(&facts, "glm", "https://example.com/CaseSensitive").as_deref(),
            Some("zai")
        );
        assert_eq!(
            identity(&facts, "glm", "https://example.com/casesensitive"),
            None
        );
    }

    #[test]
    fn singleton_seeds_cover_provider_lifecycles_and_anthropic_priority() {
        for (provider, source) in [
            ("anthropic", "hermes_pkce"),
            ("openai-codex", "device_code"),
            ("xai-oauth", "device_code"),
            ("nous", "device_code"),
            ("qwen-oauth", "qwen-cli"),
            ("minimax-oauth", "oauth"),
        ] {
            let seed = singleton(source, "new", CHINA);
            let facts = OfflineLoginFacts {
                provider,
                environments: &[],
                singleton_seeds: std::slice::from_ref(&seed),
                model: None,
            };
            let rows = hydrate_login_rows_offline(&[], &facts, 2_000);
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].source, source);
            assert_eq!(rows[0].base_url, CHINA);
        }
        let mut manual = login(9, LOCAL);
        manual.priority = 9;
        let mut stale = login(0, MOVED);
        stale.source = "claude_code".to_owned();
        let seed = singleton("hermes_pkce", "new", CHINA);
        let facts = OfflineLoginFacts {
            provider: "anthropic",
            environments: &[],
            singleton_seeds: std::slice::from_ref(&seed),
            model: None,
        };
        let rows = hydrate_login_rows_offline(&[manual, stale], &facts, 2_000);
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|row| row.source != "claude_code"));
        let pkce = rows.iter().find(|row| row.source == "hermes_pkce");
        assert!(pkce.is_some_and(|row| row.priority == 1));
        assert!(
            rows.iter()
                .find(|row| row.source == "manual")
                .is_some_and(|row| row.priority == 0)
        );
    }

    #[test]
    fn minimax_region_switch_and_removed_sign_in_match_singleton_state() {
        let mut saved = login(0, GENERIC);
        saved.source = "oauth".to_owned();
        saved.secret_fingerprint = Some("old".to_owned());
        saved.status = StoredLoginStatus::Dead;
        let mut facts = route_facts("minimax-oauth", vec![saved.clone()]);
        facts.singleton_seeds = vec![singleton("oauth", "new", CHINA)];
        assert_eq!(
            identity(&facts, "minimax-portal", CHINA).as_deref(),
            Some("minimax-oauth")
        );
        assert_eq!(identity(&facts, "minimax-portal", GENERIC), None);
        facts.stored_logins = vec![saved, login(1, LOCAL)];
        facts.singleton_seeds.clear();
        assert_eq!(
            identity(&facts, "minimax-portal", LOCAL).as_deref(),
            Some("minimax-oauth")
        );
        assert_eq!(identity(&facts, "minimax-portal", GENERIC), None);
    }

    #[test]
    fn eligible_rows_filter_active_exhaustion_and_model_cooldowns() {
        let mut exhausted = login(0, MOVED);
        exhausted.exhausted_until_seconds = Some(3_000);
        let mut cooling = login(1, GENERIC);
        cooling.model_cooldowns.insert(
            "m".to_owned(),
            ModelCooldown {
                until_seconds: 3_000,
                kind: ModelCooldownKind::RateWindow,
            },
        );
        let healthy = login(2, LOCAL);
        let mut expired = login(3, CHINA);
        expired.model_cooldowns.insert(
            "m".to_owned(),
            ModelCooldown {
                until_seconds: 1_000,
                kind: ModelCooldownKind::RateWindow,
            },
        );
        let rows = vec![exhausted, cooling, healthy, expired];
        let eligible = eligible_pool_entries(&rows, Some("m"), 2_000);
        assert_eq!(eligible.len(), 2);
        assert!(eligible.iter().any(|row| row.id == "row-2"));
        assert!(eligible.iter().any(|row| row.id == "row-3"));
        assert_eq!(eligible_pool_entries(&rows, None, 2_000).len(), 2);
    }

    #[test]
    fn suppressed_environment_keeps_its_saved_row_unchanged() {
        let mut saved = login(0, LOCAL);
        saved.source = "env:GLM_API_KEY".to_owned();
        saved.secret_state = LoginSecretState::Missing;
        saved.secret_fingerprint = Some("old".to_owned());
        saved.status = StoredLoginStatus::Dead;
        let mut suppressed = environment("env:GLM_API_KEY", "new", MOVED);
        suppressed.suppressed = true;
        let rows = hydrate_login_rows_offline(
            std::slice::from_ref(&saved),
            &offline("zai", std::slice::from_ref(&suppressed)),
            2_000,
        );
        assert_eq!(rows, vec![saved]);
    }

    #[test]
    fn profile_seeding_and_unreadable_store_short_circuit_before_hydration() {
        let mut saved = login(0, LOCAL);
        saved.source = "env:GLM_API_KEY".to_owned();
        saved.secret_state = LoginSecretState::Missing;
        let live = environment("env:GLM_API_KEY", "new", MOVED);
        let stored = vec![saved];
        for (profile_seeds, readable) in [(true, true), (false, false)] {
            let preview = preview_logins_offline(
                &stored,
                &offline("zai", std::slice::from_ref(&live)),
                LoginPoolStrategy::Rotation,
                profile_seeds,
                readable,
                2_000,
            );
            assert_eq!(preview.hydrated_rows, stored);
            assert_eq!(preview.pickable_urls.len(), 0);
        }
    }
}
