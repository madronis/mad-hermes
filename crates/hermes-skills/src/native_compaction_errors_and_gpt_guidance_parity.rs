//! Native-compaction safeguards, provider error precedence, and GPT batch guidance.
//!
//! The policies in this module are deterministic and side-effect free. Native
//! checkpoints stay above the local trigger as a safety net, callers that need
//! fewer stored rows receive written summaries, structured provider details win
//! over generic rate-limit envelopes, and batch guidance requires `execute_code`.

#![forbid(unsafe_code)]

use serde_json::{Map as JsonMap, Value};

const LOCAL_TRIGGER_SAFETY_MARGIN: u64 = 8_192;
const DEFAULT_COMPACT_THRESHOLD: u64 = 200_000;
const MINIMUM_COMPACT_THRESHOLD: u64 = 1_024;
const USAGE_WINDOW_FAILURE_REASON: &str = "usage_window";

/// Wording for a spent balance, an exhausted plan, or a named usage window:
/// an account wall rather than a momentary throttle.
const ACCOUNT_WALL_PATTERNS: &[&str] = &[
    "insufficient credits",
    "insufficient_quota",
    "insufficient balance",
    "credit balance",
    "credits exhausted",
    "credits have been exhausted",
    "requires available credits",
    "account balance is too low",
    "no usable credits",
    "top up your credits",
    "payment required",
    "billing hard limit",
    "hard billing limit",
    "exceeded your current quota",
    "account is deactivated",
    "plan does not include",
    "out of extra usage",
    "out of funds",
    "run out of funds",
    "balance_depleted",
    "insufficient funds",
    "can only afford",
    "specified api usage limits",
    "specified workspace api usage limits",
    "budget limit exceeded",
    "model_not_supported_on_free_tier",
    "not available on the free tier",
    "isn't available on the free tier",
    "monthly api usage threshold",
    "reached your api usage limits",
    "tokens per day",
    "daily limit",
    "daily quota",
    "weekly usage limit",
    "weekly limit",
    "reached your session usage limit",
    "quota exceeded",
    "quota_exceeded",
    "upgrade for higher limits",
    "key limit exceeded",
    "spending limit",
    "budget limit",
    "requires a subscription",
    "upgrade for access",
];

/// A named daily or weekly window: billing unless a reset signal says otherwise.
const LONG_QUOTA_WINDOW_PATTERNS: &[&str] = &[
    "tokens per day",
    "daily limit",
    "daily quota",
    "weekly usage limit",
    "weekly limit",
    "reached your session usage limit",
];

/// Usage wording whose meaning depends on whether the message names a reset.
const USAGE_LIMIT_PATTERNS: &[&str] = &[
    "usage limit",
    "quota",
    "limit exceeded",
    "key limit exceeded",
    "tokens per day",
    "daily limit",
    "daily quota",
    "weekly usage limit",
    "weekly limit",
    "reached your session usage limit",
];

/// Wording showing that a usage limit lifts on its own, which makes it a
/// periodic throttle rather than a spent balance.
const USAGE_LIMIT_TRANSIENT_SIGNALS: &[&str] = &[
    "try again",
    "retry",
    "resets at",
    "reset in",
    "resets in",
    "reset after",
    "available in",
    "wait",
    "requests remaining",
    "periodic",
    "window",
    "per minute",
    "per second",
    "per hour",
];

/// Body fields naming when a limit reopens, read on the body and its error object.
const RESET_FIELDS: &[&str] = &["resets_in_seconds", "resets_at", "reset_at", "retry_after"];

/// Wording that names throttling outright, which outranks quota wording.
const RATE_LIMIT_PATTERNS: &[&str] = &[
    "rate limit",
    "rate_limit",
    "ramp limit",
    "too many requests",
    "throttled",
    "throttling",
    "requests per minute",
    "tokens per minute",
    "requests per day",
    "try again in",
    "please retry after",
    "resource exhausted",
    "resource_exhausted",
    "resource-exhausted",
    "resourceexhausted",
    "rate increased too quickly",
    "throttlingexception",
    "too many concurrent requests",
    "servicequotaexceededexception",
];

/// Resolve the server compaction trigger for a native Responses route.
///
/// An unconfigured subscription route places its safety net halfway between
/// the local trigger and the full context window. Other routes retain the
/// local-trigger margin, while explicit positive thresholds remain clamped by
/// that margin so the server acts first.
#[must_use]
pub fn native_compaction_threshold(
    codex_backend: bool,
    configured_threshold: Option<u64>,
    local_trigger_tokens: u64,
    context_window: u64,
) -> u64 {
    let configured = configured_threshold.filter(|threshold| *threshold > 0);
    if codex_backend
        && configured.is_none()
        && local_trigger_tokens > 0
        && local_trigger_tokens < context_window
    {
        return local_trigger_tokens + (context_window - local_trigger_tokens) / 2;
    }
    resolve_compact_threshold(configured, local_trigger_tokens)
}

fn resolve_compact_threshold(configured: Option<u64>, local_trigger: u64) -> u64 {
    let local = (local_trigger > 0).then_some(local_trigger);
    let upper = local.map(|trigger| {
        let margin = if trigger > LOCAL_TRIGGER_SAFETY_MARGIN {
            trigger - LOCAL_TRIGGER_SAFETY_MARGIN
        } else {
            u64::try_from(u128::from(trigger) * 4 / 5).unwrap_or(u64::MAX)
        };
        MINIMUM_COMPACT_THRESHOLD.max(margin)
    });
    match (configured, upper) {
        (None, Some(upper)) => upper,
        (None, None) => DEFAULT_COMPACT_THRESHOLD,
        (Some(configured), None) => configured,
        (Some(configured), Some(upper)) => MINIMUM_COMPACT_THRESHOLD.max(configured.min(upper)),
    }
}

/// The kind of compaction pass requested by a caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionTrigger {
    /// An elective pass at the local token trigger.
    Automatic,
    /// An explicitly requested pass.
    Manual,
    /// Recovery after the provider refused an oversized request.
    OverflowRecovery,
    /// Enforcement of the gateway's stored-message limit.
    GatewayHygiene,
}

/// The representation produced by a compaction pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionMethod {
    /// A provider checkpoint that retains every plaintext transcript row.
    NativeCheckpoint,
    /// A written summary that replaces transcript rows with fewer rows.
    WrittenSummary,
}

impl CompactionMethod {
    /// Whether this method can make progress for a caller that counts rows.
    #[must_use]
    pub const fn shortens_rows(self) -> bool {
        matches!(self, Self::WrittenSummary)
    }
}

/// Select a checkpoint only when the route and caller can use one safely.
///
/// Focused summaries and row-limited recovery always use written summaries.
/// Automatic checkpoints require the subscription route; explicit requests can
/// use native checkpoints on other eligible routes.
#[must_use]
pub fn native_compaction_method(
    codex_backend: bool,
    trigger: CompactionTrigger,
    focus_topic: Option<&str>,
) -> CompactionMethod {
    let checkpoint_route = match trigger {
        CompactionTrigger::Automatic => codex_backend,
        CompactionTrigger::Manual => true,
        CompactionTrigger::OverflowRecovery | CompactionTrigger::GatewayHygiene => false,
    };
    let focused = focus_topic.is_some_and(|topic| !topic.trim().is_empty());
    if checkpoint_route && !focused {
        CompactionMethod::NativeCheckpoint
    } else {
        CompactionMethod::WrittenSummary
    }
}

/// Build checkpoint instructions with the same base and session text as a turn.
///
/// A nonempty cached prompt takes precedence over the caller fragment. Session
/// instructions are separated by a blank line and outer whitespace is trimmed,
/// preserving the normal-turn cache key and any delegated task context.
#[must_use]
pub fn native_checkpoint_instructions(
    cached_system_prompt: Option<&str>,
    caller_system_message: Option<&str>,
    session_instructions: Option<&str>,
) -> String {
    let base = cached_system_prompt
        .filter(|prompt| !prompt.is_empty())
        .or(caller_system_message)
        .unwrap_or_default();
    match session_instructions {
        Some(instructions) if !instructions.is_empty() => {
            format!("{base}\n\n{instructions}").trim().to_owned()
        }
        _ => base.to_owned(),
    }
}

/// Stable provider-failure categories used for retry and credential decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorReason {
    /// An account-level billing or quota wall.
    Billing,
    /// One model requires paid credits or an entitlement.
    ModelEntitlement,
    /// Transient provider throttling.
    RateLimit,
    /// A retryable provider-side failure that does not fail over.
    ServerError,
    /// No structured rule identified the failure.
    Unknown,
}

impl ErrorReason {
    /// Return the stable lower-case wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Billing => "billing",
            Self::ModelEntitlement => "model_entitlement",
            Self::RateLimit => "rate_limit",
            Self::ServerError => "server_error",
            Self::Unknown => "unknown",
        }
    }
}

/// Retry, fallback, and cooldown facts derived from one provider error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorClassification {
    /// The categorized failure.
    pub reason: ErrorReason,
    /// Whether retrying the same request can succeed.
    pub retryable: bool,
    /// Whether failover should be attempted.
    pub should_fallback: bool,
    /// Whether buying credits can restore this specific model.
    pub model_credits: bool,
}

const fn classification(reason: ErrorReason) -> ErrorClassification {
    let (retryable, should_fallback) = match reason {
        ErrorReason::Billing | ErrorReason::ModelEntitlement => (false, true),
        ErrorReason::RateLimit => (true, true),
        ErrorReason::ServerError | ErrorReason::Unknown => (true, false),
    };
    ErrorClassification {
        reason,
        retryable,
        should_fallback,
        model_credits: matches!(reason, ErrorReason::ModelEntitlement),
    }
}

fn normalized(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_ascii_lowercase)
}

fn string_field<'a>(object: Option<&'a JsonMap<String, Value>>, keys: &[&str]) -> Option<&'a str> {
    object.and_then(|map| {
        keys.iter()
            .find_map(|key| map.get(*key).and_then(Value::as_str))
    })
}

fn classify_code(code: &str) -> Option<ErrorClassification> {
    let reason = match code {
        "enforced_spend_limit_reached"
        | "monthly_cap"
        | "insufficient_quota"
        | "billing_not_active"
        | "payment_required"
        | "insufficient_credits"
        | "no_usable_credits"
        | "balance_depleted"
        | "model_not_supported_on_free_tier"
        | "member_spend_cap_exceeded"
        | "terminal_quota_exhausted"
        | "personal-team-blocked:spending-limit"
        | "credit_balance_exhausted"
        | "organization_spend_limit_exceeded"
        | "organization_usage_limit_exceeded"
        | "project_spend_limit_exceeded"
        | "insufficient_credits_for_paid_model"
        | "billing_hard_limit" => ErrorReason::Billing,
        "credits_required" | "model_credits" => ErrorReason::ModelEntitlement,
        "rate_limit_error" | "rate_limit_exceeded" | "too_many_requests" => ErrorReason::RateLimit,
        "server_error" | "internal_server_error" => ErrorReason::ServerError,
        _ => return None,
    };
    Some(classification(reason))
}

fn matches_any(text: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|pattern| text.contains(pattern))
}

fn is_ascii_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn starts_at_ascii_word_boundary(text: &str, start: usize) -> bool {
    start
        .checked_sub(1)
        .and_then(|index| text.as_bytes().get(index))
        .is_none_or(|byte| !is_ascii_word_byte(*byte))
}

fn strip_optional_prefix<'a>(text: &'a str, prefixes: &[&str]) -> &'a str {
    prefixes
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))
        .unwrap_or(text)
}

fn ends_at_ascii_word_boundary(text: &str) -> bool {
    text.as_bytes()
        .first()
        .is_none_or(|byte| !is_ascii_word_byte(*byte))
}

/// Whether lowercased provider text says a per-minute token or request window is spent.
fn names_spent_minute_window(message: &str) -> bool {
    let spent_window = ["rpm ", "tpm "].into_iter().any(|prefix| {
        message.match_indices(prefix).any(|(start, _)| {
            if !starts_at_ascii_word_boundary(message, start) {
                return false;
            }
            let suffix = &message[start + prefix.len()..];
            let suffix = strip_optional_prefix(suffix, &["rate limit ", "limit ", "quota "]);
            let suffix = strip_optional_prefix(suffix, &["has been ", "is ", "was "]);
            ["exhausted", "exceeded", "reached"]
                .into_iter()
                .any(|ending| {
                    suffix
                        .strip_prefix(ending)
                        .is_some_and(ends_at_ascii_word_boundary)
                })
        })
    });
    spent_window
        || message.match_indices("exceed").any(|(start, _)| {
            if !starts_at_ascii_word_boundary(message, start) {
                return false;
            }
            let suffix = &message[start + "exceed".len()..];
            let suffix = strip_optional_prefix(suffix, &["ing", "ed", "s"]);
            let Some(suffix) = suffix.strip_prefix(' ') else {
                return false;
            };
            let suffix = strip_optional_prefix(suffix, &["the ", "your "]);
            let suffix = strip_optional_prefix(suffix, &["rpm/", "tpm/"]);
            ["rpm", "tpm"].into_iter().any(|window| {
                suffix
                    .strip_prefix(window)
                    .is_some_and(ends_at_ascii_word_boundary)
            })
        })
}

fn billing_message(message: &str) -> bool {
    matches_any(message, ACCOUNT_WALL_PATTERNS)
}

/// Whether usage wording names its own reset, which makes it a periodic
/// throttle rather than a spent balance.
fn transient_usage_limit(message: &str) -> bool {
    matches_any(message, USAGE_LIMIT_PATTERNS)
        && matches_any(message, USAGE_LIMIT_TRANSIENT_SIGNALS)
}

/// A named daily or weekly window: a periodic throttle when a reset signal
/// says it reopens, otherwise a spent balance.
fn classify_long_window(reset_signal: bool) -> ErrorClassification {
    classification(if reset_signal {
        ErrorReason::RateLimit
    } else {
        ErrorReason::Billing
    })
}

/// Whether a body or its error object carries a reset field with a value,
/// which marks a usage limit as one that reopens on its own.
fn carries_reset_field(object: &JsonMap<String, Value>) -> bool {
    RESET_FIELDS.iter().any(|field| {
        object
            .get(*field)
            .is_some_and(|value| !value.is_null() && value.as_str() != Some(""))
    })
}

/// The body's message when the error object carries none, in the priority
/// order of the common provider, proxy, and relay shapes.
fn body_message(payload: Option<&JsonMap<String, Value>>) -> Option<&str> {
    let error = payload
        .and_then(|map| map.get("error"))
        .and_then(Value::as_object);
    let error_args = payload
        .and_then(|map| map.get("errorArgs"))
        .and_then(Value::as_object);
    let detail_message = payload.and_then(|map| map.get("detail")).and_then(|value| {
        value.as_str().or_else(|| {
            value
                .as_object()
                .and_then(|object| string_field(Some(object), &["message"]))
        })
    });
    [
        string_field(error, &["message"]),
        string_field(payload, &["message"]),
        string_field(payload, &["errorMessage"]),
        string_field(error_args, &["reason"]),
        detail_message,
    ]
    .into_iter()
    .flatten()
    .find(|text| !text.trim().is_empty())
}

/// Whether a retry on the same credential can never clear the verdict.
const fn is_wall(reason: ErrorReason) -> bool {
    matches!(reason, ErrorReason::Billing | ErrorReason::ModelEntitlement)
}

/// Resolve a 429: wall codes and wall wording outrank the status itself. A
/// named daily or weekly window yields only to a reset signal; other quota or
/// account-wall wording also yields to explicit throttling, so a server or
/// unknown code and any throttle or reset wording leave the verdict a
/// transient rate limit.
fn classify_rate_limited(
    detail_code: Option<&str>,
    explicit_code: Option<&str>,
    bare_type: Option<&str>,
    combined_message: &str,
    explicit_rate_limit: bool,
    reset_signal: bool,
) -> ErrorClassification {
    if let Some(verdict) = detail_code
        .and_then(classify_code)
        .filter(|verdict| is_wall(verdict.reason))
    {
        return verdict;
    }
    if let Some(verdict) = explicit_code
        .and_then(classify_code)
        .filter(|verdict| is_wall(verdict.reason))
    {
        return verdict;
    }
    if bare_type
        .and_then(classify_code)
        .is_some_and(|verdict| verdict.reason == ErrorReason::Billing)
    {
        return classification(ErrorReason::Billing);
    }
    if matches_any(combined_message, LONG_QUOTA_WINDOW_PATTERNS) {
        return classify_long_window(reset_signal);
    }
    let quota_wall = explicit_code == Some("usage_limit_reached")
        || combined_message.contains("usage_limit_reached")
        || matches_any(combined_message, USAGE_LIMIT_PATTERNS)
        || billing_message(combined_message);
    if quota_wall && !explicit_rate_limit && !reset_signal {
        return classification(ErrorReason::Billing);
    }
    classification(ErrorReason::RateLimit)
}

/// Classify a provider response or an unwrapped in-stream error object.
///
/// Detail codes identify monthly spend caps and model credit walls before any
/// generic `rate_limit_error` envelope, and a wrapped error `type` counts as a
/// code. A bare stream `type` is decisive only for billing at first; all
/// other bare types yield to recognized message rules, and a top-level `type`
/// is ignored once the body carries an `error` key.
///
/// On a 429 only billing and model-entitlement codes are decisive. A named
/// daily or weekly window is a wall unless a reset signal (reset wording, or a
/// reset field on the body or its error object) says it reopens, and other
/// quota or account-wall wording is a wall unless the message names
/// throttling or carries a reset signal. Elsewhere, usage wording that names
/// its reset is a periodic throttle, usage wording without throttle wording is
/// a wall, and account-wall wording is a wall.
#[must_use]
pub fn classify_provider_error(
    status_code: Option<u16>,
    message: &str,
    body: Option<&Value>,
) -> ErrorClassification {
    const CODE_KEYS: &[&str] = &["code", "error_code", "errorCode"];
    const WRAPPED_CODE_KEYS: &[&str] = &["code", "error_code", "errorCode", "type"];

    let payload = body.and_then(Value::as_object);
    let wrapped = payload.is_some_and(|map| map.contains_key("error"));
    let nested_error = payload
        .and_then(|map| map.get("error"))
        .and_then(Value::as_object);
    let error_object = nested_error.or(payload);
    let details = error_object
        .and_then(|map| map.get("details"))
        .and_then(Value::as_object);
    let detail_code = normalized(string_field(details, &["error_code"]));
    let explicit_code = normalized(
        nested_error
            .and_then(|error| string_field(Some(error), WRAPPED_CODE_KEYS))
            .or_else(|| string_field(payload, CODE_KEYS)),
    );
    let bare_type = if wrapped {
        None
    } else {
        normalized(string_field(payload, &["type"]))
    };
    let body_text = body_message(payload).unwrap_or_default();
    let combined_message = format!("{message} {body_text}").to_ascii_lowercase();
    let reset_signal = names_spent_minute_window(&combined_message)
        || matches_any(&combined_message, USAGE_LIMIT_TRANSIENT_SIGNALS)
        || payload.is_some_and(carries_reset_field)
        || nested_error.is_some_and(carries_reset_field);
    let explicit_rate_limit = matches_any(&combined_message, RATE_LIMIT_PATTERNS);

    if status_code == Some(429) {
        return classify_rate_limited(
            detail_code.as_deref(),
            explicit_code.as_deref(),
            bare_type.as_deref(),
            &combined_message,
            explicit_rate_limit,
            reset_signal,
        );
    }
    if status_code.is_some_and(|status| status >= 500) {
        return classification(ErrorReason::ServerError);
    }
    if let Some(verdict) = detail_code.as_deref().and_then(classify_code) {
        return verdict;
    }
    if let Some(verdict) = explicit_code.as_deref().and_then(classify_code) {
        return verdict;
    }
    if let Some(verdict) = bare_type
        .as_deref()
        .and_then(classify_code)
        .filter(|verdict| verdict.reason == ErrorReason::Billing)
    {
        return verdict;
    }
    if matches_any(&combined_message, LONG_QUOTA_WINDOW_PATTERNS) {
        return classify_long_window(reset_signal);
    }
    if transient_usage_limit(&combined_message) {
        return classification(ErrorReason::RateLimit);
    }
    if matches_any(&combined_message, USAGE_LIMIT_PATTERNS) && !explicit_rate_limit {
        return classification(ErrorReason::Billing);
    }
    if billing_message(&combined_message) {
        return classification(ErrorReason::Billing);
    }
    if combined_message.contains("internal server error")
        || combined_message.contains("something went wrong")
    {
        return classification(ErrorReason::ServerError);
    }
    if matches_any(&combined_message, RATE_LIMIT_PATTERNS) {
        return classification(ErrorReason::RateLimit);
    }
    bare_type
        .as_deref()
        .and_then(classify_code)
        .unwrap_or(classification(ErrorReason::Unknown))
}

/// Select the credential-pool failure reason, including short per-model benches.
///
/// A usage-window flag benches only a billing verdict, so a transient throttle
/// keeps its own reason. Model credit walls use the same short bench as a
/// usage-window refusal rather than the long entitlement bench, because
/// purchasing credits restores access.
#[must_use]
pub fn pool_failure_reason(
    classified: ErrorClassification,
    usage_window: bool,
    billing_unverified: bool,
) -> &'static str {
    if classified.model_credits || (usage_window && classified.reason == ErrorReason::Billing) {
        USAGE_WINDOW_FAILURE_REASON
    } else if classified.reason == ErrorReason::Billing && billing_unverified {
        "billing_unverified"
    } else {
        classified.reason.as_str()
    }
}

/// Return billing guidance appropriate for the active login kind.
#[must_use]
pub const fn anthropic_billing_guidance(oauth: bool) -> &'static str {
    if oauth {
        "Review subscription usage at https://claude.ai/settings/usage or switch credentials."
    } else {
        "Review API billing and limits in the Anthropic Console at https://console.anthropic.com/settings/billing."
    }
}

/// Guidance for doing repetitive batch work without templating human-facing text.
pub const GPT_BATCH_GUIDANCE: &str = "When many files or records need the same treatment, define a helper once in execute_code (it stays loaded between calls) and pass it short rows, several per call. The helper does the arithmetic, format and saving. Read and judge each item yourself, and write any text meant for a person for that person, as you would for a single item: pass it in the row, never build it from a template.";

/// Return GPT batch guidance only when reply guidance and `execute_code` apply.
#[must_use]
pub fn gpt_batch_guidance(
    model: &str,
    valid_tool_names: &[&str],
    platform: Option<&str>,
    one_shot: bool,
    attended_follow_through: bool,
) -> Option<&'static str> {
    const EXCLUDED_PLATFORMS: &[&str] = &[
        "api_server",
        "curator",
        "homeassistant",
        "cron",
        "subagent",
        "webhook",
        "msgraph_webhook",
        "msgraph",
        "batch",
        "raft",
        "a2a",
    ];

    let model = model.to_ascii_lowercase();
    let gated_platform = platform.is_some_and(|name| {
        EXCLUDED_PLATFORMS
            .iter()
            .any(|excluded| name.eq_ignore_ascii_case(excluded))
    });
    let executable = valid_tool_names.contains(&"execute_code");
    ((model.contains("gpt") || model.contains("codex"))
        && !valid_tool_names.is_empty()
        && executable
        && !gated_platform
        && !one_shot
        && attended_follow_through)
        .then_some(GPT_BATCH_GUIDANCE)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn subscription_threshold_is_a_safety_net_above_the_local_trigger() {
        for configured in [None, Some(0)] {
            assert_eq!(
                native_compaction_threshold(true, configured, 231_200, 272_000),
                251_600
            );
        }
        assert_eq!(
            native_compaction_threshold(false, None, 231_200, 272_000),
            223_008
        );
        assert_eq!(
            native_compaction_threshold(true, Some(2_048), 231_200, 272_000),
            2_048
        );
        assert_eq!(
            native_compaction_threshold(false, None, 0, 272_000),
            200_000
        );
    }

    #[test]
    fn checkpoints_preserve_route_rules_and_row_limited_calls_summarize() {
        assert_eq!(
            native_compaction_method(true, CompactionTrigger::Automatic, None),
            CompactionMethod::NativeCheckpoint
        );
        assert_eq!(
            native_compaction_method(false, CompactionTrigger::Automatic, None),
            CompactionMethod::WrittenSummary
        );
        assert_eq!(
            native_compaction_method(false, CompactionTrigger::Manual, None),
            CompactionMethod::NativeCheckpoint
        );
        for trigger in [
            CompactionTrigger::OverflowRecovery,
            CompactionTrigger::GatewayHygiene,
        ] {
            let method = native_compaction_method(true, trigger, None);
            assert_eq!(method, CompactionMethod::WrittenSummary);
            assert!(method.shortens_rows());
        }
        assert_eq!(
            native_compaction_method(true, CompactionTrigger::Manual, Some(" focus ")),
            CompactionMethod::WrittenSummary
        );
    }

    #[test]
    fn checkpoint_uses_normal_turn_instructions_and_cached_precedence() {
        assert_eq!(
            native_checkpoint_instructions(
                Some("Cached prompt"),
                Some("Caller fragment"),
                Some("You are in a Telegram chat."),
            ),
            "Cached prompt\n\nYou are in a Telegram chat."
        );
        assert_eq!(
            native_checkpoint_instructions(Some(""), Some("Caller fragment"), None),
            "Caller fragment"
        );
    }

    #[test]
    fn detail_codes_separate_monthly_and_credit_walls_from_throttling() {
        let cases = [
            (
                "enforced_spend_limit_reached",
                "You have reached your API usage limits: your organization has crossed its monthly API usage threshold.",
                ErrorReason::Billing,
            ),
            (
                "credits_required",
                "This request would exceed your organization's rate limit.",
                ErrorReason::ModelEntitlement,
            ),
            (
                "ramp_limit_exceeded",
                "This request would exceed your organization's ramp limit.",
                ErrorReason::RateLimit,
            ),
        ];
        for status in [Some(429), None] {
            for (detail_code, message, reason) in &cases {
                let body = json!({
                    "type": "error",
                    "error": {
                        "type": "rate_limit_error",
                        "message": message,
                        "details": {"error_code": detail_code}
                    }
                });
                let result = classify_provider_error(status, message, Some(&body));
                assert_eq!(result.reason, *reason);
                assert_eq!(result.retryable, *reason == ErrorReason::RateLimit);
                assert!(result.should_fallback);
            }
        }
    }

    #[test]
    fn bare_stream_types_are_billing_first_and_otherwise_last_resort() {
        let quota = json!({"type": "insufficient_quota", "message": "Request denied."});
        let quota_result = classify_provider_error(None, "Request denied.", Some(&quota));
        assert_eq!(quota_result.reason, ErrorReason::Billing);
        assert!(!quota_result.retryable);

        let server = json!({"type": "server_error", "message": "Something went wrong."});
        let server_result = classify_provider_error(None, "Something went wrong.", Some(&server));
        assert_eq!(server_result.reason, ErrorReason::ServerError);
        assert!(server_result.retryable);
        assert!(!server_result.should_fallback);

        let throttle = json!({"type": "rate_limit_error", "message": "Request denied."});
        let throttle_result = classify_provider_error(None, "Request denied.", Some(&throttle));
        assert_eq!(throttle_result.reason, ErrorReason::RateLimit);
        assert!(throttle_result.retryable);

        let monthly = json!({
            "type": "rate_limit_error",
            "message": "You have reached your API usage limits: your organization has crossed its monthly API usage threshold."
        });
        let monthly_result = classify_provider_error(
            None,
            "You have reached your API usage limits: your organization has crossed its monthly API usage threshold.",
            Some(&monthly),
        );
        assert_eq!(monthly_result.reason, ErrorReason::Billing);
        assert!(!monthly_result.retryable);
    }

    #[test]
    fn model_credit_walls_get_short_benches_and_login_specific_guidance() {
        let classified = classification(ErrorReason::ModelEntitlement);
        assert_eq!(
            pool_failure_reason(classified, false, false),
            USAGE_WINDOW_FAILURE_REASON
        );
        assert!(anthropic_billing_guidance(true).contains("claude.ai/settings/usage"));
        assert!(!anthropic_billing_guidance(false).contains("claude.ai/settings/usage"));
        assert_eq!(
            anthropic_billing_guidance(false),
            "Review API billing and limits in the Anthropic Console at https://console.anthropic.com/settings/billing."
        );
    }

    fn classify(status_code: Option<u16>, message: &str, body: &Value) -> ErrorClassification {
        classify_provider_error(status_code, message, Some(body))
    }

    #[test]
    fn message_only_walls_are_billing_at_429() {
        let body = json!({"error": {"message": "You exceeded your current quota"}});
        let result = classify(Some(429), "Request denied.", &body);
        assert_eq!(result.reason, ErrorReason::Billing);
        assert!(!result.retryable);
        assert!(result.should_fallback);
        for message in [
            "You exceeded your current quota",
            "Insufficient credits",
            "Billing hard limit reached",
            "Out of extra usage",
            "No usable credits",
            "Payment required",
        ] {
            let result = classify_provider_error(Some(429), message, None);
            assert_eq!(result.reason, ErrorReason::Billing, "{message}");
            assert!(!result.retryable, "{message}");
            assert!(result.should_fallback, "{message}");
        }
    }

    #[test]
    fn throttle_wording_keeps_a_429_transient() {
        for message in [
            "You exceeded your current quota, try again in 5 minutes",
            "Rate limit reached; you exceeded your current quota",
            "Insufficient credits; the limit resets at 03:00",
        ] {
            let result = classify_provider_error(Some(429), message, None);
            assert_eq!(result.reason, ErrorReason::RateLimit, "{message}");
            assert!(result.retryable && result.should_fallback, "{message}");
        }
    }

    #[test]
    fn spent_minute_windows_are_transient_but_plan_allowances_are_billing() {
        for message in [
            "rpm quota exceeded for this key",
            "429 tpm exhausted (type=quota_exceeded_error param=8)",
        ] {
            assert!(names_spent_minute_window(message));
            let result = classify_provider_error(Some(429), message, None);
            assert_eq!(result.reason, ErrorReason::RateLimit, "{message}");
            assert!(result.retryable, "{message}");
        }

        let message = "Your plan quota is exhausted; the plan TPM is 1000";
        assert!(!names_spent_minute_window(&message.to_ascii_lowercase()));
        let result = classify_provider_error(Some(429), message, None);
        assert_eq!(result.reason, ErrorReason::Billing);
        assert!(!result.retryable);
    }

    #[test]
    fn quota_wording_is_a_wall_at_429_unless_throttled_or_reset() {
        for message in [
            "Monthly quota reached.",
            "You have reached your usage limit.",
            "Limit exceeded",
            "RESOURCE_EXHAUSTED: You have reached your daily limit.",
        ] {
            let result = classify_provider_error(Some(429), message, None);
            assert_eq!(result.reason, ErrorReason::Billing, "{message}");
            assert!(!result.retryable, "{message}");
            assert!(result.should_fallback, "{message}");
        }
        let reached = json!({"error": {"type": "usage_limit_reached", "message": "Your account has reached its usage limit."}});
        let result = classify(Some(429), "", &reached);
        assert_eq!(result.reason, ErrorReason::Billing);
        assert!(!result.retryable);
        let throttled = json!({"error": {"type": "usage_limit_reached", "message": "Rate limit exceeded; please try again in 20s"}});
        assert_eq!(
            classify(Some(429), "", &throttled).reason,
            ErrorReason::RateLimit
        );
        assert_eq!(
            classify_provider_error(Some(429), "Rate limit reached; monthly quota reached", None)
                .reason,
            ErrorReason::RateLimit
        );
        assert_eq!(
            classify_provider_error(
                Some(429),
                "RESOURCE_EXHAUSTED: You have reached your daily limit, try again in 2 hours",
                None,
            )
            .reason,
            ErrorReason::RateLimit
        );
    }

    #[test]
    fn every_upstream_billing_code_is_a_wall() {
        for code in [
            "insufficient_quota",
            "billing_not_active",
            "payment_required",
            "insufficient_credits",
            "no_usable_credits",
            "balance_depleted",
            "model_not_supported_on_free_tier",
            "member_spend_cap_exceeded",
            "terminal_quota_exhausted",
            "personal-team-blocked:spending-limit",
            "credit_balance_exhausted",
            "organization_spend_limit_exceeded",
            "organization_usage_limit_exceeded",
            "project_spend_limit_exceeded",
            "insufficient_credits_for_paid_model",
        ] {
            let body = json!({"error": {"code": code, "message": "request rejected"}});
            for status_code in [Some(429), None] {
                let result = classify(status_code, "request rejected", &body);
                assert_eq!(
                    result.reason,
                    ErrorReason::Billing,
                    "{code} at {status_code:?}"
                );
                assert!(!result.retryable, "{code}");
                assert!(result.should_fallback, "{code}");
            }
        }
    }

    #[test]
    fn reset_fields_on_the_body_keep_a_429_wall_transient() {
        const WALL: &str = "You exceeded your current quota";
        let shapes = [
            json!({"retry_after": 3_600}),
            json!({"error": {"message": WALL, "resets_in_seconds": 3_600}}),
            json!({"error": {"message": WALL, "reset_at": 1_769_990_400}}),
            json!({"error": {"message": WALL}, "resets_at": "2026-12-29T00:00:00Z"}),
        ];
        for body in &shapes {
            let result = classify(Some(429), WALL, body);
            assert_eq!(result.reason, ErrorReason::RateLimit);
            assert!(result.retryable && result.should_fallback);
        }
        let blank = [
            json!({"retry_after": null}),
            json!({"retry_after": ""}),
            json!({"error": {"message": WALL, "retry_after": ""}}),
        ];
        for body in &blank {
            let result = classify(Some(429), WALL, body);
            assert_eq!(result.reason, ErrorReason::Billing);
        }
    }

    #[test]
    fn usage_wording_without_a_status_is_a_wall_unless_it_names_a_reset() {
        let wall = classify_provider_error(None, "Monthly quota reached.", None);
        assert_eq!(wall.reason, ErrorReason::Billing);
        assert!(!wall.retryable);
        assert!(wall.should_fallback);
        let daily = classify_provider_error(
            None,
            "RESOURCE_EXHAUSTED: You have reached your daily limit.",
            None,
        );
        assert_eq!(daily.reason, ErrorReason::Billing);
        let resets = json!({"retry_after": 3_600});
        let reopens =
            classify_provider_error(None, "You have reached your daily limit.", Some(&resets));
        assert_eq!(reopens.reason, ErrorReason::RateLimit);
        let throttle = classify_provider_error(None, "Rate limit exceeded", None);
        assert_eq!(throttle.reason, ErrorReason::RateLimit);
        let periodic = classify_provider_error(
            None,
            "You exceeded your current quota, try again in 5 minutes",
            None,
        );
        assert_eq!(periodic.reason, ErrorReason::RateLimit);
    }

    #[test]
    fn outer_body_messages_fill_in_a_missing_error_message() {
        let shapes = [
            json!({"message": "Insufficient credits", "error": {}}),
            json!({"errorMessage": "Insufficient credits"}),
            json!({"errorArgs": {"reason": "Insufficient credits"}}),
            json!({"detail": "Insufficient credits"}),
            json!({"detail": {"message": "Insufficient credits"}}),
        ];
        for body in &shapes {
            let result = classify_provider_error(None, "", Some(body));
            assert_eq!(result.reason, ErrorReason::Billing);
            assert!(!result.retryable);
            assert!(result.should_fallback);
        }
        let inner_wins =
            json!({"error": {"message": "Request denied."}, "message": "Insufficient credits"});
        assert_eq!(classify(None, "", &inner_wins).reason, ErrorReason::Unknown);
    }

    #[test]
    fn only_wall_codes_are_decisive_at_429() {
        for code in [
            "server_error",
            "internal_server_error",
            "rate_limit_error",
            "unrecognized",
        ] {
            let body = json!({"error": {"code": code, "message": "Request denied."}});
            let result = classify(Some(429), "Request denied.", &body);
            assert_eq!(result.reason, ErrorReason::RateLimit, "{code}");
            assert!(result.retryable, "{code}");
        }
        let details = json!({"error": {"message": "Request denied.", "details": {"error_code": "server_error"}}});
        assert_eq!(
            classify(Some(429), "Request denied.", &details).reason,
            ErrorReason::RateLimit
        );
        let wall = json!({"error": {"code": "insufficient_quota", "message": "Request denied."}});
        assert_eq!(
            classify(Some(429), "Request denied.", &wall).reason,
            ErrorReason::Billing
        );
        let entitlement =
            json!({"error": {"code": "credits_required", "message": "Request denied."}});
        let result = classify(Some(429), "Request denied.", &entitlement);
        assert_eq!(result.reason, ErrorReason::ModelEntitlement);
        assert!(result.model_credits);
    }

    #[test]
    fn wrapped_error_type_is_a_code() {
        let body = json!({"error": {"type": "insufficient_quota", "message": "Request denied."}});
        for status_code in [Some(429), None] {
            let result = classify(status_code, "Request denied.", &body);
            assert_eq!(result.reason, ErrorReason::Billing, "{status_code:?}");
            assert!(!result.retryable, "{status_code:?}");
            assert!(result.should_fallback, "{status_code:?}");
        }
        let coded = json!({"error": {"type": "insufficient_quota", "code": "server_error"}});
        assert_eq!(
            classify(None, "Request denied.", &coded).reason,
            ErrorReason::ServerError
        );
    }

    #[test]
    fn server_errors_retry_in_place_without_fallback() {
        let expected = ErrorClassification {
            reason: ErrorReason::ServerError,
            retryable: true,
            should_fallback: false,
            model_credits: false,
        };
        assert_eq!(classification(ErrorReason::ServerError), expected);
        assert_eq!(
            classify_provider_error(Some(503), "Service Unavailable", None),
            expected
        );
        let body = json!({"error": {"code": "server_error", "message": "Request denied."}});
        assert_eq!(classify(None, "Request denied.", &body), expected);
    }

    #[test]
    fn usage_wording_that_names_a_reset_is_transient() {
        let message = "You exceeded your current quota, try again in 5 minutes";
        for status_code in [Some(402), None] {
            let result = classify_provider_error(status_code, message, None);
            assert_eq!(result.reason, ErrorReason::RateLimit, "{status_code:?}");
            assert!(result.retryable, "{status_code:?}");
            assert!(result.should_fallback, "{status_code:?}");
        }
        let body = json!({"error": {"message": message}});
        assert_eq!(
            classify(Some(402), message, &body).reason,
            ErrorReason::RateLimit
        );
        let reset = classify_provider_error(
            None,
            "You reached your weekly limit; it resets in 2 hours",
            None,
        );
        assert_eq!(reset.reason, ErrorReason::RateLimit);
        let wall = classify_provider_error(Some(402), "You exceeded your current quota", None);
        assert_eq!(wall.reason, ErrorReason::Billing);
        assert!(!wall.retryable);
    }

    #[test]
    fn billing_phrases_are_billing_without_a_status() {
        for message in [
            "Insufficient credits",
            "Out of extra usage",
            "No usable credits",
            "Billing hard limit reached",
            "Payment required",
            "Your credit balance is too low",
            "Upgrade for higher limits",
        ] {
            let result = classify_provider_error(None, message, None);
            assert_eq!(result.reason, ErrorReason::Billing, "{message}");
            assert!(!result.retryable, "{message}");
            assert!(result.should_fallback, "{message}");
        }
        let throttle = classify_provider_error(None, "Rate limit exceeded", None);
        assert_eq!(throttle.reason, ErrorReason::RateLimit);
    }

    #[test]
    fn usage_window_benches_only_billing_verdicts() {
        for reason in [
            ErrorReason::RateLimit,
            ErrorReason::ServerError,
            ErrorReason::Unknown,
        ] {
            assert_eq!(
                pool_failure_reason(classification(reason), true, false),
                reason.as_str()
            );
        }
        let billing = classification(ErrorReason::Billing);
        assert_eq!(
            pool_failure_reason(billing, true, false),
            USAGE_WINDOW_FAILURE_REASON
        );
        assert_eq!(pool_failure_reason(billing, false, false), "billing");
        assert_eq!(
            pool_failure_reason(billing, false, true),
            "billing_unverified"
        );
    }

    #[test]
    fn an_error_key_hides_a_bare_top_level_type() {
        let body = json!({"error": null, "type": "insufficient_quota"});
        let status_less = classify(None, "Request denied.", &body);
        assert_eq!(status_less.reason, ErrorReason::Unknown);
        assert!(status_less.retryable);
        assert!(!status_less.should_fallback);
        assert_eq!(
            classify(Some(429), "Request denied.", &body).reason,
            ErrorReason::RateLimit
        );
        let wrapped =
            json!({"type": "insufficient_quota", "error": {"message": "Request denied."}});
        assert_eq!(
            classify(None, "Request denied.", &wrapped).reason,
            ErrorReason::Unknown
        );
        let stream = json!({"type": "insufficient_quota"});
        assert_eq!(
            classify(None, "Request denied.", &stream).reason,
            ErrorReason::Billing
        );
    }

    #[test]
    fn batch_guidance_requires_gpt_reply_guidance_and_execute_code() {
        let model = "openai/gpt-6.3-astra";
        let tools = ["terminal", "execute_code"];
        for platform in [None, Some("cli"), Some("telegram")] {
            assert_eq!(
                gpt_batch_guidance(model, &tools, platform, false, true),
                Some(GPT_BATCH_GUIDANCE)
            );
        }
        assert_eq!(
            gpt_batch_guidance(model, &["terminal"], None, false, true),
            None
        );
        assert_eq!(
            gpt_batch_guidance("anthropic/claude-opus-5.6", &tools, None, false, true),
            None
        );
        for platform in [Some("cron"), Some("api_server"), Some("curator")] {
            assert_eq!(
                gpt_batch_guidance(model, &tools, platform, false, true),
                None
            );
        }
        assert_eq!(gpt_batch_guidance(model, &tools, None, true, true), None);
        assert_eq!(gpt_batch_guidance(model, &tools, None, false, false), None);
    }
}
