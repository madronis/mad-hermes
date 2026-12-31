#![forbid(unsafe_code)]
//! Output reservation and compaction-trigger semantics for routed requests.
//!
//! A compaction trigger derives from the request window minus the output budget
//! the next request really carries. The reservation therefore has to follow the
//! active route: construction, `/model` switches, fallback activation, primary
//! restoration, and MoA aggregation all resolve the cap at the real destination.
//!
//! The module models the complete decision surface without network or file I/O:
//!
//! - Chat-completions requests run the builder steps that select, override, and
//!   drop output-cap keys.
//! - Anthropic Messages and Bedrock Converse reserve their model output ceilings.
//! - Native Gemini reserves its published 65,535-token default.
//! - MoA virtual routes are judged at the aggregator destination.
//! - The built-in compressor installs the reservation through
//!   [`BuiltInCompressor::set_output_reservation`], while plugin engines keep
//!   their own policy.
//!
//! Every helper is deterministic and side-effect free, so the module behaves the
//! same on Linux, macOS, and Windows.

/// Native Gemini output ceiling used when a request omits `max_tokens`.
pub const GEMINI_DEFAULT_MAX_OUTPUT_TOKENS: u64 = 65_535;

/// Output ceiling assumed for an unknown Anthropic Messages model.
pub const ANTHROPIC_DEFAULT_OUTPUT_LIMIT: u64 = 128_000;

/// Basis points in a whole ratio.
const RATIO_BASIS_POINTS: u64 = 10_000;

/// Minimum trigger budget before the ratio is applied.
const MINIMUM_CONTEXT_LENGTH: u64 = 64_000;

/// Windows below this size raise their trigger ratio.
const SMALL_CONTEXT_WINDOW_LIMIT: u64 = 512_000;

/// Raised trigger ratio for small context windows, in basis points.
const SMALL_CONTEXT_THRESHOLD_BASIS_POINTS: u64 = 7_500;

/// Hard upper bound applied to a derived trigger, in basis points.
const MINIMUM_TRIGGER_BASIS_POINTS: u64 = 8_500;

const MAX_TOKENS_NAME: &str = "max_tokens";
const MAX_COMPLETION_TOKENS_NAME: &str = "max_completion_tokens";
const GEMINI_STUDIO_HOST: &str = "generativelanguage.googleapis.com";
const VERTEX_EXPRESS_HOST: &str = "aiplatform.googleapis.com";

/// Anthropic output ceilings by longest matching model-family substring.
const ANTHROPIC_OUTPUT_LIMITS: [(&str, u64); 19] = [
    ("claude-fable", 128_000),
    ("claude-sonnet-5", 128_000),
    ("claude-opus-4-8", 128_000),
    ("claude-opus-4-7", 128_000),
    ("claude-opus-4-6", 128_000),
    ("claude-sonnet-4-6", 64_000),
    ("claude-opus-4-5", 64_000),
    ("claude-sonnet-4-5", 64_000),
    ("claude-haiku-4-5", 64_000),
    ("claude-opus-4", 32_000),
    ("claude-sonnet-4", 64_000),
    ("claude-3-7-sonnet", 128_000),
    ("claude-3-5-sonnet", 8_192),
    ("claude-3-5-haiku", 8_192),
    ("claude-3-opus", 4_096),
    ("claude-3-sonnet", 4_096),
    ("claude-3-haiku", 4_096),
    ("minimax", 131_072),
    ("qwen3", 65_536),
];

/// The provider wire that carries a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApiMode {
    /// OpenAI-compatible chat completions.
    ChatCompletions,
    /// Anthropic Messages.
    AnthropicMessages,
    /// Amazon Bedrock Converse.
    BedrockConverse,
    /// Any other wire, where an explicit `max_tokens` is sent unchanged.
    Other,
}

impl ApiMode {
    /// Return the stable wire name.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::ChatCompletions => "chat_completions",
            Self::AnthropicMessages => "anthropic_messages",
            Self::BedrockConverse => "bedrock_converse",
            Self::Other => "",
        }
    }
}

/// A key that can carry an output cap on a chat-completions request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum OutputCapKey {
    /// The standard `max_tokens` key.
    #[default]
    MaxTokens,
    /// The `max_completion_tokens` key used by newer OpenAI-family routes.
    MaxCompletionTokens,
}

impl OutputCapKey {
    /// Return the wire name of this key.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::MaxTokens => MAX_TOKENS_NAME,
            Self::MaxCompletionTokens => MAX_COMPLETION_TOKENS_NAME,
        }
    }
}

/// Provider defaults that participate in output-cap resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderProfile {
    default_max_tokens: Option<u64>,
    implicit_output_reservation: Option<u64>,
}

impl ProviderProfile {
    /// Build a profile from its default output cap and implicit reservation.
    #[must_use]
    pub const fn new(
        default_max_tokens: Option<u64>,
        implicit_output_reservation: Option<u64>,
    ) -> Self {
        Self {
            default_max_tokens,
            implicit_output_reservation,
        }
    }

    /// Return the transport default cap for `model`.
    #[must_use]
    pub const fn get_max_tokens(self, _model: &str) -> Option<u64> {
        self.default_max_tokens
    }

    /// Return the reservation compaction should apply when no cap is sent.
    #[must_use]
    pub const fn implicit_max_output_tokens(self, _model: &str, _base_url: &str) -> Option<u64> {
        self.implicit_output_reservation
    }
}

/// Resolve a built-in provider profile by canonical name or alias.
#[must_use]
pub fn provider_profile(provider: &str) -> Option<ProviderProfile> {
    let normalized = provider.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "nvidia" | "nvidia-nim" | "nim" | "build-nvidia" | "nemotron" => {
            Some(ProviderProfile::new(Some(16_384), None))
        }
        "qwen-oauth" | "qwen" | "qwen-portal" | "qwen-cli" => {
            Some(ProviderProfile::new(Some(65_536), None))
        }
        "kimi-coding" | "kimi" | "moonshot" | "kimi-for-coding" | "kimi-coding-cn" | "kimi-cn"
        | "moonshot-cn" => Some(ProviderProfile::new(Some(32_000), None)),
        _ => None,
    }
}

/// Output-cap entries supplied by `request_overrides`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RequestOverrides {
    /// Replacement value for the `max_tokens` key.
    pub max_tokens: Option<u64>,
    /// Replacement value for the `max_completion_tokens` key.
    pub max_completion_tokens: Option<u64>,
}

impl RequestOverrides {
    /// Build overrides that replace only `max_tokens`.
    #[must_use]
    pub const fn from_max_tokens(value: u64) -> Self {
        Self {
            max_tokens: Some(value),
            max_completion_tokens: None,
        }
    }

    /// Build overrides that replace only `max_completion_tokens`.
    #[must_use]
    pub const fn from_max_completion_tokens(value: u64) -> Self {
        Self {
            max_tokens: None,
            max_completion_tokens: Some(value),
        }
    }
}

/// Model-level request compatibility declarations.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestCompatibility {
    max_tokens_param: Option<OutputCapKey>,
    unsupported_params: Vec<String>,
}

impl RequestCompatibility {
    /// Build compatibility with an optional declared cap parameter.
    #[must_use]
    pub const fn new(max_tokens_param: Option<OutputCapKey>) -> Self {
        Self {
            max_tokens_param,
            unsupported_params: Vec::new(),
        }
    }

    /// Declare top-level parameter names the destination does not accept.
    #[must_use]
    pub fn with_unsupported_params(mut self, names: &[&str]) -> Self {
        self.unsupported_params = names.iter().copied().map(str::to_owned).collect();
        self
    }

    /// Return the declared cap parameter, if any.
    #[must_use]
    pub const fn max_tokens_param(&self) -> Option<OutputCapKey> {
        self.max_tokens_param
    }

    fn declares_unsupported(&self, name: &str) -> bool {
        self.unsupported_params
            .iter()
            .any(|candidate| candidate == name)
    }
}

/// The request-builder inputs that determine a chat-completions output cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatCompletionsParams {
    /// The user-supplied output cap.
    pub max_tokens: Option<u64>,
    /// The cap key selected when compatibility does not declare one.
    pub builder_cap_param: OutputCapKey,
    /// Effective overrides, narrowed to output-cap keys.
    pub request_overrides: RequestOverrides,
}

impl ChatCompletionsParams {
    /// Build params with the standard `max_tokens` builder key.
    #[must_use]
    pub const fn new(max_tokens: Option<u64>) -> Self {
        Self {
            max_tokens,
            builder_cap_param: OutputCapKey::MaxTokens,
            request_overrides: RequestOverrides {
                max_tokens: None,
                max_completion_tokens: None,
            },
        }
    }

    /// Select the builder's default cap key.
    #[must_use]
    pub const fn with_builder_cap_param(mut self, builder_cap_param: OutputCapKey) -> Self {
        self.builder_cap_param = builder_cap_param;
        self
    }

    /// Install effective request overrides.
    #[must_use]
    pub const fn with_request_overrides(mut self, request_overrides: RequestOverrides) -> Self {
        self.request_overrides = request_overrides;
        self
    }
}

/// The cap fields a chat-completions request would carry.
#[derive(Debug, Clone, Copy, Default)]
struct CapValues {
    max_tokens: Option<u64>,
    max_completion_tokens: Option<u64>,
}

impl CapValues {
    const fn set(&mut self, key: OutputCapKey, value: u64) {
        match key {
            OutputCapKey::MaxTokens => self.max_tokens = Some(value),
            OutputCapKey::MaxCompletionTokens => self.max_completion_tokens = Some(value),
        }
    }

    fn drop_unsupported(&mut self, compatibility: &RequestCompatibility) {
        if compatibility.declares_unsupported(MAX_TOKENS_NAME) {
            self.max_tokens = None;
        }
        if compatibility.declares_unsupported(MAX_COMPLETION_TOKENS_NAME) {
            self.max_completion_tokens = None;
        }
    }

    const fn largest_positive(self) -> Option<u64> {
        let first = positive_reservation(self.max_tokens);
        let second = positive_reservation(self.max_completion_tokens);
        match (first, second) {
            (Some(left), Some(right)) => Some(if left > right { left } else { right }),
            (Some(value), None) | (None, Some(value)) => Some(value),
            (None, None) => None,
        }
    }
}

/// Return the output cap a chat-completions request built from `params` carries.
///
/// The builder first applies its cap pick (`max_tokens`, else the provider
/// profile cap), then `request_overrides`, then the model's unsupported-parameter
/// set. The largest surviving positive cap key is the request's output cap.
#[must_use]
pub fn sent_output_cap(
    _model: &str,
    params: &ChatCompletionsParams,
    compatibility: &RequestCompatibility,
    profile_max_tokens: Option<u64>,
) -> Option<u64> {
    let builder_key = compatibility
        .max_tokens_param
        .unwrap_or(params.builder_cap_param);
    let mut cap_values = CapValues::default();
    if let Some(value) = params
        .max_tokens
        .or(positive_reservation(profile_max_tokens))
    {
        cap_values.set(builder_key, value);
    }
    if let Some(value) = params.request_overrides.max_tokens {
        cap_values.max_tokens = Some(value);
    }
    if let Some(value) = params.request_overrides.max_completion_tokens {
        cap_values.max_completion_tokens = Some(value);
    }
    cap_values.drop_unsupported(compatibility);
    cap_values.largest_positive()
}

/// Return the cap that reaches a destination for a request carrying `sent`.
///
/// The provider profile's implicit reservation wins when the request carries no
/// cap. Anthropic Messages reserves its model ceiling, Bedrock Converse reserves
/// a Claude ceiling when the cap is absent, and native Gemini reserves its
/// published default. Every other wire passes `sent` through unchanged.
#[must_use]
pub fn destination_output_cap(
    provider: &str,
    model: &str,
    base_url: &str,
    api_mode: ApiMode,
    sent: Option<u64>,
) -> Option<u64> {
    destination_output_cap_for_profile(provider_profile(provider), model, base_url, api_mode, sent)
}

/// Return the destination cap using an explicitly supplied provider profile.
#[must_use]
pub fn destination_output_cap_for_profile(
    profile: Option<ProviderProfile>,
    model: &str,
    base_url: &str,
    api_mode: ApiMode,
    sent: Option<u64>,
) -> Option<u64> {
    destination_output_cap_for_profile_with_resolver(
        profile,
        model,
        base_url,
        api_mode,
        sent,
        |_| None,
    )
}

/// Return the destination cap with a Bedrock application inference profile
/// resolver for `:application-inference-profile/` ARNs.
#[must_use]
pub fn destination_output_cap_with_resolver<F>(
    provider: &str,
    model: &str,
    base_url: &str,
    api_mode: ApiMode,
    sent: Option<u64>,
    resolve_bedrock_profile: F,
) -> Option<u64>
where
    F: FnOnce(&str) -> Option<String>,
{
    destination_output_cap_for_profile_with_resolver(
        provider_profile(provider),
        model,
        base_url,
        api_mode,
        sent,
        resolve_bedrock_profile,
    )
}

/// Return the destination cap using an explicitly supplied provider profile and
/// Bedrock application inference profile resolver.
#[must_use]
pub fn destination_output_cap_for_profile_with_resolver<F>(
    profile: Option<ProviderProfile>,
    model: &str,
    base_url: &str,
    api_mode: ApiMode,
    sent: Option<u64>,
    resolve_bedrock_profile: F,
) -> Option<u64>
where
    F: FnOnce(&str) -> Option<String>,
{
    let implicit = if sent.is_none() {
        profile.and_then(|profile| profile.implicit_max_output_tokens(model, base_url))
    } else {
        None
    };
    if let Some(reserved) = implicit {
        return Some(reserved);
    }
    match api_mode {
        ApiMode::AnthropicMessages => Some(resolve_anthropic_messages_max_tokens(sent, model)),
        ApiMode::BedrockConverse if sent.is_none() => {
            claude_output_ceiling_with_resolver(model, resolve_bedrock_profile)
        }
        ApiMode::BedrockConverse | ApiMode::ChatCompletions | ApiMode::Other => {
            if is_native_gemini_base_url(base_url) {
                Some(effective_gemini_max_output_tokens(sent, false))
            } else {
                sent
            }
        }
    }
}

/// Resolve the positive Anthropic Messages cap, else the model output ceiling.
#[must_use]
pub fn resolve_anthropic_messages_max_tokens(requested: Option<u64>, model: &str) -> u64 {
    match requested {
        None | Some(0) => anthropic_output_ceiling(model),
        Some(value) => value,
    }
}

/// Output left for the visible answer: thinking is billed against `max_tokens`.
pub const ANTHROPIC_THINKING_REPLY_RESERVE: u64 = 4_096;

/// Anthropic's documented floor for `budget_tokens`.
pub const ANTHROPIC_MIN_THINKING_BUDGET: u64 = 1_024;

/// One Anthropic Messages request's resolved thinking shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnthropicThinkingPlan {
    /// `max_tokens` sent: never above the model's own output ceiling.
    pub max_tokens: u64,
    /// `budget_tokens` when thinking stays enabled; `None` when the ceiling
    /// leaves no room to think and answer, so a plain request is sent instead
    /// of one the model would refuse.
    pub budget_tokens: Option<u64>,
}

/// Whether `model` names a Claude model, the only family the output-ceiling
/// table and Anthropic's own thinking limits describe.
#[must_use]
pub fn is_claude_model(model: &str) -> bool {
    model.to_ascii_lowercase().contains("claude")
}

/// Plan the thinking request an Anthropic Messages call sends for `model`.
///
/// Making room for the thinking budget raises `max_tokens` past what the model
/// accepts (Opus 4.1 at xhigh: 36096 > 32000), so every turn is refused; a
/// configured cap above the maximum fails the same way. For a Claude model the
/// BUDGET shrinks to fit instead: `max_tokens` never exceeds the model's own
/// output maximum, and thinking is dropped once even the minimum budget plus
/// the reply reserve no longer fits. A custom host sets its own limits and
/// other vendors' models are not in the ceiling table: both keep the plain
/// sum.
#[must_use]
pub fn plan_anthropic_thinking(
    budget: u64,
    requested_max_tokens: Option<u64>,
    model: &str,
) -> AnthropicThinkingPlan {
    plan_anthropic_thinking_for_host(budget, requested_max_tokens, model, true)
}

/// [`plan_anthropic_thinking`] with the route's host classification.
///
/// Anthropic's own host clamps a Claude model's thinking inside the model's
/// output ceiling, or drops thinking when no legal budget fits. A custom host
/// keeps its own limits: the request carries the plain sum whatever the model
/// is named, exactly as a route without a ceiling table would send it.
#[must_use]
pub fn plan_anthropic_thinking_for_host(
    budget: u64,
    requested_max_tokens: Option<u64>,
    model: &str,
    anthropic_host: bool,
) -> AnthropicThinkingPlan {
    let plain_max_tokens = requested_max_tokens
        .unwrap_or(0)
        .max(budget.saturating_add(ANTHROPIC_THINKING_REPLY_RESERVE));
    if !anthropic_host || !is_claude_model(model) {
        return AnthropicThinkingPlan {
            max_tokens: plain_max_tokens,
            budget_tokens: Some(budget),
        };
    }
    let max_tokens = plain_max_tokens.min(anthropic_output_ceiling(model));
    let budget_tokens = budget.min(max_tokens.saturating_sub(ANTHROPIC_THINKING_REPLY_RESERVE));
    if budget_tokens < ANTHROPIC_MIN_THINKING_BUDGET {
        AnthropicThinkingPlan {
            max_tokens,
            budget_tokens: None,
        }
    } else {
        AnthropicThinkingPlan {
            max_tokens,
            budget_tokens: Some(budget_tokens),
        }
    }
}

/// Return the Anthropic Messages output ceiling for `model`.
///
/// Family matching is a case-insensitive longest substring match after dots
/// become dashes, so dated ids and aliases resolve to the same ceiling. Unknown
/// models use the highest current limit.
#[must_use]
pub fn anthropic_output_ceiling(model: &str) -> u64 {
    let normalized = model.to_ascii_lowercase().replace('.', "-");
    let mut best: Option<(&str, u64)> = None;
    for &(family, limit) in &ANTHROPIC_OUTPUT_LIMITS {
        let is_better = match best {
            Some((best_family, _)) => family.len() > best_family.len(),
            None => true,
        };
        if normalized.contains(family) && is_better {
            best = Some((family, limit));
        }
    }
    best.map_or(ANTHROPIC_DEFAULT_OUTPUT_LIMIT, |(_, limit)| limit)
}

/// Return whether `model` is a Bedrock application inference profile ARN.
#[must_use]
pub fn is_bedrock_application_profile_arn(model: &str) -> bool {
    model.contains(":application-inference-profile/")
}

/// Return the Claude output ceiling for a Bedrock Converse model, if any.
#[must_use]
pub fn claude_output_ceiling(model: &str) -> Option<u64> {
    claude_output_ceiling_with_resolver(model, |_| None)
}

/// Return the Claude output ceiling for a Bedrock Converse model, resolving
/// `:application-inference-profile/` ARNs via `resolve_profile`.
///
/// Unresolved application inference profile ARNs fall back to the raw ARN
/// string and therefore return `None` unless the wrapped model resolves to a
/// Claude model identifier.
#[must_use]
pub fn claude_output_ceiling_with_resolver<F>(model: &str, resolve_profile: F) -> Option<u64>
where
    F: FnOnce(&str) -> Option<String>,
{
    let resolved = if is_bedrock_application_profile_arn(model) {
        resolve_profile(model)
    } else {
        None
    };
    let effective = resolved.as_deref().unwrap_or(model);
    if effective.to_ascii_lowercase().contains("claude") {
        Some(anthropic_output_ceiling(effective))
    } else {
        None
    }
}

/// Whether `model` names any Gemma generation after stripping an aggregator namespace.
#[must_use]
pub fn is_gemma_model(model: &str) -> bool {
    let normalized = model
        .trim()
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    normalized.starts_with("gemma")
}

/// Whether `model` names Gemma 4 after stripping any aggregator namespace.
#[must_use]
pub fn is_gemma4_model(model: &str) -> bool {
    let normalized = model
        .trim()
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    normalized.starts_with("gemma-4") || normalized.starts_with("gemma4")
}

/// Build the native thinking configuration for Gemma 4.
///
/// Gemma 4 accepts only `minimal` and `high`. Explicitly disabled reasoning,
/// `none`, and every effort below `high` map to `minimal`, which spends no
/// thought tokens. Older Gemma and non-Gemini models receive no configuration.
#[must_use]
pub fn build_gemini_thinking_config(
    model: &str,
    reasoning_config: Option<&serde_json::Value>,
) -> Option<serde_json::Value> {
    let config = reasoning_config?.as_object()?;
    if !is_gemma4_model(model) {
        return None;
    }
    let effort = config
        .get("effort")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("medium")
        .trim()
        .to_ascii_lowercase();
    let disabled =
        config.get("enabled") == Some(&serde_json::Value::Bool(false)) || effort == "none";
    let high = !disabled
        && matches!(
            effort.as_str(),
            "high" | "xhigh" | "max" | "ultra" | "persistent"
        );
    Some(serde_json::json!({
        "includeThoughts": !disabled,
        "thinkingLevel": if high { "high" } else { "minimal" },
    }))
}

/// Apply Gemini thinking headroom only to Gemma 4 with a thinking configuration.
/// Older Gemma and non-Gemma models preserve the requested cap exactly. Omitted
/// and zero caps also remain unchanged whenever no thinking configuration applies.
/// Ollama, vLLM, and aggregators serve the same model through chat completions
/// without Google's native thinking-token accounting, so their configured cap
/// is preserved exactly, including small caps and reasoning-off requests.
#[must_use]
pub fn raise_gemini_thinking_max_tokens(
    model: &str,
    reasoning_config: Option<&serde_json::Value>,
    requested: Option<u64>,
) -> Option<u64> {
    if !is_gemma_model(model) {
        return requested;
    }
    let thinking = build_gemini_thinking_config(model, reasoning_config);
    let thinking_requests_output_headroom = thinking.as_ref().is_some_and(|thinking| {
        thinking
            .get("includeThoughts")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
            && thinking
                .get("thinkingLevel")
                .and_then(serde_json::Value::as_str)
                == Some("high")
    });
    if !thinking_requests_output_headroom {
        return requested;
    }
    Some(effective_gemini_max_output_tokens(requested, true))
}

/// Return the effective native Gemini output cap.
///
/// An omitted or zero cap becomes [`GEMINI_DEFAULT_MAX_OUTPUT_TOKENS`]. A
/// positive cap is raised to that default when thinking requests output
/// headroom, and is otherwise kept.
#[must_use]
pub const fn effective_gemini_max_output_tokens(
    max_tokens: Option<u64>,
    thinking_requests_output_headroom: bool,
) -> u64 {
    let requested = match max_tokens {
        Some(v) => v,
        None => 0,
    };
    if requested == 0 || thinking_requests_output_headroom {
        if requested > GEMINI_DEFAULT_MAX_OUTPUT_TOKENS {
            requested
        } else {
            GEMINI_DEFAULT_MAX_OUTPUT_TOKENS
        }
    } else {
        requested
    }
}

/// Return whether `base_url` speaks Gemini's native REST API.
///
/// An `/openai` suffix always selects the OpenAI-compatible surface. The Google
/// AI Studio hostname and Vertex express hosts qualify otherwise, except for
/// Vertex endpoints under `/endpoints/`.
#[must_use]
pub fn is_native_gemini_base_url(base_url: &str) -> bool {
    let normalized = base_url.trim().trim_end_matches('/').to_ascii_lowercase();
    if normalized.ends_with("/openai") {
        return false;
    }
    let Some(host) = url_host(&normalized) else {
        return false;
    };
    if host == GEMINI_STUDIO_HOST {
        return true;
    }
    let vertex = host == VERTEX_EXPRESS_HOST
        || host
            .strip_suffix("-aiplatform.googleapis.com")
            .is_some_and(|prefix| !prefix.is_empty());
    vertex && !normalized.contains("/endpoints/")
}

fn url_host(base_url: &str) -> Option<&str> {
    let after_scheme = base_url
        .split_once("://")
        .map_or(base_url, |(_, rest)| rest);
    let authority = after_scheme.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    if host_port.is_empty() {
        return None;
    }
    let host = if let Some(bracketed) = host_port.strip_prefix('[') {
        let (host, rest) = bracketed.split_once(']')?;
        if !rest.is_empty() && !rest.starts_with(':') {
            return None;
        }
        host
    } else {
        if host_port.contains('[') || host_port.contains(']') {
            return None;
        }
        host_port
            .split_once(':')
            .map_or(host_port, |(host, _)| host)
    };
    let host = host.trim_end_matches('.');
    (!host.is_empty()).then_some(host)
}

/// A concrete destination route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Route {
    /// Provider slug.
    pub provider: String,
    /// Model identifier.
    pub model: String,
    /// Provider base URL.
    pub base_url: String,
    /// Wire selected by the route.
    pub api_mode: ApiMode,
    /// User-supplied output cap, if any.
    pub max_tokens: Option<u64>,
    /// Cap key selected by the chat-completions builder.
    pub builder_cap_param: OutputCapKey,
    /// Model compatibility declarations.
    pub compatibility: RequestCompatibility,
    /// Effective output-cap request overrides.
    pub request_overrides: RequestOverrides,
    /// Real aggregator route for a `moa` virtual route.
    pub moa_aggregator: Option<AggregatorRoute>,
    /// Underlying model identifier resolved for a Bedrock application
    /// inference profile ARN, if known.
    pub bedrock_resolved_model: Option<String>,
}

impl Route {
    /// Build a route with no compatibility or request overrides.
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
        base_url: impl Into<String>,
        api_mode: ApiMode,
        max_tokens: Option<u64>,
    ) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            base_url: base_url.into(),
            api_mode,
            max_tokens,
            builder_cap_param: OutputCapKey::MaxTokens,
            compatibility: RequestCompatibility::default(),
            request_overrides: RequestOverrides::default(),
            moa_aggregator: None,
            bedrock_resolved_model: None,
        }
    }

    /// Build a `moa://local` virtual route with its real aggregator destination.
    #[must_use]
    pub fn moa(
        preset: impl Into<String>,
        max_tokens: Option<u64>,
        aggregator: AggregatorRoute,
    ) -> Self {
        Self {
            provider: "moa".to_owned(),
            model: preset.into(),
            base_url: "moa://local".to_owned(),
            api_mode: ApiMode::ChatCompletions,
            max_tokens,
            builder_cap_param: OutputCapKey::MaxTokens,
            compatibility: RequestCompatibility::default(),
            request_overrides: RequestOverrides::default(),
            moa_aggregator: Some(aggregator),
            bedrock_resolved_model: None,
        }
    }

    /// Select the chat-completions builder's default cap key.
    #[must_use]
    pub const fn with_builder_cap_param(mut self, builder_cap_param: OutputCapKey) -> Self {
        self.builder_cap_param = builder_cap_param;
        self
    }

    /// Install model compatibility declarations.
    #[must_use]
    pub fn with_compatibility(mut self, compatibility: RequestCompatibility) -> Self {
        self.compatibility = compatibility;
        self
    }

    /// Install effective output-cap request overrides.
    #[must_use]
    pub const fn with_request_overrides(mut self, request_overrides: RequestOverrides) -> Self {
        self.request_overrides = request_overrides;
        self
    }

    /// Attach the real aggregator destination for a MoA route.
    #[must_use]
    pub fn with_moa_aggregator(mut self, aggregator: AggregatorRoute) -> Self {
        self.moa_aggregator = Some(aggregator);
        self
    }

    /// Attach the resolved underlying model identifier for a Bedrock
    /// application inference profile ARN.
    #[must_use]
    pub fn with_bedrock_resolved_model(mut self, resolved_model: impl Into<String>) -> Self {
        self.bedrock_resolved_model = Some(resolved_model.into());
        self
    }
}

/// The real destination an aggregator call uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregatorRoute {
    /// Aggregator provider slug.
    pub provider: String,
    /// Aggregator model identifier.
    pub model: String,
    /// Aggregator base URL.
    pub base_url: String,
    /// Aggregator wire.
    pub api_mode: ApiMode,
    /// Underlying model identifier resolved for a Bedrock application
    /// inference profile ARN, if known.
    pub bedrock_resolved_model: Option<String>,
}

impl AggregatorRoute {
    /// Build an aggregator destination route.
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
        base_url: impl Into<String>,
        api_mode: ApiMode,
    ) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            base_url: base_url.into(),
            api_mode,
            bedrock_resolved_model: None,
        }
    }

    /// Attach the resolved underlying model identifier for a Bedrock
    /// application inference profile ARN.
    #[must_use]
    pub fn with_bedrock_resolved_model(mut self, resolved_model: impl Into<String>) -> Self {
        self.bedrock_resolved_model = Some(resolved_model.into());
        self
    }
}

/// Return the output cap the next request on `route` sends.
///
/// A MoA preset is judged at its aggregator's real destination route. On the
/// chat-completions wire the cap is the transport's own pick after overrides and
/// unsupported-parameter filtering; every other wire passes `max_tokens` as
/// given. The destination adapter's default then fills an absent cap.
#[must_use]
pub fn route_output_reservation(route: &Route) -> Option<u64> {
    if route.provider.trim().eq_ignore_ascii_case("moa") {
        return route.moa_aggregator.as_ref().and_then(|aggregator| {
            destination_output_cap_with_resolver(
                &aggregator.provider,
                &aggregator.model,
                &aggregator.base_url,
                aggregator.api_mode,
                route.max_tokens,
                |_| aggregator.bedrock_resolved_model.clone(),
            )
        });
    }
    let sent = if route.api_mode == ApiMode::ChatCompletions {
        chat_completions_sent_cap(route)
    } else {
        route.max_tokens
    };
    destination_output_cap_with_resolver(
        &route.provider,
        &route.model,
        &route.base_url,
        route.api_mode,
        sent,
        |_| route.bedrock_resolved_model.clone(),
    )
}

fn chat_completions_sent_cap(route: &Route) -> Option<u64> {
    let profile = provider_profile(&route.provider);
    let profile_max_tokens = profile.and_then(|profile| profile.get_max_tokens(&route.model));
    let params = ChatCompletionsParams {
        max_tokens: route.max_tokens,
        builder_cap_param: route.builder_cap_param,
        request_overrides: route.request_overrides,
    };
    sent_output_cap(
        &route.model,
        &params,
        &route.compatibility,
        profile_max_tokens,
    )
}

/// A compaction trigger ratio represented in basis points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CompactionRatio {
    basis_points: u64,
}

impl CompactionRatio {
    /// A half-window trigger.
    pub const HALF: Self = Self {
        basis_points: RATIO_BASIS_POINTS / 2,
    };

    /// Build a ratio from basis points, capped at one whole ratio.
    #[must_use]
    pub const fn from_basis_points(basis_points: u64) -> Self {
        if basis_points > RATIO_BASIS_POINTS {
            Self {
                basis_points: RATIO_BASIS_POINTS,
            }
        } else {
            Self { basis_points }
        }
    }

    /// Build a ratio from a whole percentage, capped at 100 percent.
    #[must_use]
    pub const fn from_percent(percent: u64) -> Self {
        if percent > 100 {
            Self::from_basis_points(RATIO_BASIS_POINTS)
        } else {
            Self::from_basis_points(percent * 100)
        }
    }

    /// Return the ratio in basis points.
    #[must_use]
    pub const fn basis_points(self) -> u64 {
        self.basis_points
    }
}

impl Default for CompactionRatio {
    fn default() -> Self {
        Self::HALF
    }
}

const fn effective_threshold_ratio(
    context_length: u64,
    threshold_ratio: CompactionRatio,
) -> CompactionRatio {
    if context_length > 0
        && context_length < SMALL_CONTEXT_WINDOW_LIMIT
        && threshold_ratio.basis_points < SMALL_CONTEXT_THRESHOLD_BASIS_POINTS
    {
        CompactionRatio::from_basis_points(SMALL_CONTEXT_THRESHOLD_BASIS_POINTS)
    } else {
        threshold_ratio
    }
}

const fn scaled_floor(value: u64, basis_points: u64) -> u64 {
    let whole = value / RATIO_BASIS_POINTS;
    let remainder = value % RATIO_BASIS_POINTS;
    whole * basis_points + remainder * basis_points / RATIO_BASIS_POINTS
}

const fn compute_threshold(effective_input: u64, threshold_ratio: CompactionRatio) -> u64 {
    if effective_input <= 1 {
        return if effective_input == 0 {
            1
        } else {
            effective_input
        };
    }
    let percentage = scaled_floor(effective_input, threshold_ratio.basis_points);
    let floored = if percentage > MINIMUM_CONTEXT_LENGTH {
        percentage
    } else {
        MINIMUM_CONTEXT_LENGTH
    };
    let cap = scaled_floor(effective_input, MINIMUM_TRIGGER_BASIS_POINTS);
    let adjusted = if floored > percentage && floored > cap {
        if percentage > cap { percentage } else { cap }
    } else {
        floored
    };
    if adjusted >= effective_input {
        let limited = if cap < effective_input {
            cap
        } else {
            effective_input - 1
        };
        if limited > 1 { limited } else { 1 }
    } else {
        adjusted
    }
}

/// Return the usable input budget after reserving output tokens.
///
/// The whole window remains usable when no reservation exists or the
/// reservation leaves nothing.
#[must_use]
pub const fn effective_input_window(window: u64, reserved_output: Option<u64>) -> u64 {
    let reserved = match reserved_output {
        Some(v) => v,
        None => 0,
    };
    let remaining = window.saturating_sub(reserved);
    if remaining > 0 { remaining } else { window }
}

const fn positive_reservation(value: Option<u64>) -> Option<u64> {
    match value {
        None | Some(0) => None,
        Some(reservation) => Some(reservation),
    }
}

/// The built-in compressor state that drives the compaction trigger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltInCompressor {
    context_length: u64,
    threshold_ratio: CompactionRatio,
    output_reservation: Option<u64>,
}

impl BuiltInCompressor {
    /// Build a compressor with a context window, trigger ratio, and reservation.
    #[must_use]
    pub const fn new(
        context_length: u64,
        threshold_ratio: CompactionRatio,
        output_reservation: Option<u64>,
    ) -> Self {
        Self {
            context_length,
            threshold_ratio,
            output_reservation: positive_reservation(output_reservation),
        }
    }

    /// Return the route's context window.
    #[must_use]
    pub const fn context_length(&self) -> u64 {
        self.context_length
    }

    /// Return the configured trigger ratio.
    #[must_use]
    pub const fn threshold_ratio(&self) -> CompactionRatio {
        self.threshold_ratio
    }

    /// Return the installed output reservation.
    #[must_use]
    pub const fn output_reservation(&self) -> Option<u64> {
        self.output_reservation
    }

    /// Install the output reservation for the current route.
    pub const fn set_output_reservation(&mut self, max_tokens: Option<u64>) {
        self.output_reservation = positive_reservation(max_tokens);
    }

    /// Update the model window while keeping an unstated reservation.
    ///
    /// A route change installs the new reservation through
    /// [`Self::set_output_reservation`] before calling this method.
    pub const fn update_model(&mut self, context_length: u64, max_tokens: Option<u64>) {
        self.context_length = context_length;
        if let Some(value) = max_tokens {
            self.output_reservation = positive_reservation(Some(value));
        }
    }

    /// Return the input budget after the output reservation.
    #[must_use]
    pub const fn input_window(&self) -> u64 {
        effective_input_window(self.context_length, self.output_reservation)
    }

    /// Return the trigger, `threshold * (window - reserved output)` before the
    /// built-in ratio floors and caps.
    #[must_use]
    pub const fn threshold_tokens(&self) -> u64 {
        let trigger_ratio = effective_threshold_ratio(self.context_length, self.threshold_ratio);
        compute_threshold(self.input_window(), trigger_ratio)
    }
}

/// A plugin engine's own compaction policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginEngine {
    /// The plugin's own output reservation.
    pub output_reservation: Option<u64>,
    /// The plugin's own trigger.
    pub threshold_tokens: u64,
}

impl PluginEngine {
    /// Build a plugin engine policy.
    #[must_use]
    pub const fn new(output_reservation: Option<u64>, threshold_tokens: u64) -> Self {
        Self {
            output_reservation,
            threshold_tokens,
        }
    }
}

/// The compaction engine installed on a runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextEngine {
    /// The built-in compressor, whose reservation follows the route.
    BuiltIn(BuiltInCompressor),
    /// A plugin engine that owns its own policy.
    Plugin(PluginEngine),
}

/// A route-binding runtime with a primary route, an optional fallback, and an
/// installed context engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReservationAgent {
    primary: Route,
    active: Route,
    fallback: Option<Route>,
    engine: ContextEngine,
}

impl ReservationAgent {
    /// Build a runtime with a built-in compressor.
    ///
    /// The construction route's reservation is installed before any switch.
    #[must_use]
    pub fn with_built_in_compressor(
        primary: Route,
        fallback: Option<Route>,
        context_length: u64,
        threshold_ratio: CompactionRatio,
    ) -> Self {
        let mut compressor = BuiltInCompressor::new(context_length, threshold_ratio, None);
        compressor.set_output_reservation(route_output_reservation(&primary));
        let active = primary.clone();
        Self {
            primary,
            active,
            fallback,
            engine: ContextEngine::BuiltIn(compressor),
        }
    }

    /// Build a runtime with a plugin engine whose policy is left untouched.
    #[must_use]
    pub fn with_plugin_engine(
        primary: Route,
        fallback: Option<Route>,
        plugin: PluginEngine,
    ) -> Self {
        let active = primary.clone();
        Self {
            primary,
            active,
            fallback,
            engine: ContextEngine::Plugin(plugin),
        }
    }

    /// Return the live route.
    #[must_use]
    pub const fn active_route(&self) -> &Route {
        &self.active
    }

    /// Return the primary route.
    #[must_use]
    pub const fn primary_route(&self) -> &Route {
        &self.primary
    }

    /// Return the installed context engine.
    #[must_use]
    pub const fn engine(&self) -> &ContextEngine {
        &self.engine
    }

    /// Install the live route's cap on the built-in compressor.
    ///
    /// A plugin engine owns its own policy and is left alone.
    pub fn refresh_compressor_output_reservation(&mut self) {
        let reservation = route_output_reservation(&self.active);
        if let ContextEngine::BuiltIn(compressor) = &mut self.engine {
            compressor.set_output_reservation(reservation);
        }
    }

    const fn update_built_in_model(&mut self, context_length: u64) {
        if let ContextEngine::BuiltIn(compressor) = &mut self.engine {
            compressor.update_model(context_length, None);
        }
    }

    /// Apply a `/model` switch to `route`.
    ///
    /// Every successful model switch rebases the primary runtime snapshot so a
    /// subsequent fallback and restore returns to the switched model rather
    /// than the stale construction route. The reservation is refreshed before
    /// the built-in compressor updates its model, so the previous route's cap
    /// never outlives it.
    pub fn switch_model(&mut self, route: Route, context_length: u64) {
        self.primary.clone_from(&route);
        self.active = route;
        self.refresh_compressor_output_reservation();
        self.update_built_in_model(context_length);
    }

    /// Activate the configured fallback, returning whether one was available.
    pub fn activate_fallback(&mut self, context_length: u64) -> bool {
        let fallback = self.fallback.clone();
        let Some(fallback) = fallback else {
            return false;
        };
        self.active = fallback;
        self.refresh_compressor_output_reservation();
        self.update_built_in_model(context_length);
        true
    }

    /// Restore the primary route and its output reservation.
    pub fn restore_primary(&mut self, context_length: u64) {
        let primary = self.primary.clone();
        self.active = primary;
        self.refresh_compressor_output_reservation();
        self.update_built_in_model(context_length);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ANTHROPIC_DEFAULT_OUTPUT_LIMIT, ANTHROPIC_MIN_THINKING_BUDGET,
        ANTHROPIC_THINKING_REPLY_RESERVE, AggregatorRoute, AnthropicThinkingPlan, ApiMode,
        BuiltInCompressor, ChatCompletionsParams, CompactionRatio, ContextEngine,
        GEMINI_DEFAULT_MAX_OUTPUT_TOKENS, OutputCapKey, PluginEngine, ProviderProfile,
        RequestCompatibility, RequestOverrides, ReservationAgent, Route, anthropic_output_ceiling,
        build_gemini_thinking_config, claude_output_ceiling, destination_output_cap_for_profile,
        effective_gemini_max_output_tokens, effective_input_window, is_native_gemini_base_url,
        plan_anthropic_thinking, provider_profile, raise_gemini_thinking_max_tokens,
        route_output_reservation, sent_output_cap,
    };

    const GEMINI_NATIVE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
    const GEMINI_COMPAT_URL: &str = "https://generativelanguage.googleapis.com/v1beta/openai";
    const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1";
    const NVIDIA_URL: &str = "https://integrate.api.nvidia.com/v1";
    const QWEN_URL: &str = "https://portal.qwen.ai/v1";
    const KIMI_URL: &str = "https://api.kimi.com/coding";
    const ANTHROPIC_URL: &str = "https://api.anthropic.com";
    const BEDROCK_URL: &str = "https://bedrock-runtime.example.invalid";
    const LOOPBACK_URL: &str = "http://127.0.0.1:9/v1";

    fn chat_route(provider: &str, model: &str, base_url: &str, max_tokens: Option<u64>) -> Route {
        Route::new(
            provider,
            model,
            base_url,
            ApiMode::ChatCompletions,
            max_tokens,
        )
    }

    fn messages_route(provider: &str, model: &str, max_tokens: Option<u64>) -> Route {
        Route::new(
            provider,
            model,
            ANTHROPIC_URL,
            ApiMode::AnthropicMessages,
            max_tokens,
        )
    }

    fn bedrock_route(model: &str, max_tokens: Option<u64>) -> Route {
        Route::new(
            "bedrock",
            model,
            BEDROCK_URL,
            ApiMode::BedrockConverse,
            max_tokens,
        )
    }

    fn gemini_route(max_tokens: Option<u64>) -> Route {
        chat_route("gemini", "gemma-3-27b-it", GEMINI_NATIVE_URL, max_tokens)
    }

    fn built_in_compressor(agent: &ReservationAgent) -> &BuiltInCompressor {
        match agent.engine() {
            ContextEngine::BuiltIn(compressor) => compressor,
            ContextEngine::Plugin(_) => panic!("expected the built-in compressor"),
        }
    }

    fn plugin_engine(agent: &ReservationAgent) -> &PluginEngine {
        match agent.engine() {
            ContextEngine::Plugin(plugin) => plugin,
            ContextEngine::BuiltIn(_) => panic!("expected a plugin engine"),
        }
    }

    fn assert_reservation(agent: &ReservationAgent, expected: Option<u64>) {
        let compressor = built_in_compressor(agent);
        assert_eq!(compressor.output_reservation(), expected);
        assert_eq!(
            compressor.input_window(),
            effective_input_window(compressor.context_length(), expected)
        );
        assert!(compressor.threshold_tokens() <= compressor.input_window());
    }

    #[test]
    fn construction_reserves_the_cap_each_wire_sends() {
        let cases = [
            (gemini_route(None), Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS)),
            (gemini_route(Some(4_096)), Some(4_096)),
            (
                chat_route("gemini", "gemma-3-27b-it", GEMINI_COMPAT_URL, None),
                None,
            ),
            (
                messages_route("anthropic", "claude-sonnet-4-5", None),
                Some(64_000),
            ),
            (bedrock_route("claude-sonnet-4-5", None), Some(64_000)),
            (
                chat_route("nvidia", "meta/llama-3.1-8b-instruct", NVIDIA_URL, None),
                Some(16_384),
            ),
            (
                chat_route("qwen-oauth", "qwen3-coder", QWEN_URL, None),
                Some(65_536),
            ),
            (
                chat_route("kimi-coding", "kimi-k2", KIMI_URL, None),
                Some(32_000),
            ),
            (
                chat_route("custom", "loopback-model", LOOPBACK_URL, None),
                None,
            ),
        ];
        for (route, expected) in cases {
            assert_eq!(route_output_reservation(&route), expected);
        }
    }

    #[test]
    fn model_switch_follows_each_destination_wire() {
        let primary = chat_route("openrouter", "openai/gpt-4.1", OPENROUTER_URL, None);
        let mut agent = ReservationAgent::with_built_in_compressor(
            primary,
            None,
            1_000_000,
            CompactionRatio::HALF,
        );
        assert_reservation(&agent, None);
        agent.switch_model(gemini_route(None), 1_000_000);
        assert_reservation(&agent, Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS));
        agent.switch_model(
            chat_route("nvidia", "meta/llama-3.1-8b-instruct", NVIDIA_URL, None),
            1_000_000,
        );
        assert_reservation(&agent, Some(16_384));
        agent.switch_model(
            messages_route("anthropic", "claude-sonnet-4-5", None),
            1_000_000,
        );
        assert_reservation(&agent, Some(64_000));
        agent.switch_model(
            chat_route("custom", "loopback-model", LOOPBACK_URL, None),
            1_000_000,
        );
        assert_reservation(&agent, None);
        agent.switch_model(gemini_route(None), 1_000_000);
        assert_reservation(&agent, Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS));
    }

    #[test]
    fn fallback_onto_messages_keeps_the_ceiling_and_restore_returns_native_gemini() {
        let primary = gemini_route(None);
        let fallback = messages_route("anthropic", "claude-sonnet-4-5", None);
        let mut agent = ReservationAgent::with_built_in_compressor(
            primary,
            Some(fallback),
            1_000_000,
            CompactionRatio::HALF,
        );
        assert_reservation(&agent, Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS));
        assert!(agent.activate_fallback(1_000_000));
        assert_eq!(agent.active_route().api_mode, ApiMode::AnthropicMessages);
        assert_reservation(&agent, Some(64_000));
        agent.restore_primary(1_000_000);
        assert_eq!(agent.active_route().provider.as_str(), "gemini");
        assert_reservation(&agent, Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS));
    }

    #[test]
    fn moa_routes_reserve_the_aggregator_destination_cap() {
        let native_aggregator = AggregatorRoute::new(
            "gemini",
            "gemma-3-27b-it",
            GEMINI_NATIVE_URL,
            ApiMode::ChatCompletions,
        );
        assert_eq!(
            route_output_reservation(&Route::moa("gemini_agg", None, native_aggregator)),
            Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS)
        );
        let messages_aggregator = AggregatorRoute::new(
            "anthropic",
            "claude-sonnet-4-5",
            ANTHROPIC_URL,
            ApiMode::AnthropicMessages,
        );
        assert_eq!(
            route_output_reservation(&Route::moa("claude_agg", None, messages_aggregator)),
            Some(64_000)
        );
        let chat_aggregator = AggregatorRoute::new(
            "custom",
            "loopback-model",
            LOOPBACK_URL,
            ApiMode::ChatCompletions,
        );
        assert_eq!(
            route_output_reservation(&Route::moa(
                "loop_agg",
                Some(4_096),
                chat_aggregator.clone(),
            )),
            Some(4_096)
        );
        assert_eq!(
            route_output_reservation(&Route::moa("loop_agg", None, chat_aggregator)),
            None
        );
    }

    #[test]
    fn switch_to_moa_and_away_reinstalls_the_chat_cap() {
        let primary = chat_route("openrouter", "openai/gpt-4.1", OPENROUTER_URL, None);
        let mut agent = ReservationAgent::with_built_in_compressor(
            primary,
            None,
            1_000_000,
            CompactionRatio::HALF,
        );
        let aggregator = AggregatorRoute::new(
            "gemini",
            "gemma-3-27b-it",
            GEMINI_NATIVE_URL,
            ApiMode::ChatCompletions,
        );
        agent.switch_model(Route::moa("gemini_agg", None, aggregator), 1_000_000);
        assert_reservation(&agent, Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS));
        agent.switch_model(
            chat_route("openrouter", "openai/gpt-4.1", OPENROUTER_URL, None),
            1_000_000,
        );
        assert_reservation(&agent, None);
    }

    #[test]
    fn anthropic_messages_ceiling_uses_the_longest_family_match() {
        let cases = [
            ("claude-sonnet-4-5", 64_000),
            ("claude-opus-4.6", 128_000),
            ("claude-3-5-sonnet-20241022", 8_192),
            ("claude-3-opus-20240229", 4_096),
            ("claude-future", ANTHROPIC_DEFAULT_OUTPUT_LIMIT),
            ("minimax-m2", 131_072),
            ("qwen3-coder", 65_536),
        ];
        for (model, expected) in cases {
            let route = messages_route("anthropic", model, None);
            assert_eq!(route_output_reservation(&route), Some(expected), "{model}");
            assert_eq!(anthropic_output_ceiling(model), expected);
        }
    }

    #[test]
    fn thinking_budgets_shrink_inside_the_models_own_output_maximum() {
        // Opus 4.1 at xhigh: the plain sum (36096) exceeds the 32000 ceiling
        // every turn; the budget shrinks so the request stays inside it.
        assert_eq!(
            plan_anthropic_thinking(32_000, None, "claude-opus-4-1"),
            AnthropicThinkingPlan {
                max_tokens: 32_000,
                budget_tokens: Some(27_904),
            }
        );
        // A configured cap above the maximum is clamped the same way.
        assert_eq!(
            plan_anthropic_thinking(8_000, Some(64_000), "claude-3-5-sonnet-20241022"),
            AnthropicThinkingPlan {
                max_tokens: 8_192,
                budget_tokens: Some(4_096),
            }
        );
        // Claude 3.7 keeps its 128k ceiling, so the budget is untouched.
        assert_eq!(
            plan_anthropic_thinking(16_000, None, "claude-3-7-sonnet-latest"),
            AnthropicThinkingPlan {
                max_tokens: 20_096,
                budget_tokens: Some(16_000),
            }
        );
        // No room to think AND answer: a plain request beats a refusal.
        assert_eq!(
            plan_anthropic_thinking(8_000, None, "claude-3-opus-20240229"),
            AnthropicThinkingPlan {
                max_tokens: 4_096,
                budget_tokens: None,
            }
        );
        assert_eq!(
            plan_anthropic_thinking(4_096, Some(4_096), "claude-3-haiku-20240307"),
            AnthropicThinkingPlan {
                max_tokens: 4_096,
                budget_tokens: None,
            }
        );
        // Another vendor's model is not in the ceiling table: the plain sum.
        assert_eq!(
            plan_anthropic_thinking(8_000, None, "minimax-m2"),
            AnthropicThinkingPlan {
                max_tokens: 12_096,
                budget_tokens: Some(8_000),
            }
        );
        assert_eq!(ANTHROPIC_THINKING_REPLY_RESERVE, 4_096);
        assert_eq!(ANTHROPIC_MIN_THINKING_BUDGET, 1_024);
    }

    #[test]
    fn bedrock_converse_reserves_only_claude_ceilings_when_unset() {
        assert_eq!(
            route_output_reservation(&bedrock_route("claude-sonnet-4-5", None)),
            Some(64_000)
        );
        assert_eq!(
            route_output_reservation(&bedrock_route("claude-sonnet-4-5", Some(2_048))),
            Some(2_048)
        );
        assert_eq!(
            route_output_reservation(&bedrock_route("amazon.nova-pro-v1:0", None)),
            None
        );
        assert_eq!(
            route_output_reservation(&bedrock_route("amazon.nova-pro-v1:0", Some(4_096))),
            Some(4_096)
        );
        assert_eq!(claude_output_ceiling("amazon.nova-pro-v1:0"), None);
    }

    #[test]
    fn explicit_caps_replace_wire_defaults_and_ceiling_zero() {
        assert_eq!(
            route_output_reservation(&messages_route(
                "anthropic",
                "claude-sonnet-4-5",
                Some(4_096),
            )),
            Some(4_096)
        );
        assert_eq!(
            route_output_reservation(&messages_route("anthropic", "claude-sonnet-4-5", Some(0),)),
            Some(64_000)
        );
        assert_eq!(
            route_output_reservation(&chat_route(
                "nvidia",
                "meta/llama-3.1-8b-instruct",
                NVIDIA_URL,
                Some(20_000),
            )),
            Some(20_000)
        );
        assert_eq!(
            route_output_reservation(&gemini_route(Some(0))),
            Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS)
        );
    }

    #[test]
    fn provider_profiles_expose_their_default_output_caps() {
        let cases = [
            ("nvidia", 16_384),
            ("nvidia-nim", 16_384),
            ("qwen-oauth", 65_536),
            ("kimi-coding", 32_000),
            ("moonshot", 32_000),
        ];
        for (name, expected) in cases {
            let Some(profile) = provider_profile(name) else {
                panic!("missing provider profile for {name}");
            };
            assert_eq!(profile.get_max_tokens("any-model"), Some(expected));
        }
        assert!(provider_profile("custom").is_none());
    }

    #[test]
    fn chat_completions_cap_applies_overrides_then_unsupported_params() {
        let base = ChatCompletionsParams::new(None);
        let permissive = RequestCompatibility::new(None);
        assert_eq!(
            sent_output_cap("nvidia-model", &base, &permissive, Some(16_384)),
            Some(16_384)
        );
        let lowered = ChatCompletionsParams::new(None)
            .with_request_overrides(RequestOverrides::from_max_tokens(4_096));
        assert_eq!(
            sent_output_cap("nvidia-model", &lowered, &permissive, Some(16_384)),
            Some(4_096)
        );
        let dropped = RequestCompatibility::new(None).with_unsupported_params(&["max_tokens"]);
        assert_eq!(
            sent_output_cap("nvidia-model", &base, &dropped, Some(16_384)),
            None
        );
        assert_eq!(
            sent_output_cap("nvidia-model", &lowered, &dropped, Some(16_384)),
            None
        );
    }

    #[test]
    fn chat_completions_cap_honors_the_declared_wire_key() {
        let params = ChatCompletionsParams::new(None)
            .with_builder_cap_param(OutputCapKey::MaxCompletionTokens);
        let declared = RequestCompatibility::new(Some(OutputCapKey::MaxCompletionTokens));
        assert_eq!(
            sent_output_cap("gpt-model", &params, &declared, Some(16_384)),
            Some(16_384)
        );
        let drop_max_tokens = RequestCompatibility::new(Some(OutputCapKey::MaxCompletionTokens))
            .with_unsupported_params(&["max_tokens"]);
        assert_eq!(
            sent_output_cap("gpt-model", &params, &drop_max_tokens, Some(16_384)),
            Some(16_384)
        );
        let drop_completion = RequestCompatibility::new(Some(OutputCapKey::MaxCompletionTokens))
            .with_unsupported_params(&["max_completion_tokens"]);
        assert_eq!(
            sent_output_cap("gpt-model", &params, &drop_completion, Some(16_384)),
            None
        );
    }

    #[test]
    fn chat_completions_cap_merges_both_override_keys_before_filtering() {
        let overrides = RequestOverrides {
            max_tokens: Some(2_000),
            max_completion_tokens: Some(5_000),
        };
        let params = ChatCompletionsParams::new(None).with_request_overrides(overrides);
        let permissive = RequestCompatibility::new(None);
        assert_eq!(
            sent_output_cap("model", &params, &permissive, Some(16_384)),
            Some(5_000)
        );
        let dropped = RequestCompatibility::new(None)
            .with_unsupported_params(&["max_tokens", "max_completion_tokens"]);
        assert_eq!(
            sent_output_cap("model", &params, &dropped, Some(16_384)),
            None
        );
        let completion_only = ChatCompletionsParams::new(None)
            .with_request_overrides(RequestOverrides::from_max_completion_tokens(7_000));
        assert_eq!(
            sent_output_cap("model", &completion_only, &permissive, Some(16_384)),
            Some(16_384)
        );
        let drop_max_tokens =
            RequestCompatibility::new(None).with_unsupported_params(&["max_tokens"]);
        assert_eq!(
            sent_output_cap("model", &completion_only, &drop_max_tokens, Some(16_384)),
            Some(7_000)
        );
        assert_eq!(
            sent_output_cap("model", &completion_only, &permissive, None),
            Some(7_000)
        );
    }

    #[test]
    fn profile_implicit_reservation_fills_only_an_absent_cap() {
        let profile = ProviderProfile::new(Some(16_384), Some(9_000));
        assert_eq!(
            destination_output_cap_for_profile(
                Some(profile),
                "any-model",
                LOOPBACK_URL,
                ApiMode::ChatCompletions,
                None,
            ),
            Some(9_000)
        );
        assert_eq!(
            destination_output_cap_for_profile(
                Some(profile),
                "any-model",
                LOOPBACK_URL,
                ApiMode::ChatCompletions,
                Some(4_096),
            ),
            Some(4_096)
        );
    }

    #[test]
    fn native_gemini_detection_rejects_lookalikes_and_openai_compatibility() {
        assert!(is_native_gemini_base_url(GEMINI_NATIVE_URL));
        assert!(is_native_gemini_base_url(
            "https://GENERATIVELANGUAGE.googleapis.com/v1beta/"
        ));
        assert!(is_native_gemini_base_url(
            "https://aiplatform.googleapis.com/v1beta1/publishers/google"
        ));
        assert!(is_native_gemini_base_url(
            "https://eu-aiplatform.googleapis.com/v1beta1"
        ));
        assert!(!is_native_gemini_base_url(GEMINI_COMPAT_URL));
        assert!(!is_native_gemini_base_url(
            "https://generativelanguage.googleapis.com.evil.example/v1beta"
        ));
        assert!(!is_native_gemini_base_url(
            "https://aiplatform.googleapis.com/endpoints/openapi"
        ));
    }

    #[test]
    fn gemini_cap_uses_the_published_default_when_unset() {
        assert_eq!(
            effective_gemini_max_output_tokens(None, false),
            GEMINI_DEFAULT_MAX_OUTPUT_TOKENS
        );
        assert_eq!(
            effective_gemini_max_output_tokens(Some(4_096), false),
            4_096
        );
        assert_eq!(
            effective_gemini_max_output_tokens(Some(4_096), true),
            GEMINI_DEFAULT_MAX_OUTPUT_TOKENS
        );
        assert_eq!(
            effective_gemini_max_output_tokens(Some(100_000), true),
            100_000
        );
    }

    #[test]
    fn trigger_uses_threshold_times_the_window_after_reservation() {
        let reserved = BuiltInCompressor::new(1_000_000, CompactionRatio::HALF, Some(65_535));
        assert_eq!(reserved.input_window(), 934_465);
        assert_eq!(reserved.threshold_tokens(), 467_232);
        let open = BuiltInCompressor::new(1_000_000, CompactionRatio::HALF, None);
        assert_eq!(open.input_window(), 1_000_000);
        assert_eq!(open.threshold_tokens(), 500_000);
        let excessive = BuiltInCompressor::new(50_000, CompactionRatio::HALF, Some(60_000));
        assert_eq!(excessive.input_window(), 50_000);
        let small = BuiltInCompressor::new(100_000, CompactionRatio::HALF, None);
        assert_eq!(small.threshold_tokens(), 75_000);
    }

    #[test]
    fn model_updates_keep_the_reservation_until_a_route_refreshes_it() {
        let mut compressor = BuiltInCompressor::new(1_000_000, CompactionRatio::HALF, Some(65_535));
        compressor.update_model(900_000, None);
        assert_eq!(compressor.context_length(), 900_000);
        assert_eq!(compressor.output_reservation(), Some(65_535));
        compressor.set_output_reservation(Some(16_384));
        compressor.update_model(800_000, None);
        assert_eq!(compressor.output_reservation(), Some(16_384));
        compressor.update_model(800_000, Some(32_000));
        assert_eq!(compressor.output_reservation(), Some(32_000));
        compressor.set_output_reservation(Some(0));
        assert_eq!(compressor.output_reservation(), None);
        compressor.update_model(800_000, Some(0));
        assert_eq!(compressor.output_reservation(), None);
    }

    #[test]
    fn plugin_engine_keeps_its_own_policy_across_route_changes() {
        let primary = gemini_route(None);
        let fallback = messages_route("anthropic", "claude-sonnet-4-5", None);
        let plugin = PluginEngine::new(Some(12_345), 40_000);
        let mut agent = ReservationAgent::with_plugin_engine(primary, Some(fallback), plugin);
        assert_eq!(plugin_engine(&agent).output_reservation, Some(12_345));
        assert_eq!(plugin_engine(&agent).threshold_tokens, 40_000);
        agent.switch_model(
            chat_route("nvidia", "meta/llama-3.1-8b-instruct", NVIDIA_URL, None),
            1_000_000,
        );
        assert_eq!(plugin_engine(&agent).output_reservation, Some(12_345));
        assert!(agent.activate_fallback(1_000_000));
        assert_eq!(plugin_engine(&agent).output_reservation, Some(12_345));
        agent.restore_primary(1_000_000);
        assert_eq!(plugin_engine(&agent).output_reservation, Some(12_345));
        assert_eq!(plugin_engine(&agent).threshold_tokens, 40_000);
    }

    #[test]
    fn switch_model_rebases_primary_restored_after_fallback() {
        let initial = gemini_route(None);
        let switched = messages_route("anthropic", "claude-sonnet-4-5", None);
        let fallback = chat_route("openrouter", "openai/gpt-4o", OPENROUTER_URL, None);
        let mut agent = ReservationAgent::with_built_in_compressor(
            initial,
            Some(fallback),
            1_000_000,
            CompactionRatio::HALF,
        );
        assert_eq!(
            built_in_compressor(&agent).output_reservation(),
            Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS)
        );

        agent.switch_model(switched.clone(), 200_000);
        assert_eq!(agent.primary_route(), &switched);
        assert_eq!(agent.active_route(), &switched);
        assert_eq!(
            built_in_compressor(&agent).output_reservation(),
            Some(64_000)
        );

        assert!(agent.activate_fallback(128_000));
        assert_eq!(built_in_compressor(&agent).output_reservation(), None);

        agent.restore_primary(200_000);
        assert_eq!(agent.active_route(), &switched);
        assert_eq!(
            built_in_compressor(&agent).output_reservation(),
            Some(64_000)
        );
    }

    #[test]
    fn bedrock_application_inference_profile_resolves_wrapped_claude_ceiling() {
        let profile_arn =
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123def456";
        assert!(super::is_bedrock_application_profile_arn(profile_arn));
        assert_eq!(claude_output_ceiling(profile_arn), None);
        assert_eq!(
            super::claude_output_ceiling_with_resolver(profile_arn, |arn| {
                assert_eq!(arn, profile_arn);
                Some("anthropic.claude-sonnet-4-5-20250929-v1:0".to_owned())
            }),
            Some(64_000)
        );
        assert_eq!(
            super::claude_output_ceiling_with_resolver(profile_arn, |_| {
                Some("anthropic.claude-opus-4-6-v1:0".to_owned())
            }),
            Some(128_000)
        );
        assert_eq!(
            super::claude_output_ceiling_with_resolver(profile_arn, |_| {
                Some("amazon.nova-pro-v1:0".to_owned())
            }),
            None
        );

        let resolved_route = Route::new(
            "bedrock",
            profile_arn,
            BEDROCK_URL,
            ApiMode::BedrockConverse,
            None,
        )
        .with_bedrock_resolved_model("anthropic.claude-sonnet-4-5-20250929-v1:0");
        assert_eq!(route_output_reservation(&resolved_route), Some(64_000));

        let unresolved_route = Route::new(
            "bedrock",
            profile_arn,
            BEDROCK_URL,
            ApiMode::BedrockConverse,
            None,
        );
        assert_eq!(route_output_reservation(&unresolved_route), None);

        let moa_bedrock = Route::moa(
            "balanced",
            None,
            AggregatorRoute::new(
                "bedrock",
                profile_arn,
                BEDROCK_URL,
                ApiMode::BedrockConverse,
            )
            .with_bedrock_resolved_model("anthropic.claude-opus-4-6-v1:0"),
        );
        assert_eq!(route_output_reservation(&moa_bedrock), Some(128_000));
    }

    #[test]
    fn native_gemini_detection_rejects_malformed_brackets() {
        assert!(!is_native_gemini_base_url(
            "https://[generativelanguage.googleapis.com/v1beta"
        ));
        assert!(!is_native_gemini_base_url(
            "https://[generativelanguage.googleapis.com]extra/v1beta"
        ));
        assert!(!is_native_gemini_base_url(
            "https://generativelanguage.googleapis.com]/v1beta"
        ));
    }

    #[test]
    fn gemma4_thinking_level_maps_off_low_and_high_efforts() {
        for (reasoning, level, thoughts) in [
            (
                serde_json::json!({"enabled": false, "effort": "high"}),
                "minimal",
                false,
            ),
            (serde_json::json!({"effort": "none"}), "minimal", false),
            (serde_json::json!({"effort": "minimal"}), "minimal", true),
            (serde_json::json!({"effort": "low"}), "minimal", true),
            (serde_json::json!({}), "minimal", true),
            (serde_json::json!({"effort": "high"}), "high", true),
            (serde_json::json!({"effort": "xhigh"}), "high", true),
            (serde_json::json!({"effort": "max"}), "high", true),
            (serde_json::json!({"effort": "ultra"}), "high", true),
            (serde_json::json!({"effort": "persistent"}), "high", true),
        ] {
            for model in ["gemma-4-27b", "google/gemma4-27b-it"] {
                let Some(config) = build_gemini_thinking_config(model, Some(&reasoning)) else {
                    panic!("expected thinking config for {model}");
                };
                assert_eq!(config["thinkingLevel"], level, "{model} {reasoning}");
                assert_eq!(config["includeThoughts"], thoughts, "{model} {reasoning}");
                assert!(config.get("thinkingBudget").is_none());
            }
        }
        assert_eq!(
            build_gemini_thinking_config(
                "gemma-3-27b",
                Some(&serde_json::json!({"effort": "high"}))
            ),
            None
        );
        assert_eq!(build_gemini_thinking_config("gemini-4-pro", None), None);
    }

    #[test]
    fn gemma_caps_only_raise_for_gemma4_with_thinking() {
        let thinking = serde_json::json!({"effort": "high"});
        let disabled = serde_json::json!({"enabled": false});
        for model in ["gemma-2-2b-it", "google/gemma-3-27b-it", "gemini-2.5-pro"] {
            for reasoning in [None, Some(&thinking), Some(&disabled)] {
                assert_eq!(
                    raise_gemini_thinking_max_tokens(model, reasoning, None),
                    None,
                    "{model} {reasoning:?}"
                );
                assert_eq!(
                    raise_gemini_thinking_max_tokens(model, reasoning, Some(0)),
                    Some(0),
                    "{model} {reasoning:?}"
                );
                assert_eq!(
                    raise_gemini_thinking_max_tokens(model, reasoning, Some(128)),
                    Some(128),
                    "{model} {reasoning:?}"
                );
            }
        }
        for model in ["gemma-4-27b", "google/gemma4-27b-it"] {
            for reasoning in [None, Some(&disabled)] {
                assert_eq!(
                    raise_gemini_thinking_max_tokens(model, reasoning, None),
                    None
                );
                assert_eq!(
                    raise_gemini_thinking_max_tokens(model, reasoning, Some(0)),
                    Some(0)
                );
                assert_eq!(
                    raise_gemini_thinking_max_tokens(model, reasoning, Some(128)),
                    Some(128)
                );
            }
            assert_eq!(
                raise_gemini_thinking_max_tokens(model, Some(&thinking), None),
                Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS)
            );
            assert_eq!(
                raise_gemini_thinking_max_tokens(model, Some(&thinking), Some(128)),
                Some(GEMINI_DEFAULT_MAX_OUTPUT_TOKENS)
            );
        }
    }

    #[test]
    fn open_weights_serving_routes_preserve_omitted_and_small_caps() {
        for (provider, url) in [
            ("ollama", "http://localhost:11434"),
            ("vllm", "http://localhost:8000/v1"),
            ("openrouter", OPENROUTER_URL),
        ] {
            for model in [
                "google/gemma-2-2b-it",
                "google/gemma-3-27b-it",
                "google/gemma-4-27b-it",
            ] {
                let omitted = chat_route(provider, model, url, None);
                assert_eq!(route_output_reservation(&omitted), None, "{provider}");
                let small = chat_route(provider, model, url, Some(128));
                assert_eq!(route_output_reservation(&small), Some(128), "{provider}");
            }
        }
        let native = chat_route("gemini", "gemma-4-27b", GEMINI_NATIVE_URL, Some(128));
        assert_eq!(route_output_reservation(&native), Some(128));
    }
}
