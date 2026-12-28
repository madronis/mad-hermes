//! Codex route selection and summary-input scrubbing.
//!
//! Two rules share one home because both decide what leaves the process:
//!
//! * an `openai-codex` route must not send its stored login to another
//!   provider's endpoint. A keyless fallback row, a saved session, or a
//!   `delegation.base_url` left over from a provider switch is ignored with a
//!   once-per-host warning, while a proxy the caller configured stays in force;
//! * a trajectory summary is egress to another model, so every turn is scrubbed
//!   before it is truncated or joined with its neighbours. Tool JSON is decoded
//!   first, object names are scrubbed, and escaped words are checked one at a
//!   time so a key spanning two tool results cannot hide the text between them.
//!
//! Provider names and model names are compared by the rules route construction
//! uses: a built-in alias and its canonical id are one provider only when they
//! reach the same endpoint on the same API mode, and a model request id is
//! compared after the Messages wire respells it.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt;
use std::sync::LazyLock;

use hermes_security::Redactor;
use regex::{Captures, Regex};
use serde_json::Value;
use url::Url;

use crate::redact_structured::redact_structured;

/// Provider id whose stored login must stay on its own route.
pub const CODEX_PROVIDER: &str = "openai-codex";

/// Anthropic Messages API mode.
pub const ANTHROPIC_MESSAGES: &str = "anthropic_messages";

/// OpenAI-compatible chat-completions API mode.
pub const CHAT_COMPLETIONS: &str = "chat_completions";

/// Codex Responses API mode.
pub const CODEX_RESPONSES: &str = "codex_responses";

/// Generic OpenAI Responses API mode.
pub const RESPONSES: &str = "responses";

/// Turns longer than this are elided around the middle after scrubbing.
pub const SUMMARY_TURN_LIMIT: usize = 3000;

/// Characters kept from the head of a long turn.
pub const SUMMARY_HEAD_CHARS: usize = 1500;

/// Characters kept from the tail of a long turn.
pub const SUMMARY_TAIL_CHARS: usize = 500;

/// Maximum JSON segments decoded in one turn.
const MAX_JSON_SEGMENTS: usize = 1024;

/// Hosts known to serve another provider's inference.
const KNOWN_OTHER_PROVIDER_HOSTS: &[&str] = &[
    "openrouter.ai",
    "api.deepseek.com",
    "inference-api.nousresearch.com",
    "api.anthropic.com",
    "api.openai.com",
    "api.minimax.io",
    "api.minimaxi.com",
    "api.moonshot.ai",
    "api.moonshot.cn",
    "open.bigmodel.cn",
    "api.xiaomimimo.com",
    "api.actual.inc",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "opencode.ai",
    "aliyuncs.com",
];

/// Codex hosts that are the provider's own route, not another provider's.
const CODEX_OWN_HOSTS: &[&str] = &["chatgpt.com", "openai.com"];

/// Prefix spellings the redactor knows, used to decide whether a word is worth
/// a redaction attempt after an escape.
const KNOWN_SECRET_PREFIXES: &[&str] = &[
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "AKIA",
    "AIza",
    "xox",
    "xapp-",
    "glpat-",
    "npm_",
    "hf_",
    "gsk_",
    "pplx-",
    "xai-",
    "whsec_",
    "sbp_",
];

fn parse_base_url(base_url: &str) -> Option<Url> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("https://{trimmed}")
    };
    Url::parse(&candidate).ok()
}

fn normalized_url_host(url: &Url) -> Option<String> {
    let host = url.host_str()?.trim_end_matches('.').to_ascii_lowercase();
    (!host.is_empty()).then_some(host)
}

fn host_without_brackets(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(host)
}

/// Return the lowercased, percent-decoded, punycode-normalized host of a base
/// URL, without userinfo, port, path, or query. An unparseable value yields an
/// empty host.
#[must_use]
pub fn base_url_hostname(base_url: &str) -> String {
    parse_base_url(base_url)
        .as_ref()
        .and_then(normalized_url_host)
        .map_or_else(String::new, |host| host_without_brackets(&host).to_owned())
}

/// Whether `base_url`'s host equals `domain` or is one of its subdomains.
#[must_use]
pub fn base_url_host_matches(base_url: &str, domain: &str) -> bool {
    let host = base_url_hostname(base_url);
    let domain = domain.trim().trim_end_matches('.').to_ascii_lowercase();
    !host.is_empty() && (host == domain || host.ends_with(&format!(".{domain}")))
}

fn host_matches(host: &str, domain: &str) -> bool {
    host == domain || host.ends_with(&format!(".{domain}"))
}

/// Whether a hostname is loopback and therefore never another provider's
/// inference host for this rule.
#[must_use]
pub fn is_loopback_hostname(host: &str) -> bool {
    let host = host.trim_matches(|character| matches!(character, '[' | ']'));
    host.eq_ignore_ascii_case("localhost")
        || host == "::1"
        || host == "0.0.0.0"
        || host.starts_with("127.")
}

/// Canonical provider id for an alias.
#[must_use]
pub fn canonical_provider_name(provider: &str) -> String {
    let lower = provider.trim().to_ascii_lowercase();
    if lower.starts_with("custom:") {
        return "custom".to_owned();
    }
    match lower.as_str() {
        "z.ai" | "z-ai" | "zhipu" | "glm" => "zai".to_owned(),
        "or" => "openrouter".to_owned(),
        "nous-portal" | "nousresearch" | "nous portal" => "nous".to_owned(),
        "codex" | "openai_codex" | "openai codex" => CODEX_PROVIDER.to_owned(),
        "azure" => "azure-foundry".to_owned(),
        "vertex-ai" | "vertexai" | "google-vertex" | "gcp-vertex" => "vertex".to_owned(),
        _ => lower,
    }
}

fn is_aggregator(provider: &str) -> bool {
    matches!(
        canonical_provider_name(provider).as_str(),
        "openrouter" | "nous" | "ai-gateway" | "kilocode"
    )
}

fn is_nous_provider(provider: &str) -> bool {
    canonical_provider_name(provider) == "nous"
}

fn is_matching_prefix_strip_provider(provider: &str) -> bool {
    matches!(
        canonical_provider_name(provider).as_str(),
        "zai"
            | "kimi-coding"
            | "kimi-coding-cn"
            | "minimax"
            | "minimax-oauth"
            | "minimax-cn"
            | "alibaba"
            | "qwen-oauth"
            | "xiaomi"
            | "arcee"
            | "ollama-cloud"
            | "nebius-token-factory"
            | "custom"
            | "gemini"
            | "xai"
    )
}

fn is_opencode_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("opencode")
}

/// The wire protocol Nous Portal uses for `model`.
#[must_use]
pub fn nous_api_mode(model: &str, anthropic_wire_native: bool) -> &'static str {
    if model.trim().to_ascii_lowercase().starts_with("anthropic/") && anthropic_wire_native {
        ANTHROPIC_MESSAGES
    } else {
        CHAT_COMPLETIONS
    }
}

/// Whether `base_url` is Nous Portal's Anthropic Messages route.
#[must_use]
pub fn is_nous_portal_endpoint(base_url: &str) -> bool {
    if base_url_host_matches(base_url, "inference-api.nousresearch.com") {
        return true;
    }
    let Ok(override_url) = std::env::var("NOUS_INFERENCE_BASE_URL") else {
        return false;
    };
    let override_host = base_url_hostname(&override_url);
    !override_host.is_empty() && base_url_hostname(base_url) == override_host
}

/// Whether `model` is a Bedrock inference-profile id whose dots are namespace
/// separators.
#[must_use]
pub fn is_bedrock_model_id(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    ["us.", "eu.", "apac.", "global.", "anthropic."]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

fn strip_prefix_ignore_ascii_case<'a>(value: &'a str, prefix: &str) -> Option<&'a str> {
    value
        .get(..prefix.len())
        .is_some_and(|candidate| candidate.eq_ignore_ascii_case(prefix))
        .then(|| value.get(prefix.len()..))
        .flatten()
}

/// Normalize a model id for the Anthropic Messages wire.
#[must_use]
pub fn normalize_model_name(model: &str, preserve_dots: bool) -> String {
    let stripped = strip_prefix_ignore_ascii_case(model, "anthropic/")
        .map_or_else(|| model.to_owned(), str::to_owned);
    if !preserve_dots
        && !is_bedrock_model_id(&stripped)
        && stripped.to_ascii_lowercase().starts_with("claude-")
    {
        return stripped.replace('.', "-");
    }
    stripped
}

/// Whether an Anthropic-compatible endpoint keeps dots in its model ids.
#[must_use]
pub fn keeps_model_dots(provider: &str, base_url: &str) -> bool {
    let canonical = canonical_provider_name(provider);
    if matches!(
        canonical.as_str(),
        "alibaba"
            | "minimax"
            | "minimax-cn"
            | "opencode-go"
            | "opencode-zen"
            | "zai"
            | "bedrock"
            | "xiaomi"
            | "vertex"
    ) {
        return true;
    }
    let lower = base_url.to_ascii_lowercase();
    let host = base_url_hostname(base_url);
    host.contains("dashscope")
        || base_url_host_matches(&lower, "aliyuncs.com")
        || host.contains("minimax")
        || (base_url_host_matches(&lower, "opencode.ai") && lower.contains("/zen/"))
        || base_url_host_matches(&lower, "bigmodel.cn")
        || base_url_host_matches(&lower, "xiaomimimo.com")
        || base_url_host_matches(&lower, "aiplatform.googleapis.com")
        || host.starts_with("bedrock-runtime.")
}

/// The id a Messages request to `base_url` sends for `model`.
#[must_use]
pub fn wire_model_name(model: &str, base_url: &str, preserve_dots: bool) -> String {
    if is_nous_portal_endpoint(base_url) {
        model.to_owned()
    } else {
        normalize_model_name(model, preserve_dots)
    }
}

/// Whether a provider or endpoint is the Actual route.
#[must_use]
pub fn is_actual_route(provider: &str, base_url: &str) -> bool {
    canonical_provider_name(provider) == "actual" || base_url_hostname(base_url) == "api.actual.inc"
}

fn strip_matching_provider_prefix(model: &str, provider: &str) -> String {
    let slash = model.find('/');
    let colon = model.find(':');
    let Some(cut) = slash.into_iter().chain(colon).min() else {
        return model.to_owned();
    };
    let (prefix, remainder) = model.split_at(cut);
    let remainder = remainder.get(1..).unwrap_or("");
    if prefix.trim().is_empty() || remainder.trim().is_empty() {
        return model.to_owned();
    }
    if canonical_provider_name(provider) == "custom" {
        return if prefix.trim().eq_ignore_ascii_case("custom") {
            remainder.trim().to_owned()
        } else {
            model.to_owned()
        };
    }
    if canonical_provider_name(prefix) == canonical_provider_name(provider) {
        remainder.trim().to_owned()
    } else {
        model.to_owned()
    }
}

/// The model id an agent on `provider` starts `model` under.
#[must_use]
pub fn startup_spelling(model: &str, provider: &str) -> String {
    let canonical = canonical_provider_name(provider);
    if is_aggregator(&canonical) {
        return model.to_owned();
    }
    if is_opencode_name(&canonical) {
        let bare = model
            .split_once('/')
            .map_or(model, |(_vendor, remainder)| remainder.trim());
        if canonical == "opencode-zen" && bare.to_ascii_lowercase().starts_with("claude-") {
            return bare.replace('.', "-");
        }
        return bare.to_owned();
    }
    if canonical == "anthropic" {
        let bare = strip_matching_provider_prefix(model, &canonical);
        return if bare.contains('/') {
            bare
        } else {
            bare.replace('.', "-")
        };
    }
    if canonical == CODEX_PROVIDER {
        let stripped = strip_matching_provider_prefix(model, &canonical);
        if stripped == model {
            if let Some(rest) = strip_prefix_ignore_ascii_case(model, "openai/") {
                return rest.to_owned();
            }
            if let Some(rest) = strip_prefix_ignore_ascii_case(model, "openai:") {
                return rest.to_owned();
            }
        }
        return stripped;
    }
    if is_matching_prefix_strip_provider(&canonical) {
        let stripped = strip_matching_provider_prefix(model, &canonical);
        return if canonical == "xiaomi" {
            stripped.to_ascii_lowercase()
        } else {
            stripped
        };
    }
    model.to_owned()
}

/// Whether `base_url` is another provider's inference host for `provider`.
#[must_use]
pub fn is_other_provider_inference_host(provider: &str, base_url: &str) -> bool {
    let Some(parsed) = parse_base_url(base_url) else {
        return true;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return true;
    }
    let Some(host) = normalized_url_host(&parsed) else {
        return true;
    };
    let host = host_without_brackets(&host);
    if is_loopback_hostname(host) {
        return false;
    }
    let canonical = canonical_provider_name(provider);
    if canonical == CODEX_PROVIDER && CODEX_OWN_HOSTS.iter().any(|own| host_matches(host, own)) {
        return false;
    }
    let provider_owns_known_host = match canonical.as_str() {
        "anthropic" => host_matches(host, "anthropic.com"),
        "openai" | "openai-codex" => host_matches(host, "openai.com"),
        "openrouter" => host_matches(host, "openrouter.ai"),
        "nous" => host_matches(host, "nousresearch.com"),
        "deepseek" => host_matches(host, "deepseek.com"),
        "minimax" | "minimax-cn" => {
            host_matches(host, "minimax.io") || host_matches(host, "minimaxi.com")
        }
        "moonshot" | "kimi-coding" | "kimi-coding-cn" => {
            host_matches(host, "moonshot.ai") || host_matches(host, "moonshot.cn")
        }
        "zai" => host_matches(host, "bigmodel.cn"),
        "xiaomi" => host_matches(host, "xiaomimimo.com"),
        "actual" => host_matches(host, "actual.inc"),
        "vertex" => host_matches(host, "googleapis.com"),
        _ => false,
    };
    if provider_owns_known_host {
        return false;
    }
    KNOWN_OTHER_PROVIDER_HOSTS
        .iter()
        .any(|domain| host_matches(host, domain))
}

/// A warning emitted once for an ignored Codex base URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IgnoredBaseUrlWarning {
    /// Setting name (`model.base_url` or `base_url`).
    pub setting: String,
    /// Host whose endpoint was ignored.
    pub host: String,
    /// Complete log line.
    pub message: String,
}

/// Decision for one Codex base URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodexBaseUrlDecision {
    /// Use this base URL.
    Keep {
        /// Base URL.
        base_url: String,
    },
    /// Ignore the base URL and use the ordinary Codex route.
    Ignore {
        /// Warning when this host has not been reported yet.
        warning: Option<IgnoredBaseUrlWarning>,
    },
}

/// One Codex base URL request.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CodexRouteRequest<'a> {
    /// Provider id.
    pub provider: &'a str,
    /// Requested base URL.
    pub base_url: &'a str,
    /// Explicit API key, when the caller supplied one.
    pub explicit_api_key: Option<&'a str>,
    /// Setting name for the warning.
    pub setting: &'a str,
}

impl fmt::Debug for CodexRouteRequest<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_key = self.explicit_api_key.map(|_key| "<redacted>");
        formatter
            .debug_struct("CodexRouteRequest")
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("explicit_api_key", &redacted_key)
            .field("setting", &self.setting)
            .finish()
    }
}

impl<'a> CodexRouteRequest<'a> {
    /// Build a request with the default `model.base_url` setting.
    #[must_use]
    pub fn new(provider: &'a str, base_url: &'a str) -> Self {
        Self {
            provider,
            base_url,
            explicit_api_key: None,
            setting: "model.base_url",
        }
    }

    /// Attach an explicit API key.
    #[must_use]
    pub fn with_api_key(mut self, api_key: &'a str) -> Self {
        self.explicit_api_key = Some(api_key);
        self
    }

    /// Attach the setting name used in the warning.
    #[must_use]
    pub fn with_setting(mut self, setting: &'a str) -> Self {
        self.setting = setting;
        self
    }
}

/// Once-per-host tracker for ignored Codex base URLs.
#[derive(Debug, Clone, Default)]
pub struct CodexEndpointGuard {
    warned: BTreeSet<String>,
}

impl CodexEndpointGuard {
    /// Build an empty guard.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decide whether one Codex request keeps or ignores its base URL.
    pub fn decide(&mut self, request: CodexRouteRequest<'_>) -> CodexBaseUrlDecision {
        let base_url = request.base_url.trim().trim_end_matches('/').to_owned();
        if canonical_provider_name(request.provider) != CODEX_PROVIDER {
            return CodexBaseUrlDecision::Keep { base_url };
        }
        if base_url.is_empty() {
            return CodexBaseUrlDecision::Keep { base_url };
        }
        if request
            .explicit_api_key
            .is_some_and(|api_key| !api_key.trim().is_empty())
        {
            return CodexBaseUrlDecision::Keep { base_url };
        }
        if !is_other_provider_inference_host(CODEX_PROVIDER, &base_url) {
            return CodexBaseUrlDecision::Keep { base_url };
        }
        let host = base_url_hostname(&base_url);
        let setting = if request.setting.trim().is_empty() {
            "model.base_url"
        } else {
            request.setting.trim()
        };
        let warning = self.warned.insert(host.clone()).then(|| IgnoredBaseUrlWarning {
            setting: setting.to_owned(),
            host: host.clone(),
            message: format!(
                "Ignoring {setting} on {host} for provider 'openai-codex': it is another provider's endpoint (left over from a provider switch?). Set HERMES_CODEX_BASE_URL to route Codex through a proxy."
            ),
        });
        CodexBaseUrlDecision::Ignore { warning }
    }
}

/// Whether a delegation base URL is a leftover another provider's endpoint.
#[must_use]
pub fn delegation_base_url_is_ignored(
    provider: &str,
    base_url: &str,
    explicit_api_key: Option<&str>,
) -> bool {
    canonical_provider_name(provider) == CODEX_PROVIDER
        && !explicit_api_key.is_some_and(|api_key| !api_key.trim().is_empty())
        && is_other_provider_inference_host(CODEX_PROVIDER, base_url)
}

/// The route a delegated child starts on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegationRouteDecision {
    /// Canonical provider id.
    pub provider: String,
    /// Base URL, or `None` for the provider's ordinary route.
    pub base_url: Option<String>,
    /// Configured API mode.
    pub api_mode: Option<String>,
    /// Whether the configured base URL was ignored as another provider's.
    pub ignored_base_url: bool,
}

/// Resolve a delegated child's endpoint without moving its credential.
#[must_use]
pub fn resolve_delegation_route(
    provider: &str,
    base_url: Option<&str>,
    explicit_api_key: Option<&str>,
    override_api_mode: Option<&str>,
) -> DelegationRouteDecision {
    let canonical = canonical_provider_name(provider);
    let base = base_url.map(str::trim).filter(|value| !value.is_empty());
    let ignored =
        base.is_some_and(|url| delegation_base_url_is_ignored(provider, url, explicit_api_key));
    let api_mode = override_api_mode
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    if ignored {
        DelegationRouteDecision {
            provider: canonical,
            base_url: None,
            api_mode: Some(CODEX_RESPONSES.to_owned()),
            ignored_base_url: true,
        }
    } else {
        DelegationRouteDecision {
            provider: canonical,
            base_url: base.map(|url| url.trim_end_matches('/').to_owned()),
            api_mode,
            ignored_base_url: false,
        }
    }
}

/// The wire a child on `provider` is built with.
///
/// An override always wins. Nous Portal is dual-wire within one provider, so
/// its mode is re-derived rather than inherited. A different provider
/// re-derives its own mode; the same provider inherits the parent's.
#[must_use]
pub fn child_api_mode(
    parent_provider: &str,
    provider: &str,
    model: &str,
    override_api_mode: Option<&str>,
    parent_api_mode: Option<&str>,
    nous_anthropic_wire_native: bool,
) -> Option<String> {
    if let Some(mode) = override_api_mode
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return Some(mode.to_owned());
    }
    if is_nous_provider(provider) {
        return Some(nous_api_mode(model, nous_anthropic_wire_native).to_owned());
    }
    if canonical_provider_name(provider) != canonical_provider_name(parent_provider) {
        return None;
    }
    parent_api_mode
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

/// One provider identity, as startup resolves a name at its live endpoint.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProviderIdentity {
    /// A built-in provider id.
    Builtin(String),
    /// A user's named custom entry at its config path and API mode.
    Custom {
        /// Config path (`providers:<key>` or `custom_providers:<index>`).
        path: String,
        /// Wire mode the entry gets.
        api_mode: String,
    },
}

/// A built-in provider route used by identity resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltinProviderEntry {
    /// Canonical provider id.
    pub id: String,
    /// Names that select this provider.
    pub aliases: Vec<String>,
    /// The provider's own inference base URL.
    pub inference_base_url: String,
    /// A configured mirror URL, when one is set.
    pub configured_base_url: Option<String>,
}

impl BuiltinProviderEntry {
    /// Build a built-in without a configured mirror.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        aliases: &[&str],
        inference_base_url: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            aliases: aliases.iter().map(|alias| (*alias).to_owned()).collect(),
            inference_base_url: inference_base_url.into(),
            configured_base_url: None,
        }
    }

    /// Attach a configured mirror.
    #[must_use]
    pub fn with_configured_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.configured_base_url = Some(base_url.into());
        self
    }
}

/// A user's named custom provider entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomProviderEntry {
    /// Config path (`providers:<key>` or `custom_providers:<index>`).
    pub config_path: String,
    /// Display name.
    pub name: String,
    /// Config key, when the entry lives under `providers:`.
    pub provider_key: Option<String>,
    /// Base URL.
    pub base_url: String,
    /// Static API mode.
    pub api_mode: Option<String>,
    /// Whether the entry is enabled.
    pub enabled: bool,
}

impl CustomProviderEntry {
    /// Build an enabled entry.
    #[must_use]
    pub fn new(
        path: impl Into<String>,
        name: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Self {
        Self {
            config_path: path.into(),
            name: name.into(),
            provider_key: None,
            base_url: base_url.into(),
            api_mode: None,
            enabled: true,
        }
    }

    /// Attach a config key.
    #[must_use]
    pub fn with_provider_key(mut self, provider_key: impl Into<String>) -> Self {
        self.provider_key = Some(provider_key.into());
        self
    }

    /// Attach a static API mode.
    #[must_use]
    pub fn with_api_mode(mut self, api_mode: impl Into<String>) -> Self {
        self.api_mode = Some(api_mode.into());
        self
    }

    /// Mark the entry disabled.
    #[must_use]
    pub fn disabled(mut self) -> Self {
        self.enabled = false;
        self
    }
}

/// The provider and entry facts startup resolution needs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProviderRouteRegistry {
    /// Built-in providers.
    pub builtins: Vec<BuiltinProviderEntry>,
    /// Named custom entries.
    pub custom_entries: Vec<CustomProviderEntry>,
    /// Provider names disabled by configuration.
    pub disabled: BTreeSet<String>,
    /// `model.auth_mode`, when set.
    pub auth_mode: Option<String>,
    /// Whether an OpenRouter environment key is configured.
    pub openrouter_env_key_present: bool,
}

fn alias_text(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

fn slugify(raw: &str) -> String {
    let mut slug = String::new();
    let mut separator = false;
    for character in raw.trim().chars() {
        if character.is_ascii_alphanumeric() {
            if separator && !slug.is_empty() {
                slug.push('-');
            }
            separator = false;
            slug.push(character.to_ascii_lowercase());
        } else {
            separator = true;
        }
    }
    slug
}

fn insert_alias(aliases: &mut BTreeSet<String>, raw: &str) {
    let alias = alias_text(raw);
    if !alias.is_empty() {
        aliases.insert(alias);
    }
}

/// Every spelling that selects `entry`, including `custom:` forms.
#[must_use]
pub fn custom_provider_aliases(entry: &CustomProviderEntry) -> BTreeSet<String> {
    let mut aliases = BTreeSet::new();
    insert_alias(&mut aliases, &entry.name);
    if let Some(key) = entry.provider_key.as_deref() {
        insert_alias(&mut aliases, key);
    }
    let slug = slugify(&entry.name);
    insert_alias(&mut aliases, &slug);
    if let Some(key) = entry.provider_key.as_deref() {
        let key_slug = slugify(key);
        insert_alias(&mut aliases, &key_slug);
    }
    let prefixed: Vec<String> = aliases
        .iter()
        .map(|alias| format!("custom:{alias}"))
        .collect();
    aliases.extend(prefixed);
    aliases
}

fn entry_claims(entry: &CustomProviderEntry, requested: &str) -> bool {
    !requested.is_empty() && custom_provider_aliases(entry).contains(requested)
}

fn detect_api_mode_for_url(base_url: &str) -> &'static str {
    let lower = base_url.to_ascii_lowercase();
    if lower.contains("/anthropic") {
        ANTHROPIC_MESSAGES
    } else if lower.contains("/responses") {
        RESPONSES
    } else {
        CHAT_COMPLETIONS
    }
}

fn opencode_family(entry: &CustomProviderEntry) -> bool {
    is_opencode_name(&entry.name)
        || is_opencode_name(entry.provider_key.as_deref().unwrap_or(""))
        || base_url_host_matches(&entry.base_url, "opencode.ai")
}

fn opencode_model_api_mode(family_name: &str, model: &str) -> &'static str {
    let bare = model
        .trim()
        .to_ascii_lowercase()
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_owned();
    if bare.starts_with("gpt-5")
        || bare.starts_with("codex")
        || bare.starts_with("o3")
        || bare.starts_with("o4")
    {
        RESPONSES
    } else if bare.starts_with("claude-") && is_opencode_name(family_name) {
        ANTHROPIC_MESSAGES
    } else {
        CHAT_COMPLETIONS
    }
}

fn entry_wire(entry: &CustomProviderEntry, model: &str) -> (String, String) {
    let base_url = entry.base_url.trim().trim_end_matches('/').to_owned();
    let configured = entry
        .api_mode
        .as_deref()
        .map(str::trim)
        .filter(|mode| !mode.is_empty());
    let mut api_mode = configured
        .map(str::to_owned)
        .unwrap_or_else(|| detect_api_mode_for_url(&base_url).to_owned());
    if configured.is_none() && opencode_family(entry) {
        api_mode = opencode_model_api_mode(&entry.name, model).to_owned();
    }
    (api_mode, base_url)
}

fn route_key(url: &str) -> String {
    let Some(parsed) = parse_base_url(url) else {
        return String::new();
    };
    let Some(host) = normalized_url_host(&parsed) else {
        return String::new();
    };
    let port = parsed
        .port()
        .map(|port| format!(":{port}"))
        .unwrap_or_default();
    let path = parsed.path().trim_end_matches('/');
    let mut key = format!("{}://{host}{port}{path}", parsed.scheme());
    while key.ends_with('/') {
        key.pop();
    }
    if let Some(stripped) = key.strip_suffix("/v1") {
        key = stripped.to_owned();
    }
    key
}

fn builtin_runs_at(entry: &BuiltinProviderEntry, base_url: &str) -> bool {
    let live = route_key(base_url);
    if live.is_empty() {
        return false;
    }
    if let Some(configured) = entry
        .configured_base_url
        .as_deref()
        .map(str::trim)
        .filter(|url| !url.is_empty())
    {
        return route_key(configured) == live;
    }
    if entry.inference_base_url.trim().is_empty() {
        return false;
    }
    route_key(&entry.inference_base_url) == live
}

/// The provider identity startup resolves `name` to at `base_url`.
#[must_use]
pub fn startup_provider_identity(
    registry: &ProviderRouteRegistry,
    name: &str,
    base_url: &str,
    model: &str,
) -> Option<ProviderIdentity> {
    let requested = name.trim().to_ascii_lowercase();
    if requested.is_empty() || requested == "auto" || base_url.trim().is_empty() {
        return None;
    }
    if registry.disabled.contains(&requested)
        || registry
            .disabled
            .contains(&canonical_provider_name(&requested))
    {
        return None;
    }
    let bypass = matches!(
        requested.as_str(),
        "moa"
            | "azure-foundry"
            | "vertex"
            | "google-vertex"
            | "vertex-ai"
            | "gcp-vertex"
            | "vertexai"
    );
    if !bypass {
        let claims: Vec<&CustomProviderEntry> = registry
            .custom_entries
            .iter()
            .filter(|entry| entry.enabled && entry_claims(entry, &requested))
            .collect();
        if claims.len() > 1 {
            return None;
        }
        if let Some(entry) = claims.first() {
            let (api_mode, wire_url) = entry_wire(entry, model);
            if route_key(&wire_url) == route_key(base_url) {
                return Some(ProviderIdentity::Custom {
                    path: entry.config_path.clone(),
                    api_mode,
                });
            }
            return None;
        }
    }
    let canonical = canonical_provider_name(&requested);
    if canonical == "custom" {
        return None;
    }
    let builtin = registry.builtins.iter().find(|entry| {
        canonical_provider_name(&entry.id) == canonical
            || entry
                .aliases
                .iter()
                .any(|alias| canonical_provider_name(alias) == canonical)
    })?;
    if canonical_provider_name(&builtin.id) == "openrouter"
        && requested != "openrouter"
        && builtin
            .configured_base_url
            .as_deref()
            .is_some_and(|url| !url.trim().is_empty())
    {
        return None;
    }
    if canonical_provider_name(&builtin.id) == "azure-foundry"
        && requested != "azure-foundry"
        && registry
            .auth_mode
            .as_deref()
            .is_some_and(|mode| mode.trim().eq_ignore_ascii_case("entra_id"))
    {
        return None;
    }
    builtin_runs_at(builtin, base_url).then(|| ProviderIdentity::Builtin(builtin.id.clone()))
}

/// The custom entry that owns a route, when the route is a named entry.
#[must_use]
pub fn custom_runtime_name(
    registry: &ProviderRouteRegistry,
    provider: &str,
    requested: &str,
    base_url: &str,
    model: &str,
) -> Option<String> {
    if canonical_provider_name(provider) != "custom" {
        return None;
    }
    let requested = requested.trim().to_ascii_lowercase();
    let mut claims = registry
        .custom_entries
        .iter()
        .filter(|entry| entry.enabled && entry_claims(entry, &requested));
    let entry = claims.next()?;
    if claims.next().is_some() {
        return None;
    }
    let (_api_mode, wire_url) = entry_wire(entry, model);
    (route_key(&wire_url) == route_key(base_url)).then(|| entry.config_path.clone())
}

/// The identities of a route at its live URL.
#[must_use]
pub fn provider_identities(
    registry: &ProviderRouteRegistry,
    provider: &str,
    requested: &str,
    base_url: &str,
    model: &str,
) -> BTreeSet<ProviderIdentity> {
    let mut identities = BTreeSet::new();
    if let Some(entry_path) = custom_runtime_name(registry, provider, requested, base_url, model) {
        if let Some(entry) = registry
            .custom_entries
            .iter()
            .find(|entry| entry.config_path == entry_path)
        {
            let (api_mode, wire_url) = entry_wire(entry, model);
            if route_key(&wire_url) == route_key(base_url) {
                identities.insert(ProviderIdentity::Custom {
                    path: entry.config_path.clone(),
                    api_mode,
                });
            }
        }
        return identities;
    }
    let builtin = ProviderIdentity::Builtin(canonical_provider_name(provider));
    if startup_provider_identity(registry, provider, base_url, model).as_ref() == Some(&builtin) {
        identities.insert(builtin);
    }
    identities
}

/// A route field a delegation caller may name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteField {
    /// Model id.
    Model,
    /// Provider id or alias.
    Provider,
}

/// What a child starts on for one configured route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfiguredRoute {
    /// Canonical provider id the child starts with.
    pub provider: String,
    /// Provider spellings that name this route directly.
    pub provider_names: BTreeSet<String>,
    /// Provider identities that name this route through the resolver.
    pub provider_identities: BTreeSet<ProviderIdentity>,
    /// Live base URL, when the route has one.
    pub base_url: Option<String>,
    /// API mode, when the route has one.
    pub api_mode: Option<String>,
    /// Model id the child starts with.
    pub model: String,
    /// Whether endpoint construction replaces the configured model.
    pub endpoint_picks_model: bool,
}

impl ConfiguredRoute {
    /// Build a route with the provider as its first name.
    #[must_use]
    pub fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        let provider: String = provider.into();
        let provider = canonical_provider_name(&provider);
        let mut provider_names = BTreeSet::new();
        provider_names.insert(provider.clone());
        Self {
            provider,
            provider_names,
            provider_identities: BTreeSet::new(),
            base_url: None,
            api_mode: None,
            model: model.into(),
            endpoint_picks_model: false,
        }
    }

    /// Add a provider spelling.
    #[must_use]
    pub fn with_provider_name(mut self, name: impl AsRef<str>) -> Self {
        let name = name.as_ref().trim().to_ascii_lowercase();
        if !name.is_empty() {
            self.provider_names.insert(name);
        }
        self
    }

    /// Add a resolver identity.
    #[must_use]
    pub fn with_provider_identity(mut self, identity: ProviderIdentity) -> Self {
        self.provider_identities.insert(identity);
        self
    }

    /// Attach the live base URL.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Attach the API mode.
    #[must_use]
    pub fn with_api_mode(mut self, api_mode: impl Into<String>) -> Self {
        self.api_mode = Some(api_mode.into());
        self
    }

    /// Mark the endpoint as replacing the configured model.
    #[must_use]
    pub fn with_endpoint_picks_model(mut self, endpoint_picks_model: bool) -> Self {
        self.endpoint_picks_model = endpoint_picks_model;
        self
    }

    /// Whether `requested` names this start's provider.
    #[must_use]
    pub fn runs_on_provider(&self, requested: &str, identity: Option<&ProviderIdentity>) -> bool {
        let asked = requested.trim().to_ascii_lowercase();
        if asked.is_empty() {
            return false;
        }
        self.provider_names.contains(&asked)
            || identity.is_some_and(|identity| self.provider_identities.contains(identity))
    }

    /// Whether `requested` names this start's model.
    #[must_use]
    pub fn runs_on_model(&self, requested: &str) -> bool {
        let asked = requested.trim();
        if asked.is_empty() || self.model.trim().is_empty() {
            return false;
        }
        let model_lower = self.model.trim().to_ascii_lowercase();
        let asked_lower = asked.to_ascii_lowercase();
        if self.endpoint_picks_model && asked_lower != model_lower {
            return false;
        }
        if asked_lower == model_lower {
            return true;
        }
        let respelled = startup_spelling(asked, &self.provider);
        if respelled.to_ascii_lowercase() == model_lower {
            return true;
        }
        let base_url = self.base_url.as_deref().unwrap_or("");
        let requested_id = self.request_model(&respelled, base_url);
        let configured_id = self.request_model(&self.model, base_url);
        !requested_id.is_empty() && requested_id.eq_ignore_ascii_case(&configured_id)
    }

    /// Whether `requested` names the given route field.
    #[must_use]
    pub fn runs_on(
        &self,
        field: RouteField,
        requested: &str,
        identity: Option<&ProviderIdentity>,
    ) -> bool {
        match field {
            RouteField::Model => self.runs_on_model(requested),
            RouteField::Provider => self.runs_on_provider(requested, identity),
        }
    }

    fn request_model(&self, model: &str, base_url: &str) -> String {
        if self.api_mode.as_deref() != Some(ANTHROPIC_MESSAGES)
            || is_actual_route(&self.provider, base_url)
        {
            return model.to_owned();
        }
        wire_model_name(model, base_url, keeps_model_dots(&self.provider, base_url))
    }
}

static ESCAPE_WORD_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(\\[bfnrt]|)([A-Za-z0-9_-][A-Za-z0-9_.+/=%-]{9,})").ok());

static VENDOR_KEY_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r"^(?:AKIA|AIza|AQ\.|SG\.|gAAAA|GR1348941|xox[a-eprs]-|xapp-\d|gl[a-z]+-)").ok()
});

fn starts_generalized_gitlab_prefix(candidate: &str) -> bool {
    candidate
        .strip_prefix("gl")
        .and_then(|rest| rest.split_once('-'))
        .is_some_and(|(name, _body)| {
            !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_lowercase())
        })
}

fn may_start_prefixed_token(word: &str) -> bool {
    let candidate = word.trim_start_matches(|character| matches!(character, '_' | '-'));
    let has_prefixed_s_key = candidate
        .strip_prefix('s')
        .is_some_and(|rest| rest.starts_with("k-"));
    has_prefixed_s_key
        || candidate.starts_with("SG.")
        || candidate.starts_with("AQ.")
        || candidate.starts_with("gAAAA")
        || candidate.starts_with("GR1348941")
        || starts_generalized_gitlab_prefix(candidate)
        || KNOWN_SECRET_PREFIXES
            .iter()
            .any(|prefix| candidate.starts_with(prefix))
}

fn vendor_key_starts_word(word: &str) -> bool {
    let candidate = word.trim_start_matches(|character| matches!(character, '_' | '-'));
    VENDOR_KEY_RE
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(candidate))
}

fn mask_word_with_visible_prefix(word: &str, force: bool) -> String {
    let redacted = Redactor::redact_text(word, None);
    if redacted == word && !force {
        return word.to_owned();
    }
    let candidate = word.trim_start_matches(|character| matches!(character, '_' | '-'));
    let prefix_end = candidate
        .char_indices()
        .nth(4)
        .map_or(candidate.len(), |(index, _character)| index);
    let prefix = candidate.get(..prefix_end).unwrap_or("");
    let leading_len = word.len().saturating_sub(candidate.len());
    let mut output = String::new();
    if let Some(leading) = word.get(..leading_len) {
        output.push_str(leading);
    }
    output.push_str(prefix);
    output.push_str(redaction_marker());
    output
}

fn scrub_word(captures: &Captures<'_>) -> String {
    let Some(word) = captures.get(2).map(|matched| matched.as_str()) else {
        return captures
            .get(0)
            .map_or_else(String::new, |matched| matched.as_str().to_owned());
    };
    let escape = captures.get(1).map_or("", |matched| matched.as_str());
    if !may_start_prefixed_token(word) {
        return captures
            .get(0)
            .map_or_else(String::new, |matched| matched.as_str().to_owned());
    }
    let vendor = vendor_key_starts_word(word);
    if escape.is_empty() || vendor {
        return format!("{escape}{}", mask_word_with_visible_prefix(word, vendor));
    }
    let boundary_probe = format!(" {word}");
    let redacted = Redactor::redact_text(&boundary_probe, None);
    if redacted == boundary_probe {
        return captures
            .get(0)
            .map_or_else(String::new, |matched| matched.as_str().to_owned());
    }
    format!("{escape}{}", mask_word_with_visible_prefix(word, false))
}

fn scrub_words(text: &str) -> String {
    let Some(pattern) = ESCAPE_WORD_RE.as_ref() else {
        return text.to_owned();
    };
    pattern.replace_all(text, scrub_word).into_owned()
}

fn decode_json_prefix(text: &str) -> Option<(Value, usize)> {
    let mut stream = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let value = stream.next()?.ok()?;
    Some((value, stream.byte_offset()))
}

fn redact_plain_chunk(chunk: &str) -> String {
    Redactor::redact_text(chunk, None)
}

fn scrub_json_segments(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut plain_start = 0_usize;
    let mut segments = 0_usize;
    while cursor < text.len() {
        let Some(character) = text.get(cursor..).and_then(|rest| rest.chars().next()) else {
            break;
        };
        if matches!(character, '{' | '[') && segments < MAX_JSON_SEGMENTS {
            if let Some((value, consumed)) = decode_json_prefix(text.get(cursor..).unwrap_or("")) {
                if value.is_object() || value.is_array() {
                    if let Some(plain) = text.get(plain_start..cursor) {
                        output.push_str(&redact_plain_chunk(plain));
                    }
                    let redacted = redact_structured(&value);
                    match serde_json::to_string(&redacted) {
                        Ok(serialized) => {
                            output.push_str(&Redactor::redact_text(&serialized, None));
                        }
                        Err(_) => output.push_str(
                            text.get(cursor..cursor.saturating_add(consumed))
                                .unwrap_or(""),
                        ),
                    }
                    cursor = cursor.saturating_add(consumed);
                    plain_start = cursor;
                    segments = segments.saturating_add(1);
                    continue;
                }
            }
            cursor = cursor.saturating_add(character.len_utf8());
            while text
                .get(cursor..)
                .is_some_and(|rest| rest.starts_with(character))
            {
                cursor = cursor.saturating_add(character.len_utf8());
            }
            continue;
        }
        cursor = cursor.saturating_add(character.len_utf8());
    }
    if let Some(plain) = text.get(plain_start..) {
        output.push_str(&redact_plain_chunk(plain));
    }
    scrub_words(&output)
}

fn scrub_turn_text(text: &str) -> String {
    scrub_json_segments(text)
}

fn elide_middle(value: &str, head_chars: usize, tail_chars: usize) -> String {
    let total = value.chars().count();
    if total <= head_chars.saturating_add(tail_chars) {
        return value.to_owned();
    }
    let head_end = value
        .char_indices()
        .nth(head_chars)
        .map_or(value.len(), |(index, _character)| index);
    let tail_start = value
        .char_indices()
        .nth(total.saturating_sub(tail_chars))
        .map_or(value.len(), |(index, _character)| index);
    let head = value.get(..head_end).unwrap_or("");
    let tail = value.get(tail_start..).unwrap_or("");
    format!("{head}\n... [middle omitted] ...\n{tail}")
}

/// One trajectory turn handed to the summarizer.
#[derive(Debug, Clone, PartialEq)]
pub struct SummaryTurn {
    /// Author (`human`, `gpt`, `tool`, and so on).
    pub from: String,
    /// Turn value. Stored tool turns may be a JSON string or a JSON value.
    pub value: Value,
}

impl SummaryTurn {
    /// Build a text turn.
    #[must_use]
    pub fn text(from: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            from: from.into(),
            value: Value::String(value.into()),
        }
    }

    /// Build a turn from an arbitrary JSON value.
    #[must_use]
    pub fn json(from: impl Into<String>, value: Value) -> Self {
        Self {
            from: from.into(),
            value,
        }
    }
}

fn value_as_summary_text(value: &Value) -> String {
    match value {
        Value::String(text) => scrub_turn_text(text),
        Value::Object(_) | Value::Array(_) => {
            let redacted = redact_structured(value);
            match serde_json::to_string(&redacted) {
                Ok(serialized) => scrub_words(&Redactor::redact_text(&serialized, None)),
                Err(_) => scrub_words(&value.to_string()),
            }
        }
        other => scrub_words(&other.to_string()),
    }
}

/// Scrub one turn value before it is joined, cut, or sent to the summarizer.
#[must_use]
pub fn scrub_turn_value(value: &Value) -> Value {
    Value::String(value_as_summary_text(value))
}

/// Format turns `[start, end)` for a summary request.
///
/// Every turn is scrubbed on its own and before the middle-elision cut. A
/// key-armor opening in one turn therefore cannot consume the unrelated turns
/// before its closing line in another.
#[must_use]
pub fn extract_turn_content_for_summary(
    trajectory: &[SummaryTurn],
    start: usize,
    end: usize,
) -> String {
    let start = start.min(trajectory.len());
    let end = end.min(trajectory.len());
    let mut parts = Vec::new();
    for index in start..end {
        let Some(turn) = trajectory.get(index) else {
            break;
        };
        let mut value = value_as_summary_text(&turn.value);
        if value.chars().count() > SUMMARY_TURN_LIMIT {
            value = elide_middle(&value, SUMMARY_HEAD_CHARS, SUMMARY_TAIL_CHARS);
        }
        parts.push(format!(
            "[Turn {index} - {}]:\n{value}",
            turn.from.to_uppercase()
        ));
    }
    parts.join("\n\n")
}

/// Scrub one stored tool turn without cutting it.
#[must_use]
pub fn scrub_summary_text(text: &str) -> String {
    scrub_turn_text(text)
}

/// The redaction marker used by the underlying redactor.
#[must_use]
pub fn redaction_marker() -> &'static str {
    "[REDACTED]"
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn synthetic_secret() -> String {
        format!("{}k-{}", "s", "V".repeat(40))
    }

    fn synthetic_github_token() -> String {
        format!("{}{}", "ghp_", "b".repeat(36))
    }

    fn synthetic_slack_token() -> String {
        format!("{}{}", "xoxb-", "c".repeat(24))
    }

    fn mixed_secret() -> String {
        format!("{}k-{}", "s", "aB3x".repeat(10))
    }

    fn mixed_github() -> String {
        format!("{}{}", "ghp_", "aB3x".repeat(9))
    }

    fn key_body() -> String {
        "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7".repeat(2)
    }

    fn pem_markers() -> (String, String) {
        (
            format!("-----BEGIN {}RSA PRIVATE KEY-----", ""),
            format!("-----END {}RSA PRIVATE KEY-----", ""),
        )
    }

    fn pgp_markers() -> (String, String) {
        (
            format!("-----BEGIN {}PGP PRIVATE KEY BLOCK-----", ""),
            format!("-----END {}PGP PRIVATE KEY BLOCK-----", ""),
        )
    }

    fn tool_json(tag: &str, data: &Value) -> String {
        format!("<{tag}>\n{data}\n</{tag}>")
    }

    fn terminal(output: &str) -> String {
        tool_json(
            "tool_response",
            &json!({"name": "terminal", "content": {"output": output}}),
        )
    }

    #[test]
    fn provider_hosts_are_parsed_without_userinfo_or_query() {
        let url = [
            "https://user:secret",
            "eu.OpenRouter.ai:443/api/v1?k=sentinel",
        ]
        .join("@");
        assert_eq!(base_url_hostname(&url), "eu.openrouter.ai");
        assert_eq!(base_url_hostname("http://[::1]:8400/v1"), "::1");
        assert_eq!(
            base_url_hostname("https://api.deepseek.com/v1"),
            "api.deepseek.com"
        );
        assert_eq!(
            base_url_hostname("https://%6fpenrouter.ai/v1"),
            "openrouter.ai"
        );
        assert_eq!(
            base_url_hostname("https://OPENROUTER.AI./v1"),
            "openrouter.ai"
        );
        assert_eq!(base_url_hostname("https://[::1"), "");
        assert!(base_url_host_matches(
            "https://openrouter.ai/api/v1",
            "openrouter.ai"
        ));
        assert!(!base_url_host_matches(
            "https://notopenrouter.ai",
            "openrouter.ai"
        ));
        assert!(is_loopback_hostname("127.0.0.1"));
        assert!(is_loopback_hostname("::1"));
        assert!(!is_loopback_hostname("api.deepseek.com"));
    }

    #[test]
    fn dot_preserving_anthropic_endpoints_are_recognized() {
        for (provider, base_url) in [
            ("alibaba", ""),
            ("minimax", ""),
            ("opencode-go", ""),
            ("opencode-zen", ""),
            ("zai", ""),
            ("bedrock", ""),
            ("xiaomi", ""),
            ("vertex", ""),
            ("", "https://dashscope.aliyuncs.com/anthropic"),
            ("", "https://api.minimax.io/anthropic"),
            ("", "https://opencode.ai/zen/v1"),
            ("", "https://open.bigmodel.cn/api/anthropic"),
            ("", "https://api.xiaomimimo.com/anthropic"),
            ("", "https://aiplatform.googleapis.com/v1"),
            ("", "https://bedrock-runtime.us-east-1.amazonaws.com"),
        ] {
            assert!(
                keeps_model_dots(provider, base_url),
                "{provider} {base_url}"
            );
        }
        assert!(!keeps_model_dots("anthropic", "https://api.anthropic.com"));
        assert!(!keeps_model_dots("custom", "http://127.0.0.1:9/anthropic"));
    }

    #[test]
    fn claude_names_are_respelled_but_catalog_ids_are_kept() {
        assert_eq!(
            normalize_model_name("anthropic/claude-opus-4.6", false),
            "claude-opus-4-6"
        );
        assert_eq!(
            normalize_model_name("anthropic/claude-opus-4.6", true),
            "claude-opus-4.6"
        );
        assert_eq!(
            normalize_model_name("us.anthropic.claude-opus-4-7", false),
            "us.anthropic.claude-opus-4-7"
        );
        assert_eq!(normalize_model_name("gpt-5.4", false), "gpt-5.4");
        assert_eq!(
            wire_model_name(
                "anthropic/claude-opus-4.8",
                "https://inference-api.nousresearch.com/v1",
                false
            ),
            "anthropic/claude-opus-4.8"
        );
        assert_eq!(
            wire_model_name(
                "anthropic/claude-opus-4.8",
                "https://api.anthropic.com",
                false
            ),
            "claude-opus-4-8"
        );
    }

    #[test]
    fn codex_ignores_a_keyless_foreign_endpoint_once_per_host() {
        let mut guard = CodexEndpointGuard::new();
        let request =
            CodexRouteRequest::new(CODEX_PROVIDER, "https://openrouter.ai/api/v1?k=sentinel")
                .with_setting("base_url");
        let first = guard.decide(request);
        let second = guard.decide(request);
        assert!(matches!(
            first,
            CodexBaseUrlDecision::Ignore {
                warning: Some(warning)
            } if warning.host == "openrouter.ai"
                && warning.setting == "base_url"
                && !warning.message.contains("sentinel")
        ));
        assert_eq!(second, CodexBaseUrlDecision::Ignore { warning: None });
        assert_eq!(
            guard.decide(
                CodexRouteRequest::new(CODEX_PROVIDER, "https://openrouter.ai/api/v1")
                    .with_setting("model.base_url")
            ),
            CodexBaseUrlDecision::Ignore { warning: None }
        );

        for proxy in [
            "https://codex-proxy.example.test/backend-api/codex",
            "http://127.0.0.1:8400/backend-api/codex",
            "https://chatgpt.com/backend-api/codex",
        ] {
            assert!(matches!(
                guard.decide(CodexRouteRequest::new(CODEX_PROVIDER, proxy)),
                CodexBaseUrlDecision::Keep { .. }
            ));
        }
        assert!(matches!(
            guard.decide(
                CodexRouteRequest::new(CODEX_PROVIDER, "https://api.deepseek.com/v1")
                    .with_api_key("sentinel-entry-key")
            ),
            CodexBaseUrlDecision::Keep { .. }
        ));
    }

    #[test]
    fn normalized_and_known_provider_hosts_are_rejected_on_keyless_codex_routes() {
        for base_url in [
            "https://%6fpenrouter.ai/api/v1",
            "https://openrouter.ai./api/v1",
            "https://opencode.ai/zen/v1",
            "https://dashscope.aliyuncs.com/anthropic",
            "https://aiplatform.googleapis.com/v1",
        ] {
            assert!(
                is_other_provider_inference_host(CODEX_PROVIDER, base_url),
                "{base_url}"
            );
            let decision =
                CodexEndpointGuard::new().decide(CodexRouteRequest::new(CODEX_PROVIDER, base_url));
            assert!(
                matches!(decision, CodexBaseUrlDecision::Ignore { .. }),
                "{base_url}"
            );
        }
        assert!(is_other_provider_inference_host(
            CODEX_PROVIDER,
            "https://[::1"
        ));
        assert!(matches!(
            CodexEndpointGuard::new()
                .decide(CodexRouteRequest::new(CODEX_PROVIDER, "https://[::1")),
            CodexBaseUrlDecision::Ignore { .. }
        ));
    }

    #[test]
    fn codex_request_debug_never_prints_the_explicit_api_key() {
        let request = CodexRouteRequest::new(CODEX_PROVIDER, "https://proxy.example.test/v1")
            .with_api_key("sentinel-explicit-key");
        let debug = format!("{request:?}");
        assert!(debug.contains("Some(\"<redacted>\")"));
        assert!(!debug.contains("sentinel-explicit-key"));
        let no_key = format!("{:?}", CodexRouteRequest::new(CODEX_PROVIDER, ""));
        assert!(no_key.contains("explicit_api_key: None"));
    }

    #[test]
    fn a_leftover_delegation_url_stays_on_the_codex_route() {
        let leftover = resolve_delegation_route(
            CODEX_PROVIDER,
            Some("https://openrouter.ai/api/v1"),
            None,
            Some(CHAT_COMPLETIONS),
        );
        assert_eq!(
            leftover,
            DelegationRouteDecision {
                provider: CODEX_PROVIDER.to_owned(),
                base_url: None,
                api_mode: Some(CODEX_RESPONSES.to_owned()),
                ignored_base_url: true,
            }
        );

        let proxy = resolve_delegation_route(
            CODEX_PROVIDER,
            Some("https://codex-proxy.example.test/backend-api/codex"),
            None,
            Some(CHAT_COMPLETIONS),
        );
        assert_eq!(
            proxy.base_url.as_deref(),
            Some("https://codex-proxy.example.test/backend-api/codex")
        );
        assert_eq!(proxy.api_mode.as_deref(), Some(CHAT_COMPLETIONS));
        assert!(!proxy.ignored_base_url);

        let keyful = resolve_delegation_route(
            CODEX_PROVIDER,
            Some("https://api.deepseek.com/v1"),
            Some("sentinel-entry-key"),
            None,
        );
        assert_eq!(
            keyful.base_url.as_deref(),
            Some("https://api.deepseek.com/v1")
        );
        assert!(!keyful.ignored_base_url);
    }

    #[test]
    fn child_api_mode_re_derives_only_where_the_wire_differs() {
        assert_eq!(
            child_api_mode(
                "openrouter",
                "minimax",
                "minimax-m2",
                Some(ANTHROPIC_MESSAGES),
                Some(CHAT_COMPLETIONS),
                false
            ),
            Some(ANTHROPIC_MESSAGES.to_owned())
        );
        assert_eq!(
            child_api_mode(
                "openrouter",
                "minimax",
                "minimax-m2",
                None,
                Some(CHAT_COMPLETIONS),
                false
            ),
            None
        );
        assert_eq!(
            child_api_mode(
                "openrouter",
                "openrouter",
                "openai/gpt-5",
                None,
                Some(CHAT_COMPLETIONS),
                false
            ),
            Some(CHAT_COMPLETIONS.to_owned())
        );
        assert_eq!(
            child_api_mode(
                "openrouter",
                "nous",
                "anthropic/catalog-model",
                None,
                Some(CHAT_COMPLETIONS),
                true
            ),
            Some(ANTHROPIC_MESSAGES.to_owned())
        );
        assert_eq!(
            child_api_mode(
                "openrouter",
                "nous",
                "anthropic/catalog-model",
                None,
                Some(CHAT_COMPLETIONS),
                false
            ),
            Some(CHAT_COMPLETIONS.to_owned())
        );
    }

    #[test]
    fn a_configured_route_accepts_equivalent_model_spellings() {
        let route = ConfiguredRoute::new("anthropic", "claude-sonnet-4-5")
            .with_base_url("https://api.anthropic.com")
            .with_api_mode(ANTHROPIC_MESSAGES);
        assert!(route.runs_on_model("claude-sonnet-4-5"));
        assert!(route.runs_on_model("anthropic/claude-sonnet-4.5"));
        assert!(route.runs_on_model("Claude-Sonnet-4.5"));
        assert!(!route.runs_on_model("claude-opus-4-5"));
        assert!(!route.runs_on_model("openai/claude-sonnet-4.5"));

        let messages = ConfiguredRoute::new("custom", "anthropic/claude-sonnet-4.5")
            .with_base_url("http://127.0.0.1:9/anthropic")
            .with_api_mode(ANTHROPIC_MESSAGES);
        assert!(messages.runs_on_model("claude-sonnet-4-5"));
        assert!(messages.runs_on_model("claude-sonnet-4.5"));

        let dots = ConfiguredRoute::new("custom", "anthropic/claude-sonnet-4.5")
            .with_base_url("https://dashscope.aliyuncs.com/anthropic")
            .with_api_mode(ANTHROPIC_MESSAGES);
        assert!(dots.runs_on_model("claude-sonnet-4.5"));
        assert!(!dots.runs_on_model("claude-sonnet-4-5"));
    }

    #[test]
    fn provider_aliases_must_match_the_same_endpoint_and_api_mode() {
        let registry = ProviderRouteRegistry {
            builtins: vec![BuiltinProviderEntry::new(
                "zai",
                &["z.ai", "glm"],
                "http://127.0.0.1:9/v1",
            )],
            custom_entries: vec![
                CustomProviderEntry::new("providers:foo", "Foo Relay", "http://127.0.0.1:9/v1")
                    .with_provider_key("foo"),
                CustomProviderEntry::new("providers:bar", "Bar Relay", "http://127.0.0.1:9/v1")
                    .with_provider_key("bar"),
            ],
            ..ProviderRouteRegistry::default()
        };
        let foo = startup_provider_identity(&registry, "custom:foo", "http://127.0.0.1:9/v1", "m");
        assert_eq!(
            foo,
            Some(ProviderIdentity::Custom {
                path: "providers:foo".to_owned(),
                api_mode: CHAT_COMPLETIONS.to_owned(),
            })
        );
        assert_eq!(
            startup_provider_identity(&registry, "Foo Relay", "http://127.0.0.1:9/v1", "m"),
            foo
        );
        assert_eq!(
            startup_provider_identity(&registry, "custom:foo", "http://127.0.0.1:9/v2", "m"),
            None
        );
        assert_ne!(
            startup_provider_identity(&registry, "custom:bar", "http://127.0.0.1:9/v1", "m"),
            foo
        );
        assert_eq!(
            startup_provider_identity(&registry, "glm", "http://127.0.0.1:9/v1", "glm-5"),
            Some(ProviderIdentity::Builtin("zai".to_owned()))
        );
        assert_eq!(
            startup_provider_identity(&registry, "glm", "https://other.example.test/v1", "glm-5"),
            None
        );
        assert_eq!(
            startup_provider_identity(&registry, "glm", "https://127.0.0.1:9/v1", "glm-5"),
            None
        );
        assert_eq!(
            startup_provider_identity(&registry, "glm", "http://127.0.0.1:9/v2", "glm-5"),
            None
        );
        assert_ne!(
            route_key("http://127.0.0.1:9/v1"),
            route_key("https://127.0.0.1:9/v1")
        );
        assert_ne!(
            route_key("https://127.0.0.1:9/v1"),
            route_key("https://127.0.0.1:9/v2")
        );

        let route = ConfiguredRoute {
            provider: "custom".to_owned(),
            provider_names: ["custom".to_owned(), "custom:foo".to_owned()]
                .into_iter()
                .collect(),
            provider_identities: [ProviderIdentity::Custom {
                path: "providers:foo".to_owned(),
                api_mode: CHAT_COMPLETIONS.to_owned(),
            }]
            .into_iter()
            .collect(),
            base_url: Some("http://127.0.0.1:9/v1".to_owned()),
            api_mode: Some(CHAT_COMPLETIONS.to_owned()),
            model: "m".to_owned(),
            endpoint_picks_model: false,
        };
        assert!(route.runs_on_provider("custom:foo", None));
        assert!(route.runs_on_provider(
            "foo",
            Some(&ProviderIdentity::Custom {
                path: "providers:foo".to_owned(),
                api_mode: CHAT_COMPLETIONS.to_owned(),
            })
        ));
        assert!(!route.runs_on_provider(
            "foo",
            Some(&ProviderIdentity::Custom {
                path: "providers:bar".to_owned(),
                api_mode: CHAT_COMPLETIONS.to_owned(),
            })
        ));
        assert!(!route.runs_on_provider("foo", None));
        assert!(!route.runs_on_provider("auto", None));
    }

    #[test]
    fn opencode_entries_derive_the_wire_from_the_model() {
        let gpt = entry_wire(
            &CustomProviderEntry::new(
                "providers:opencode-zen-bridge",
                "opencode-zen-bridge",
                "http://127.0.0.1:9/v1",
            ),
            "gpt-5.4",
        );
        assert_eq!(gpt.0, RESPONSES);
        let glm = entry_wire(
            &CustomProviderEntry::new(
                "providers:opencode-zen-bridge",
                "opencode-zen-bridge",
                "http://127.0.0.1:9/v1",
            ),
            "glm-5",
        );
        assert_eq!(glm.0, CHAT_COMPLETIONS);
    }

    #[test]
    fn every_turn_is_scrubbed_before_it_is_cut() {
        let secret = synthetic_secret();
        let text = format!("$ cat .env\nANTHROPIC_API_KEY={secret}\nrequest succeeded\n");
        let scrubbed = scrub_summary_text(&text);
        assert!(!scrubbed.contains(&secret));
        assert!(scrubbed.contains("ANTHROPIC_API_KEY"));
        assert!(scrubbed.contains("request succeeded"));

        let github = synthetic_github_token();
        let slack = synthetic_slack_token();
        for secret in [synthetic_secret(), github, slack] {
            let scrubbed = scrub_summary_text(&format!("leaked: {secret}\n"));
            assert!(!scrubbed.contains(&secret), "{scrubbed}");
        }
    }

    #[test]
    fn tool_json_is_decoded_before_the_word_scan() {
        for (turn, secret) in [
            (
                tool_json(
                    "tool_response",
                    &json!({"name": "terminal", "content": {"output": format!("ok\n{}\nrequest succeeded", synthetic_secret())}}),
                ),
                synthetic_secret(),
            ),
            (
                tool_json(
                    "tool_response",
                    &json!({"name": "terminal", "content": {"output": format!("ok\t{}\trequest succeeded", synthetic_github_token())}}),
                ),
                synthetic_github_token(),
            ),
            (
                tool_json(
                    "tool_call",
                    &json!({"name": "terminal", "arguments": {"command": format!("request succeeded\n{}", synthetic_secret())}}),
                ),
                synthetic_secret(),
            ),
        ] {
            let scrubbed = scrub_summary_text(&turn);
            assert!(!scrubbed.contains(&secret), "{scrubbed}");
            assert!(scrubbed.contains("request succeeded"), "{scrubbed}");
        }
    }

    #[test]
    fn a_long_turn_is_scrubbed_before_the_middle_is_elided() {
        let secret = synthetic_secret();
        let long_json = tool_json(
            "tool_response",
            &json!({"name": "terminal", "content": {
                "first": {"nested": {"output": "y".repeat(3000)}},
                "second": {"output": format!("y".repeat(600) + "\n" + &secret + "\ndone")}
            }}),
        );
        let turns = vec![SummaryTurn::text("tool", long_json)];
        let prompt = extract_turn_content_for_summary(&turns, 0, 1);
        assert!(!prompt.contains(&secret));
        assert!(prompt.contains("done"));

        let tail_cut = format!("z".repeat(3000) + " " + &secret + " " + &"t".repeat(469));
        let turns = vec![SummaryTurn::text("tool", tail_cut)];
        let prompt = extract_turn_content_for_summary(&turns, 0, 1);
        assert!(!prompt.contains(&secret));
    }

    #[test]
    fn key_markers_split_over_turns_do_not_drop_the_turns_between() {
        let (pem_start, pem_end) = pem_markers();
        let (pgp_start, pgp_end) = pgp_markers();
        for (start, end) in [(pem_start, pem_end), (pgp_start, pgp_end)] {
            let turns = vec![
                SummaryTurn::text(
                    "tool",
                    format!("start of the key file:\n{start}\n{}", "x".repeat(400)),
                ),
                SummaryTurn::text("tool", format!("unrelated middle turn {}", "x".repeat(400))),
                SummaryTurn::text(
                    "tool",
                    format!("end of the key file:\n{end}\n{}", "x".repeat(400)),
                ),
            ];
            let prompt = extract_turn_content_for_summary(&turns, 0, 3);
            assert!(prompt.contains("unrelated middle turn"), "{prompt}");
        }
    }

    #[test]
    fn refused_tool_json_is_still_scrubbed() {
        let secret = synthetic_secret();
        let refused = format!(
            "<tool_response>\n{{\"note\": \"request succeeded, key {secret} MY_API_SECRET={}\", \"content\": {}}}\n</tool_response>",
            "Q7w".repeat(14),
            "9".repeat(5000)
        );
        let turns = vec![SummaryTurn::text("tool", refused)];
        let prompt = extract_turn_content_for_summary(&turns, 0, 1);
        assert!(!prompt.contains(&secret));
        assert!(!prompt.contains(&"Q7w".repeat(14)));
        assert!(prompt.contains("request succeeded"));

        let deep = format!(
            "<tool_response>\n{{\"note\": \"request succeeded {secret}\", \"content\": {}{}}}\n</tool_response>",
            "[".repeat(100_000),
            "]".repeat(100_000)
        );
        let turns = vec![SummaryTurn::text("tool", deep)];
        let prompt = extract_turn_content_for_summary(&turns, 0, 1);
        assert!(!prompt.contains(&secret));
        assert!(prompt.contains("request succeeded"));
    }

    #[test]
    fn escapes_that_were_not_decoded_still_reach_the_redactor() {
        let secret = mixed_secret();
        let github = mixed_github();
        for (turn, key) in [
            (
                terminal(&format!(
                    "the block ends with </tool_response>\n{secret}\nrequest succeeded"
                )),
                secret,
            ),
            (
                terminal(&format!(
                    "the block ends with </tool_response>\t{github}\trequest succeeded"
                )),
                github,
            ),
            (
                format!(
                    "thinking\n<tool_call>\n{}\n</tool_call>",
                    json!({"name": "terminal", "arguments": {"command": format!("request succeeded\n{secret}")}})
                ),
                secret,
            ),
        ] {
            let turns = vec![SummaryTurn::text("tool", turn)];
            let prompt = extract_turn_content_for_summary(&turns, 0, 1);
            assert!(!prompt.contains(&key), "{prompt}");
            assert!(prompt.contains("request succeeded"), "{prompt}");
        }
    }

    #[test]
    fn object_names_are_scrubbed_and_entries_survive_collisions() {
        let secret = synthetic_secret();
        let other = format!(
            "{}{}{}",
            &secret[..8],
            "Z".repeat(secret.len() - 12),
            &secret[secret.len() - 4..]
        );
        let mut object = serde_json::Map::new();
        object.insert(secret.clone(), json!({"used_by": "first owner"}));
        object.insert(other.clone(), json!({"used_by": "second owner"}));
        object.insert("api_key".to_owned(), json!("correct-horse-battery"));
        object.insert("output".to_owned(), json!("y".repeat(5000)));
        let value = Value::Object(object);
        let turns = vec![SummaryTurn::json("tool", value)];
        let prompt = extract_turn_content_for_summary(&turns, 0, 1);
        assert!(!prompt.contains(&secret), "{prompt}");
        assert!(!prompt.contains(&other), "{prompt}");
        assert!(prompt.contains("first owner"), "{prompt}");
        assert!(prompt.contains("second owner"), "{prompt}");
        assert!(!prompt.contains("correct-horse-battery"), "{prompt}");
        assert!(!prompt.contains(&"y".repeat(2000)), "{prompt}");
    }

    #[test]
    fn windows_paths_are_not_mistaken_for_secrets() {
        for path in [
            r"C:\src\new\tools\readme.txt",
            r"C:\src\projects\build-scripts\README.md",
            r"C:\src\work\documentation\index.html",
            r"C:\src\projects\_build-scripts\README.md",
            r"C:\src\work\backup-build-scripts\README.md",
            r"C:\src\infra\tfc-infrastructure\main.tf",
        ] {
            let turns = vec![SummaryTurn::text(
                "tool",
                format!("{path} {}", "x".repeat(400)),
            )];
            let prompt = extract_turn_content_for_summary(&turns, 0, 1);
            assert!(prompt.contains(path), "{path} -> {prompt}");
        }
    }

    #[test]
    fn escaped_word_boundary_tokens_reach_the_redactor() {
        for key in [
            format!("npm_{}", "A".repeat(36)),
            format!("hf_{}", "A".repeat(20)),
        ] {
            let input = format!("\\n{key}");
            let scrubbed = scrub_words(&input);
            assert!(!scrubbed.contains(&key), "{scrubbed}");
            assert!(scrubbed.starts_with("\\n"), "{scrubbed}");
        }
    }

    #[test]
    fn every_vendor_key_prefix_is_reachable() {
        for key in [
            format!("SG.{}", "Ab3dE5gH".repeat(4)),
            format!("AQ.{}", "Ab3dE5gH".repeat(4)),
            format!("gAAAA{}", "Ab3dE5gH".repeat(4)),
            format!("GR1348941{}", "Ab3dE5gH".repeat(4)),
            format!("glcustom-{}", "Ab3dE5gH".repeat(4)),
        ] {
            assert!(may_start_prefixed_token(&key), "{key}");
            let input = format!("\\n{key}");
            let scrubbed = scrub_words(&input);
            assert!(!scrubbed.contains(&key), "{scrubbed}");
        }
    }

    #[test]
    fn vendor_key_prefixes_need_no_random_looking_body() {
        let slack_cookie = format!("{}{}{}", "xoxd-", "Ab3dE5gH%2B".repeat(5), "x9%3D");
        let short_head = format!("{}{}{}", "xoxd-", "Ab3d%2F".repeat(8), "x9%3D");
        for key in [
            format!("{}{}", "AKIA", "QWERTYUIOPASDFGH"),
            format!("{}{}", "AIza", "Sy-Ab3_dE5".repeat(4)),
            format!("{}{}{}", "xoxb-", "123456789012-".repeat(2), "aB3dE5gH7j"),
            slack_cookie,
            short_head,
            format!(
                "{}{}{}",
                "xapp-1-", "A0B1C2D3E4-", "123456789012-ab12cd34ef"
            ),
            format!("{}{}", "glpat-", "aB3_dE5gH-".repeat(2)),
        ] {
            let turn =
                terminal(&json!({"log": format!("ok\n{key}\nrequest succeeded")}).to_string());
            let turns = vec![SummaryTurn::text("tool", turn)];
            let prompt = extract_turn_content_for_summary(&turns, 0, 1);
            assert!(!prompt.contains(&key), "{prompt}");
            assert!(prompt.contains("request succeeded"), "{prompt}");
        }
    }

    #[test]
    fn a_small_key_dictionary_stays_readable() {
        let turns = vec![SummaryTurn::text("human", "Check the deployment.")];
        let prompt = extract_turn_content_for_summary(&turns, 0, 1);
        assert!(prompt.starts_with("[Turn 0 - HUMAN]:"));
        assert!(prompt.contains("Check the deployment."));
        assert_eq!(redaction_marker(), "[REDACTED]");
    }
}
