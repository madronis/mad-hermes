//! Trial-to-default routing, clipped turn handoffs, quiet wakes, and bounded attachment names.
//!
//! The helpers here are deterministic and side-effect free. Credential-bearing route and policy
//! values use manual redacted `Debug` implementations so logs and test failures never echo typed
//! URLs, API keys, or launch credential references.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use hermes_security::ssrf::is_cloud_metadata_host;
use serde_json::{Map, Value, json};

/// Model name served by the Nous welcome trial.
pub const GUEST_MODEL: &str = "nous/welcome";

/// Config marker set on a trial chat that follows its profile until it leaves the trial.
pub const FOLLOW_ADOPTED: &str = "follow_adopted";

/// Provider sentinel meaning "no explicit provider pick".
pub const AUTO_PROVIDER: &str = "auto";

/// Legacy summary prefix kept for compatibility with older compacted transcripts.
const LEGACY_SUMMARY_PREFIX: &str = "[CONTEXT SUMMARY]:";

/// Bracketed marker every shipped compaction handoff opens with.
const SUMMARY_MARKER: &str = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY]";

/// Key carrying the in-process compressed-summary flag.
const COMPRESSED_SUMMARY_METADATA_KEY: &str = "_compressed_summary";

/// Metadata key declaring how a row is presented to a human.
pub const PRESENTATION_KEY: &str = "presentation";

/// Presentation value for a producer-delivered notice.
pub const NOTICE_PRESENTATION: &str = "notice";

/// Presentation value for a caller's or person's own words.
pub const USER_PRESENTATION: &str = "user";

/// Persisted machinery user-row display kinds.
pub const MACHINERY_DISPLAY_KINDS: [&str; 3] = [
    "internal_notification",
    "process_complete",
    "async_delegation_complete",
];

/// Per-component byte limit on APFS, ext4, and NTFS.
pub const NAME_COMPONENT_MAX_BYTES: usize = 255;

/// Longest extension kept intact for MIME and preview heuristics.
pub const NAME_EXTENSION_MAX_BYTES: usize = 32;

/// First wake retry delay (kept for parity with the gateway wake guard).
pub const FIRST_WAKE_RETRY_MS: u64 = 5_000;

/// Longest wake retry delay.
pub const MAX_WAKE_RETRY_MS: u64 = 15 * 60 * 1_000;

fn redacted(value: Option<&str>) -> Option<&'static str> {
    value.map(|_| "[redacted]")
}

fn normalized_token(value: &str) -> String {
    value.trim().to_ascii_lowercase()
}

fn normalize_base_url(value: &str) -> String {
    value.trim().trim_end_matches('/').to_ascii_lowercase()
}

fn url_host(url: &str) -> Option<&str> {
    let (_, rest) = url.split_once("://")?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host_port = authority.rsplit('@').next()?;
    if let Some(stripped) = host_port.strip_prefix('[') {
        return stripped.split(']').next();
    }
    Some(host_port.split(':').next().unwrap_or(host_port))
}

fn is_cloud_host(host: &str) -> bool {
    let host = host.to_ascii_lowercase();
    host == "api.anthropic.com"
        || host == "api.openai.com"
        || host.ends_with(".openai.com")
        || host == "openrouter.ai"
        || host == "api.deepseek.com"
        || host == "welcome-api.nousresearch.com"
        || host == "inference-api.nousresearch.com"
}

fn uses_local_endpoint(route: &RouteConfig) -> bool {
    let Some(base_url) = route
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|url| !url.is_empty())
    else {
        return false;
    };
    let provider = route.provider.as_deref().map_or_default(normalized_token);
    if !provider.is_empty() && provider != AUTO_PROVIDER {
        return false;
    }
    // A cloud metadata address is never a local model server: treating it as
    // local would bypass the proxy policy and let a typed endpoint reach the
    // node's credentials. Ordinary link-local and loopback servers stay local.
    url_host(base_url).is_none_or(|host| !is_cloud_host(host) && !is_cloud_metadata_host(host))
}

/// One configured custom provider entry.
#[derive(Clone, PartialEq, Eq)]
pub struct ProviderEntry {
    /// Optional display name.
    pub name: Option<String>,
    /// Endpoint base URL.
    pub base_url: Option<String>,
    /// Configured default model.
    pub model: Option<String>,
    /// Configured model list.
    pub models: Vec<String>,
    /// Optional inline credential.
    pub api_key: Option<String>,
    /// Optional environment variable carrying a credential.
    pub key_env: Option<String>,
    /// Whether the entry is enabled.
    pub enabled: bool,
}

impl Default for ProviderEntry {
    fn default() -> Self {
        Self {
            name: None,
            base_url: None,
            model: None,
            models: Vec::new(),
            api_key: None,
            key_env: None,
            enabled: true,
        }
    }
}

impl fmt::Debug for ProviderEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderEntry")
            .field("name", &self.name)
            .field("base_url", &redacted(self.base_url.as_deref()))
            .field("model", &self.model)
            .field("models_len", &self.models.len())
            .field("api_key", &redacted(self.api_key.as_deref()))
            .field("key_env", &redacted(self.key_env.as_deref()))
            .field("enabled", &self.enabled)
            .finish()
    }
}

/// The `model:` block of a profile configuration.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct RouteConfig {
    /// Provider name.
    pub provider: Option<String>,
    /// Configured default model (newer spelling).
    pub default: Option<String>,
    /// Configured default model (legacy spelling).
    pub model: Option<String>,
    /// Endpoint base URL.
    pub base_url: Option<String>,
    /// Optional inline credential.
    pub api_key: Option<String>,
    /// Pointer to an alias entry's private credential.
    pub api_key_from: Option<Vec<String>>,
    /// Optional environment variable carrying a credential.
    pub key_env: Option<String>,
    /// Profile target recorded when a composer pick was committed.
    pub selection_profile: Option<Vec<String>>,
}

impl fmt::Debug for RouteConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RouteConfig")
            .field("provider", &self.provider)
            .field("default", &self.default)
            .field("model", &self.model)
            .field("base_url", &redacted(self.base_url.as_deref()))
            .field("api_key", &redacted(self.api_key.as_deref()))
            .field(
                "api_key_from",
                &self.api_key_from.as_ref().map(|_| "[redacted]"),
            )
            .field("key_env", &redacted(self.key_env.as_deref()))
            .field("selection_profile", &self.selection_profile)
            .finish()
    }
}

impl RouteConfig {
    fn configured_model(&self) -> Option<String> {
        self.default
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .or_else(|| {
                self.model
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
            })
            .map(str::to_owned)
    }
}

/// A profile's model route and configured provider endpoints.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ProfileConfig {
    /// Profile model route.
    pub model: RouteConfig,
    /// New-style named providers.
    pub providers: BTreeMap<String, ProviderEntry>,
    /// Legacy custom provider list.
    pub custom_providers: Vec<ProviderEntry>,
}

impl fmt::Debug for ProfileConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProfileConfig")
            .field("model", &self.model)
            .field(
                "providers",
                &self
                    .providers
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
            )
            .field("custom_providers_len", &self.custom_providers.len())
            .finish()
    }
}

impl ProfileConfig {
    fn provider_entry(&self, requested: &str) -> Option<(String, &ProviderEntry)> {
        let mut requested = normalized_token(requested);
        if let Some(stripped) = requested.strip_prefix("custom:") {
            requested = stripped.to_owned();
        }
        if requested.is_empty() || requested == AUTO_PROVIDER {
            return None;
        }
        for (key, entry) in &self.providers {
            if !entry.enabled {
                continue;
            }
            if normalized_token(key) == requested
                || entry
                    .name
                    .as_deref()
                    .is_some_and(|name| normalized_token(name) == requested)
            {
                return Some((key.clone(), entry));
            }
        }
        for (index, entry) in self.custom_providers.iter().enumerate() {
            if !entry.enabled {
                continue;
            }
            if entry
                .name
                .as_deref()
                .is_some_and(|name| normalized_token(name) == requested)
            {
                return Some((format!("custom-{index}"), entry));
            }
        }
        None
    }

    fn entry_for_base_url(&self, base_url: &str) -> Option<(String, &ProviderEntry)> {
        let wanted = normalize_base_url(base_url);
        if wanted.is_empty() {
            return None;
        }
        for (key, entry) in &self.providers {
            if entry.enabled
                && entry
                    .base_url
                    .as_deref()
                    .is_some_and(|url| normalize_base_url(url) == wanted)
            {
                return Some((key.clone(), entry));
            }
        }
        for (index, entry) in self.custom_providers.iter().enumerate() {
            if entry.enabled
                && entry
                    .base_url
                    .as_deref()
                    .is_some_and(|url| normalize_base_url(url) == wanted)
            {
                return Some((format!("custom-{index}"), entry));
            }
        }
        None
    }

    fn profile_provider(&self) -> Option<String> {
        let provider = self.model.provider.as_deref().map(normalized_token)?;
        if provider.is_empty() || provider == AUTO_PROVIDER {
            None
        } else {
            Some(provider)
        }
    }
}

/// Static built-in provider default models used when no configured entry names one.
#[must_use]
pub fn default_model_for_provider(provider: &str) -> Option<String> {
    match normalized_token(provider).as_str() {
        "deepseek" => Some("deepseek-chat".to_owned()),
        "openai" => Some("gpt-4o-mini".to_owned()),
        "anthropic" => Some("claude-3-5-sonnet".to_owned()),
        "openrouter" => Some("openai/gpt-4o-mini".to_owned()),
        "google" => Some("gemini-2.5-flash".to_owned()),
        "xai" => Some("grok-4".to_owned()),
        _ => None,
    }
}

/// Launch parameters naming a model, provider, endpoint, or key.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct LaunchRoute {
    /// Explicit model (`-m`).
    pub model: Option<String>,
    /// Explicit provider.
    pub provider: Option<String>,
    /// Explicit endpoint.
    pub base_url: Option<String>,
    /// Explicit launch-only key.
    pub api_key: Option<String>,
}

impl fmt::Debug for LaunchRoute {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LaunchRoute")
            .field("model", &self.model)
            .field("provider", &self.provider)
            .field("base_url", &redacted(self.base_url.as_deref()))
            .field("api_key", &redacted(self.api_key.as_deref()))
            .finish()
    }
}

impl LaunchRoute {
    fn without_auto_pick(&self) -> Self {
        let provider = self
            .provider
            .as_deref()
            .filter(|provider| normalized_token(provider) != AUTO_PROVIDER)
            .map(str::to_owned);
        Self {
            model: self.model.clone(),
            provider,
            base_url: self.base_url.clone(),
            api_key: self.api_key.clone(),
        }
    }

    fn explicit_model(&self) -> Option<String> {
        self.model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .map(str::to_owned)
    }
}

/// Named refusal of a launch parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteRefusal {
    /// Wire refusal reason.
    pub reason: String,
    /// Launch field that failed validation.
    pub field: String,
    /// Human-readable reason, never echoing typed URL text.
    pub detail: String,
}

impl RouteRefusal {
    fn invalid(field: &str, detail: impl Into<String>) -> Self {
        Self {
            reason: "invalid_params".to_owned(),
            field: field.to_owned(),
            detail: detail.into(),
        }
    }
}

/// Result of resolving a launch onto the free trial.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedLaunch {
    /// Resolved model.
    pub model: Option<String>,
    /// Resolved provider name.
    pub provider: Option<String>,
    /// Whether the chat follows its profile (created on the trial).
    pub follows_profile: bool,
}

fn resolve_provider_for_route(route: &LaunchRoute, config: &ProfileConfig) -> Option<String> {
    let picked = route.without_auto_pick();
    if let Some(base_url) = picked.base_url.as_deref() {
        if let Some((provider, _)) = config.entry_for_base_url(base_url) {
            return Some(format!("custom:{provider}"));
        }
        if picked.provider.is_none() {
            return Some("custom".to_owned());
        }
    }
    let provider = picked.provider?;
    if let Some((key, _)) = config.provider_entry(&provider) {
        Some(key)
    } else {
        let normalized = normalized_token(&provider);
        if normalized.is_empty() || normalized == AUTO_PROVIDER {
            None
        } else {
            Some(normalized)
        }
    }
}

fn resolve_builtin_provider_alias(name: &str) -> String {
    match normalized_token(name).as_str() {
        "openai-codex" => "openai".to_owned(),
        other => other.to_owned(),
    }
}

/// The configured default model of a provider entry named at launch, if any.
#[must_use]
pub fn entry_default_model(route: &LaunchRoute, config: &ProfileConfig) -> Option<String> {
    if route.model.is_some() {
        return None;
    }
    let provider = route.provider.as_deref()?.trim();
    if provider.is_empty() {
        return None;
    }
    let (_, entry) = config.provider_entry(provider)?;
    entry
        .model
        .as_deref()
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(str::to_owned)
}

/// Model a launch without `-m` runs on the provider or endpoint it named.
///
/// `Ok(None)` means the profile's model stands. A refusal never echoes the typed URL because a
/// proxy URL can carry an access token in its path.
///
/// # Errors
///
/// Returns [`RouteRefusal`] with field `model` when a named route has no known model.
pub fn launch_default_model(
    route: &LaunchRoute,
    config: &ProfileConfig,
    policy: &SessionPolicy,
) -> Result<Option<String>, RouteRefusal> {
    if let Some(model) = entry_default_model(route, config) {
        return Ok(Some(model));
    }
    named_route_model(route, config, policy)
}

fn named_route_model(
    route: &LaunchRoute,
    config: &ProfileConfig,
    policy: &SessionPolicy,
) -> Result<Option<String>, RouteRefusal> {
    let picked = route.without_auto_pick();
    if picked.provider.is_none() && picked.base_url.is_none() {
        return Ok(None);
    }
    if policy.config.model.configured_model().as_deref() != Some(GUEST_MODEL) {
        return Ok(None);
    }
    let name = policy.provider.clone().unwrap_or_default();
    let entry = config.provider_entry(&name);
    let resolved = if entry.is_none() && !name.is_empty() {
        resolve_builtin_provider_alias(&name)
    } else {
        normalized_token(&name)
    };
    if picked.base_url.is_none() && (resolved == "nous" || keeps_profile_route(&name, config)) {
        return Ok(None);
    }
    let model = if let Some((_, entry)) = entry {
        entry
            .model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .map(str::to_owned)
            .or_else(|| entry.models.first().cloned())
    } else if resolved.is_empty() || resolved == "nous" {
        None
    } else {
        default_model_for_provider(&resolved)
    };
    if let Some(model) = model
        .as_deref()
        .map(str::trim)
        .filter(|model| !model.is_empty())
    {
        Ok(Some(model.to_owned()))
    } else {
        let selector = if picked.base_url.is_some() {
            "--base-url".to_owned()
        } else {
            picked
                .provider
                .as_deref()
                .map(str::trim)
                .filter(|provider| !provider.is_empty())
                .unwrap_or("provider")
                .to_owned()
        };
        Err(RouteRefusal::invalid(
            "model",
            format!("no model is known for {selector}: add -m <model>"),
        ))
    }
}

fn keeps_profile_route(name: &str, config: &ProfileConfig) -> bool {
    let Some(profile_provider) = config.profile_provider() else {
        return false;
    };
    let candidate = config
        .provider_entry(name)
        .map_or_else(|| normalized_token(name), |(key, _)| normalized_token(&key));
    if candidate.is_empty() {
        return false;
    }
    candidate == profile_provider
}

fn nous_welcome_selected(_model: &str, auto: bool, free_tier_route: bool) -> bool {
    free_tier_route || !auto
}

/// Provider a bare model pick on the free trial routes to, if the picker can prove one.
#[must_use]
pub fn trial_pick_provider(
    route: &LaunchRoute,
    config: &ProfileConfig,
    free_tier_route: bool,
) -> Option<String> {
    let model = route.model.as_deref().unwrap_or_default();
    let picked = route.without_auto_pick();
    if route.api_key.is_some() || (model.trim().is_empty() && picked.base_url.is_none()) {
        return None;
    }
    if picked.provider.is_some() || config.profile_provider().is_some() {
        return None;
    }
    if picked.base_url.is_some() {
        return nous_welcome_selected(model, true, free_tier_route).then(|| "custom".to_owned());
    }
    if model == GUEST_MODEL
        || uses_local_endpoint(&config.model)
        || !nous_welcome_selected(model, true, free_tier_route)
    {
        return None;
    }
    let matches: Vec<&String> = config
        .providers
        .iter()
        .filter(|(_, entry)| {
            entry.enabled
                && (entry.model.as_deref() == Some(model)
                    || entry.models.iter().any(|row| row == model))
        })
        .map(|(key, _)| key)
        .collect();
    if matches.len() == 1 {
        matches.first().map(|key| (*key).clone())
    } else {
        None
    }
}

/// Resolve and stage a launch request against a trial-enabled profile.
///
/// # Errors
///
/// Returns [`RouteRefusal`] when a named provider or endpoint has no known model.
pub fn stage_launch(
    route: &LaunchRoute,
    config: &ProfileConfig,
    free_trial_active: bool,
) -> Result<StagedLaunch, RouteRefusal> {
    let picked = route.without_auto_pick();
    let resolved_provider = resolve_provider_for_route(route, config);
    let profile_model = config.model.configured_model();
    let gateway_model = if profile_model.is_some() {
        profile_model.clone()
    } else if free_trial_active {
        Some(GUEST_MODEL.to_owned())
    } else {
        None
    };
    let provisional = SessionPolicy {
        model: gateway_model.clone(),
        provider: resolved_provider.clone(),
        follows_profile: false,
        follow_adopted: false,
        request_follow_profile_config: false,
        config: ProfileConfig {
            model: RouteConfig {
                provider: config.model.provider.clone(),
                default: gateway_model.clone(),
                ..config.model.clone()
            },
            ..config.clone()
        },
        credential_ref: route.api_key.as_ref().map(|_| "launch-key".to_owned()),
        toolsets: Vec::new(),
        bot_chat_lineage: false,
        source: "cli".to_owned(),
    };
    if let Some(explicit) = route.explicit_model() {
        return Ok(StagedLaunch {
            model: Some(explicit),
            provider: resolved_provider,
            follows_profile: false,
        });
    }
    let entry_model = entry_default_model(&picked, config);
    let launch_model = launch_default_model(&picked, config, &provisional)?;
    let model = entry_model
        .clone()
        .or_else(|| launch_model.clone())
        .or_else(|| profile_model.clone())
        .or_else(|| free_trial_active.then(|| GUEST_MODEL.to_owned()));
    let follows_profile =
        entry_model.is_none() && launch_model.is_none() && model.as_deref() == Some(GUEST_MODEL);
    Ok(StagedLaunch {
        model,
        provider: resolved_provider,
        follows_profile,
    })
}

/// A session's frozen routing policy.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, PartialEq, Eq)]
pub struct SessionPolicy {
    /// Session model.
    pub model: Option<String>,
    /// Resolved provider.
    pub provider: Option<String>,
    /// Whether the session follows its profile.
    pub follows_profile: bool,
    /// Whether the profile-follow marker was set for the welcome trial.
    pub follow_adopted: bool,
    /// Whether the creation request explicitly asked to follow the profile.
    pub request_follow_profile_config: bool,
    /// Frozen policy config (may contain credentials).
    pub config: ProfileConfig,
    /// Launch credential reference (sensitive).
    pub credential_ref: Option<String>,
    /// Toolsets frozen at launch.
    pub toolsets: Vec<String>,
    /// Whether this is a Bot Chat lineage or branch of one.
    pub bot_chat_lineage: bool,
    /// Creation surface.
    pub source: String,
}

impl fmt::Debug for SessionPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SessionPolicy")
            .field("model", &self.model)
            .field("provider", &self.provider)
            .field("follows_profile", &self.follows_profile)
            .field("follow_adopted", &self.follow_adopted)
            .field(
                "request_follow_profile_config",
                &self.request_follow_profile_config,
            )
            .field("config", &self.config)
            .field("credential_ref", &redacted(self.credential_ref.as_deref()))
            .field("toolsets", &self.toolsets)
            .field("bot_chat_lineage", &self.bot_chat_lineage)
            .field("source", &self.source)
            .finish()
    }
}

impl SessionPolicy {
    /// Whether this policy is a welcome-trial chat that has not yet left the trial.
    #[must_use]
    pub fn is_trial_chat(&self) -> bool {
        self.follows_profile
            && self.follow_adopted
            && !self.request_follow_profile_config
            && !self.bot_chat_lineage
    }
}

/// A resolved model pick.
#[derive(Clone, PartialEq, Eq)]
pub struct ModelSwitchResult {
    /// Newly selected model.
    pub new_model: String,
    /// Resolved target provider.
    pub target_provider: String,
    /// Resolved target endpoint.
    pub base_url: Option<String>,
}

impl fmt::Debug for ModelSwitchResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelSwitchResult")
            .field("new_model", &self.new_model)
            .field("target_provider", &self.target_provider)
            .field("base_url", &redacted(self.base_url.as_deref()))
            .finish()
    }
}

/// Outcome of leaving the free trial.
#[derive(Clone, PartialEq, Eq)]
pub struct LeaveTrialOutcome {
    /// Ordinary frozen policy after leaving the trial.
    pub policy: SessionPolicy,
    /// Whether a launch-only key was dropped because the route changed.
    pub dropped_launch_key: bool,
}

impl fmt::Debug for LeaveTrialOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LeaveTrialOutcome")
            .field("policy", &self.policy)
            .field("dropped_launch_key", &self.dropped_launch_key)
            .finish()
    }
}

fn route_is_welcome_host(base_url: Option<&str>) -> bool {
    base_url.and_then(url_host).is_some_and(|host| {
        host.eq_ignore_ascii_case("welcome-api.nousresearch.com")
            || host.eq_ignore_ascii_case("127.0.0.1")
    })
}

fn resolved_route_identity(route: &RouteConfig, config: &ProfileConfig) -> (String, String) {
    let provider = normalized_token(route.provider.as_deref().unwrap_or_default());
    let mut resolved_provider = provider.clone();
    let mut base_url = normalize_base_url(route.base_url.as_deref().unwrap_or_default());
    if base_url.is_empty() {
        if let Some((key, entry)) = config.provider_entry(&provider) {
            resolved_provider = normalized_token(&key);
            base_url = normalize_base_url(entry.base_url.as_deref().unwrap_or_default());
        }
    } else if let Some((key, entry)) = config.entry_for_base_url(&base_url) {
        resolved_provider = normalized_token(&key);
        if base_url.is_empty() {
            base_url = normalize_base_url(entry.base_url.as_deref().unwrap_or_default());
        }
    }
    if resolved_provider == "custom"
        && let Some((key, _)) = config.entry_for_base_url(&base_url)
    {
        resolved_provider = format!("custom:{}", normalized_token(&key));
    }
    (resolved_provider, base_url)
}

fn bound_route_holds(bound: &ProfileConfig, effective: &ProfileConfig) -> bool {
    let bound_route = &bound.model;
    let effective_route = &effective.model;
    let bound_provider = normalized_token(bound_route.provider.as_deref().unwrap_or_default());
    let effective_provider =
        normalized_token(effective_route.provider.as_deref().unwrap_or_default());
    if bound_provider == AUTO_PROVIDER
        || bound_provider.is_empty()
        || effective_provider == AUTO_PROVIDER
        || effective_provider.is_empty()
    {
        let bound_url = normalize_base_url(bound_route.base_url.as_deref().unwrap_or_default());
        let effective_url =
            normalize_base_url(effective_route.base_url.as_deref().unwrap_or_default());
        return bound_provider == effective_provider && bound_url == effective_url;
    }
    let bound_id = resolved_route_identity(bound_route, bound);
    let effective_id = resolved_route_identity(effective_route, effective);
    bound_id.0 == effective_id.0 && bound_id.1 == effective_id.1
}

/// The launch-only key valid for the route `config` currently runs.
#[must_use]
pub fn route_launch_key<'a>(policy: &'a SessionPolicy, config: &ProfileConfig) -> Option<&'a str> {
    let reference = policy.credential_ref.as_deref()?;
    bound_route_holds(&policy.config, config).then_some(reference)
}

/// Leave the free trial for the route the profile now names.
///
/// Returns `None` for any non-trial chat, while the chat is still on the trial, while a pick is
/// still the trial's own route, or while the profile names a provider but no model yet.
#[must_use]
pub fn leave_trial_policy(
    policy: &SessionPolicy,
    effective: &ProfileConfig,
    picked: Option<&ModelSwitchResult>,
) -> Option<LeaveTrialOutcome> {
    if !policy.is_trial_chat() {
        return None;
    }
    let route = &effective.model;
    let provider = normalized_token(route.provider.as_deref().unwrap_or(AUTO_PROVIDER));
    let lazy_model = route.configured_model().or_else(|| policy.model.clone());
    let on_trial = (provider == AUTO_PROVIDER || provider == "nous")
        && !uses_local_endpoint(route)
        && lazy_model.as_deref() == Some(GUEST_MODEL);
    let stays = if let Some(picked) = picked {
        on_trial
            && normalized_token(&picked.target_provider) == "nous"
            && route_is_welcome_host(picked.base_url.as_deref())
    } else {
        on_trial || route.configured_model().is_none()
    };
    if stays {
        return None;
    }
    let mut next = policy.clone();
    let mut dropped_launch_key = false;
    if route_launch_key(policy, effective).is_none() && policy.credential_ref.is_some() {
        next.credential_ref = None;
        dropped_launch_key = true;
    }
    let mut frozen = effective.clone();
    frozen.model.selection_profile = None;
    if frozen.model.provider.is_none() {
        frozen.model.provider = Some(if frozen.model.base_url.is_some() {
            "custom".to_owned()
        } else {
            AUTO_PROVIDER.to_owned()
        });
    }
    if frozen.model.api_key_from.is_some() {
        frozen.model.api_key = None;
    }
    next.model = lazy_model;
    next.follows_profile = false;
    next.follow_adopted = false;
    next.config = frozen;
    Some(LeaveTrialOutcome {
        policy: next,
        dropped_launch_key,
    })
}

/// Durable session row used by the first configured-model pickup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionModelRow {
    /// Persisted model name.
    pub model: Option<String>,
    /// Persisted system prompt hash.
    pub system_prompt_hash: Option<String>,
    /// Number of API calls made by the session.
    pub api_call_count: u64,
    /// Whether the row belongs to a Bot Chat.
    pub bot_chat: bool,
}

/// Whether a chat begun with no provider takes the first configured default once.
#[must_use]
pub fn should_adopt_configured_model(
    row: &SessionModelRow,
    configured_model: Option<&str>,
    configured_provider: &str,
) -> bool {
    if row.bot_chat {
        return false;
    }
    let row_model_is_trial = row.model.as_deref() == Some(GUEST_MODEL);
    let row_has_route = row.model.as_deref().is_some_and(|model| !model.is_empty())
        || row
            .system_prompt_hash
            .as_deref()
            .is_some_and(|hash| !hash.is_empty())
        || row.api_call_count > 0;
    if !row_model_is_trial && row_has_route {
        return false;
    }
    let Some(model) = configured_model
        .map(str::trim)
        .filter(|model| !model.is_empty())
    else {
        return false;
    };
    let provider = normalized_token(configured_provider);
    !(model == GUEST_MODEL && (provider.is_empty() || provider == "nous"))
}

fn row_role(row: &Value) -> Option<&str> {
    row.as_object()?.get("role")?.as_str()
}

fn content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| match part {
                Value::String(text) => Some(text.as_str()),
                Value::Object(object) => object.get("text").and_then(Value::as_str),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn is_context_summary_message(row: &Value) -> bool {
    let Some(object) = row.as_object() else {
        return false;
    };
    if object
        .get(COMPRESSED_SUMMARY_METADATA_KEY)
        .is_some_and(json_truthy)
    {
        return true;
    }
    let text = content_text(object.get("content"));
    let trimmed = text.trim_start();
    if row_role(row) == Some("tool") {
        return trimmed
            .starts_with("[PRIOR CONTEXT \u{2014} for reference only; not a new message]");
    }
    trimmed.starts_with(SUMMARY_MARKER) || trimmed.starts_with(LEGACY_SUMMARY_PREFIX)
}

fn is_usable_checkpoint(item: &Value) -> bool {
    let Some(object) = item.as_object() else {
        return false;
    };
    if object.get("type").and_then(Value::as_str) != Some("compaction") {
        return false;
    }
    object
        .get("encrypted_content")
        .and_then(Value::as_str)
        .is_some_and(|payload| !payload.trim().is_empty())
}

fn has_compaction_checkpoint(items: Option<&Value>) -> bool {
    items
        .and_then(Value::as_array)
        .is_some_and(|items| items.iter().any(is_usable_checkpoint))
}

fn row_has_checkpoint(row: &Value) -> bool {
    has_compaction_checkpoint(
        row.as_object()
            .and_then(|object| object.get("codex_reasoning_items")),
    )
}

fn handoff_rows(history: &[Value], end: usize, marked: &[usize]) -> BTreeSet<usize> {
    let position = marked.partition_point(|index| *index < end);
    if position == 0 {
        return BTreeSet::new();
    }
    let mut index = marked[position - 1];
    while index > 0 && row_role(&history[index]) == Some("tool") {
        index -= 1;
    }
    let mut keep = BTreeSet::new();
    keep.insert(index);
    if row_role(&history[index]) == Some("assistant") {
        if let Some(opener) = (0..index)
            .rev()
            .find(|candidate| row_role(&history[*candidate]) == Some("user"))
        {
            keep.insert(opener);
        }
        if history[index]
            .as_object()
            .and_then(|object| object.get("tool_calls"))
            .is_some_and(|calls| calls.as_array().is_some_and(|calls| !calls.is_empty()))
        {
            for (offset, row) in history.iter().enumerate().skip(index + 1) {
                if row_role(row) != Some("tool") {
                    break;
                }
                keep.insert(offset);
            }
        }
    }
    keep
}

fn bound_with_handoff(history: &[Value], head_end: usize, room: usize) -> Option<Vec<Value>> {
    let summaries: Vec<usize> = history
        .iter()
        .enumerate()
        .filter_map(|(index, row)| is_context_summary_message(row).then_some(index))
        .collect();
    let checkpoints: Vec<usize> = history
        .iter()
        .enumerate()
        .filter_map(|(index, row)| row_has_checkpoint(row).then_some(index))
        .collect();
    let newest_user = history
        .iter()
        .enumerate()
        .filter_map(|(index, row)| (row_role(row) == Some("user")).then_some(index))
        .next_back();
    let wanted_sets: Vec<Vec<&[usize]>> = vec![
        vec![summaries.as_slice(), checkpoints.as_slice()],
        vec![summaries.as_slice()],
        vec![checkpoints.as_slice()],
    ];
    for wanted in wanted_sets {
        if wanted.iter().all(|marked| marked.is_empty()) {
            continue;
        }
        let first_start = history.len().saturating_sub(room).max(head_end);
        for start in first_start..history.len() {
            if row_role(&history[start]) == Some("tool") {
                continue;
            }
            let mut keep = BTreeSet::new();
            for marked in &wanted {
                keep.extend(handoff_rows(history, start, marked));
            }
            if keep.is_empty() {
                if row_role(&history[start]) == Some("user") {
                    break;
                }
                continue;
            }
            if let Some(newest_user) = newest_user.filter(|index| *index < start) {
                keep.insert(newest_user);
            }
            keep.retain(|index| *index >= head_end && *index < start);
            if keep.len() > room.saturating_mul(3) / 4 {
                break;
            }
            if keep.len().saturating_add(history.len() - start) <= room
                && keep
                    .iter()
                    .next()
                    .or(Some(&start))
                    .and_then(|index| history.get(*index))
                    .and_then(|row| row_role(row))
                    == Some("user")
            {
                let mut bounded = Vec::with_capacity(
                    head_end
                        .saturating_add(keep.len())
                        .saturating_add(history.len() - start),
                );
                bounded.extend_from_slice(&history[..head_end]);
                bounded.extend(keep.iter().filter_map(|index| history.get(*index)).cloned());
                bounded.extend_from_slice(&history[start..]);
                return Some(bounded);
            }
        }
    }
    None
}

/// Fail-closed in-context bound for a turn where hygiene has not landed.
///
/// Keeps leading setup rows, the compaction summary and provider checkpoint the cut would drop,
/// the newest user request, and the newest tail starting at a whole tool round, total `<= limit`.
/// A zero limit yields an empty payload.
#[must_use]
pub fn bound_model_input_without_hygiene(history: &[Value], limit: usize) -> Vec<Value> {
    if limit == 0 {
        return Vec::new();
    }
    if history.len() <= limit {
        return history.to_vec();
    }
    let mut head_end = 0;
    while head_end < history.len()
        && matches!(
            row_role(&history[head_end]),
            Some("system" | "session_meta")
        )
    {
        head_end += 1;
    }
    head_end = head_end.min(limit - 1);
    if let Some(bounded) = bound_with_handoff(history, head_end, limit - head_end) {
        return bounded;
    }
    let mut tail_start = history.len() - (limit - head_end);
    while tail_start < history.len() && row_role(&history[tail_start]) != Some("user") {
        tail_start += 1;
    }
    let mut bounded = Vec::with_capacity(head_end.saturating_add(history.len() - tail_start));
    bounded.extend_from_slice(&history[..head_end]);
    bounded.extend_from_slice(&history[tail_start..]);
    bounded
}

/// Whether a display kind marks producer bookkeeping rather than human input.
#[must_use]
pub fn is_machinery_display_kind(kind: Option<&str>) -> bool {
    kind.is_some_and(|kind| MACHINERY_DISPLAY_KINDS.contains(&kind))
}

/// Whether the latest user row is a machinery notice with no tool round after it.
#[must_use]
pub fn notification_turn_without_tool_round(messages: &[Value]) -> bool {
    for message in messages.iter().rev() {
        let Some(object) = message.as_object() else {
            continue;
        };
        match object.get("role").and_then(Value::as_str) {
            Some("tool") => return false,
            Some("user") => {
                return is_machinery_display_kind(
                    object.get("display_kind").and_then(Value::as_str),
                );
            }
            _ => {}
        }
    }
    false
}

/// Whether the latest user row is what an API client asked.
#[must_use]
pub fn is_api_callers_prompt(platform: &str, messages: &[Value]) -> bool {
    let Some(row) = messages.iter().rev().find(|message| {
        message
            .as_object()
            .and_then(|object| object.get("role"))
            .and_then(Value::as_str)
            == Some("user")
    }) else {
        return false;
    };
    let presentation = row
        .as_object()
        .and_then(|object| object.get("display_metadata"))
        .and_then(Value::as_object)
        .and_then(|metadata| metadata.get(PRESENTATION_KEY))
        .and_then(Value::as_str);
    presentation == Some(USER_PRESENTATION) && normalized_token(platform) == "api_server"
}

/// Whether an empty machinery turn ends quietly without retry or a warning reply.
#[must_use]
pub fn machinery_quiet_exit(platform: &str, messages: &[Value], finish_reason: &str) -> bool {
    !(finish_reason == "tool_calls"
        || !notification_turn_without_tool_round(messages)
        || is_api_callers_prompt(platform, messages))
}

/// Whether an API chat-completions request was posted by the gateway's own wake path.
#[must_use]
pub fn api_chat_request_is_wake(body: &Value, provided_session_id: bool) -> bool {
    provided_session_id
        && body
            .as_object()
            .and_then(|object| object.get("hermes_wake"))
            == Some(&Value::Bool(true))
}

/// Admission metadata keys accepted for an API turn.
pub const API_TURN_OPTION_KEYS: [&str; 10] = [
    "history",
    "settings",
    "turn_author",
    "media",
    "run_owner_scope",
    "browser_control",
    "relay_metadata",
    "resume_unanswered",
    "durable_approvals",
    "wake",
];

/// Whether a stored API-turn options object is complete and well formed.
#[must_use]
pub fn valid_api_turn_options(options: &Map<String, Value>) -> bool {
    let allowed = API_TURN_OPTION_KEYS
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    if options.keys().any(|key| !allowed.contains(key.as_str())) {
        return false;
    }
    for key in ["resume_unanswered", "durable_approvals", "wake"] {
        if options
            .get(key)
            .is_some_and(|value| value != &Value::Bool(true))
        {
            return false;
        }
    }
    if !options.contains_key("history") || !options.contains_key("settings") {
        return false;
    }
    options
        .get("relay_metadata")
        .is_none_or(serde_json::Value::is_object)
}

/// Presentation metadata value stored for an API ingress row.
#[must_use]
pub fn ingress_presentation(is_wake: bool) -> &'static str {
    if is_wake {
        NOTICE_PRESENTATION
    } else {
        USER_PRESENTATION
    }
}

/// The JSON body a wake self-posts to `/v1/chat/completions`.
#[must_use]
pub fn wake_self_post_payload(
    model: &str,
    text: &str,
    notification_category: Option<&str>,
) -> Value {
    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(model.to_owned()));
    body.insert(
        "messages".to_owned(),
        json!([{"role": "user", "content": text}]),
    );
    body.insert("stream".to_owned(), Value::Bool(false));
    body.insert("hermes_wake".to_owned(), Value::Bool(true));
    if notification_category == Some("diagnostic") {
        body.insert(
            "hermes_notification_category".to_owned(),
            Value::String("diagnostic".to_owned()),
        );
    }
    Value::Object(body)
}

/// Build the `message.complete` payload for one settled turn.
#[must_use]
pub fn completion_payload(settled_outcome: &str, response: &str, captured_result: &Value) -> Value {
    let status = match settled_outcome {
        "completed" => "complete",
        "interrupted" => "interrupted",
        _ => "error",
    };
    let outcome = if settled_outcome == "interrupted" {
        "cancelled"
    } else {
        settled_outcome
    };
    let mut complete = Map::new();
    complete.insert("text".to_owned(), Value::String(response.to_owned()));
    complete.insert("content".to_owned(), Value::String(response.to_owned()));
    complete.insert("outcome".to_owned(), Value::String(outcome.to_owned()));
    complete.insert("status".to_owned(), Value::String(status.to_owned()));
    if captured_result
        .as_object()
        .and_then(|object| object.get("silenced"))
        == Some(&Value::Bool(true))
    {
        complete.insert("text".to_owned(), Value::String(String::new()));
        complete.insert("content".to_owned(), Value::String(String::new()));
        complete.insert("silent".to_owned(), Value::Bool(true));
    }
    // A reply typed into a scheduled job's chat runs in a new one: a viewer
    // follows `continued_session_id` to the chat that holds the turn.
    if let Some(continued) = captured_result
        .as_object()
        .and_then(|object| object.get("continued_session_id"))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        complete.insert(
            "continued_session_id".to_owned(),
            Value::String(continued.to_owned()),
        );
    }
    Value::Object(complete)
}

fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

/// Replay fields that preserve a row's own display marks through compaction.
#[must_use]
pub fn replayed_display_fields(row: &Map<String, Value>) -> Map<String, Value> {
    let mut fields = Map::new();
    for key in ["display_kind", "display_metadata"] {
        if let Some(value) = row.get(key).filter(|value| json_truthy(value)) {
            fields.insert(key.to_owned(), value.clone());
        }
    }
    fields
}

/// A request-facing copy of a replay row with persistence-only display marks removed.
#[must_use]
pub fn without_persistence_fields(row: &Map<String, Value>) -> Map<String, Value> {
    let mut cleaned = row.clone();
    cleaned.remove("display_kind");
    cleaned.remove("display_metadata");
    cleaned
}

/// A hidden assistant row that absorbed a visible reply takes the visible reply's display fields.
pub fn unhide_merged_reply(target: &mut Map<String, Value>, absorbed: &Map<String, Value>) {
    if target.get("display_kind").and_then(Value::as_str) != Some("hidden")
        || absorbed.get("display_kind").and_then(Value::as_str) == Some("hidden")
    {
        return;
    }
    for key in ["display_kind", "display_metadata"] {
        target.remove(key);
        if let Some(value) = absorbed.get(key).filter(|value| json_truthy(value)) {
            target.insert(key.to_owned(), value.clone());
        }
    }
}

/// Merge an adjacent assistant row into `prev`, keeping a visible reply visible.
///
/// Returns whether the content was rewritten.
pub fn merge_assistant_rows(prev: &mut Map<String, Value>, msg: &Map<String, Value>) -> bool {
    let prev_content = prev
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let new_content = msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let mut rewritten = false;
    if !prev_content.is_empty() && !new_content.is_empty() {
        let joined = [prev_content.trim(), new_content.trim()]
            .into_iter()
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        if joined != prev_content {
            prev.insert("content".to_owned(), Value::String(joined));
            rewritten = true;
        }
    } else if prev_content.is_empty() && !new_content.is_empty() {
        prev.insert("content".to_owned(), Value::String(new_content));
        rewritten = true;
    }
    if rewritten {
        unhide_merged_reply(prev, msg);
    }
    rewritten
}

/// Drop streamed reasoning from a bubble when its wake completed silently.
pub fn clear_silent_turn_thoughts(bubble: &mut Value, silent: bool) {
    if !silent {
        return;
    }
    let Some(object) = bubble.as_object_mut() else {
        return;
    };
    if object
        .get("role")
        .and_then(Value::as_str)
        .is_some_and(|role| role == "tool")
    {
        return;
    }
    for key in ["thought", "reasoning", "reasoning_content"] {
        object.remove(key);
    }
}

/// Sources this TUI backend must never end under; the messaging gateway owns them.
pub const NON_GATEWAY_SOURCES: [&str; 13] = [
    "",
    "tui",
    "cli",
    "webui",
    "desktop",
    "cron",
    "kanban",
    "subagent",
    "test",
    "local",
    "acp",
    "webhook",
    "api_server",
];

/// Platforms still present in the core gateway.
pub const CORE_GATEWAY_PLATFORMS: [&str; 17] = [
    "telegram",
    "discord",
    "slack",
    "whatsapp",
    "signal",
    "matrix",
    "mattermost",
    "sms",
    "email",
    "ntfy",
    "google_chat",
    "bluebubbles",
    "line",
    "simplex",
    "irc",
    "qq",
    "homeassistant",
];

/// Platforms that left core but still belong to the messaging gateway even when their plugin is
/// not loaded in this backend process.
pub const LEFT_CORE_PLATFORMS: [&str; 8] = [
    "homeassistant",
    "yuanbao",
    "dingtalk",
    "wecom",
    "wecom_callback",
    "weixin",
    "qqbot",
    "feishu",
];

/// Whether a session source belongs to the messaging gateway.
#[must_use]
pub fn is_gateway_owned_source(source: &str) -> bool {
    let source = normalized_token(source);
    if NON_GATEWAY_SOURCES.contains(&source.as_str()) {
        return false;
    }
    CORE_GATEWAY_PLATFORMS.contains(&source.as_str())
        || LEFT_CORE_PLATFORMS.contains(&source.as_str())
}

/// Whether closing a TUI viewer should end the underlying session.
#[must_use]
pub fn viewer_close_ends_session(source: &str) -> bool {
    !is_gateway_owned_source(source)
}

fn truncate_utf8_bytes(value: &str, max_bytes: usize) -> &str {
    if max_bytes >= value.len() {
        return value;
    }
    let mut end = max_bytes;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

fn sanitize_lossy_surrogates(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character == '\u{fffd}' {
                '_'
            } else {
                character
            }
        })
        .collect()
}

fn split_stem_extension(name: &str) -> (&str, &str, &str) {
    if let Some(index) = name.rfind('.') {
        let stem = &name[..index];
        let ext = &name[index + 1..];
        if !stem.is_empty() && ext.len() <= NAME_EXTENSION_MAX_BYTES {
            return (stem, ".", ext);
        }
    }
    (name, "", "")
}

/// Replace path syntax that could split a cache component into more than one file name.
///
/// A name is a single filename segment on Linux, macOS, and Windows. `/`, `\`, `:`, and NUL are
/// separator or drive syntax one of those platforms would interpret, so they never survive.
fn sanitize_component_path_syntax(value: &str) -> String {
    value
        .chars()
        .map(|character| match character {
            '/' | '\\' | ':' | '\0' => '_',
            other => other,
        })
        .collect()
}

/// Fit `prefix + name` into one path component within [`NAME_COMPONENT_MAX_BYTES`] UTF-8 bytes.
///
/// The stem is cut on a UTF-8 codepoint boundary, an extension of up to
/// [`NAME_EXTENSION_MAX_BYTES`] bytes is preserved, replacement characters from lossy decoding
/// are turned into `_` so a lone surrogate cannot lose the attachment, and path separators,
/// drive colons, and NUL are replaced so the result is always exactly one file name.
#[must_use]
pub fn fit_name_component(prefix: &str, name: &str) -> String {
    let sanitized = sanitize_component_path_syntax(&sanitize_lossy_surrogates(name));
    let (mut stem, mut dot, mut ext) = split_stem_extension(&sanitized);
    let prefix = if prefix.len() > NAME_COMPONENT_MAX_BYTES {
        truncate_utf8_bytes(prefix, NAME_COMPONENT_MAX_BYTES)
    } else {
        prefix
    };
    let mut fixed_len = prefix
        .len()
        .saturating_add(dot.len())
        .saturating_add(ext.len());
    if fixed_len >= NAME_COMPONENT_MAX_BYTES {
        stem = &sanitized;
        dot = "";
        ext = "";
        fixed_len = prefix.len();
    }
    if fixed_len >= NAME_COMPONENT_MAX_BYTES {
        return truncate_utf8_bytes(prefix, NAME_COMPONENT_MAX_BYTES).to_owned();
    }
    let budget = NAME_COMPONENT_MAX_BYTES - fixed_len;
    let truncated = truncate_utf8_bytes(stem, budget).trim_end();
    let chosen = if truncated.is_empty() {
        if budget >= "document".len() {
            "document"
        } else {
            ""
        }
    } else {
        truncated
    };
    let candidate = format!("{prefix}{chosen}{dot}{ext}");
    if candidate.len() <= NAME_COMPONENT_MAX_BYTES {
        candidate
    } else {
        truncate_utf8_bytes(&candidate, NAME_COMPONENT_MAX_BYTES).to_owned()
    }
}

/// Fit a UTF-16 platform filename into one bounded path component.
///
/// Unpaired surrogates become `_` instead of aborting the conversion, so a malformed header
/// never loses the file.
#[must_use]
pub fn fit_name_component_utf16(prefix: &str, units: &[u16]) -> String {
    let mut name = String::new();
    let mut index = 0;
    while let Some(&unit) = units.get(index) {
        if (0xd800..=0xdbff).contains(&unit) {
            if let Some(&low) = units.get(index + 1)
                && (0xdc00..=0xdfff).contains(&low)
            {
                let scalar =
                    0x1_0000 + ((u32::from(unit) - 0xd800) << 10) + (u32::from(low) - 0xdc00);
                if let Some(character) = char::from_u32(scalar) {
                    name.push(character);
                    index += 2;
                    continue;
                }
            }
            name.push('_');
            index += 1;
        } else if (0xdc00..=0xdfff).contains(&unit) {
            name.push('_');
            index += 1;
        } else if let Some(character) = char::from_u32(u32::from(unit)) {
            name.push(character);
            index += 1;
        } else {
            name.push('_');
            index += 1;
        }
    }
    fit_name_component(prefix, &name)
}

fn basename_for_cache(filename: &str) -> &str {
    filename.rsplit(['/', '\\']).next().unwrap_or_default()
}

fn sanitize_cache_id(id: &str) -> String {
    let filtered: String = id
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(12)
        .collect();
    if filtered.is_empty() {
        "000000000000".to_owned()
    } else {
        filtered
    }
}

/// Safe component for an inbound cached document named `doc_<id>_<name>`.
#[must_use]
pub fn cache_document_component(id: &str, filename: &str) -> String {
    let base = basename_for_cache(filename)
        .replace('\0', "")
        .replace('@', "_")
        .trim()
        .to_owned();
    let safe_name = if base.is_empty() || base == "." || base == ".." {
        "document".to_owned()
    } else {
        base
    };
    let prefix = format!("doc_{}_", sanitize_cache_id(id));
    fit_name_component(&prefix, &safe_name)
}

/// Safe component for a remotely fetched attachment named `remote_<id>_<name>`.
#[must_use]
pub fn remote_fetch_component(id: &str, raw_basename: &str) -> String {
    let base = basename_for_cache(raw_basename);
    let mut sanitized = String::new();
    for character in base.chars() {
        if character.is_alphanumeric() || matches!(character, '_' | '.' | '-') {
            sanitized.push(character);
        } else {
            sanitized.push('_');
        }
    }
    let safe_name = if sanitized.is_empty() {
        "file".to_owned()
    } else {
        sanitized
    };
    let prefix = format!("remote_{}_", sanitize_cache_id(id));
    fit_name_component(&prefix, &safe_name)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;

    use super::*;

    fn route() -> ProfileConfig {
        let mut providers = BTreeMap::new();
        providers.insert(
            "saved".to_owned(),
            ProviderEntry {
                name: Some("saved".to_owned()),
                base_url: Some("http://saved.invalid/v1".to_owned()),
                model: Some("model-saved".to_owned()),
                ..ProviderEntry::default()
            },
        );
        providers.insert(
            "bare".to_owned(),
            ProviderEntry {
                name: Some("bare".to_owned()),
                base_url: Some("http://bare.invalid/v1".to_owned()),
                ..ProviderEntry::default()
            },
        );
        ProfileConfig {
            model: RouteConfig::default(),
            providers,
            custom_providers: Vec::new(),
        }
    }

    fn trial_policy() -> SessionPolicy {
        SessionPolicy {
            model: Some(GUEST_MODEL.to_owned()),
            provider: None,
            follows_profile: true,
            follow_adopted: true,
            request_follow_profile_config: false,
            config: ProfileConfig {
                model: RouteConfig {
                    default: Some(GUEST_MODEL.to_owned()),
                    ..RouteConfig::default()
                },
                ..ProfileConfig::default()
            },
            credential_ref: None,
            toolsets: Vec::new(),
            bot_chat_lineage: false,
            source: "cli".to_owned(),
        }
    }

    #[test]
    fn named_provider_and_endpoint_beat_the_trial() {
        let config = route();
        let launch = |pick: LaunchRoute| stage_launch(&pick, &config, true).unwrap();
        let saved = launch(LaunchRoute {
            provider: Some("saved".to_owned()),
            ..LaunchRoute::default()
        });
        assert_eq!(
            (
                saved.model.as_deref(),
                saved.provider.as_deref(),
                saved.follows_profile
            ),
            (Some("model-saved"), Some("saved"), false)
        );
        let endpoint = launch(LaunchRoute {
            base_url: Some("http://saved.invalid/v1".to_owned()),
            ..LaunchRoute::default()
        });
        assert_eq!(
            (
                endpoint.model.as_deref(),
                endpoint.provider.as_deref(),
                endpoint.follows_profile
            ),
            (Some("model-saved"), Some("custom:saved"), false)
        );
        let deepseek = launch(LaunchRoute {
            provider: Some("deepseek".to_owned()),
            ..LaunchRoute::default()
        });
        assert_eq!(
            deepseek.model.as_deref(),
            default_model_for_provider("deepseek").as_deref()
        );
        let typed = launch(LaunchRoute {
            base_url: Some("http://typed.invalid/v1".to_owned()),
            model: Some("typed".to_owned()),
            ..LaunchRoute::default()
        });
        assert_eq!(
            (
                typed.model.as_deref(),
                typed.provider.as_deref(),
                typed.follows_profile
            ),
            (Some("typed"), Some("custom"), false)
        );
        let plain = launch(LaunchRoute::default());
        assert_eq!(
            (
                plain.model.as_deref(),
                plain.provider.as_deref(),
                plain.follows_profile
            ),
            (Some(GUEST_MODEL), None, true)
        );
        let nous = launch(LaunchRoute {
            provider: Some("nous".to_owned()),
            ..LaunchRoute::default()
        });
        assert_eq!(
            (
                nous.model.as_deref(),
                nous.provider.as_deref(),
                nous.follows_profile
            ),
            (Some(GUEST_MODEL), Some("nous"), true)
        );
    }

    #[test]
    fn refused_trial_route_never_repeats_the_typed_url() {
        let config = route();
        for pick in [
            LaunchRoute {
                provider: Some("bare".to_owned()),
                ..LaunchRoute::default()
            },
            LaunchRoute {
                base_url: Some("http://typed.invalid/secret-in-path/v1".to_owned()),
                ..LaunchRoute::default()
            },
            LaunchRoute {
                provider: Some("nous".to_owned()),
                base_url: Some("http://typed.invalid/secret-in-path/v1".to_owned()),
                ..LaunchRoute::default()
            },
        ] {
            let refusal = stage_launch(&pick, &config, true).unwrap_err();
            assert_eq!(refusal.field, "model");
            assert!(refusal.detail.contains("add -m"));
            assert!(!refusal.detail.contains("secret-in-path"));
            assert!(!format!("{refusal:?}").contains("secret-in-path"));
            if pick.base_url.is_some() {
                assert!(refusal.detail.contains("--base-url"));
            }
        }
    }

    #[test]
    fn debug_output_redacts_urls_keys_and_credential_refs() {
        let launch = LaunchRoute {
            base_url: Some("http://proxy.invalid/token-path/v1".to_owned()),
            api_key: Some("launch-secret-value".to_owned()),
            ..LaunchRoute::default()
        };
        let debug = format!("{launch:?}");
        assert!(!debug.contains("token-path"));
        assert!(!debug.contains("launch-secret-value"));

        let mut policy = trial_policy();
        policy.credential_ref = Some("secret-ref".to_owned());
        policy.config.providers.insert(
            "saved".to_owned(),
            ProviderEntry {
                base_url: Some("http://saved.invalid/private".to_owned()),
                api_key: Some("provider-secret".to_owned()),
                key_env: Some("SECRET_ENV".to_owned()),
                ..ProviderEntry::default()
            },
        );
        let debug = format!("{policy:?}");
        assert!(!debug.contains("saved.invalid"));
        assert!(!debug.contains("provider-secret"));
        assert!(!debug.contains("secret-ref"));
        assert!(!debug.contains("SECRET_ENV"));

        let switch = ModelSwitchResult {
            new_model: "model".to_owned(),
            target_provider: "nous".to_owned(),
            base_url: Some("http://proxy.invalid/token-path".to_owned()),
        };
        assert!(!format!("{switch:?}").contains("token-path"));
    }

    #[test]
    fn debug_output_redacts_api_key_from_pointer() {
        let route = RouteConfig {
            api_key_from: Some(vec![
                "providers".to_owned(),
                "alias-private-key-value".to_owned(),
            ]),
            ..RouteConfig::default()
        };
        let debug = format!("{route:?}");
        assert!(debug.contains("api_key_from"));
        assert!(!debug.contains("alias-private-key-value"));
        assert!(!debug.contains("providers"));
        assert!(debug.contains("[redacted]"));
    }

    #[test]
    fn trial_pick_provider_handles_custom_endpoints() {
        let config = route();
        assert_eq!(
            trial_pick_provider(
                &LaunchRoute {
                    base_url: Some("http://typed.invalid/v1".to_owned()),
                    model: Some(GUEST_MODEL.to_owned()),
                    ..LaunchRoute::default()
                },
                &config,
                true,
            )
            .as_deref(),
            Some("custom")
        );
        assert_eq!(
            trial_pick_provider(
                &LaunchRoute {
                    base_url: Some("http://typed.invalid/v1".to_owned()),
                    ..LaunchRoute::default()
                },
                &config,
                false,
            ),
            None
        );
        assert_eq!(
            trial_pick_provider(
                &LaunchRoute {
                    model: Some("saved-model".to_owned()),
                    ..LaunchRoute::default()
                },
                &ProfileConfig {
                    providers: BTreeMap::from([(
                        "only".to_owned(),
                        ProviderEntry {
                            model: Some("saved-model".to_owned()),
                            ..ProviderEntry::default()
                        },
                    )]),
                    ..ProfileConfig::default()
                },
                true,
            )
            .as_deref(),
            Some("only")
        );
    }

    fn policy_with_default(provider: &str, model: &str, base_url: &str) -> ProfileConfig {
        ProfileConfig {
            model: RouteConfig {
                provider: Some(provider.to_owned()),
                default: Some(model.to_owned()),
                base_url: Some(base_url.to_owned()),
                ..RouteConfig::default()
            },
            ..ProfileConfig::default()
        }
    }

    #[test]
    fn trial_chat_leaves_once_and_keeps_its_provider() {
        let mut policy = trial_policy();
        let trial_config = ProfileConfig {
            model: RouteConfig {
                default: Some(GUEST_MODEL.to_owned()),
                ..RouteConfig::default()
            },
            ..ProfileConfig::default()
        };
        assert!(leave_trial_policy(&policy, &trial_config, None).is_none());

        let office = policy_with_default("office", "shared", "http://office.invalid/v1");
        let left = leave_trial_policy(&policy, &office, None).unwrap();
        assert!(!left.policy.follows_profile);
        assert!(!left.policy.follow_adopted);
        assert_eq!(left.policy.model.as_deref(), Some("shared"));
        assert_eq!(left.policy.config.model.provider.as_deref(), Some("office"));

        // Once left, the policy is no longer a trial chat.
        policy.follows_profile = false;
        policy.follow_adopted = false;
        assert!(leave_trial_policy(&policy, &office, None).is_none());
    }

    #[test]
    fn picking_the_trial_model_after_a_default_holds() {
        let policy = trial_policy();
        let office = policy_with_default("office", "shared", "http://office.invalid/v1");
        let pick = ModelSwitchResult {
            new_model: GUEST_MODEL.to_owned(),
            target_provider: "nous".to_owned(),
            base_url: Some("https://welcome-api.nousresearch.com/v1".to_owned()),
        };
        let left = leave_trial_policy(&policy, &office, Some(&pick)).unwrap();
        assert_eq!(left.policy.model.as_deref(), Some("shared"));
        assert_eq!(left.policy.config.model.provider.as_deref(), Some("office"));
    }

    #[test]
    fn picking_the_trial_route_while_still_on_the_trial_stays() {
        let policy = trial_policy();
        let trial_config = ProfileConfig {
            model: RouteConfig {
                default: Some(GUEST_MODEL.to_owned()),
                ..RouteConfig::default()
            },
            ..ProfileConfig::default()
        };
        let pick = ModelSwitchResult {
            new_model: GUEST_MODEL.to_owned(),
            target_provider: "nous".to_owned(),
            base_url: Some("https://welcome-api.nousresearch.com/v1".to_owned()),
        };
        assert!(leave_trial_policy(&policy, &trial_config, Some(&pick)).is_none());
    }

    #[test]
    fn another_endpoint_serving_the_trial_name_is_not_the_trial() {
        let policy = trial_policy();
        let private = policy_with_default("private", GUEST_MODEL, "http://private.invalid/v1");
        let pick = ModelSwitchResult {
            new_model: GUEST_MODEL.to_owned(),
            target_provider: "private".to_owned(),
            base_url: Some("http://private.invalid/v1".to_owned()),
        };
        assert!(leave_trial_policy(&policy, &private, Some(&pick)).is_some());
    }

    #[test]
    fn half_set_default_provider_settles_nothing() {
        let policy = trial_policy();
        let unnamed = ProfileConfig {
            model: RouteConfig {
                provider: Some("third".to_owned()),
                base_url: Some("http://third.invalid/v1".to_owned()),
                ..RouteConfig::default()
            },
            ..ProfileConfig::default()
        };
        assert!(leave_trial_policy(&policy, &unnamed, None).is_none());
    }

    #[test]
    fn launch_key_stays_with_the_route_it_was_given_for() {
        let mut policy = trial_policy();
        policy.provider = Some("nous".to_owned());
        policy.credential_ref = Some("launch-key-ref".to_owned());
        policy.config = ProfileConfig {
            model: RouteConfig {
                provider: Some("nous".to_owned()),
                default: Some(GUEST_MODEL.to_owned()),
                base_url: Some("https://welcome-api.nousresearch.com/v1".to_owned()),
                ..RouteConfig::default()
            },
            ..ProfileConfig::default()
        };
        let same = policy.config.clone();
        assert!(route_launch_key(&policy, &same).is_some());

        let third = policy_with_default("third", "third-model", "http://third.invalid/v1");
        let left = leave_trial_policy(&policy, &third, None).unwrap();
        assert!(left.dropped_launch_key);
        assert!(left.policy.credential_ref.is_none());
    }

    #[test]
    fn a_trial_answered_chat_takes_the_first_configured_default() {
        let answered = SessionModelRow {
            model: Some(GUEST_MODEL.to_owned()),
            api_call_count: 2,
            ..SessionModelRow::default()
        };
        assert!(should_adopt_configured_model(
            &answered,
            Some("shared"),
            "office"
        ));
        assert!(!should_adopt_configured_model(
            &answered,
            Some(GUEST_MODEL),
            "nous"
        ));
        assert!(!should_adopt_configured_model(
            &answered,
            Some(GUEST_MODEL),
            ""
        ));
        assert!(should_adopt_configured_model(
            &answered,
            Some(GUEST_MODEL),
            "custom"
        ));
        let chosen = SessionModelRow {
            model: Some("chosen".to_owned()),
            ..SessionModelRow::default()
        };
        assert!(!should_adopt_configured_model(
            &chosen,
            Some("shared"),
            "office"
        ));
        let bot = SessionModelRow {
            model: Some(GUEST_MODEL.to_owned()),
            bot_chat: true,
            ..SessionModelRow::default()
        };
        assert!(!should_adopt_configured_model(
            &bot,
            Some("shared"),
            "office"
        ));
    }

    fn round(index: usize, extra: &Value) -> Vec<Value> {
        let mut assistant = json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": format!("c{index}"),
                "type": "function",
                "function": {"name": "t", "arguments": "{}"}
            }]
        });
        if let (Some(target), Some(extra)) = (assistant.as_object_mut(), extra.as_object()) {
            for (key, value) in extra {
                target.insert(key.clone(), value.clone());
            }
        }
        vec![
            assistant,
            json!({"role": "tool", "tool_call_id": format!("c{index}"), "content": "ok"}),
        ]
    }

    fn summary() -> Value {
        json!({
            "role": "user",
            "content": format!("{SUMMARY_MARKER} Never merge without asking."),
            (COMPRESSED_SUMMARY_METADATA_KEY): true
        })
    }

    fn checkpoint() -> Value {
        json!({
            "codex_reasoning_items": [
                {"type": "compaction", "encrypted_content": "opaque"}
            ]
        })
    }

    fn summary_fields() -> Value {
        json!({
            "content": format!("{SUMMARY_MARKER} Never merge without asking."),
            (COMPRESSED_SUMMARY_METADATA_KEY): true
        })
    }

    fn heads() -> Vec<Vec<Value>> {
        let mut summary_on_assistant = vec![json!({"role": "user", "content": "request"})];
        summary_on_assistant.extend(round(100, &summary_fields()));
        let summary_merged = vec![
            json!({"role": "user", "content": "request"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{
                "id": "m", "type": "function",
                "function": {"name": "t", "arguments": "{}"}
            }]}),
            json!({
                "role": "tool", "tool_call_id": "m", "content": "ok",
                (COMPRESSED_SUMMARY_METADATA_KEY): true
            }),
        ];
        let mut checkpoint_head = vec![json!({"role": "user", "content": "request"})];
        checkpoint_head.extend(round(101, &checkpoint()));
        vec![
            vec![summary()],
            summary_on_assistant,
            summary_merged,
            checkpoint_head,
        ]
    }

    fn is_handoff(row: &Value) -> bool {
        row.as_object().is_some_and(|object| {
            object
                .get(COMPRESSED_SUMMARY_METADATA_KEY)
                .is_some_and(json_truthy)
                || object.contains_key("codex_reasoning_items")
        })
    }

    fn assert_well_formed(rows: &[Value], bounded: &[Value], limit: usize) {
        assert!(bounded.len() <= limit);
        assert_eq!(bounded.last(), rows.last());
        assert_eq!(bounded[0]["role"], "user");
        let request = rows.iter().rev().find(|row| row["role"] == "user").unwrap();
        assert!(bounded.iter().any(|row| row == request));
        let called: Vec<&str> = bounded
            .iter()
            .flat_map(|row| {
                row.get("tool_calls")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
            })
            .filter_map(|call| call["id"].as_str())
            .collect();
        let results: Vec<&str> = bounded
            .iter()
            .filter(|row| row["role"] == "tool")
            .filter_map(|row| row["tool_call_id"].as_str())
            .collect();
        assert_eq!(called, results);
    }

    #[test]
    fn clipped_turn_keeps_handoff_request_and_recent_work() {
        for head in heads() {
            for notice_every in [10_usize, 7, 1000] {
                let mut rows = head.clone();
                for index in 0..60 {
                    if index % notice_every == 0 {
                        rows.push(json!({"role": "user", "content": format!("notice {index}")}));
                    }
                    rows.extend(round(index, &json!({})));
                }
                let bounded = bound_model_input_without_hygiene(&rows, 50);
                let handoff = head.iter().find(|row| is_handoff(row)).unwrap();
                assert!(bounded.iter().any(|row| row == handoff));
                assert_well_formed(&rows, &bounded, 50);
                assert!(bounded.len() >= 45);
            }
        }
    }

    #[test]
    fn summary_exactly_on_the_cut_is_kept_for_every_limit() {
        for head in heads() {
            for before in 0..4 {
                let mut rows = Vec::new();
                for index in 0..before {
                    rows.push(json!({"role": "user", "content": format!("old {index}")}));
                    rows.extend(round(200 + index, &json!({})));
                }
                rows.extend(head.clone());
                for index in 0..4 {
                    rows.push(json!({"role": "user", "content": format!("new {index}")}));
                    rows.extend(round(300 + index, &json!({})));
                }
                let handoff = rows.iter().find(|row| is_handoff(row)).unwrap().clone();
                for limit in 8..rows.len() {
                    let bounded = bound_model_input_without_hygiene(&rows, limit);
                    assert!(
                        bounded.iter().any(|row| row == &handoff),
                        "before {before}, limit {limit}"
                    );
                    assert_well_formed(&rows, &bounded, limit);
                }
            }
        }
    }

    #[test]
    fn random_histories_keep_newest_summary_and_recent_checkpoint() {
        let mut state = 64_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize
        };
        for case in 0..120 {
            let mut rows = vec![summary()];
            while rows.len() < 90 {
                if next() % 100 < 15 {
                    rows.push(
                        json!({"role": "user", "content": format!("message {}", rows.len())}),
                    );
                }
                let count = match next() % 4 {
                    0 | 1 => 1,
                    2 => 3,
                    _ => 30,
                };
                let mut calls = Vec::new();
                for n in 0..count {
                    calls.push(json!({
                        "id": format!("c{}-{}", rows.len(), n),
                        "type": "function",
                        "function": {"name": "t", "arguments": "{}"}
                    }));
                }
                let mut assistant = json!({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": calls
                });
                if next() % 100 < 5
                    && let (Some(target), Some(extra)) =
                        (assistant.as_object_mut(), checkpoint().as_object())
                {
                    for (key, value) in extra {
                        target.insert(key.clone(), value.clone());
                    }
                }
                let ids: Vec<String> = assistant["tool_calls"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|call| call["id"].as_str().map(str::to_owned))
                    .collect();
                rows.push(assistant);
                for id in ids {
                    rows.push(json!({"role": "tool", "tool_call_id": id, "content": "ok"}));
                }
            }
            let limit = [40_usize, 64, 80][next() % 3];
            let bounded = bound_model_input_without_hygiene(&rows, limit);
            if bounded == rows {
                continue;
            }
            assert!(
                bounded.iter().any(|row| row == &rows[0]),
                "case {case}: summary lost"
            );
            let last_assistant = rows
                .iter()
                .rposition(|row| row["role"] == "assistant")
                .unwrap();
            if rows.len() - last_assistant < limit - 2 {
                assert_well_formed(&rows, &bounded, limit);
            }
            let tail_start = rows.len() - limit / 2;
            let checkpoint = rows[tail_start..]
                .iter()
                .rev()
                .find(|row| row.get("codex_reasoning_items").is_some());
            if let Some(checkpoint) = checkpoint {
                assert!(
                    bounded.iter().any(|row| row == checkpoint),
                    "case {case}: recent checkpoint lost"
                );
            }
        }
    }

    #[test]
    fn clipping_edge_limits_and_malformed_rows_are_safe() {
        assert_eq!(
            bound_model_input_without_hygiene(&[json!(null)], 0),
            [] as [serde_json::Value; 0]
        );
        let rows = vec![json!(null), json!({"role": "user", "content": "hi"})];
        assert_eq!(bound_model_input_without_hygiene(&rows, 10), rows);
        let bounded = bound_model_input_without_hygiene(&rows, 1);
        assert_eq!(bounded.len(), 1);
        assert_eq!(bounded[0]["role"], "user");
    }

    #[test]
    fn api_prompt_keeps_the_empty_reply_ladder_while_plugin_wakes_stay_quiet() {
        let messages = vec![json!({
            "role": "user",
            "content": "anything new?",
            "display_kind": "internal_notification",
            "display_metadata": {"presentation": "user"}
        })];
        assert!(!machinery_quiet_exit("api_server", &messages, "stop"));
        assert!(machinery_quiet_exit("telegram", &messages, "stop"));
        let notice = vec![json!({
            "role": "user",
            "content": "[kanban] Board updated.",
            "display_kind": "internal_notification",
            "display_metadata": {"presentation": "notice"}
        })];
        assert!(machinery_quiet_exit("api_server", &notice, "stop"));
        assert!(!machinery_quiet_exit("api_server", &messages, "tool_calls"));
        let acted = vec![
            json!({"role": "user", "content": "wake", "display_kind": "internal_notification"}),
            json!({"role": "tool", "content": "ok"}),
        ];
        assert!(!notification_turn_without_tool_round(&acted));
        assert!(!machinery_quiet_exit("telegram", &acted, "stop"));
    }

    #[test]
    fn api_wake_is_stored_as_a_notice_and_validated() {
        let body = json!({"messages": [{"role": "user", "content": "hi"}], "hermes_wake": true});
        assert!(api_chat_request_is_wake(&body, true));
        assert!(!api_chat_request_is_wake(&body, false));
        assert!(!api_chat_request_is_wake(&json!({}), true));
        assert_eq!(ingress_presentation(true), NOTICE_PRESENTATION);
        assert_eq!(ingress_presentation(false), USER_PRESENTATION);

        let payload =
            wake_self_post_payload("hermes-agent", "process finished", Some("diagnostic"));
        assert_eq!(payload["hermes_wake"], true);
        assert_eq!(payload["hermes_notification_category"], "diagnostic");

        let valid = json!({
            "history": [],
            "settings": {},
            "wake": true,
            "durable_approvals": true,
            "resume_unanswered": true
        });
        assert!(valid_api_turn_options(valid.as_object().unwrap()));
        let invalid = json!({
            "history": [],
            "settings": {},
            "wake": false
        });
        assert!(!valid_api_turn_options(invalid.as_object().unwrap()));
        let unknown = json!({"history": [], "settings": {}, "extra": true});
        assert!(!valid_api_turn_options(unknown.as_object().unwrap()));
        let missing = json!({"history": []});
        assert!(!valid_api_turn_options(missing.as_object().unwrap()));
    }

    #[test]
    fn silent_wake_leaves_nothing_behind() {
        let silent = completion_payload("completed", "stored prose", &json!({"silenced": true}));
        assert_eq!(silent["text"], "");
        assert_eq!(silent["content"], "");
        assert_eq!(silent["status"], "complete");
        assert_eq!(silent["silent"], true);

        let normal = completion_payload("completed", "A useful reply.", &json!({}));
        assert_eq!(normal["text"], "A useful reply.");
        assert!(normal.get("silent").is_none());

        let mut bubble = json!({"role": "assistant", "thought": "thinking", "text": "x"});
        clear_silent_turn_thoughts(&mut bubble, true);
        assert!(bubble.get("thought").is_none());
        assert_eq!(bubble["text"], "x");
        let mut tool = json!({"role": "tool", "thought": "keep"});
        clear_silent_turn_thoughts(&mut tool, true);
        assert_eq!(tool["thought"], "keep");
    }

    #[test]
    fn replayed_history_keeps_display_marks_and_requests_strip_them() {
        let stored = json!({
            "role": "user",
            "content": "[IMPORTANT: Background process done]",
            "display_kind": "process_complete",
            "display_metadata": {"display_text": "Background process finished"}
        });
        let fields = replayed_display_fields(stored.as_object().unwrap());
        assert_eq!(fields["display_kind"], "process_complete");
        assert_eq!(
            fields["display_metadata"]["display_text"],
            "Background process finished"
        );
        let mut replayed = stored.as_object().unwrap().clone();
        replayed.extend(fields);
        let cleaned = without_persistence_fields(&replayed);
        assert!(!cleaned.contains_key("display_kind"));
        assert!(!cleaned.contains_key("display_metadata"));
    }

    #[test]
    fn a_visible_reply_after_a_hidden_row_stays_visible() {
        for hidden in ["", "[SILENT]"] {
            let mut prev = json!({
                "role": "assistant",
                "content": hidden,
                "display_kind": "hidden",
                "display_metadata": {"legacy": true},
                "api_content": if hidden.is_empty() { "(interrupted)" } else { hidden }
            })
            .as_object()
            .unwrap()
            .clone();
            let msg = json!({"role": "assistant", "content": "The answer."});
            assert!(merge_assistant_rows(&mut prev, msg.as_object().unwrap()));
            assert!(prev["content"].as_str().unwrap().contains("The answer."));
            assert!(!prev.contains_key("display_kind"));
            assert!(!prev.contains_key("display_metadata"));
        }
        let mut hidden_prev = json!({"role": "assistant", "content": "", "display_kind": "hidden"})
            .as_object()
            .unwrap()
            .clone();
        let hidden_msg =
            json!({"role": "assistant", "content": "[SILENT]", "display_kind": "hidden"});
        assert!(merge_assistant_rows(
            &mut hidden_prev,
            hidden_msg.as_object().unwrap()
        ));
        assert_eq!(hidden_prev["display_kind"], "hidden");
    }

    #[test]
    fn closing_a_messaging_gateway_viewer_keeps_the_session() {
        for source in ["telegram", "weixin", "feishu", "dingtalk", "wecom", "qqbot"] {
            assert!(is_gateway_owned_source(source), "{source}");
            assert!(!viewer_close_ends_session(source), "{source}");
        }
        for source in ["tui", "cli", "desktop", "cron", "unknown-source", ""] {
            assert!(!is_gateway_owned_source(source), "{source}");
            assert!(viewer_close_ends_session(source), "{source}");
        }
    }

    #[test]
    fn oversized_cjk_and_percent_encoded_names_are_bounded() {
        let name = format!("{}{}.doc", "名单".repeat(130), "");
        let component = cache_document_component("abc123def456", &name);
        assert!(component.len() <= NAME_COMPONENT_MAX_BYTES);
        assert!(component.starts_with("doc_abc123def456_"));
        assert!(
            Path::new(&component)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("doc"))
        );

        let percent = format!("{}.doc", "4-2.%E4%BB%A3%E8%A1%A8".repeat(24));
        assert!(percent.len() > 237);
        let component = cache_document_component("abc123def456", &percent);
        assert!(component.len() <= NAME_COMPONENT_MAX_BYTES);
        assert!(
            Path::new(&component)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("doc"))
        );

        let normal = cache_document_component("abc123def456", "季度报表 2026.docx");
        assert!(normal.ends_with("_季度报表 2026.docx"));

        let long_no_ext = cache_document_component("abc123def456", &"a".repeat(300));
        assert!(long_no_ext.len() <= NAME_COMPONENT_MAX_BYTES);
        assert!(!long_no_ext.contains('.'));

        let long_ext = cache_document_component(
            "abc123def456",
            &format!("{}.{}", "a".repeat(300), "e".repeat(40)),
        );
        assert!(long_ext.len() <= NAME_COMPONENT_MAX_BYTES);
        assert!(!long_ext.ends_with(&"e".repeat(32)));
    }

    #[test]
    fn utf8_truncation_never_splits_a_codepoint_and_surrogates_become_underscores() {
        let component =
            cache_document_component("abc123def456", &format!("{}.pdf", "文".repeat(200)));
        assert!(component.len() <= NAME_COMPONENT_MAX_BYTES);
        assert!(
            Path::new(&component)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("pdf"))
        );
        let stem = component
            .split('_')
            .nth(2)
            .unwrap()
            .rsplit_once('.')
            .unwrap()
            .0;
        assert!(std::str::from_utf8(stem.as_bytes()).is_ok());

        let lossy = cache_document_component("abc123def456", "a\u{fffd}.pdf");
        assert!(lossy.ends_with("_a_.pdf"));
        let units = [
            u16::from(b'a'),
            0xdcff,
            u16::from(b'.'),
            u16::from(b'p'),
            u16::from(b'd'),
            u16::from(b'f'),
        ];
        let component = fit_name_component_utf16("doc_abc123def456_", &units);
        assert!(component.ends_with("_a_.pdf"));
    }

    #[test]
    fn cache_components_strip_traversal_separators_and_nul() {
        let component = cache_document_component("abc123def456", "../evil\\path/@file.txt");
        assert!(!component.contains('/'));
        assert!(!component.contains('\\'));
        assert!(!component.contains('@'));
        assert!(!component.contains('\0'));
        assert!(component.ends_with("_file.txt"));
        assert_eq!(
            cache_document_component("abc123def456", ".."),
            "doc_abc123def456_document"
        );
        let remote = remote_fetch_component("abc123def456", "dir/report 2026?.pdf");
        assert!(remote.ends_with("_report_2026_.pdf"));
        assert!(remote.len() <= NAME_COMPONENT_MAX_BYTES);
    }

    #[test]
    fn cache_component_path_syntax_stays_in_one_file_name() {
        for name in [
            "a/b.txt",
            "a\\b.txt",
            "C:report.txt",
            "..",
            "nul\0name.txt",
            "/absolute/path.txt",
            "..\\..\\escape.txt",
        ] {
            let component = fit_name_component("doc_abc123def456_", name);
            assert!(!component.contains('/'), "{name:?} kept a separator");
            assert!(!component.contains('\\'), "{name:?} kept a separator");
            assert!(!component.contains(':'), "{name:?} kept a drive colon");
            assert!(!component.contains('\0'), "{name:?} kept a NUL");
            assert_eq!(
                Path::new(&component).components().count(),
                1,
                "{name:?} produced more than one component: {component:?}"
            );
            assert!(!component.is_empty(), "{name:?} produced an empty name");
        }
        assert_eq!(fit_name_component("doc_", "a/b"), "doc_a_b");
        assert_eq!(
            fit_name_component("doc_", "C:report.txt"),
            "doc_C_report.txt"
        );
        assert_eq!(fit_name_component("doc_", ".."), "doc_..");
    }

    #[test]
    fn cloud_metadata_endpoint_is_never_treated_as_a_local_model_server() {
        for base_url in [
            "http://169.254.169.254/latest",
            "http://metadata.google.internal/",
            "http://169.254.43518/v1",
            "http://100.100.100.200/",
        ] {
            let route = RouteConfig {
                base_url: Some(base_url.to_owned()),
                ..RouteConfig::default()
            };
            assert!(!uses_local_endpoint(&route), "{base_url}");
        }
        for base_url in [
            "http://127.0.0.1:8880/v1",
            "http://169.254.1.2/v1",
            "http://192.168.1.5:11434/v1",
        ] {
            let route = RouteConfig {
                base_url: Some(base_url.to_owned()),
                ..RouteConfig::default()
            };
            assert!(uses_local_endpoint(&route), "{base_url}");
        }
    }
}
