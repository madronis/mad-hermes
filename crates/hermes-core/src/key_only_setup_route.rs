//! Key-only setup, first-run continuation, and safe model-route adoption.
//!
//! A fresh installation needs no copied model default. When an API key is
//! present, this module resolves that key's provider and a cost-safe model.
//! Only an unqualified terminal launch may persist the route, and persisting
//! it always removes endpoint credentials left by another route.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;

use serde::Deserialize;
use serde_json::{Map, Value};

/// The model written by older installers and never seeded by a fresh install.
pub const FORMER_CONFIG_DEFAULT_MODEL: &str = "anthropic/claude-opus-4.6";

/// The OpenRouter endpoint written beside the former installer default.
pub const FORMER_CONFIG_DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";

/// The dead setup-wizard key accepted when loading older configurations.
pub const REMOVED_SMART_MODEL_ROUTING_KEY: &str = "smart_model_routing";

const PREFERRED_SILENT_DEFAULT_MODEL: &str = "z-ai/glm-5.3";

/// An API key whose debug representation never contains the secret.
#[derive(Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(transparent)]
pub struct ApiKey(String);

impl ApiKey {
    /// Wrap an API key read from a secret source.
    pub fn new(secret: impl Into<String>) -> Self {
        Self(secret.into())
    }

    /// Return the secret for use by an authenticated transport.
    pub fn expose_secret(&self) -> &str {
        &self.0
    }

    fn is_usable(&self) -> bool {
        !self.0.trim().is_empty()
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ApiKey([REDACTED])")
    }
}

/// Static setup information for one API-key provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Provider {
    /// Canonical provider identifier saved in the model configuration.
    pub id: &'static str,
    /// Human-readable provider name for setup labels.
    pub label: &'static str,
    /// Environment or scoped-secret names accepted for this provider.
    pub key_names: &'static [&'static str],
    /// Alternative provider selectors accepted during key detection.
    pub aliases: &'static [&'static str],
    /// Built-in cost-safe model, or an empty string when discovery is needed.
    pub default_model: &'static str,
    /// Preferred discovered models, in order.
    pub fallback_models: &'static [&'static str],
}

impl Provider {
    fn matches(&self, requested: &str) -> bool {
        self.id.eq_ignore_ascii_case(requested)
            || self
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(requested))
    }
}

/// Providers supported by key-only setup, in automatic-detection order.
pub const PROVIDER_REGISTRY: &[Provider] = &[
    Provider {
        id: "openrouter",
        label: "OpenRouter",
        key_names: &["OPENROUTER_API_KEY"],
        aliases: &[],
        default_model: "deepseek/deepseek-v4.1-flash-1017",
        fallback_models: &[],
    },
    Provider {
        id: "anthropic",
        label: "Anthropic",
        key_names: &["ANTHROPIC_API_KEY"],
        aliases: &[],
        default_model: "anthropic/claude-sonnet-4-5",
        fallback_models: &[],
    },
    Provider {
        id: "openai-api",
        label: "OpenAI",
        key_names: &["OPENAI_API_KEY"],
        aliases: &["openai"],
        default_model: "gpt-4.1-mini",
        fallback_models: &[],
    },
    Provider {
        id: "deepseek",
        label: "DeepSeek",
        key_names: &["DEEPSEEK_API_KEY"],
        aliases: &[],
        default_model: "deepseek-chat",
        fallback_models: &[],
    },
    Provider {
        id: "deepinfra",
        label: "DeepInfra",
        key_names: &["DEEPINFRA_API_KEY"],
        aliases: &[],
        default_model: "",
        fallback_models: &["deepseek-ai/DeepSeek-V4-Flash"],
    },
];

/// A provider key and the static metadata needed to resolve its route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedKey {
    provider: Provider,
    api_key: ApiKey,
}

impl DetectedKey {
    /// Return the provider whose credential was detected.
    pub const fn provider(&self) -> &Provider {
        &self.provider
    }

    /// Return the redacted credential for an authenticated transport.
    pub const fn api_key(&self) -> &ApiKey {
        &self.api_key
    }

    /// Resolve the cost-safe model, consulting a previously fetched model list
    /// only for providers without a built-in default.
    ///
    /// The caller must supply the provider's cached model IDs in catalog order,
    /// without sorting or filtering them. This function performs no I/O. Listed
    /// profile fallbacks win first, followed by the offline preferred silent
    /// default, the first non-frontier model, and finally the first listed model.
    pub fn route(&self, listed_models: &[String]) -> Option<ProviderRoute> {
        let model = if self.provider.default_model.is_empty() {
            self.provider
                .fallback_models
                .iter()
                .find(|fallback| {
                    listed_models
                        .iter()
                        .any(|listed| listed.as_str() == **fallback)
                })
                .map(|fallback| (*fallback).to_owned())
                .or_else(|| pick_silent_default_model(listed_models).map(str::to_owned))
                .filter(|model| !model.is_empty())?
        } else {
            self.provider.default_model.to_owned()
        };
        Some(ProviderRoute {
            provider: self.provider.id.to_owned(),
            model,
        })
    }
}

fn pick_silent_default_model(listed_models: &[String]) -> Option<&str> {
    let first = listed_models.first()?;
    listed_models
        .iter()
        .find(|model| model.as_str() == PREFERRED_SILENT_DEFAULT_MODEL)
        .or_else(|| {
            listed_models
                .iter()
                .find(|model| !is_anthropic_frontier_tier(model))
        })
        .or(Some(first))
        .map(String::as_str)
}

/// A concrete provider and model pair used by every configuration reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderRoute {
    /// Canonical provider identifier.
    pub provider: String,
    /// Selected model identifier.
    pub model: String,
}

fn detect_for_provider<F>(provider: &Provider, read_key: &mut F) -> Option<DetectedKey>
where
    F: FnMut(&str) -> Option<ApiKey>,
{
    provider
        .key_names
        .iter()
        .filter_map(|name| read_key(name))
        .find(ApiKey::is_usable)
        .map(|api_key| DetectedKey {
            provider: *provider,
            api_key,
        })
}

/// Detect the provider API key that a chat would use without network access.
///
/// An omitted, empty, or `auto` requested provider scans the registry in
/// order. A named provider selects only its own usable key and fails closed
/// when the provider is unknown or has no key.
pub fn detected_key_route<F>(
    providers: &[Provider],
    requested_provider: Option<&str>,
    mut read_key: F,
) -> Option<DetectedKey>
where
    F: FnMut(&str) -> Option<ApiKey>,
{
    let requested = requested_provider
        .map(str::trim)
        .filter(|provider| !provider.is_empty())
        .unwrap_or("auto");
    if requested.eq_ignore_ascii_case("auto") {
        providers
            .iter()
            .find_map(|provider| detect_for_provider(provider, &mut read_key))
    } else {
        providers
            .iter()
            .find(|provider| provider.matches(requested))
            .and_then(|provider| detect_for_provider(provider, &mut read_key))
    }
}

/// Whether a model identifier belongs to Anthropic's premium frontier tier.
pub fn is_anthropic_frontier_tier(model: &str) -> bool {
    let normalized = model.trim().to_ascii_lowercase();
    let without_vendor = normalized
        .split_once('/')
        .map_or(normalized.as_str(), |(_, model)| model);
    let base = without_vendor
        .split_once(':')
        .map_or(without_vendor, |(base, _)| base);
    base.starts_with("claude-") && (base.contains("opus-") || base.contains("fable-"))
}

/// The model section of a setup configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    /// Selected provider, or `None` while setup has not selected one.
    pub provider: Option<String>,
    /// Model stored under the configuration's `default` key.
    #[serde(rename = "default")]
    pub default_model: Option<String>,
    /// Legacy model alias, considered only when `default_model` is absent.
    pub model: Option<String>,
    /// Custom endpoint belonging to an explicitly configured route.
    pub base_url: Option<String>,
    /// Endpoint-specific credential, redacted in debug output.
    pub api_key: Option<ApiKey>,
    /// Endpoint-specific API protocol mode.
    pub api_mode: Option<String>,
    /// Unmodeled model fields preserved during setup operations.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl ModelConfig {
    fn chosen_model(&self) -> Option<&str> {
        self.default_model
            .as_deref()
            .or(self.model.as_deref())
            .map(str::trim)
            .filter(|model| !model.is_empty())
    }

    fn has_explicit_provider(&self) -> bool {
        self.provider.as_deref().is_some_and(|provider| {
            let provider = provider.trim();
            !provider.is_empty() && !provider.eq_ignore_ascii_case("auto")
        })
    }

    fn has_custom_endpoint(&self) -> bool {
        self.base_url.as_deref().is_some_and(|endpoint| {
            let endpoint = endpoint.trim().trim_end_matches('/');
            !endpoint.is_empty() && !endpoint.eq_ignore_ascii_case(FORMER_CONFIG_DEFAULT_BASE_URL)
        })
    }

    fn blocks_key_only_route(&self) -> bool {
        self.chosen_model().is_some()
            || self.has_explicit_provider()
            || self
                .base_url
                .as_deref()
                .is_some_and(|endpoint| !endpoint.trim().is_empty())
    }
}

/// A setup document with arbitrary legacy root keys preserved.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct SetupConfig {
    /// Model route selected by setup or terminal key-only adoption.
    pub model: ModelConfig,
    /// Unmodeled root values retained verbatim by configuration loading.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Construct an empty fresh-install configuration with no seeded route.
pub fn fresh_install_config() -> SetupConfig {
    SetupConfig::default()
}

/// Clear only the exact stale route formerly copied into fresh installs.
pub fn clear_former_starter_default(config: &mut ModelConfig) {
    let stale_provider = !config.has_explicit_provider();
    let stale_endpoint = !config.has_custom_endpoint();
    let stale_model = config
        .default_model
        .as_deref()
        .is_some_and(|model| model.trim() == FORMER_CONFIG_DEFAULT_MODEL);
    if stale_provider && stale_endpoint && stale_model {
        config.default_model = None;
    }
}

/// Whether setup should treat this model route as already configured.
pub fn model_route_configured(config: &ModelConfig, detected_key: Option<&DetectedKey>) -> bool {
    if config.chosen_model().is_none() {
        return false;
    }
    config.has_explicit_provider()
        || config.api_key.as_ref().is_some_and(ApiKey::is_usable)
        || config.has_custom_endpoint()
        || detected_key.is_some()
}

/// Resolve the route a key-only chat uses when configuration names no route.
pub fn unset_model_route(
    config: &ModelConfig,
    detected_key: Option<&DetectedKey>,
    listed_models: &[String],
) -> Option<ProviderRoute> {
    if config.blocks_key_only_route() {
        return None;
    }
    detected_key.and_then(|key| key.route(listed_models))
}

/// Save a detected route without retaining another route's endpoint or key.
pub fn set_model(config: &mut ModelConfig, route: &ProviderRoute) {
    config.base_url = None;
    config.api_key = None;
    config.api_mode = None;
    for key in ["api", "key_env", "api_key_env"] {
        config.extra.remove(key);
    }
    config.provider = Some(route.provider.clone());
    config.default_model = Some(route.model.clone());
}

fn set_extra_flag(extra: &mut BTreeMap<String, Value>, section: &str, key: &str) {
    let section = extra
        .entry(section.to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    if !section.is_object() {
        *section = Value::Object(Map::new());
    }
    if let Value::Object(values) = section {
        values.insert(key.to_owned(), Value::Bool(false));
    }
}

/// Apply Blank Slate's optional-feature defaults without writing dead keys.
pub fn apply_blank_slate_minimization(config: &mut SetupConfig) {
    set_extra_flag(&mut config.extra, "compression", "enabled");
    set_extra_flag(&mut config.extra, "memory", "memory_enabled");
    set_extra_flag(&mut config.extra, "memory", "user_profile_enabled");
    set_extra_flag(&mut config.extra, "checkpoints", "enabled");
}

/// Return unknown root keys, ignoring the retired wizard key for old configs.
pub fn unrecognized_root_keys<'a>(config: &'a SetupConfig, known_keys: &[&str]) -> Vec<&'a str> {
    config
        .extra
        .keys()
        .filter(|key| {
            key.as_str() != REMOVED_SMART_MODEL_ROUTING_KEY && !known_keys.contains(&key.as_str())
        })
        .map(String::as_str)
        .collect()
}

/// A user's answer to the first-run setup offer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupAnswer {
    /// Run setup and then re-check provider readiness.
    Accept,
    /// Decline setup.
    Decline,
    /// Setup cannot be offered in this launch environment.
    NonInteractive,
}

/// What the first-run guard permits the caller to do next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstRunAction {
    /// Setup configured a provider, so continue directly into chat.
    StartChat,
    /// Setup finished without a working provider, so stop normally.
    Stop,
    /// Setup was declined or unavailable, so exit with failure.
    ExitFailure,
}

/// Run accepted setup once and continue into chat only if a provider is ready.
pub fn first_run_setup_guard<S, C>(
    answer: SetupAnswer,
    run_setup: S,
    provider_configured: C,
) -> FirstRunAction
where
    S: FnOnce(),
    C: FnOnce() -> bool,
{
    match answer {
        SetupAnswer::Accept => {
            run_setup();
            if provider_configured() {
                FirstRunAction::StartChat
            } else {
                FirstRunAction::Stop
            }
        }
        SetupAnswer::Decline | SetupAnswer::NonInteractive => FirstRunAction::ExitFailure,
    }
}

/// The launch surface requesting key-only route adoption.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LaunchKind {
    /// An interactive terminal chat.
    #[default]
    Terminal,
    /// A gateway launch.
    Gateway,
    /// A scheduled job.
    Cron,
    /// A status query.
    Status,
    /// A web interface launch.
    Web,
}

/// Launch-local and environment route selections relevant to persistence.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaunchContext {
    /// Surface on which Hermes was started.
    pub kind: LaunchKind,
    /// Terminal flag selecting a model for this launch only.
    pub model: Option<String>,
    /// Terminal flag selecting a provider for this launch only.
    pub provider: Option<String>,
    /// Terminal flag selecting an endpoint for this launch only.
    pub base_url: Option<String>,
    /// Terminal flag supplying an endpoint key for this launch only.
    pub api_key: Option<ApiKey>,
    /// Global provider preference used to choose between detected keys.
    pub requested_provider: Option<String>,
    /// Model selected through `HERMES_MODEL` or `HERMES_INFERENCE_MODEL`.
    pub environment_model: Option<String>,
}

impl LaunchContext {
    fn has_launch_route(&self) -> bool {
        [&self.model, &self.provider, &self.base_url]
            .into_iter()
            .flatten()
            .any(|value| !value.trim().is_empty())
            || self.api_key.as_ref().is_some_and(ApiKey::is_usable)
    }

    fn has_environment_model(&self) -> bool {
        self.environment_model
            .as_deref()
            .is_some_and(|model| !model.trim().is_empty())
    }

    fn requests_specific_provider(&self) -> bool {
        self.requested_provider.as_deref().is_some_and(|provider| {
            let provider = provider.trim();
            !provider.is_empty() && !provider.eq_ignore_ascii_case("auto")
        })
    }
}

/// Record a detected key's model only for an unqualified terminal launch.
///
/// Named launch routes, environment models, background surfaces, an already
/// configured route, and a global provider preference all suppress the write.
pub fn adopt_key_only_model(
    config: &mut ModelConfig,
    launch: &LaunchContext,
    detected_key: Option<&DetectedKey>,
    listed_models: &[String],
) -> Option<ProviderRoute> {
    if launch.kind != LaunchKind::Terminal
        || launch.has_launch_route()
        || launch.has_environment_model()
        || launch.requests_specific_provider()
    {
        return None;
    }
    let route = unset_model_route(config, detected_key, listed_models)?;
    set_model(config, &route);
    Some(route)
}

/// Format the user-facing notice after successful key-only adoption.
pub fn adoption_notice(route: &ProviderRoute) -> String {
    format!(
        "Using your {} key with {}. Change it any time with: hermes model",
        route.provider, route.model
    )
}

/// Optional provider and endpoint pins on a scheduled or background job.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoutePin<'a> {
    /// Provider this job must use.
    pub provider: Option<&'a str>,
    /// Endpoint this job must use.
    pub base_url: Option<&'a str>,
}

/// Resolve a model before terminal adoption, without crossing route pins.
///
/// A claimed welcome model takes precedence. Otherwise, an explicit job
/// endpoint or a provider different from the detected key's provider fails
/// closed rather than borrowing a model or sending that key to another route.
pub fn unpicked_model(
    config: &ModelConfig,
    detected_key: Option<&DetectedKey>,
    listed_models: &[String],
    pin: RoutePin<'_>,
    welcome_trial: Option<&str>,
) -> Option<String> {
    if let Some(trial) = welcome_trial
        .map(str::trim)
        .filter(|trial| !trial.is_empty())
    {
        return Some(trial.to_owned());
    }
    let route = unset_model_route(config, detected_key, listed_models)?;
    if pin
        .base_url
        .is_some_and(|endpoint| !endpoint.trim().is_empty())
    {
        return None;
    }
    if pin.provider.is_some_and(|provider| {
        let provider = provider.trim();
        !provider.is_empty() && !route.provider.eq_ignore_ascii_case(provider)
    }) {
        return None;
    }
    Some(route.model)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const KEY: &str = "sk-test-super-secret-0123456789abcdef";

    fn detect(names: &[(&str, &str)], requested: Option<&str>) -> DetectedKey {
        detected_key_route(PROVIDER_REGISTRY, requested, |name| {
            names
                .iter()
                .find(|(candidate, _)| *candidate == name)
                .map(|(_, secret)| ApiKey::new(*secret))
        })
        .unwrap()
    }

    fn openai_key() -> DetectedKey {
        detect(&[("OPENAI_API_KEY", KEY)], None)
    }

    fn listed(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn fresh_install_does_not_seed_the_former_default_model() {
        let fresh = fresh_install_config();
        assert_eq!(fresh.model, ModelConfig::default());
        assert!(fresh.model.default_model.is_none());
        assert!(fresh.model.provider.is_none());
        assert!(fresh.model.base_url.is_none());
        assert!(!model_route_configured(&fresh.model, None));

        let mut stale = ModelConfig {
            provider: Some("auto".to_owned()),
            default_model: Some(FORMER_CONFIG_DEFAULT_MODEL.to_owned()),
            base_url: Some(FORMER_CONFIG_DEFAULT_BASE_URL.to_owned()),
            ..ModelConfig::default()
        };
        assert!(!model_route_configured(&stale, None));
        clear_former_starter_default(&mut stale);
        assert_eq!(stale.default_model, None);
    }

    #[test]
    fn legacy_smart_model_routing_loads_without_a_structure_issue() {
        let config: SetupConfig = serde_yaml_ng::from_str(
            "model:\n  provider: openrouter\n  default: deepseek/deepseek-v4.1-flash-1017\nsmart_model_routing:\n  enabled: false\n",
        )
        .unwrap();
        assert_eq!(
            config.model.default_model.as_deref(),
            Some("deepseek/deepseek-v4.1-flash-1017")
        );
        assert_eq!(
            config.extra.get(REMOVED_SMART_MODEL_ROUTING_KEY),
            Some(&serde_json::json!({"enabled": false}))
        );
        assert_eq!(unrecognized_root_keys(&config, &[]), Vec::<String>::new());
    }

    #[test]
    fn blank_slate_never_writes_smart_model_routing() {
        let mut fresh = SetupConfig::default();
        apply_blank_slate_minimization(&mut fresh);
        assert!(!fresh.extra.contains_key(REMOVED_SMART_MODEL_ROUTING_KEY));

        let mut legacy = SetupConfig::default();
        legacy.extra.insert(
            REMOVED_SMART_MODEL_ROUTING_KEY.to_owned(),
            serde_json::json!({"enabled": false}),
        );
        apply_blank_slate_minimization(&mut legacy);
        assert!(legacy.extra.contains_key(REMOVED_SMART_MODEL_ROUTING_KEY));
    }

    #[test]
    fn first_run_setup_continues_into_chat_only_when_provider_is_ready() {
        let mut setup_calls = 0;
        let action = first_run_setup_guard(SetupAnswer::Accept, || setup_calls += 1, || true);
        assert_eq!(action, FirstRunAction::StartChat);
        assert_eq!(setup_calls, 1);

        let action = first_run_setup_guard(SetupAnswer::Accept, || setup_calls += 1, || false);
        assert_eq!(action, FirstRunAction::Stop);
        assert_eq!(setup_calls, 2);

        for answer in [SetupAnswer::Decline, SetupAnswer::NonInteractive] {
            assert_eq!(
                first_run_setup_guard(answer, || setup_calls += 1, || true),
                FirstRunAction::ExitFailure
            );
        }
        assert_eq!(setup_calls, 2);
    }

    #[test]
    fn first_setup_offers_every_detected_provider_and_enter_can_accept_it() {
        for (name, provider) in [
            ("OPENROUTER_API_KEY", "openrouter"),
            ("ANTHROPIC_API_KEY", "anthropic"),
            ("OPENAI_API_KEY", "openai-api"),
        ] {
            let key = detect(&[(name, KEY)], None);
            let fresh = fresh_install_config();
            let route = unset_model_route(&fresh.model, Some(&key), &[]).unwrap();
            assert_eq!(route.provider, provider);
            assert!(!is_anthropic_frontier_tier(&route.model));

            let mut accepted = fresh.model;
            set_model(&mut accepted, &route);
            assert_eq!(accepted.provider.as_deref(), Some(provider));
            assert_eq!(accepted.default_model, Some(route.model));
            assert!(model_route_configured(&accepted, None));
        }
    }

    #[test]
    fn provider_discovery_matches_the_silent_default_ranking() {
        let key = detect(&[("DEEPINFRA_API_KEY", KEY)], None);

        let models = listed(&[
            PREFERRED_SILENT_DEFAULT_MODEL,
            "deepseek-ai/DeepSeek-V4-Flash",
        ]);
        let route = key.route(&models).unwrap();
        assert_eq!(route.provider, "deepinfra");
        assert_eq!(route.model, "deepseek-ai/DeepSeek-V4-Flash");

        let models = listed(&[
            "anthropic/claude-sonnet-4-5",
            PREFERRED_SILENT_DEFAULT_MODEL,
        ]);
        assert_eq!(
            key.route(&models).unwrap().model,
            PREFERRED_SILENT_DEFAULT_MODEL
        );

        let models = listed(&[
            "anthropic/claude-opus-4-9",
            "anthropic/claude-fable-5:free",
            "deepseek-ai/DeepSeek-V3.2",
        ]);
        assert_eq!(
            key.route(&models).unwrap().model,
            "deepseek-ai/DeepSeek-V3.2"
        );

        let models = listed(&["anthropic/claude-opus-4-9", "anthropic/claude-fable-5"]);
        assert_eq!(
            key.route(&models).unwrap().model,
            "anthropic/claude-opus-4-9"
        );
        assert!(key.route(&[]).is_none());
        assert!(!is_anthropic_frontier_tier("anthropic/claudette-opus-copy"));
    }

    #[test]
    fn terminal_key_only_start_records_one_model_shared_by_all_readers() {
        let key = openai_key();
        let mut config = fresh_install_config().model;
        let cron_default = unpicked_model(&config, Some(&key), &[], RoutePin::default(), None);
        assert_eq!(cron_default.as_deref(), Some("gpt-4.1-mini"));

        let adopted =
            adopt_key_only_model(&mut config, &LaunchContext::default(), Some(&key), &[]).unwrap();
        assert_eq!(adopted.provider, "openai-api");
        assert_eq!(config.default_model, Some(adopted.model.clone()));
        assert_eq!(config.provider, Some(adopted.provider.clone()));
        assert!(adoption_notice(&adopted).contains("openai-api"));
        assert!(
            adopt_key_only_model(&mut config, &LaunchContext::default(), Some(&key), &[],)
                .is_none()
        );
    }

    #[test]
    fn requested_provider_selects_between_keys_but_is_not_saved() {
        let detected = detect(
            &[("OPENROUTER_API_KEY", KEY), ("DEEPSEEK_API_KEY", KEY)],
            Some("deepseek"),
        );
        assert_eq!(detected.provider().id, "deepseek");
        let launch = LaunchContext {
            requested_provider: Some("deepseek".to_owned()),
            ..LaunchContext::default()
        };
        let mut config = fresh_install_config().model;
        assert!(adopt_key_only_model(&mut config, &launch, Some(&detected), &[]).is_none());
        assert!(config.provider.is_none());
        assert!(config.default_model.is_none());
    }

    #[test]
    fn background_launches_never_persist_a_detected_model() {
        for kind in [
            LaunchKind::Gateway,
            LaunchKind::Cron,
            LaunchKind::Status,
            LaunchKind::Web,
        ] {
            let mut config = fresh_install_config().model;
            let launch = LaunchContext {
                kind,
                ..LaunchContext::default()
            };
            assert!(adopt_key_only_model(&mut config, &launch, Some(&openai_key()), &[]).is_none());
            assert!(config.default_model.is_none());
        }
    }

    #[test]
    fn launches_naming_a_route_or_environment_model_save_nothing() {
        let launches = [
            LaunchContext {
                provider: Some("deepseek".to_owned()),
                ..LaunchContext::default()
            },
            LaunchContext {
                model: Some("gpt-4.1-mini".to_owned()),
                ..LaunchContext::default()
            },
            LaunchContext {
                base_url: Some("http://127.0.0.1:9/v1".to_owned()),
                ..LaunchContext::default()
            },
            LaunchContext {
                api_key: Some(ApiKey::new(KEY)),
                ..LaunchContext::default()
            },
            LaunchContext {
                environment_model: Some("gpt-4.1-mini".to_owned()),
                ..LaunchContext::default()
            },
        ];
        for launch in launches {
            let mut config = fresh_install_config().model;
            assert!(adopt_key_only_model(&mut config, &launch, Some(&openai_key()), &[]).is_none());
            assert!(config.default_model.is_none());
        }
    }

    #[test]
    fn detected_key_is_never_saved_beside_another_routes_endpoint() {
        let key = detect(&[("DEEPSEEK_API_KEY", KEY)], None);
        let own_server = ModelConfig {
            provider: Some("auto".to_owned()),
            base_url: Some("http://127.0.0.1:9/v1".to_owned()),
            ..ModelConfig::default()
        };
        assert!(unset_model_route(&own_server, Some(&key), &[]).is_none());
        let mut unmodified = own_server.clone();
        assert!(
            adopt_key_only_model(&mut unmodified, &LaunchContext::default(), Some(&key), &[],)
                .is_none()
        );
        assert_eq!(unmodified, own_server);

        let mut stale = ModelConfig {
            base_url: Some(FORMER_CONFIG_DEFAULT_BASE_URL.to_owned()),
            api_key: Some(ApiKey::new("old-route-secret")),
            api_mode: Some("codex_responses".to_owned()),
            ..ModelConfig::default()
        };
        for key in ["api", "key_env", "api_key_env"] {
            stale
                .extra
                .insert(key.to_owned(), Value::String("stale".to_owned()));
        }
        stale
            .extra
            .insert("unrelated".to_owned(), Value::Bool(true));
        let route = key.route(&[]).unwrap();
        set_model(&mut stale, &route);
        assert_eq!(stale.provider.as_deref(), Some("deepseek"));
        assert_eq!(stale.default_model.as_deref(), Some("deepseek-chat"));
        assert!(stale.base_url.is_none());
        assert!(stale.api_key.is_none());
        assert!(stale.api_mode.is_none());
        for key in ["api", "key_env", "api_key_env"] {
            assert!(!stale.extra.contains_key(key));
        }
        assert_eq!(stale.extra.get("unrelated"), Some(&Value::Bool(true)));
    }

    #[test]
    fn configured_routes_are_recognized_without_an_environment_key() {
        for model in [
            ModelConfig {
                provider: Some("custom".to_owned()),
                base_url: Some("http://127.0.0.1:9/v1".to_owned()),
                default_model: Some("m".to_owned()),
                ..ModelConfig::default()
            },
            ModelConfig {
                provider: Some("bedrock".to_owned()),
                default_model: Some("m".to_owned()),
                ..ModelConfig::default()
            },
        ] {
            assert!(model_route_configured(&model, None));
        }
        let stale = ModelConfig {
            provider: Some("auto".to_owned()),
            base_url: Some(FORMER_CONFIG_DEFAULT_BASE_URL.to_owned()),
            default_model: Some(FORMER_CONFIG_DEFAULT_MODEL.to_owned()),
            ..ModelConfig::default()
        };
        assert!(!model_route_configured(&stale, None));
    }

    #[test]
    fn jobs_pinned_to_foreign_routes_get_no_detected_model() {
        let key = detect(&[("DEEPSEEK_API_KEY", KEY)], None);
        let config = fresh_install_config().model;
        let same = RoutePin {
            provider: Some("deepseek"),
            base_url: None,
        };
        assert_eq!(
            unpicked_model(&config, Some(&key), &[], same, None).as_deref(),
            Some("deepseek-chat")
        );
        for pin in [
            RoutePin {
                provider: Some("xai"),
                base_url: None,
            },
            RoutePin {
                provider: Some("deepseek"),
                base_url: Some("http://127.0.0.1:9/v1"),
            },
        ] {
            assert!(unpicked_model(&config, Some(&key), &[], pin, None).is_none());
        }
    }

    #[test]
    fn debug_output_redacts_every_wrapped_api_key() {
        let detected = openai_key();
        let launch = LaunchContext {
            api_key: Some(ApiKey::new(KEY)),
            ..LaunchContext::default()
        };
        let config = ModelConfig {
            api_key: Some(ApiKey::new(KEY)),
            ..ModelConfig::default()
        };
        for rendered in [
            format!("{:?}", ApiKey::new(KEY)),
            format!("{detected:?}"),
            format!("{launch:?}"),
            format!("{config:?}"),
        ] {
            assert!(!rendered.contains(KEY), "{rendered}");
            assert!(rendered.contains("REDACTED"), "{rendered}");
        }
        assert_eq!(detected.api_key.expose_secret(), KEY);
    }
}
