//! Idle context-window resolution, `/model` route rehydration, and switch keys.
//!
//! This module ports the pure routing decisions from upstream
//! `gateway/session_tui_reads.py` and `gateway/slash_commands_model.py`:
//!
//! - An idle chat keeps the context window its last turn actually resolved for
//!   this model on this endpoint, including Codex accounts and a managed local
//!   llama.cpp/Ollama-style server whose address is runtime state.
//! - A `base_url` or proxy override never inherits the previous endpoint's
//!   saved window; an explicit configured `context_length` always wins.
//! - Bare `/model` rehydrates a persisted session pick read-only so it names
//!   the model the next reply runs on without renewing a login.
//! - A `/model` switch resolves the current endpoint's own key and never
//!   carries a previous route's key onto a different address.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hermes_core::{HermesConfig, HermesHome, SessionMetadata};
use hmac::{Hmac, Mac};
use serde_json::{Map, Value};
use sha2::Sha256;

/// Model-config key saving the route a turn actually ran.
pub const CONTEXT_ROUTE_MODEL_CONFIG_KEY: &str = "_context_route";

/// Model-config key saving the gateway runtime route beside a turn.
pub const GATEWAY_RUNTIME_MODEL_CONFIG_KEY: &str = "gateway_runtime";

/// Native Codex provider identifier.
pub const OPENAI_CODEX_PROVIDER: &str = "openai-codex";

/// Default native Codex backend address.
pub const CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api/codex";

/// Placeholder a route resolver returns when no credential exists yet.
pub const NO_KEY_PLACEHOLDER: &str = "NO_KEY";

/// Built-in offline context window for a standard Codex chat.
pub const STANDARD_CODEX_CONTEXT_WINDOW: u64 = 272_000;

/// Accepted local-server provider aliases.
pub const LLAMACPP_ALIASES: [&str; 3] = ["llamacpp", "llama.cpp", "llama-cpp"];

/// Maximum bytes read from one raw config YAML file for read-only route data.
const MAX_RAW_CONFIG_BYTES: u64 = 4 * 1024 * 1024;

/// Resolved endpoint key and address for a custom endpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EndpointRuntime {
    /// Credential the endpoint resolver returned, or empty/placeholder.
    pub api_key: String,
    /// Endpoint address the resolver selected.
    pub base_url: String,
}

/// A configured provider route (provider, model, and endpoint address).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfiguredRoute {
    /// Provider slug the route resolves to.
    pub provider: String,
    /// Bundled or configured model for the route.
    pub model: String,
    /// Endpoint address the route calls.
    pub base_url: String,
}

/// The chat's model pick, live or rehydrated from storage.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelPick {
    /// Chosen model identifier.
    pub model: String,
    /// Chosen provider slug (empty means the default provider).
    pub provider: String,
    /// Chosen endpoint address (empty falls back to the configured route).
    pub base_url: String,
    /// Live credential when this pick was made on one.
    pub api_key: String,
}

/// Resolver callbacks used while rehydrating a saved pick read-only.
#[derive(Clone, Copy)]
pub struct ModelPickResolvers<'a> {
    /// Whether a configured provider/endpoint no longer exists.
    pub provider_is_gone: &'a dyn Fn(&str, Option<&str>) -> bool,
    /// Read-only configured route lookup for one provider (no login refresh).
    pub configured_route: &'a dyn Fn(&str) -> Option<ConfiguredRoute>,
    /// Whether `base_url` belongs to a foreign provider endpoint (drop it).
    pub is_foreign_provider_endpoint: &'a dyn Fn(&str, &str) -> bool,
}

/// Current `/model` switch context.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelSwitchContext {
    /// Provider the chat is currently on.
    pub current_provider: String,
    /// Model the chat is currently on.
    pub current_model: String,
    /// Endpoint address the chat is currently on.
    pub current_base_url: String,
    /// Resolved credential for the current endpoint, when one is live.
    pub current_api_key: String,
    /// The route under the chat's own saved pick, exposed as a key lender.
    pub under_pick: (String, String, String),
}

impl ModelSwitchContext {
    /// Apply one route override map.
    ///
    /// A key belongs to the address it came with: the old route's key is never
    /// kept on a new address, and an override without `api_key` clears it.
    pub fn apply_override(&mut self, route: &Value) {
        let Some(object) = route.as_object() else {
            return;
        };
        if let Some(value) = object.get("model").and_then(Value::as_str) {
            value.clone_into(&mut self.current_model);
        }
        if let Some(value) = object.get("provider").and_then(Value::as_str) {
            value.clone_into(&mut self.current_provider);
        }
        if let Some(value) = object.get("base_url").and_then(Value::as_str) {
            value.clone_into(&mut self.current_base_url);
        }
        if let Some(value) = object.get("api_key").and_then(Value::as_str) {
            value.clone_into(&mut self.current_api_key);
        } else {
            self.current_api_key.clear();
        }
    }

    /// Return a copy carrying the current custom endpoint's own key.
    ///
    /// The route itself is read key-free; only a switch that starts asks the
    /// resolver for a key. The saved pick under the chat may lend its key to
    /// the same origin. A built-in provider's key is left to the switch, so no
    /// login is renewed by this read path.
    #[must_use]
    pub fn with_endpoint_key(
        &self,
        lookup: &dyn Fn(&str, &str, &str) -> Option<EndpointRuntime>,
    ) -> Self {
        if !self.current_api_key.is_empty() || !is_custom_endpoint(&self.current_provider) {
            return self.clone();
        }
        let mut key = String::new();
        let candidates = [
            (
                self.current_provider.clone(),
                self.current_model.clone(),
                self.current_base_url.clone(),
            ),
            self.under_pick.clone(),
        ];
        for (provider, model, base_url) in candidates {
            if !same_base_url_origin(&self.current_base_url, &base_url)
                || !is_custom_endpoint(&provider)
            {
                continue;
            }
            let Some(runtime) = lookup(&provider, &model, &base_url) else {
                continue;
            };
            if same_base_url_origin(&self.current_base_url, &runtime.base_url)
                && !runtime.api_key.is_empty()
            {
                key = runtime.api_key;
            }
            if !key.is_empty() && key != NO_KEY_PLACEHOLDER {
                break;
            }
        }
        let mut next = self.clone();
        next.current_api_key = key;
        next
    }
}

/// One parsed `/model` command request.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelCommandRequest {
    /// Requested model target, when one was typed.
    pub target: Option<String>,
    /// Explicit `--provider` target.
    pub explicit_provider: Option<String>,
    /// `--reset` (or a bare `reset`) clears the session pick.
    pub is_reset: bool,
    /// `--refresh` busts caches and revalidates the manifest.
    pub force_refresh: bool,
    /// `--once` applies the switch only to this turn.
    pub once: bool,
    /// `--session` persists the switch for the conversation.
    pub session: bool,
    /// Parse errors, if any.
    pub errors: Vec<String>,
}

impl ModelCommandRequest {
    /// Whether this request is a bare read-only `/model` listing.
    #[must_use]
    pub fn is_listing(&self) -> bool {
        self.target.is_none() && self.explicit_provider.is_none() && !self.is_reset
    }
}

/// Inputs for one idle context-window lookup.
#[derive(Debug, Clone, Copy)]
pub struct IdleLookupInput<'a> {
    /// Profile config value (raw YAML shape or flat serialized shape).
    pub config: &'a Value,
    /// Model whose window is requested.
    pub model: &'a str,
    /// The session's stored `_context_route`/`gateway_runtime` model config.
    pub row_model_config: Option<&'a Value>,
    /// Session creation-request address, when known.
    pub launch_url: Option<&'a str>,
    /// Relevant environment variables (URL overrides only).
    pub env: &'a BTreeMap<String, String>,
    /// Provider alias table (`chatgpt` -> `openai-codex`).
    pub plugin_aliases: &'a BTreeMap<String, String>,
    /// What the resolver returned before any saved-route preference.
    pub resolved_window: u64,
    /// Whether the resolver only guessed the window (custom endpoint offline).
    pub guessed: bool,
    /// Whether the resolver's window was unconfirmed (local server/account).
    pub unconfirmed: bool,
}

/// Default plugin provider aliases relevant to route resolution.
#[must_use]
pub fn default_plugin_aliases() -> BTreeMap<String, String> {
    BTreeMap::from([("chatgpt".to_owned(), OPENAI_CODEX_PROVIDER.to_owned())])
}

/// Compare two base URLs by origin: scheme, host, and effective port.
///
/// Paths and query strings may differ while still naming the same server.
#[must_use]
pub fn same_base_url_origin(left: &str, right: &str) -> bool {
    let Some(left) = url_origin(left) else {
        return false;
    };
    let Some(right) = url_origin(right) else {
        return false;
    };
    left == right
}

/// Whether a provider names a custom/local endpoint rather than a built-in.
#[must_use]
pub fn is_custom_endpoint(provider: &str) -> bool {
    let normalized = provider.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return false;
    }
    normalized == "custom"
        || normalized.starts_with("custom:")
        || matches!(
            normalized.as_str(),
            "lmstudio" | "ollama" | "vllm" | "local" | "llamacpp" | "llama.cpp" | "llama-cpp"
        )
}

/// Whether a provider is the local server Hermes runs or detects.
#[must_use]
pub fn managed_local(provider: &str, config: &Value) -> bool {
    LLAMACPP_ALIASES.contains(&provider.trim().to_ascii_lowercase().as_str())
        && named_entry_url(provider, config).is_none()
}

/// Configured base URL of a named provider entry, if one exists.
#[must_use]
pub fn named_entry_url(provider: &str, config: &Value) -> Option<String> {
    let keys = provider_lookup_keys(provider);
    if let Some(providers) = config.get("providers").and_then(Value::as_object) {
        for key in &keys {
            if let Some(entry) = object_get_ci(providers, key)
                && let Some(url) = entry_url(entry)
            {
                return Some(url);
            }
        }
    }
    if let Some(entries) = config.get("custom_providers").and_then(Value::as_array) {
        for entry in entries.iter().filter_map(Value::as_object) {
            let name = entry
                .get("name")
                .and_then(Value::as_str)
                .map_or_default(str::trim);
            if !name.is_empty()
                && keys
                    .iter()
                    .any(|key| name.eq_ignore_ascii_case(key.as_str()))
                && let Some(url) = entry_map_url(entry)
            {
                return Some(url);
            }
        }
    }
    None
}

/// The configured endpoint runtime of the provider entry matching `provider`
/// or `base_url`.
///
/// Scans the raw profile config's `providers` map and `custom_providers`
/// entries: an entry whose name matches the provider's lookup keys wins, then
/// an entry served at the same base-URL origin. The returned runtime carries
/// that entry's own credential and address, so a `/model` read never borrows
/// a key from a different origin.
#[must_use]
pub fn configured_endpoint_runtime(
    config: Option<&Value>,
    provider: &str,
    base_url: &str,
) -> Option<EndpointRuntime> {
    let config = config?;
    let keys = provider_lookup_keys(provider);
    let mut by_name: Option<EndpointRuntime> = None;
    let mut by_origin: Option<EndpointRuntime> = None;
    if let Some(providers) = config.get("providers").and_then(Value::as_object) {
        for key in &keys {
            if let Some(entry) = object_get_ci(providers, key) {
                consider_endpoint_entry(entry, true, base_url, &mut by_name, &mut by_origin);
            }
        }
        if by_name.is_none() {
            for (name, entry) in providers {
                let name_matches = keys
                    .iter()
                    .any(|key| name.eq_ignore_ascii_case(key.as_str()));
                consider_endpoint_entry(
                    entry,
                    name_matches,
                    base_url,
                    &mut by_name,
                    &mut by_origin,
                );
            }
        }
    }
    if by_name.is_none() {
        for entry in config
            .get("custom_providers")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let name = entry
                .get("name")
                .and_then(Value::as_str)
                .map_or_default(str::trim);
            let name_matches = !name.is_empty()
                && keys
                    .iter()
                    .any(|key| name.eq_ignore_ascii_case(key.as_str()));
            consider_endpoint_entry(entry, name_matches, base_url, &mut by_name, &mut by_origin);
        }
    }
    by_name.or(by_origin)
}

/// The `(api_key, base_url)` one raw provider entry configures.
fn entry_runtime(entry: &Value) -> Option<EndpointRuntime> {
    let object = entry.as_object()?;
    let url = entry_url(entry);
    let key = object
        .get("api_key")
        .or_else(|| object.get("apiKey"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_owned();
    Some(EndpointRuntime {
        api_key: key,
        base_url: url.unwrap_or_default(),
    })
}

/// Weigh one raw provider entry for the endpoint-key lookup.
///
/// A name match fills the by-name slot once; otherwise an entry serving the
/// requested base-URL origin fills the by-origin slot once.
fn consider_endpoint_entry(
    entry: &Value,
    name_matches: bool,
    base_url: &str,
    by_name: &mut Option<EndpointRuntime>,
    by_origin: &mut Option<EndpointRuntime>,
) {
    let Some(runtime) = entry_runtime(entry) else {
        return;
    };
    if name_matches && by_name.is_none() {
        *by_name = Some(runtime);
    } else if by_origin.is_none()
        && !base_url.trim().is_empty()
        && !runtime.base_url.is_empty()
        && same_base_url_origin(base_url, &runtime.base_url)
    {
        *by_origin = Some(runtime);
    }
}

/// Configured context length an entry/model names explicitly.
#[must_use]
pub fn configured_context_length(
    config: &Value,
    _model: &str,
    provider: &str,
    base_url: &str,
) -> Option<u64> {
    let (_, _, _, model_block_length) = model_fields(config);
    if let Some(length) = model_block_length {
        return Some(length);
    }
    let keys = provider_lookup_keys(provider);
    if let Some(providers) = config.get("providers").and_then(Value::as_object) {
        for key in &keys {
            if let Some(entry) = object_get_ci(providers, key)
                && let Some(length) = positive_u64(entry.get("context_length"))
            {
                return Some(length);
            }
        }
    }
    if let Some(entries) = config.get("custom_providers").and_then(Value::as_array) {
        for entry in entries.iter().filter_map(Value::as_object) {
            let name = entry
                .get("name")
                .and_then(Value::as_str)
                .map_or_default(str::trim);
            let entry_url = entry_map_url(entry);
            let same_name = !name.is_empty()
                && keys
                    .iter()
                    .any(|key| name.eq_ignore_ascii_case(key.as_str()));
            let same_url = entry_url
                .as_deref()
                .is_some_and(|url| !base_url.is_empty() && trim_slash(url) == trim_slash(base_url));
            if (same_name || same_url)
                && let Some(length) = positive_u64(entry.get("context_length"))
            {
                return Some(length);
            }
        }
    }
    None
}

/// The provider a turn records for a configured alias.
#[must_use]
pub fn turn_provider(
    provider: &str,
    config: &Value,
    plugin_aliases: &BTreeMap<String, String>,
) -> String {
    let normalized = provider.trim().to_ascii_lowercase();
    let name = plugin_aliases
        .get(&normalized)
        .cloned()
        .unwrap_or_else(|| "custom".to_owned());
    if name == "custom" || named_entry_url(provider, config).is_some() {
        provider.to_owned()
    } else {
        name
    }
}

/// The endpoint address provider config resolves to right now.
#[must_use]
pub fn configured_url(
    config: &Value,
    provider: &str,
    launch_url: Option<&str>,
    env: &BTreeMap<String, String>,
) -> String {
    if let Some(launch) = launch_url.map(str::trim).filter(|url| !url.is_empty()) {
        return trim_slash(launch).to_owned();
    }
    if let Some(named) = named_entry_url(provider, config) {
        return trim_slash(&named).to_owned();
    }
    let normalized = provider.trim().to_ascii_lowercase();
    let (_, _, model_base_url, _) = model_fields(config);
    if normalized == OPENAI_CODEX_PROVIDER {
        if let Some(url) = env_nonempty(env, "HERMES_CODEX_BASE_URL") {
            return trim_slash(url).to_owned();
        }
        if !model_base_url.is_empty() {
            return trim_slash(&model_base_url).to_owned();
        }
        return CODEX_BASE_URL.to_owned();
    }
    let env_vars = [
        "CUSTOM_BASE_URL",
        "OPENROUTER_BASE_URL",
        "OPENAI_BASE_URL",
        "LM_BASE_URL",
        "OLLAMA_BASE_URL",
    ];
    for name in env_vars {
        if let Some(url) = env_nonempty(env, name) {
            return trim_slash(url).to_owned();
        }
    }
    if !model_base_url.is_empty() {
        return trim_slash(&model_base_url).to_owned();
    }
    provider_default_url(&normalized)
        .unwrap_or_default()
        .to_owned()
}

/// The window a session last resolved for this model on this endpoint.
#[must_use]
pub fn saved_context_window(
    row_model_config: Option<&Value>,
    model: &str,
    configured_url: &str,
    provider: &str,
) -> u64 {
    let Some(ran) = row_model_config
        .and_then(|row| row.get(CONTEXT_ROUTE_MODEL_CONFIG_KEY))
        .and_then(Value::as_object)
    else {
        return 0;
    };
    let window = positive_u64(ran.get("context_length")).unwrap_or(0);
    let saved_url = ran
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let saved_provider = ran
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim();
    let requested_provider = ran
        .get("requested_provider")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim();
    let runtime_provider =
        gateway_runtime(row_model_config).map_or_default(|(provider, _)| provider);
    // A persisted route restores its window only onto the provider the turn
    // actually ran it for: two different providers can share a model name and
    // an empty URL (a managed-local turn saves no address), and one
    // provider's saved window must never leak onto the other. Named-entry
    // routes pass an empty `provider` and keep matching on the URL and model
    // alone.
    if !provider.trim().is_empty() {
        let requested = provider.trim();
        let provider_matches = |candidate: &str| {
            !candidate.trim().is_empty() && candidate.trim().eq_ignore_ascii_case(requested)
        };
        if !provider_matches(saved_provider)
            && !provider_matches(requested_provider)
            && !provider_matches(runtime_provider.trim())
        {
            return 0;
        }
    }
    // A managed-local turn saves an empty `base_url` and names the live
    // server beside the row instead, so the runtime endpoint stands in for
    // the saved one; two empty endpoints still match on the persisted
    // `(provider, model)` route so its saved window restores.
    let runtime_url = gateway_runtime(row_model_config).map_or_default(|(_, base_url)| base_url);
    let effective_saved_url = if saved_url.trim().is_empty() {
        runtime_url.as_str()
    } else {
        saved_url
    };
    let same = ran.get("model").and_then(Value::as_str) == Some(model)
        && trim_slash(effective_saved_url) == trim_slash(configured_url);
    if same { window } else { 0 }
}

/// The live provider and endpoint a turn would use for `model`.
#[must_use]
pub fn idle_route(
    config: &Value,
    model: &str,
    row_model_config: Option<&Value>,
    env: &BTreeMap<String, String>,
    plugin_aliases: &BTreeMap<String, String>,
) -> (String, String) {
    let (_, configured_provider, model_base_url, _) = model_fields(config);
    let provider = turn_provider(&configured_provider, config, plugin_aliases);
    let ran = row_model_config
        .and_then(|row| row.get(CONTEXT_ROUTE_MODEL_CONFIG_KEY))
        .and_then(Value::as_object);
    let held = gateway_runtime(row_model_config);
    if let Some(ran) = ran {
        let configured_ran_url = ran
            .get("base_url")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let ran_base_url = if configured_ran_url.is_empty() {
            held.as_ref().map_or("", |runtime| runtime.1.as_str())
        } else {
            configured_ran_url
        };
        let ran_provider = ran
            .get("provider")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let same_model = ran.get("model").and_then(Value::as_str) == Some(model);
        let same_provider =
            ran_provider.is_empty() || ran_provider.eq_ignore_ascii_case(provider.as_str());
        if !ran_base_url.is_empty() && same_model && same_provider {
            return (
                if provider.is_empty() {
                    ran_provider.to_owned()
                } else {
                    provider.clone()
                },
                ran_base_url.to_owned(),
            );
        }
    }
    if managed_local(&provider, config) {
        let held = gateway_runtime(row_model_config);
        let requested = ran
            .and_then(|ran| ran.get("requested_provider"))
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
            .or_else(|| held.as_ref().map(|runtime| runtime.0.as_str()))
            .unwrap_or_default()
            .to_owned();
        let ran_base_url = ran
            .and_then(|ran| ran.get("base_url"))
            .and_then(Value::as_str)
            .filter(|url| !url.trim().is_empty())
            .or_else(|| held.as_ref().map(|runtime| runtime.1.as_str()))
            .unwrap_or_default();
        let held_url = held.as_ref().map_or_default(|runtime| runtime.1.as_str());
        let configured_here = if model_base_url.is_empty() {
            ran_base_url
        } else {
            model_base_url.as_str()
        };
        let same_model =
            ran.and_then(|ran| ran.get("model")).and_then(Value::as_str) == Some(model);
        if !ran_base_url.is_empty()
            && held_url == ran_base_url
            && same_model
            && managed_local(&requested, config)
            && trim_slash(configured_here) == trim_slash(ran_base_url)
        {
            return (provider, ran_base_url.to_owned());
        }
    }
    let base_url = if model_base_url.is_empty() {
        configured_url(config, &provider, None, env)
    } else {
        trim_slash(&model_base_url).to_owned()
    };
    (provider, base_url)
}

/// Resolve the idle context window for one model.
///
/// An explicit `context_length` setting wins. Otherwise, when the offline
/// resolver only guessed or left the window unconfirmed, a matching saved
/// route decides; a guessed window with no match reads `0` instead of a hosted
/// model's number.
#[must_use]
pub fn idle_lookup(input: &IdleLookupInput<'_>) -> u64 {
    let (provider, base_url) = idle_route(
        input.config,
        input.model,
        input.row_model_config,
        input.env,
        input.plugin_aliases,
    );
    let local = managed_local(&provider, input.config);
    let pinned = configured_context_length(input.config, input.model, &provider, &base_url);
    if let Some(pinned) = pinned {
        return pinned;
    }
    if !input.guessed && !input.unconfirmed {
        return input.resolved_window;
    }
    let now = if local {
        base_url
    } else {
        configured_url(input.config, &provider, input.launch_url, input.env)
    };
    let native = if named_entry_url(&provider, input.config).is_some() {
        ""
    } else {
        provider.as_str()
    };
    let saved = saved_context_window(input.row_model_config, input.model, &now, native);
    if saved > 0 {
        saved
    } else if input.guessed {
        0
    } else {
        input.resolved_window
    }
}

/// Parse `/model` arguments with the minimal canonical flag surface.
#[must_use]
pub fn parse_model_switch_args(args: &str) -> ModelCommandRequest {
    let mut request = ModelCommandRequest::default();
    let mut tokens = args.split_whitespace().peekable();
    while let Some(token) = tokens.next() {
        match token {
            "--reset" => request.is_reset = true,
            "--refresh" | "--force-refresh" => request.force_refresh = true,
            "--once" => request.once = true,
            "--session" => request.session = true,
            "--provider" => {
                if let Some(provider) = tokens.next() {
                    request.explicit_provider = Some(provider.to_owned());
                } else {
                    request
                        .errors
                        .push("--provider requires a provider name".to_owned());
                }
            }
            _ if token.starts_with("--provider=") => {
                let provider = token.trim_start_matches("--provider=").trim();
                if provider.is_empty() {
                    request
                        .errors
                        .push("--provider requires a provider name".to_owned());
                } else {
                    request.explicit_provider = Some(provider.to_owned());
                }
            }
            "reset" if request.target.is_none() => request.is_reset = true,
            _ if token.starts_with("--") => {
                request.errors.push(format!("unknown option {token}"));
            }
            _ => {
                if request.target.is_none() {
                    request.target = Some(token.to_owned());
                } else {
                    request.errors.push(format!("unexpected argument {token}"));
                }
            }
        }
    }
    request
}

/// Rehydrate the chat's own model pick without activating it or renewing a login.
#[must_use]
pub fn chosen_model_pick(pick: Option<&Value>, resolvers: &ModelPickResolvers<'_>) -> ModelPick {
    let Some(object) = pick.and_then(Value::as_object) else {
        return ModelPick::default();
    };
    let text = |key: &str| {
        object
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned()
    };
    let mut rehydrated = ModelPick {
        model: text("model"),
        provider: text("provider"),
        base_url: text("base_url"),
        api_key: text("api_key"),
    };
    if !rehydrated.api_key.is_empty() {
        return rehydrated;
    }
    if !rehydrated.base_url.is_empty()
        && (resolvers.is_foreign_provider_endpoint)(&rehydrated.provider, &rehydrated.base_url)
    {
        rehydrated.base_url.clear();
    }
    if rehydrated.provider.is_empty() {
        return if rehydrated.model.is_empty() {
            ModelPick::default()
        } else {
            ModelPick {
                model: rehydrated.model,
                ..ModelPick::default()
            }
        };
    }
    if (resolvers.provider_is_gone)(
        &rehydrated.provider,
        (!rehydrated.base_url.is_empty()).then_some(rehydrated.base_url.as_str()),
    ) {
        return ModelPick::default();
    }
    if rehydrated.base_url.is_empty()
        && let Some(route) = (resolvers.configured_route)(&rehydrated.provider)
    {
        rehydrated.base_url = route.base_url;
    }
    rehydrated
}

/// Lay a channel override's route over the configured model, key-free.
#[must_use]
pub fn channel_route(
    channel_override: Option<&Value>,
    base_model: &str,
    configured_route: &dyn Fn(&str) -> Option<ConfiguredRoute>,
) -> ModelPick {
    let mut model = base_model.to_owned();
    let mut provider = String::new();
    let mut base_url = String::new();
    if let Some(channel) = channel_override.and_then(Value::as_object) {
        let channel_model = channel
            .get("model")
            .and_then(Value::as_str)
            .map_or_default(str::trim);
        let channel_provider = channel
            .get("provider")
            .and_then(Value::as_str)
            .map_or_default(str::trim);
        if !channel_model.is_empty() {
            channel_model.clone_into(&mut model);
        }
        if !channel_provider.is_empty() {
            let route = configured_route(channel_provider);
            let resolved_provider = route
                .as_ref()
                .map(|route| route.provider.clone())
                .filter(|provider| !provider.is_empty())
                .unwrap_or_else(|| channel_provider.to_owned());
            if channel_model.is_empty()
                && let Some(route) = route.as_ref()
                && !route.model.is_empty()
            {
                route.model.clone_into(&mut model);
            }
            provider = resolved_provider;
            base_url = route.map_or_default(|route| route.base_url);
        }
    }
    ModelPick {
        model,
        provider,
        base_url,
        api_key: String::new(),
    }
}

/// Resolve the idle context window for one stored session (live gateway path).
///
/// Prefers raw YAML when a profile home is attached (so nested
/// `model.context_length` survives), falling back to the serialized typed
/// config. The stored session contributes its model/provider route when no
/// saved route exists, and a persisted route record (the session metadata a
/// finished turn wrote) contributes its real endpoint and context window.
#[must_use]
pub fn session_context_max(
    home: Option<&HermesHome>,
    typed_config: Option<&HermesConfig>,
    metadata: &SessionMetadata,
    stored_route: Option<&Value>,
) -> u64 {
    let config_value = raw_config_json(home)
        .or_else(|| typed_config.and_then(|config| serde_json::to_value(config).ok()));
    let Some(config) = config_value else {
        return 0;
    };
    let env = process_env_map();
    let aliases = default_plugin_aliases();
    let row = merged_session_route(metadata, stored_route);
    let provider = session_turn_provider(&metadata.provider, &metadata.model, &config, &aliases);
    let resolved_window = if provider.eq_ignore_ascii_case(OPENAI_CODEX_PROVIDER) {
        STANDARD_CODEX_CONTEXT_WINDOW
    } else {
        0
    };
    let unconfirmed =
        provider.eq_ignore_ascii_case(OPENAI_CODEX_PROVIDER) || managed_local(&provider, &config);
    let input = IdleLookupInput {
        config: &config,
        model: &metadata.model,
        row_model_config: Some(&row),
        launch_url: None,
        env: &env,
        plugin_aliases: &aliases,
        resolved_window,
        guessed: false,
        unconfirmed,
    };
    idle_lookup(&input)
}

/// Merge the session row's own route with a persisted route record.
///
/// The persisted record wins per key: it names what the last turn actually
/// resolved, including its endpoint and context window. Keys the record does
/// not carry keep the session row's values.
fn merged_session_route(metadata: &SessionMetadata, stored_route: Option<&Value>) -> Value {
    let mut row = session_route_value(metadata);
    let Some(stored_route) = stored_route.and_then(Value::as_object) else {
        return row;
    };
    if let Some(stored_ran) = stored_route
        .get(CONTEXT_ROUTE_MODEL_CONFIG_KEY)
        .and_then(Value::as_object)
        && let Some(row_ran) = row
            .get_mut(CONTEXT_ROUTE_MODEL_CONFIG_KEY)
            .and_then(Value::as_object_mut)
    {
        for (key, value) in stored_ran {
            row_ran.insert(key.clone(), value.clone());
        }
    }
    if let Some(requested_provider) = stored_route
        .get("requested_provider")
        .and_then(Value::as_str)
        && let Some(row_ran) = row
            .get_mut(CONTEXT_ROUTE_MODEL_CONFIG_KEY)
            .and_then(Value::as_object_mut)
    {
        row_ran.insert(
            "requested_provider".to_owned(),
            Value::String(requested_provider.to_owned()),
        );
    }
    if let Some(runtime) = stored_route.get(GATEWAY_RUNTIME_MODEL_CONFIG_KEY)
        && let Some(row) = row.as_object_mut()
    {
        row.insert(GATEWAY_RUNTIME_MODEL_CONFIG_KEY.to_owned(), runtime.clone());
    }
    row
}

fn session_route_value(metadata: &SessionMetadata) -> Value {
    let mut ran = Map::new();
    ran.insert("model".to_owned(), Value::String(metadata.model.clone()));
    ran.insert(
        "provider".to_owned(),
        Value::String(metadata.provider.clone()),
    );
    let mut row = Map::new();
    row.insert(
        CONTEXT_ROUTE_MODEL_CONFIG_KEY.to_owned(),
        Value::Object(ran),
    );
    Value::Object(row)
}

fn session_turn_provider(
    provider: &str,
    _model: &str,
    config: &Value,
    plugin_aliases: &BTreeMap<String, String>,
) -> String {
    if provider.trim().is_empty() {
        let (_, configured, _, _) = model_fields(config);
        turn_provider(&configured, config, plugin_aliases)
    } else {
        turn_provider(provider, config, plugin_aliases)
    }
}

/// Read a profile's raw `config.yaml` as JSON for read-only nested provider
/// keys that the typed config does not retain.
#[must_use]
pub fn raw_config_json(home: Option<&HermesHome>) -> Option<Value> {
    let home = home?;
    let path = home.config_file();
    read_bounded_regular(&path)?;
    let raw = std::fs::read_to_string(&path).ok()?;
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    serde_yaml_ng::from_str::<Value>(raw).ok()
}

fn read_bounded_regular(path: &Path) -> Option<()> {
    let metadata = std::fs::symlink_metadata(path).ok()?;
    if !metadata.file_type().is_file() || metadata.len() > MAX_RAW_CONFIG_BYTES {
        return None;
    }
    Some(())
}

/// Environment variables relevant to route resolution (URLs only).
#[must_use]
pub fn process_env_map() -> BTreeMap<String, String> {
    const NAMES: [&str; 6] = [
        "HERMES_CODEX_BASE_URL",
        "CUSTOM_BASE_URL",
        "OPENROUTER_BASE_URL",
        "OPENAI_BASE_URL",
        "LM_BASE_URL",
        "OLLAMA_BASE_URL",
    ];
    let mut env = BTreeMap::new();
    for name in NAMES {
        if let Ok(value) = std::env::var(name)
            && !value.trim().is_empty()
        {
            env.insert(name.to_owned(), value);
        }
    }
    env
}

fn gateway_runtime(row_model_config: Option<&Value>) -> Option<(String, String)> {
    let row = row_model_config?;
    let runtime = row
        .get(GATEWAY_RUNTIME_MODEL_CONFIG_KEY)
        .or_else(|| row.get("_gateway_runtime"))
        .and_then(Value::as_object)?;
    let provider = runtime
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let base_url = runtime
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    Some((provider, base_url))
}

fn model_fields(config: &Value) -> (String, String, String, Option<u64>) {
    if let Some(block) = config.get("model").and_then(Value::as_object) {
        let model = block
            .get("default")
            .or_else(|| block.get("model"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let provider = block
            .get("provider")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let base_url = block
            .get("base_url")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let context_length = positive_u64(block.get("context_length"));
        return (model, provider, base_url, context_length);
    }
    let model = config
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let provider = config
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let base_url = config
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let nested = config.get("agent").and_then(Value::as_object);
    let context_length = nested.and_then(|agent| positive_u64(agent.get("context_length")));
    (model, provider, base_url, context_length)
}

fn provider_lookup_keys(provider: &str) -> Vec<String> {
    let trimmed = provider.trim();
    let mut keys = Vec::new();
    if !trimmed.is_empty() {
        keys.push(trimmed.to_owned());
        if let Some(stripped) = trimmed.strip_prefix("custom:")
            && !stripped.is_empty()
        {
            keys.push(stripped.to_owned());
        }
    }
    keys
}

fn object_get_ci<'a>(map: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    map.get(key).or_else(|| {
        map.iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(key))
            .map(|(_, value)| value)
    })
}

/// Configured base URL of one raw provider entry map.
///
/// Reads `base_url`, `api_base`, `url`, or `api` directly from the map, so
/// `custom_providers` array entries (already `Map<String, Value>`) need no
/// re-wrap into a `Value`.
fn entry_map_url(entry: &Map<String, Value>) -> Option<String> {
    let url = entry
        .get("base_url")
        .or_else(|| entry.get("api_base"))
        .or_else(|| entry.get("url"))
        .or_else(|| entry.get("api"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|url| !url.is_empty())?;
    Some(trim_slash(url).to_owned())
}

fn entry_url(entry: &Value) -> Option<String> {
    entry_map_url(entry.as_object()?)
}

fn provider_default_url(provider: &str) -> Option<&'static str> {
    match provider {
        "openai" => Some("https://api.openai.com/v1"),
        "anthropic" => Some("https://api.anthropic.com/v1"),
        "openrouter" => Some("https://openrouter.ai/api/v1"),
        "deepseek" => Some("https://api.deepseek.com/v1"),
        "nous" => Some("https://inference-api.nousresearch.com/v1"),
        _ => None,
    }
}

fn positive_u64(value: Option<&Value>) -> Option<u64> {
    let value = value?;
    if let Some(number) = value.as_u64() {
        return (number > 0).then_some(number);
    }
    let signed = value.as_i64()?;
    if signed <= 0 {
        return None;
    }
    u64::try_from(signed).ok()
}

fn env_nonempty<'a>(env: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    env.get(key)
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
}

fn trim_slash(url: &str) -> &str {
    url.trim().trim_end_matches('/')
}

fn url_origin(raw: &str) -> Option<(String, String, Option<u16>)> {
    let trimmed = raw.trim();
    let (scheme, rest) = trimmed.split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    if scheme.is_empty() || rest.is_empty() {
        return None;
    }
    let authority = rest
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default()
        .rsplit('@')
        .next()
        .unwrap_or_default();
    if authority.is_empty() {
        return None;
    }
    let (host, port_text) = if let Some(stripped) = authority.strip_prefix('[') {
        let end = stripped.find(']')?;
        let host = stripped.get(..end)?.to_ascii_lowercase();
        let after = stripped.get(end.saturating_add(1)..).unwrap_or_default();
        let port = if after.is_empty() {
            ""
        } else {
            after.strip_prefix(':')?
        };
        (host, port)
    } else if let Some((host, port)) = authority.rsplit_once(':') {
        if host.contains(':') {
            return None;
        }
        (host.to_ascii_lowercase(), port)
    } else {
        (authority.to_ascii_lowercase(), "")
    };
    if host.is_empty() {
        return None;
    }
    let port = if port_text.is_empty() {
        default_port(&scheme)
    } else {
        Some(port_text.parse::<u16>().ok()?)
    };
    Some((scheme, host, port))
}

fn default_port(scheme: &str) -> Option<u16> {
    match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }
}

type HmacSha256 = Hmac<Sha256>;

/// JSON field carrying the redacted fallback-provider key token.
pub const FALLBACK_KEY_ID_FIELD: &str = "_fallback_key_id";

/// Length of one redacted credential preview (`abcd...wxyz`).
const CREDENTIAL_PREVIEW_LEN: usize = 11;

/// Masked preview used for credentials too short to split.
const SHORT_CREDENTIAL_PREVIEW: &str = "****...****";

/// HMAC-SHA256 row token binding a stored key to one route row.
///
/// The token is the first 24 lowercase hex characters of
/// `HMAC-SHA256(secret, "{route_name}\0{index}\0{raw_identity}")`, so it is
/// stable across GET/PUT round-trips yet bound to the route, the row
/// position, and the exact stored identity.
#[must_use]
pub fn compute_fallback_key_token(
    secret: &[u8; 32],
    route_name: &str,
    index: usize,
    raw_identity: &str,
) -> String {
    let Ok(mut mac) = HmacSha256::new_from_slice(secret) else {
        return String::new();
    };
    mac.update(format!("{route_name}\0{index}\0{raw_identity}").as_bytes());
    let encoded = hex::encode(mac.finalize().into_bytes());
    encoded.get(..24).unwrap_or_default().to_owned()
}

/// Constant-time equality for two same-length ASCII token strings.
fn constant_time_eq(left: &str, right: &str) -> bool {
    let left = left.as_bytes();
    let right = right.as_bytes();
    if left.len() != right.len() {
        return false;
    }
    left.iter()
        .zip(right.iter())
        .fold(0_u8, |diff, (a, b)| diff | (a ^ b))
        == 0
}

/// Deterministic masked preview of one credential, or `None` when empty.
///
/// Long credentials keep only their first and last four characters around a
/// literal `...`; shorter ones collapse to `****...****`. The full secret is
/// never exposed.
#[must_use]
pub fn redact_credential_preview(raw_key: &str) -> Option<String> {
    let trimmed = raw_key.trim();
    if trimmed.is_empty() {
        return None;
    }
    let char_count = trimmed.chars().count();
    if char_count > 8 {
        let head: String = trimmed.chars().take(4).collect();
        let tail: String = trimmed.chars().skip(char_count - 4).collect();
        Some(format!("{head}...{tail}"))
    } else {
        Some(SHORT_CREDENTIAL_PREVIEW.to_owned())
    }
}

/// Whether a value is one of the masked previews this module produces.
#[must_use]
pub fn is_redacted_credential_preview(val: &str) -> bool {
    let trimmed = val.trim();
    let separator = trimmed
        .char_indices()
        .nth(4)
        .zip(trimmed.char_indices().nth(7))
        .and_then(|((start, _), (end, _))| trimmed.get(start..end));
    trimmed == SHORT_CREDENTIAL_PREVIEW
        || (trimmed.chars().count() == CREDENTIAL_PREVIEW_LEN && separator == Some("..."))
}

/// The non-empty trimmed `api_key` string of one fallback row, if any.
fn fallback_row_api_key(row: &Value) -> Option<&str> {
    row.get("api_key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|key| !key.is_empty())
}

/// Whether one fallback row is a valid single provider mapping.
fn fallback_entry_is_valid_mapping(row: &Value) -> bool {
    let provider = row
        .get("provider")
        .and_then(Value::as_str)
        .map_or_default(str::trim);
    let model = row
        .get("model")
        .and_then(Value::as_str)
        .map_or_default(str::trim);
    !provider.is_empty() && !model.is_empty()
}

/// The normalized `(provider, base_url)` endpoint one fallback row names.
///
/// `custom:foo` matches `foo`; `base_url` is trimmed, has trailing `/`
/// stripped, and both sides are lowercased.
fn normalized_fallback_endpoint(row: &Value) -> (String, String) {
    let provider = row
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim();
    let provider = provider.strip_prefix("custom:").unwrap_or(provider);
    let base_url = row
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .trim_end_matches('/');
    (
        provider.trim().to_ascii_lowercase(),
        base_url.to_ascii_lowercase(),
    )
}

/// The raw fallback row aligned with effective row `index`, if any.
fn raw_fallback_row_at(raw: Option<&Value>, index: usize) -> Option<&Value> {
    match raw? {
        Value::Array(items) => items.get(index),
        row @ Value::Object(_) => (index == 0).then_some(row),
        _ => None,
    }
}

/// Rows of one stored fallback value, index-aligned for matching.
fn stored_fallback_rows(value: Option<&Value>) -> Vec<&Value> {
    match value {
        Some(Value::Array(items)) => items.iter().collect(),
        Some(row @ Value::Object(_)) => vec![row],
        _ => Vec::new(),
    }
}

/// The identity one stored candidate row binds its key token to.
///
/// The raw `api_key` wins; without one, a raw row that differs from its
/// effective row (a `${ENV_VAR}` endpoint template) binds over its canonical
/// raw JSON so the template stays attached across model edits.
fn fallback_candidate_identity(raw: Option<&Value>, effective: Option<&Value>) -> Option<String> {
    if let Some(key) = raw.and_then(fallback_row_api_key) {
        return Some(key.to_owned());
    }
    if let Some(raw) = raw
        && Some(raw) != effective
    {
        return serde_json::to_string(raw)
            .ok()
            .filter(|text| !text.is_empty());
    }
    effective.and_then(fallback_row_api_key).map(str::to_owned)
}

/// Redact one fallback row for a GET response.
fn redact_fallback_row(
    secret: &[u8; 32],
    route_name: &str,
    index: usize,
    effective_row: &Value,
    raw_row: Option<&Value>,
) -> Value {
    let mut row = effective_row.clone();
    let Some(object) = row.as_object_mut() else {
        return row;
    };
    object.remove(FALLBACK_KEY_ID_FIELD);
    let raw_key = raw_row.and_then(fallback_row_api_key);
    let effective_key = fallback_row_api_key(effective_row);
    if let Some(key) = raw_key.or(effective_key)
        && let Some(preview) = redact_credential_preview(key)
    {
        object.insert("api_key".to_owned(), Value::String(preview));
    } else if object
        .get("api_key")
        .is_some_and(|value| !value.is_null() && value.as_str().is_none())
    {
        // A non-string `api_key` (number, boolean, array, or object) has no
        // safe preview to keep, so it is masked wholesale: a GET response must
        // never echo a stored non-string value back.
        object.insert(
            "api_key".to_owned(),
            Value::String(SHORT_CREDENTIAL_PREVIEW.to_owned()),
        );
    }
    let identity = match raw_key {
        Some(key) => Some(key.to_owned()),
        None => match raw_row {
            Some(raw) if Some(raw) != Some(effective_row) => serde_json::to_string(raw).ok(),
            _ => effective_key.map(str::to_owned),
        },
    };
    if let Some(identity) = identity {
        object.insert(
            FALLBACK_KEY_ID_FIELD.to_owned(),
            Value::String(compute_fallback_key_token(
                secret, route_name, index, &identity,
            )),
        );
    }
    row
}

/// Redact `fallback_providers` for a `/api/delegation/routing` GET response.
///
/// Supports both an array of rows and a single-mapping object (a valid single
/// mapping normalizes to a one-element array; an incomplete mapping stays an
/// object). Every row loses any client-supplied `_fallback_key_id`, has its
/// `api_key` replaced by a masked preview of the raw (or effective) key, or by
/// the short mask when the stored value is not a string, and gains a fresh
/// `_fallback_key_id` bound to the stored identity.
#[must_use]
pub fn redact_route_fallback_providers(
    secret: &[u8; 32],
    route_name: &str,
    effective_fallbacks: &serde_json::Value,
    raw_fallbacks: Option<&serde_json::Value>,
) -> serde_json::Value {
    match effective_fallbacks {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    redact_fallback_row(
                        secret,
                        route_name,
                        index,
                        row,
                        raw_fallback_row_at(raw_fallbacks, index),
                    )
                })
                .collect(),
        ),
        Value::Object(_) => {
            let raw_row = raw_fallback_row_at(raw_fallbacks, 0);
            if fallback_entry_is_valid_mapping(effective_fallbacks) {
                Value::Array(vec![redact_fallback_row(
                    secret,
                    route_name,
                    0,
                    effective_fallbacks,
                    raw_row,
                )])
            } else {
                redact_fallback_row(secret, route_name, 0, effective_fallbacks, raw_row)
            }
        }
        other => other.clone(),
    }
}

/// Restore raw stored keys and env refs into one submitted fallback row.
///
/// A `_fallback_key_id` row resolves through a constant-time token match
/// within the same normalized `(provider, base_url)` endpoint. A tokenless
/// row carrying a redacted preview resolves only against a single distinct
/// stored key for `(endpoint, preview)`. Rows with no credential pass through
/// with the token stripped.
fn restore_fallback_row(
    secret: &[u8; 32],
    label: &str,
    route_name: &str,
    row: &Map<String, Value>,
    raw_rows: &[&Value],
    effective_rows: &[&Value],
    used: &mut BTreeSet<usize>,
) -> Result<Value, String> {
    let mut object = row.clone();
    let token_value = object.remove(FALLBACK_KEY_ID_FIELD);
    let has_token = token_value.is_some();
    let token_str = token_value.and_then(|value| value.as_str().map(str::to_owned));
    let preview = object
        .get("api_key")
        .and_then(Value::as_str)
        .filter(|key| is_redacted_credential_preview(key))
        .map(str::to_owned);
    let endpoint = normalized_fallback_endpoint(&Value::Object(row.clone()));
    if !has_token {
        if let Some(preview) = preview.as_deref() {
            let (index, key) = resolve_tokenless_fallback_preview(
                label,
                &endpoint,
                preview,
                raw_rows,
                effective_rows,
                used,
            )?;
            object.insert("api_key".to_owned(), Value::String(key));
            if let Some(raw) = raw_rows.get(index).copied() {
                merge_raw_template_fields(&mut object, raw, effective_rows.get(index).copied());
            }
            used.insert(index);
        }
        return Ok(Value::Object(object));
    }
    let Some(token) = token_str.as_deref() else {
        return Err(format!(
            "{label}: fallback provider credential does not match the stored route state"
        ));
    };
    let count = raw_rows.len().max(effective_rows.len());
    for index in 0..count {
        if used.contains(&index) {
            continue;
        }
        let raw = raw_rows.get(index).copied();
        let effective = effective_rows.get(index).copied();
        let endpoint_matches = [raw, effective]
            .into_iter()
            .flatten()
            .any(|candidate| normalized_fallback_endpoint(candidate) == endpoint);
        if !endpoint_matches {
            continue;
        }
        let Some(identity) = fallback_candidate_identity(raw, effective) else {
            continue;
        };
        if !constant_time_eq(
            &compute_fallback_key_token(secret, route_name, index, &identity),
            token,
        ) {
            continue;
        }
        if let Some(preview) = preview.as_deref() {
            let key = raw
                .and_then(fallback_row_api_key)
                .or_else(|| effective.and_then(fallback_row_api_key));
            let Some(key) = key else {
                continue;
            };
            if redact_credential_preview(key).as_deref() != Some(preview) {
                continue;
            }
            object.insert("api_key".to_owned(), Value::String(key.to_owned()));
        }
        if let Some(raw) = raw {
            merge_raw_template_fields(&mut object, raw, effective);
        }
        used.insert(index);
        return Ok(Value::Object(object));
    }
    Err(format!(
        "{label}: fallback provider credential does not match the stored route state"
    ))
}

/// Re-attach raw `${ENV_VAR}` template fields a client left unchanged.
///
/// Fields whose raw and effective values differ (an env-ref template the
/// effective route resolved) are restored from the raw row only when the
/// submitted row still carries either the raw or effective value, so a client's
/// own edits survive while templates stay attached.
fn merge_raw_template_fields(row: &mut Map<String, Value>, raw: &Value, effective: Option<&Value>) {
    let Some(raw_object) = raw.as_object() else {
        return;
    };
    let Some(effective_object) = effective.and_then(Value::as_object) else {
        return;
    };
    for (key, raw_value) in raw_object {
        if key == FALLBACK_KEY_ID_FIELD {
            continue;
        }
        let Some(effective_value) = effective_object.get(key) else {
            continue;
        };
        if effective_value == raw_value {
            continue;
        }
        if row.get(key) == Some(raw_value) || row.get(key) == Some(effective_value) {
            row.insert(key.clone(), raw_value.clone());
        }
    }
}

/// Restore stored keys and env refs into a `/api/delegation/backends/model_map`
/// PUT submission, failing closed.
///
/// Accepts an array of rows or a single-mapping object. An incomplete mapping
/// passes through only when it exactly equals `raw_stored` (so `{}`
/// preserves `{}` only if `raw_stored` was `{}`). An incomplete mapping that
/// carries a `_fallback_key_id` is restored and accepted only when the result
/// reproduces the object-shaped `raw_stored` exactly; anything else is `Err`.
/// Every returned row is stripped of `_fallback_key_id`. A tokenless row with a
/// redacted preview resolves only when exactly one distinct stored key exists
/// for the `(endpoint, preview)` pair; zero or multiple matches are `Err` (a
/// `400` fail-closed refusal). A single restored row equal to an object-shaped
/// `raw_stored` keeps the stored single-mapping dict shape.
pub fn restore_route_fallback_providers(
    secret: &[u8; 32],
    label: &str,
    route_name: &str,
    submitted: &serde_json::Value,
    raw_stored: Option<&serde_json::Value>,
    effective_stored: Option<&serde_json::Value>,
) -> Result<Option<serde_json::Value>, String> {
    if submitted.is_null() {
        return Ok(None);
    }
    let rows: Vec<Value> = match submitted {
        Value::Array(items) => items.clone(),
        Value::Object(map) => {
            if fallback_entry_is_valid_mapping(submitted) {
                vec![submitted.clone()]
            } else if Some(submitted) == raw_stored {
                // An incomplete mapping passes through unchanged only when it
                // exactly equals the stored raw value, with any client token
                // stripped before returning.
                let mut passthrough = submitted.clone();
                if let Some(object) = passthrough.as_object_mut() {
                    object.remove(FALLBACK_KEY_ID_FIELD);
                }
                return Ok(Some(passthrough));
            } else {
                // A GET-rendered single mapping carries its row token and a
                // masked key. It is accepted only when restoring it reproduces
                // the stored object exactly; a partial or forged row would
                // otherwise silently drop stored fields.
                let restored = if map.contains_key(FALLBACK_KEY_ID_FIELD)
                    && raw_stored.is_some_and(Value::is_object)
                {
                    Some(restore_fallback_row(
                        secret,
                        label,
                        route_name,
                        map,
                        &stored_fallback_rows(raw_stored),
                        &stored_fallback_rows(effective_stored),
                        &mut BTreeSet::new(),
                    )?)
                } else {
                    None
                };
                if let Some(restored) = restored
                    && Some(&restored) == raw_stored
                {
                    return Ok(Some(restored));
                }
                return Err(format!(
                    "{label}: fallback_providers mapping is incomplete and does not match the stored route"
                ));
            }
        }
        _ => {
            return Err(format!(
                "{label}: fallback_providers must be an array or a single provider mapping"
            ));
        }
    };
    let raw_rows = stored_fallback_rows(raw_stored);
    let effective_rows = stored_fallback_rows(effective_stored);
    let mut restored = Vec::with_capacity(rows.len());
    let mut used = BTreeSet::new();
    for row in &rows {
        let object = row
            .as_object()
            .ok_or_else(|| format!("{label}: fallback provider entries must be JSON objects"))?;
        restored.push(restore_fallback_row(
            secret,
            label,
            route_name,
            object,
            &raw_rows,
            &effective_rows,
            &mut used,
        )?);
    }
    if restored.len() == 1
        && raw_stored.is_some_and(Value::is_object)
        && Some(&restored[0]) == raw_stored
    {
        Ok(Some(restored.remove(0)))
    } else {
        Ok(Some(Value::Array(restored)))
    }
}

/// Resolve tokenless rows carrying only a redacted preview against stored keys.
///
/// Returns the index and value of the single distinct, unused stored key for
/// the `(endpoint, preview)` pair, or `Err` when zero (forged, moved, consumed,
/// or stale) or multiple distinct stored keys match.
fn resolve_tokenless_fallback_preview(
    label: &str,
    endpoint: &(String, String),
    preview: &str,
    raw_rows: &[&Value],
    effective_rows: &[&Value],
    used: &BTreeSet<usize>,
) -> Result<(usize, String), String> {
    let mut distinct = BTreeMap::new();
    let count = raw_rows.len().max(effective_rows.len());
    for index in 0..count {
        if used.contains(&index) {
            continue;
        }
        let raw = raw_rows.get(index).copied();
        let effective = effective_rows.get(index).copied();
        let endpoint_matches = [raw, effective]
            .into_iter()
            .flatten()
            .any(|candidate| normalized_fallback_endpoint(candidate) == *endpoint);
        if !endpoint_matches {
            continue;
        }
        let key = raw
            .and_then(fallback_row_api_key)
            .or_else(|| effective.and_then(fallback_row_api_key));
        let Some(key) = key else {
            continue;
        };
        if redact_credential_preview(key).as_deref() == Some(preview) {
            distinct.insert(key.to_owned(), index);
        }
    }
    match distinct.len() {
        0 => Err(format!(
            "{label}: fallback provider credential does not match any stored key for this endpoint"
        )),
        1 => distinct.into_iter().next().map_or_else(
            || {
                Err(format!(
                    "{label}: fallback provider credential does not match any stored key for this endpoint"
                ))
            },
            |(key, index)| Ok((index, key)),
        ),
        _ => Err(format!(
            "{label}: fallback provider credential matches multiple stored keys"
        )),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use serde_json::json;

    use super::*;

    fn config_with(model: &Value, provider: &str, extra: &Value) -> Value {
        let mut config = json!({
            "model": {
                "default": model,
                "provider": provider,
            }
        });
        if let Some(block) = config.get_mut("model").and_then(Value::as_object_mut)
            && let Some(extra) = extra.as_object()
        {
            for (key, value) in extra {
                block.insert(key.clone(), value.clone());
            }
        }
        config
    }

    fn env(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn row(ran: &Value) -> Value {
        json!({ CONTEXT_ROUTE_MODEL_CONFIG_KEY: ran })
    }

    fn lookup(
        config: &Value,
        model: &str,
        row: Option<&Value>,
        env: &BTreeMap<String, String>,
        resolved: u64,
        guessed: bool,
        unconfirmed: bool,
    ) -> u64 {
        let aliases = default_plugin_aliases();
        idle_lookup(&IdleLookupInput {
            config,
            model,
            row_model_config: row,
            launch_url: None,
            env,
            plugin_aliases: &aliases,
            resolved_window: resolved,
            guessed,
            unconfirmed,
        })
    }

    #[test]
    fn idle_standard_saved_window_prefers_only_the_matching_route() {
        let empty_env = BTreeMap::new();
        let model = "extended-model";
        let route = json!({
            "model": model,
            "provider": "openai-codex",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "context_length": 872_000,
        });
        let base_config = config_with(&json!(model), "openai-codex", &json!({}));
        assert_eq!(
            lookup(
                &base_config,
                model,
                Some(&row(&route)),
                &empty_env,
                0,
                true,
                true
            ),
            872_000
        );
        assert_eq!(
            lookup(&base_config, model, None, &empty_env, 0, true, true),
            0
        );
        let renamed_route = json!({
            "model": "standard-model",
            "provider": "openai-codex",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "context_length": 872_000,
        });
        assert_eq!(
            lookup(
                &base_config,
                model,
                Some(&row(&renamed_route)),
                &empty_env,
                0,
                true,
                true
            ),
            0
        );
        let custom_provider = json!({
            "model": model,
            "provider": "custom",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "context_length": 872_000,
        });
        assert_eq!(
            lookup(
                &base_config,
                model,
                Some(&row(&custom_provider)),
                &empty_env,
                0,
                true,
                true
            ),
            0
        );
        let moved_config = config_with(
            &json!(model),
            "openai-codex",
            &json!({"base_url": "https://other.example/v1"}),
        );
        assert_eq!(
            lookup(
                &moved_config,
                model,
                Some(&row(&json!({
                    "model": model,
                    "provider": "openai-codex",
                    "base_url": "https://chatgpt.com/backend-api/codex",
                    "context_length": 872_000,
                }))),
                &empty_env,
                0,
                true,
                true
            ),
            0
        );
        let pinned_config = config_with(
            &json!(model),
            "openai-codex",
            &json!({"context_length": 700_000}),
        );
        assert_eq!(
            lookup(
                &pinned_config,
                model,
                Some(&row(&route)),
                &empty_env,
                0,
                true,
                true
            ),
            700_000
        );
    }

    #[test]
    fn standard_alias_and_proxy_override_rules() {
        let empty_env = BTreeMap::new();
        let model = "standard-model";
        let config = config_with(&json!(model), "chatgpt", &json!({}));
        assert_eq!(
            lookup(&config, model, None, &empty_env, 272_000, false, false),
            272_000
        );
        let aliases = default_plugin_aliases();
        assert_eq!(turn_provider("chatgpt", &config, &aliases), "openai-codex");

        let proxy = env(&[("HERMES_CODEX_BASE_URL", "https://proxy.example/codex")]);
        let model = "extended-model";
        let config = config_with(&json!(model), "openai-codex", &json!({}));
        let saved_chatgpt = row(&json!({
            "model": model,
            "provider": "openai-codex",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "context_length": 872_000,
        }));
        assert_eq!(
            lookup(&config, model, Some(&saved_chatgpt), &proxy, 0, true, true),
            0
        );
        let saved_proxy = row(&json!({
            "model": model,
            "provider": "openai-codex",
            "base_url": "https://proxy.example/codex",
            "context_length": 872_000,
        }));
        assert_eq!(
            lookup(&config, model, Some(&saved_proxy), &proxy, 0, true, true),
            872_000
        );
        let pinned = config_with(
            &json!(model),
            "openai-codex",
            &json!({"context_length": 700_000}),
        );
        let saved_other = row(&json!({
            "model": model,
            "provider": "openai-codex",
            "base_url": "https://other.example/codex",
            "context_length": 872_000,
        }));
        assert_eq!(
            lookup(&pinned, model, Some(&saved_other), &proxy, 0, true, true),
            700_000
        );
    }

    #[test]
    fn named_entry_keeps_the_window_saved_at_its_own_address() {
        let empty_env = BTreeMap::new();
        for (provider, model, entry_url, expected) in [
            (
                "openai-codex",
                "proxy-model",
                "https://proxy.example/v1",
                872_000,
            ),
            ("openai-codex", "proxy-model", "https://moved.example/v1", 0),
            (
                "team-codex",
                "extended-model",
                "https://proxy.example/v1",
                872_000,
            ),
            (
                "team-codex",
                "extended-model",
                "https://moved.example/v1",
                0,
            ),
        ] {
            let config = json!({
                "model": {"default": model, "provider": provider},
                "providers": {provider: {"base_url": entry_url, "api_mode": "codex_responses"}},
            });
            let saved = row(&json!({
                "model": model,
                "provider": "custom",
                "base_url": "https://proxy.example/v1",
                "context_length": 872_000,
            }));
            assert_eq!(
                lookup(&config, model, Some(&saved), &empty_env, 0, true, true),
                expected,
                "{provider} {entry_url}"
            );
        }
    }

    #[test]
    fn managed_local_server_keeps_saved_window_and_explicit_override_wins() {
        let empty_env = BTreeMap::new();
        let model = "local-model";
        let server = "http://127.0.0.1:18080/v1";
        let config = config_with(&json!(model), "llamacpp", &json!({}));
        let saved = json!({
            CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
                "model": model,
                "provider": "custom",
                "base_url": server,
                "context_length": 65_536,
                "requested_provider": "llamacpp",
            },
            GATEWAY_RUNTIME_MODEL_CONFIG_KEY: {
                "model": model,
                "provider": "custom",
                "base_url": server,
            },
        });
        assert_eq!(
            lookup(&config, model, Some(&saved), &empty_env, 0, true, true),
            65_536
        );
        let pinned = config_with(
            &json!(model),
            "llamacpp",
            &json!({"context_length": 32_768}),
        );
        assert_eq!(
            lookup(&pinned, model, Some(&saved), &empty_env, 0, true, true),
            32_768
        );
        let moved = json!({
            CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
                "model": model,
                "provider": "custom",
                "base_url": server,
                "context_length": 65_536,
                "requested_provider": "llamacpp",
            },
            GATEWAY_RUNTIME_MODEL_CONFIG_KEY: {
                "model": model,
                "provider": "custom",
                "base_url": "http://127.0.0.1:9999/v1",
            },
        });
        assert_eq!(
            lookup(&config, model, Some(&moved), &empty_env, 0, true, true),
            0
        );
        let other_setting = config_with(
            &json!(model),
            "llamacpp",
            &json!({"base_url": "http://127.0.0.1:9999/v1"}),
        );
        assert_eq!(
            lookup(
                &other_setting,
                model,
                Some(&saved),
                &empty_env,
                0,
                true,
                true
            ),
            0
        );
        let another_model = config_with(&json!("another-model"), "llamacpp", &json!({}));
        let saved_other_model = json!({
            CONTEXT_ROUTE_MODEL_CONFIG_KEY: {
                "model": "another-model",
                "provider": "custom",
                "base_url": server,
                "context_length": 65_536,
                "requested_provider": "llamacpp",
            },
            GATEWAY_RUNTIME_MODEL_CONFIG_KEY: {
                "model": "another-model",
                "provider": "custom",
                "base_url": server,
            },
        });
        assert_eq!(
            lookup(
                &another_model,
                model,
                Some(&saved_other_model),
                &empty_env,
                0,
                true,
                true
            ),
            0
        );
    }

    #[test]
    fn persisted_gateway_runtime_restores_idle_context_windows() {
        let metadata = SessionMetadata {
            id: hermes_core::SessionId("persisted-route".to_owned()),
            title: "Chat".to_owned(),
            platform: "local".to_owned(),
            provider: String::new(),
            model: "route-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: hermes_core::TokenUsage::default(),
            message_count: 0,
            created_at: time::OffsetDateTime::UNIX_EPOCH,
            updated_at: time::OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        };
        let server = "http://127.0.0.1:18080/v1";
        let local = json!({
            "model": {"default": "route-model", "provider": "llamacpp"},
            "_context_route": {
                "model": "route-model",
                "provider": "custom",
                "base_url": "",
                "context_length": 65_536,
                "requested_provider": "llamacpp"
            },
            "requested_provider": "llamacpp",
            "gateway_runtime": {
                "model": "route-model",
                "provider": "llamacpp",
                "base_url": server
            }
        });
        let local_config = HermesConfig {
            provider: "llamacpp".to_owned(),
            model: "route-model".to_owned(),
            ..HermesConfig::default()
        };
        let merged = merged_session_route(&metadata, Some(&local));
        assert_eq!(merged["gateway_runtime"]["base_url"], server);
        assert_eq!(
            session_context_max(None, Some(&local_config), &metadata, Some(&local)),
            65_536
        );
        let codex = json!({
            "_context_route": {
                "model": "route-model",
                "provider": "openai-codex",
                "base_url": "",
                "context_length": 272_000
            },
            "gateway_runtime": {
                "model": "route-model",
                "provider": "openai-codex",
                "base_url": CODEX_BASE_URL
            }
        });
        let codex_config = HermesConfig {
            provider: "openai-codex".to_owned(),
            model: "route-model".to_owned(),
            ..HermesConfig::default()
        };
        assert_eq!(
            session_context_max(None, Some(&codex_config), &metadata, Some(&codex)),
            STANDARD_CODEX_CONTEXT_WINDOW
        );
    }

    #[test]
    fn saved_window_never_crosses_providers_on_an_empty_url() {
        let empty_env = BTreeMap::new();
        let model = "route-model";
        // A managed-local Ollama turn persisted an empty-URL route; a VLLM
        // chat sharing the model name and the empty URL must not inherit it.
        let saved = row(&json!({
            "model": model,
            "provider": "ollama",
            "base_url": "",
            "context_length": 65_536,
        }));
        let config = config_with(&json!(model), "vllm", &json!({}));
        assert_eq!(
            lookup(&config, model, Some(&saved), &empty_env, 0, true, true),
            0
        );
        // The same holds for a Codex route read back onto a custom provider.
        let codex_saved = row(&json!({
            "model": model,
            "provider": "openai-codex",
            "base_url": "",
            "context_length": 272_000,
        }));
        let custom_config = config_with(&json!(model), "custom", &json!({}));
        assert_eq!(
            lookup(
                &custom_config,
                model,
                Some(&codex_saved),
                &empty_env,
                0,
                true,
                true
            ),
            0
        );
    }

    #[test]
    fn bare_model_listing_is_a_read() {
        let bare = parse_model_switch_args("");
        assert!(bare.is_listing());
        assert!(bare.errors.is_empty());
        assert!(!parse_model_switch_args("other --session").is_listing());
        assert_eq!(
            parse_model_switch_args("other --provider custom --once"),
            ModelCommandRequest {
                target: Some("other".to_owned()),
                explicit_provider: Some("custom".to_owned()),
                once: true,
                ..ModelCommandRequest::default()
            }
        );
        assert!(parse_model_switch_args("--reset").is_reset);
        let refresh = parse_model_switch_args("--refresh");
        assert!(refresh.force_refresh);
        assert!(refresh.is_listing());
    }

    #[test]
    fn rehydrated_pick_names_the_next_route_without_activating() {
        let configured = |provider: &str| match provider {
            "regional" => Some(ConfiguredRoute {
                provider: "regional".to_owned(),
                model: "picked-model".to_owned(),
                base_url: "https://api.regional.example/v1".to_owned(),
            }),
            _ => None,
        };
        let gone = |provider: &str, base_url: Option<&str>| {
            provider.starts_with("custom:") && base_url == Some("http://127.0.0.1:9/gone")
        };
        let foreign = |_provider: &str, _base_url: &str| false;
        let resolvers = ModelPickResolvers {
            provider_is_gone: &gone,
            configured_route: &configured,
            is_foreign_provider_endpoint: &foreign,
        };
        let pick = chosen_model_pick(
            Some(&json!({
                "model": "persisted-session-model",
                "provider": "regional",
                "base_url": "https://api.regional.example/v1",
            })),
            &resolvers,
        );
        assert_eq!(pick.model, "persisted-session-model");
        assert_eq!(pick.provider, "regional");
        assert_eq!(pick.base_url, "https://api.regional.example/v1");

        // A provider removed since the pick: the next reply runs on the default.
        let removed = chosen_model_pick(
            Some(&json!({
                "model": "gone-model",
                "provider": "custom:gone",
                "base_url": "http://127.0.0.1:9/gone",
            })),
            &resolvers,
        );
        assert_eq!(removed, ModelPick::default());

        // A pick with no provider is served by the default provider.
        let default_served = chosen_model_pick(Some(&json!({"model": "own-model"})), &resolvers);
        assert_eq!(
            default_served,
            ModelPick {
                model: "own-model".to_owned(),
                ..ModelPick::default()
            }
        );
        // A live key wins whatever config says now.
        let live = chosen_model_pick(
            Some(&json!({
                "model": "live",
                "provider": "custom:alpha",
                "api_key": "KEY",
            })),
            &resolvers,
        );
        assert_eq!(live.api_key, "KEY");
    }

    #[test]
    fn channel_route_lays_override_over_configured_model() {
        let configured = |provider: &str| match provider {
            "custom:beta" => Some(ConfiguredRoute {
                provider: "custom:beta".to_owned(),
                model: "beta-model".to_owned(),
                base_url: "http://127.0.0.1:9/beta/v1".to_owned(),
            }),
            _ => None,
        };
        let model_only = channel_route(
            Some(&json!({"model": "lane-model", "provider": ""})),
            "alpha-model",
            &configured,
        );
        assert_eq!(model_only.model, "lane-model");
        assert!(model_only.provider.is_empty());

        let provider_only = channel_route(
            Some(&json!({"model": "", "provider": "custom:beta"})),
            "alpha-model",
            &configured,
        );
        assert_eq!(provider_only.model, "beta-model");
        assert_eq!(provider_only.provider, "custom:beta");
        assert_eq!(provider_only.base_url, "http://127.0.0.1:9/beta/v1");

        let both = channel_route(
            Some(&json!({"model": "lane-model", "provider": "custom:beta"})),
            "alpha-model",
            &configured,
        );
        assert_eq!(both.model, "lane-model");
        assert_eq!(both.provider, "custom:beta");
    }

    #[test]
    fn configured_endpoint_runtime_resolves_the_matching_entry_only() {
        let config = json!({
            "providers": {
                "custom:alpha": {
                    "base_url": "http://127.0.0.1:9001/v1",
                    "api_key": "KEY_ALPHA"
                },
                "custom:beta": {
                    "base_url": "http://127.0.0.1:9002/v1",
                    "api_key": "KEY_BETA"
                }
            }
        });
        let runtime =
            configured_endpoint_runtime(Some(&config), "custom:alpha", "http://127.0.0.1:9001/v1");
        assert_eq!(
            runtime,
            Some(EndpointRuntime {
                api_key: "KEY_ALPHA".to_owned(),
                base_url: "http://127.0.0.1:9001/v1".to_owned(),
            })
        );
        // An unknown provider with a known address resolves by origin.
        let by_origin =
            configured_endpoint_runtime(Some(&config), "custom", "http://127.0.0.1:9002/v1");
        assert_eq!(
            by_origin.map(|runtime| runtime.api_key),
            Some("KEY_BETA".to_owned())
        );
        // A name match resolves the provider's own entry, whatever address was
        // requested; the switch context checks the origin before using a key.
        let by_name =
            configured_endpoint_runtime(Some(&config), "custom:alpha", "http://127.0.0.1:9003/v1");
        assert_eq!(
            by_name.map(|runtime| runtime.base_url),
            Some("http://127.0.0.1:9001/v1".to_owned())
        );
        // No config resolves nothing.
        assert_eq!(configured_endpoint_runtime(None, "custom:alpha", ""), None);
    }

    #[test]
    fn switch_context_keeps_each_key_on_its_own_origin() {
        let mut ctx = ModelSwitchContext::default();
        ctx.apply_override(&json!({
            "provider": "custom",
            "model": "alpha-one",
            "base_url": "http://127.0.0.1:9001/v1",
            "api_key": "KEY_ALPHA",
        }));
        assert_eq!(ctx.current_api_key, "KEY_ALPHA");

        // A different address never inherits the previous route's key.
        ctx.apply_override(&json!({
            "provider": "custom",
            "model": "plain-one",
            "base_url": "http://127.0.0.1:9002/v1",
            "api_key": null,
        }));
        assert_eq!(ctx.current_api_key, "");
        ctx.under_pick = (
            "custom".to_owned(),
            "alpha-one".to_owned(),
            "http://127.0.0.1:9001/v1".to_owned(),
        );
        let lookup = |provider: &str, _model: &str, base_url: &str| {
            if provider == "custom" && base_url.contains("9001") {
                Some(EndpointRuntime {
                    api_key: "KEY_ALPHA".to_owned(),
                    base_url: "http://127.0.0.1:9001/v1".to_owned(),
                })
            } else if provider == "custom" && base_url.contains("9002") {
                Some(EndpointRuntime {
                    api_key: "KEY_BETA".to_owned(),
                    base_url: "http://127.0.0.1:9002/v1".to_owned(),
                })
            } else {
                None
            }
        };
        // The chat's own address (9002) resolves its own key; another origin
        // never lends its key.
        let resolved = ctx.with_endpoint_key(&lookup);
        assert_eq!(resolved.current_api_key, "KEY_BETA");

        // Same origin, different path still lends a key.
        let mut same_origin = ctx.clone();
        same_origin.current_base_url = "http://127.0.0.1:9002/v2".to_owned();
        same_origin.under_pick = (
            "custom".to_owned(),
            "alpha-one".to_owned(),
            "http://127.0.0.1:9002/v1".to_owned(),
        );
        let borrowed = same_origin.with_endpoint_key(&|_provider, _model, _url| {
            Some(EndpointRuntime {
                api_key: "KEY_SAME_ORIGIN".to_owned(),
                base_url: "http://127.0.0.1:9002/v1".to_owned(),
            })
        });
        assert_eq!(borrowed.current_api_key, "KEY_SAME_ORIGIN");

        // A built-in provider's key is left to the switch (no login renewal).
        let built_in = ModelSwitchContext {
            current_provider: "openai".to_owned(),
            current_base_url: "https://api.openai.com/v1".to_owned(),
            ..ModelSwitchContext::default()
        };
        assert_eq!(built_in.with_endpoint_key(&lookup).current_api_key, "");
        assert!(same_base_url_origin(
            "https://example.invalid:443/v1",
            "https://EXAMPLE.invalid/v2"
        ));
        assert!(!same_base_url_origin(
            "http://127.0.0.1:9001/v1",
            "http://127.0.0.1:9002/v1"
        ));
    }

    const TEST_SECRET: [u8; 32] = [7; 32];

    fn fallback_row(provider: &str, model: &str, base_url: &str, api_key: &str) -> Value {
        json!({
            "provider": provider,
            "model": model,
            "base_url": base_url,
            "api_key": api_key,
        })
    }

    #[test]
    fn credential_previews_are_deterministic_and_recognized() {
        assert_eq!(redact_credential_preview(""), None);
        assert_eq!(redact_credential_preview("   "), None);
        assert_eq!(
            redact_credential_preview("key-alpha-111111"),
            Some("key-...1111".to_owned())
        );
        assert_eq!(
            redact_credential_preview("  key-alpha-111111  "),
            Some("key-...1111".to_owned())
        );
        assert_eq!(
            redact_credential_preview("short"),
            Some("****...****".to_owned())
        );
        assert!(is_redacted_credential_preview("key-...1111"));
        assert!(is_redacted_credential_preview("****...****"));
        let unicode_preview = redact_credential_preview("ééééééééé").unwrap();
        assert_eq!(unicode_preview, "éééé...éééé");
        assert!(is_redacted_credential_preview(&unicode_preview));
        assert!(!is_redacted_credential_preview("key-alpha-111111"));
        assert!(!is_redacted_credential_preview(""));
        assert!(!is_redacted_credential_preview("key-...111"));
    }

    #[test]
    fn fallback_key_tokens_bind_route_index_and_identity() {
        let secret = [9_u8; 32];
        let token = compute_fallback_key_token(&secret, "route-a", 0, "key-alpha-111111");
        assert_eq!(token.len(), 24);
        assert!(
            token
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
            "{token}"
        );
        assert_eq!(
            token,
            compute_fallback_key_token(&secret, "route-a", 0, "key-alpha-111111")
        );
        assert_ne!(
            token,
            compute_fallback_key_token(&secret, "route-a", 1, "key-alpha-111111")
        );
        assert_ne!(
            token,
            compute_fallback_key_token(&secret, "route-b", 0, "key-alpha-111111")
        );
        assert_ne!(
            token,
            compute_fallback_key_token(&secret, "route-a", 0, "key-bravo-222222")
        );
    }

    #[test]
    fn fallback_get_redaction_previews_keys_and_binds_row_tokens() {
        let raw = json!([
            fallback_row(
                "custom:alpha",
                "m1",
                "http://127.0.0.1:9001/v1",
                "key-alpha-111111"
            ),
            fallback_row(
                "custom:bravo",
                "m2",
                "http://127.0.0.1:9002/v1",
                "key-bravo-222222"
            ),
        ]);
        let redacted = redact_route_fallback_providers(&TEST_SECRET, "route-a", &raw, Some(&raw));
        let rows = redacted.as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["api_key"], "key-...1111");
        assert_eq!(rows[1]["api_key"], "key-...2222");
        assert_eq!(
            rows[0][FALLBACK_KEY_ID_FIELD],
            compute_fallback_key_token(&TEST_SECRET, "route-a", 0, "key-alpha-111111")
        );
        assert_eq!(
            rows[1][FALLBACK_KEY_ID_FIELD],
            compute_fallback_key_token(&TEST_SECRET, "route-a", 1, "key-bravo-222222")
        );
        let serialized = redacted.to_string();
        assert!(!serialized.contains("key-alpha-111111"));
        assert!(!serialized.contains("key-bravo-222222"));

        // A client-supplied token field is stripped before a fresh one lands.
        let supplied = json!([{
            "provider": "custom:alpha",
            "model": "m1",
            "base_url": "http://127.0.0.1:9001/v1",
            "api_key": "key-alpha-111111",
            "_fallback_key_id": "0".repeat(24),
        }]);
        let redacted_supplied =
            redact_route_fallback_providers(&TEST_SECRET, "route-a", &supplied, Some(&supplied));
        assert_ne!(
            redacted_supplied[0][FALLBACK_KEY_ID_FIELD],
            json!("0".repeat(24))
        );
    }

    #[test]
    fn fallback_restore_keeps_keys_across_reorder_edit_and_delete() {
        let raw = json!([
            fallback_row(
                "custom:alpha",
                "m1",
                "http://127.0.0.1:9001/v1",
                "key-alpha-111111"
            ),
            fallback_row(
                "custom:bravo",
                "m2",
                "http://127.0.0.1:9002/v1",
                "key-bravo-222222"
            ),
        ]);
        let redacted = redact_route_fallback_providers(&TEST_SECRET, "route-a", &raw, Some(&raw));

        // Reorder plus a model edit: each row keeps its own key via its token.
        let mut moved_first = redacted[1].clone();
        moved_first["model"] = json!("m2-edited");
        let mut moved_second = redacted[0].clone();
        moved_second["model"] = json!("m1-edited");
        let restored = restore_route_fallback_providers(
            &TEST_SECRET,
            "model_map",
            "route-a",
            &json!([moved_first, moved_second]),
            Some(&raw),
            Some(&raw),
        )
        .unwrap()
        .unwrap();
        assert_eq!(restored[0]["api_key"], "key-bravo-222222");
        assert_eq!(restored[0]["model"], "m2-edited");
        assert_eq!(restored[1]["api_key"], "key-alpha-111111");
        assert_eq!(restored[1]["model"], "m1-edited");
        assert!(!restored.to_string().contains(FALLBACK_KEY_ID_FIELD));

        // Delete: submitting one row restores just that row.
        let restored = restore_route_fallback_providers(
            &TEST_SECRET,
            "model_map",
            "route-a",
            &json!([redacted[1].clone()]),
            Some(&raw),
            Some(&raw),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            restored,
            json!([fallback_row(
                "custom:bravo",
                "m2",
                "http://127.0.0.1:9002/v1",
                "key-bravo-222222"
            )])
        );
    }

    #[test]
    fn fallback_restore_rejects_cross_endpoint_theft_and_forged_tokens() {
        let raw = json!([
            fallback_row(
                "custom:alpha",
                "m1",
                "http://127.0.0.1:9001/v1",
                "key-alpha-111111"
            ),
            fallback_row(
                "custom:bravo",
                "m2",
                "http://127.0.0.1:9002/v1",
                "key-bravo-222222"
            ),
        ]);
        let redacted = redact_route_fallback_providers(&TEST_SECRET, "route-a", &raw, Some(&raw));

        // Moving alpha's keyed row onto bravo's endpoint is refused.
        let mut theft = redacted[0].clone();
        theft["provider"] = json!("custom:bravo");
        theft["base_url"] = json!("http://127.0.0.1:9002/v1");
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &json!([theft]),
                Some(&raw),
                Some(&raw)
            )
            .is_err()
        );

        // A forged token never resolves.
        let mut forged = redacted[0].clone();
        forged[FALLBACK_KEY_ID_FIELD] = json!("f".repeat(24));
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &json!([forged]),
                Some(&raw),
                Some(&raw)
            )
            .is_err()
        );

        // A tokenless stale preview with no stored state fails closed.
        let stale = json!([fallback_row(
            "custom:alpha",
            "m1",
            "http://127.0.0.1:9001/v1",
            "key-...1111"
        )]);
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &stale,
                None,
                None
            )
            .is_err()
        );
    }

    #[test]
    fn fallback_restore_rejects_every_present_non_string_token() {
        let raw = json!([fallback_row(
            "custom:alpha",
            "m1",
            "http://127.0.0.1:9001/v1",
            "key-alpha-111111"
        )]);
        let redacted = redact_route_fallback_providers(&TEST_SECRET, "route-a", &raw, Some(&raw));
        for token in [json!(7), Value::Null, json!(true), json!(""), json!("clé")] {
            let mut submitted = redacted[0].clone();
            submitted[FALLBACK_KEY_ID_FIELD] = token.clone();
            assert!(
                restore_route_fallback_providers(
                    &TEST_SECRET,
                    "model_map",
                    "route-a",
                    &json!([submitted]),
                    Some(&raw),
                    Some(&raw),
                )
                .is_err(),
                "token {token} must not fall back to tokenless preview restoration"
            );
        }
    }

    #[test]
    fn fallback_restore_consumes_each_stored_key_once() {
        let raw = json!([fallback_row(
            "custom:alpha",
            "m1",
            "http://127.0.0.1:9001/v1",
            "key-alpha-111111"
        )]);
        let redacted = redact_route_fallback_providers(&TEST_SECRET, "route-a", &raw, Some(&raw));
        let keyed = json!([redacted[0].clone(), redacted[0].clone()]);
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &keyed,
                Some(&raw),
                Some(&raw),
            )
            .is_err()
        );

        let mut tokenless = redacted[0].clone();
        tokenless
            .as_object_mut()
            .unwrap()
            .remove(FALLBACK_KEY_ID_FIELD);
        let tokenless = json!([tokenless.clone(), tokenless]);
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &tokenless,
                Some(&raw),
                Some(&raw),
            )
            .is_err()
        );
    }

    #[test]
    fn fallback_restore_rejects_ambiguous_duplicate_previews_without_tokens() {
        let raw = json!([
            fallback_row(
                "custom:alpha",
                "m1",
                "http://127.0.0.1:9001/v1",
                "key-alpha-111111"
            ),
            fallback_row(
                "custom:alpha",
                "m2",
                "http://127.0.0.1:9001/v1/",
                "key-bravo-111111"
            ),
        ]);
        // Both stored keys share their first and last four characters and the
        // same normalized endpoint, and the submitted base URL only differs
        // by a trailing slash.
        let submitted = json!([fallback_row(
            "custom:alpha",
            "m1",
            "http://127.0.0.1:9001/v1/",
            "key-...1111"
        )]);
        let error = restore_route_fallback_providers(
            &TEST_SECRET,
            "model_map",
            "route-a",
            &submitted,
            Some(&raw),
            Some(&raw),
        )
        .unwrap_err();
        assert!(error.contains("multiple stored keys"), "{error}");

        // A single distinct stored key still resolves without a token.
        let single = json!([
            fallback_row(
                "custom:alpha",
                "m1",
                "http://127.0.0.1:9001/v1",
                "key-alpha-111111"
            ),
            fallback_row(
                "custom:alpha",
                "m2",
                "http://127.0.0.1:9001/v1",
                "key-alpha-111111"
            ),
        ]);
        let restored = restore_route_fallback_providers(
            &TEST_SECRET,
            "model_map",
            "route-a",
            &submitted,
            Some(&single),
            Some(&single),
        )
        .unwrap()
        .unwrap();
        assert_eq!(restored[0]["api_key"], "key-alpha-111111");
    }

    #[test]
    fn fallback_single_mapping_round_trips_through_redaction() {
        let raw = json!(fallback_row(
            "custom:alpha",
            "m1",
            "http://127.0.0.1:9001/v1",
            "key-alpha-111111"
        ));
        let redacted = redact_route_fallback_providers(&TEST_SECRET, "route-a", &raw, Some(&raw));
        let rows = redacted.as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["api_key"], "key-...1111");
        let restored = restore_route_fallback_providers(
            &TEST_SECRET,
            "model_map",
            "route-a",
            &redacted,
            Some(&raw),
            Some(&raw),
        )
        .unwrap()
        .unwrap();
        assert_eq!(restored, raw);

        // An incomplete mapping stays an object on GET and passes through only
        // when it exactly matches the stored raw value.
        let incomplete = json!({"provider": "custom:alpha"});
        assert_eq!(
            redact_route_fallback_providers(
                &TEST_SECRET,
                "route-a",
                &incomplete,
                Some(&incomplete)
            ),
            incomplete
        );
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &incomplete,
                Some(&incomplete),
                None
            )
            .is_ok()
        );
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &json!({}),
                Some(&raw),
                None
            )
            .is_err()
        );
        let empty_raw = json!({});
        assert_eq!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &json!({}),
                Some(&empty_raw),
                None
            )
            .unwrap()
            .unwrap(),
            json!({})
        );
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &json!("nope"),
                None,
                None
            )
            .is_err()
        );
    }

    #[test]
    fn fallback_env_ref_templates_stay_attached_across_model_edits() {
        let raw = json!([{
            "provider": "custom:relay",
            "model": "m1",
            "base_url": "${RELAY_URL}/v1",
        }]);
        let effective = json!([{
            "provider": "custom:relay",
            "model": "m1",
            "base_url": "http://127.0.0.1:9100/v1",
        }]);
        let redacted =
            redact_route_fallback_providers(&TEST_SECRET, "route-a", &effective, Some(&raw));
        let expected_identity = serde_json::to_string(&raw[0]).unwrap_or_default();
        assert_eq!(
            redacted[0][FALLBACK_KEY_ID_FIELD],
            json!(compute_fallback_key_token(
                &TEST_SECRET,
                "route-a",
                0,
                &expected_identity
            ))
        );
        assert!(redacted[0].get("api_key").is_none());

        // A model edit keeps the edit and re-attaches the raw env-ref template.
        let mut edited = redacted[0].clone();
        edited["model"] = json!("m2");
        let restored = restore_route_fallback_providers(
            &TEST_SECRET,
            "model_map",
            "route-a",
            &json!([edited]),
            Some(&raw),
            Some(&effective),
        )
        .unwrap()
        .unwrap();
        assert_eq!(restored[0]["base_url"], "${RELAY_URL}/v1");
        assert_eq!(restored[0]["model"], "m2");
    }

    #[test]
    fn fallback_keyed_and_tokenless_restores_keep_env_templates() {
        let raw = json!([{
            "provider": "custom:relay",
            "model": "m1",
            "base_url": "${CUSTOM_URL}",
            "api_key": "key-alpha-111111",
        }]);
        let effective = json!([{
            "provider": "custom:relay",
            "model": "m1",
            "base_url": "http://127.0.0.1:9100/v1",
            "api_key": "key-alpha-111111",
        }]);
        let redacted =
            redact_route_fallback_providers(&TEST_SECRET, "route-a", &effective, Some(&raw));

        let mut keyed = redacted[0].clone();
        keyed["model"] = json!("m2");
        let restored = restore_route_fallback_providers(
            &TEST_SECRET,
            "model_map",
            "route-a",
            &json!([keyed]),
            Some(&raw),
            Some(&effective),
        )
        .unwrap()
        .unwrap();
        assert_eq!(restored[0]["api_key"], "key-alpha-111111");
        assert_eq!(restored[0]["base_url"], "${CUSTOM_URL}");
        assert_eq!(restored[0]["model"], "m2");

        let mut tokenless = redacted[0].clone();
        tokenless
            .as_object_mut()
            .unwrap()
            .remove(FALLBACK_KEY_ID_FIELD);
        tokenless["model"] = json!("m3");
        tokenless["base_url"] = json!("${CUSTOM_URL}");
        let restored = restore_route_fallback_providers(
            &TEST_SECRET,
            "model_map",
            "route-a",
            &json!([tokenless]),
            Some(&raw),
            Some(&effective),
        )
        .unwrap()
        .unwrap();
        assert_eq!(restored[0]["api_key"], "key-alpha-111111");
        assert_eq!(restored[0]["base_url"], "${CUSTOM_URL}");
        assert_eq!(restored[0]["model"], "m3");
    }

    #[test]
    fn fallback_get_redaction_masks_every_non_string_api_key() {
        for api_key in [
            json!(12_345),
            json!(true),
            json!({"secret": "nested-credential"}),
            json!(["nested-credential"]),
        ] {
            let raw = json!([{
                "provider": "custom:alpha",
                "model": "m1",
                "base_url": "http://127.0.0.1:9001/v1",
                "api_key": api_key.clone(),
            }]);
            let redacted =
                redact_route_fallback_providers(&TEST_SECRET, "route-a", &raw, Some(&raw));
            assert_eq!(redacted[0]["api_key"], "****...****", "{api_key}");
            let serialized = redacted.to_string();
            assert!(!serialized.contains("nested-credential"), "{serialized}");
            assert!(!serialized.contains("12345"), "{serialized}");

            // An incomplete single-mapping object keeps its shape and is
            // masked just the same.
            let incomplete = json!({
                "provider": "custom:alpha",
                "api_key": api_key.clone(),
            });
            let redacted_single = redact_route_fallback_providers(
                &TEST_SECRET,
                "route-a",
                &incomplete,
                Some(&incomplete),
            );
            assert_eq!(redacted_single["api_key"], "****...****", "{api_key}");
            assert!(!redacted_single.to_string().contains("12345"), "{api_key}");
        }
    }

    #[test]
    fn fallback_incomplete_single_mapping_restores_only_to_the_stored_object() {
        // A `${ENV_VAR}` template row: the GET renders the resolved endpoint,
        // so the stored identity is the raw JSON and the row carries a token.
        let raw = json!({
            "provider": "custom:relay",
            "base_url": "${RELAY_URL}",
        });
        let effective = json!({
            "provider": "custom:relay",
            "base_url": "http://127.0.0.1:9100/v1",
        });
        let redacted =
            redact_route_fallback_providers(&TEST_SECRET, "route-a", &effective, Some(&raw));
        assert!(redacted.is_object(), "{redacted}");
        assert!(redacted.get(FALLBACK_KEY_ID_FIELD).is_some(), "{redacted}");
        assert_eq!(redacted["base_url"], "http://127.0.0.1:9100/v1");
        assert_eq!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &redacted,
                Some(&raw),
                Some(&effective),
            )
            .unwrap()
            .unwrap(),
            raw
        );

        // A redacted key on an incomplete row round-trips the same way.
        let keyed = json!({
            "provider": "custom:alpha",
            "api_key": "key-alpha-111111",
        });
        let redacted_keyed =
            redact_route_fallback_providers(&TEST_SECRET, "route-a", &keyed, Some(&keyed));
        assert_eq!(redacted_keyed["api_key"], "key-...1111");
        assert_eq!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &redacted_keyed,
                Some(&keyed),
                Some(&keyed),
            )
            .unwrap()
            .unwrap(),
            keyed
        );

        // A forged token, or a row whose restored shape differs from the
        // stored object, is refused instead of being persisted.
        let mut forged = redacted.clone();
        forged[FALLBACK_KEY_ID_FIELD] = json!("f".repeat(24));
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &forged,
                Some(&raw),
                Some(&effective),
            )
            .is_err()
        );
        let mut edited = redacted.clone();
        edited["timeout"] = json!(30);
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &edited,
                Some(&raw),
                Some(&effective),
            )
            .is_err()
        );
        let tokenless = json!({
            "provider": "custom:relay",
            "base_url": "${RELAY_URL}",
            "timeout": 30,
        });
        assert!(
            restore_route_fallback_providers(
                &TEST_SECRET,
                "model_map",
                "route-a",
                &tokenless,
                Some(&raw),
                Some(&effective),
            )
            .is_err()
        );
    }
}
