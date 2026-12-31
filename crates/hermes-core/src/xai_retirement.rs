//! Detect retired xAI models and migrate `config.yaml` references.
//!
//! The scan walks the raw YAML document (this port's loader keeps slot values
//! literal), and the rewrite round-trips that document so every unmodeled key
//! survives. The rewrite is atomic and symlink-safe: a replacement is staged
//! as a new owner-only file beside the config and renamed over it, and a
//! symlinked config is refused rather than written through.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_yaml_ng::Value as YamlValue;

use crate::paths::{self, MAX_YAML_FILE_BYTES, TempFileGuard};
use crate::yaml::reject_yaml_aliases;
use crate::{HermesError, HermesResult};

/// Address of the xAI migration guide for the retired models.
pub const MIGRATION_GUIDE_URL: &str = "https://docs.x.ai/developers/migration/may-15-retirement";

/// Address of the xAI migration guide for the November 2 image-quality
/// retirement.
const IMAGE_GUIDE_URL: &str = "https://docs.x.ai/developers/migration/imagine-image-quality-nov-2";

/// Date the retired xAI models stopped serving.
pub const RETIREMENT_DATE: &str = "May 15, 2026";

/// Date the xAI web search build model stopped serving.
const WEB_SEARCH_RETIREMENT_DATE: &str = "November 19, 2026";

/// Address of the xAI release notes that retire the web search build model.
const WEB_SEARCH_GUIDE_URL: &str = "https://docs.x.ai/developers/release-notes";

/// The xAI web search model the web search slot migrates to.
const WEB_SEARCH_REPLACEMENT: &str = "grok-4.7";

/// The retired xAI web search build model: the only id the web search slot
/// scan reports, because other providers may still serve it and `auxiliary`
/// can point at one.
const RETIRED_WEB_SEARCH_MODEL: &str = "grok-build-0.1";

/// Backups kept per migration reason, newest first.
const KEEP_BACKUPS: usize = 5;

/// Reason stamped into the pre-migration backup file name.
const BACKUP_REASON: &str = "pre-migrate-xai";

/// Official mapping per the xAI migration guide.
///
/// `grok-4.3` reasons by default, so `*-non-reasoning` variants need
/// `reasoning_effort: none` to emulate their behavior.
struct RetiredModel {
    /// Bare replacement model identifier.
    replacement: &'static str,
    /// Reasoning effort that emulates a non-reasoning variant, when needed.
    reasoning_effort: Option<&'static str>,
}

/// Retired model ids mapped to their replacements.
const RETIRED_MODELS: &[(&str, RetiredModel)] = &[
    (
        "grok-4-0709",
        RetiredModel {
            replacement: "grok-4.3",
            reasoning_effort: None,
        },
    ),
    (
        "grok-4-fast-reasoning",
        RetiredModel {
            replacement: "grok-4.3",
            reasoning_effort: None,
        },
    ),
    (
        "grok-4-fast-non-reasoning",
        RetiredModel {
            replacement: "grok-4.3",
            reasoning_effort: Some("none"),
        },
    ),
    (
        "grok-4-1-fast-reasoning",
        RetiredModel {
            replacement: "grok-4.3",
            reasoning_effort: None,
        },
    ),
    (
        "grok-4-1-fast-non-reasoning",
        RetiredModel {
            replacement: "grok-4.3",
            reasoning_effort: Some("none"),
        },
    ),
    (
        "grok-code-fast-1",
        RetiredModel {
            replacement: "grok-4.3",
            reasoning_effort: None,
        },
    ),
    (
        "grok-3",
        RetiredModel {
            replacement: "grok-4.3",
            reasoning_effort: None,
        },
    ),
    (
        "grok-imagine-image-pro",
        RetiredModel {
            replacement: "grok-imagine-image-quality",
            reasoning_effort: None,
        },
    ),
];

/// A retired image-generation pick with its own retirement date and guide.
///
/// The keys image generation actually reads (`image_gen.model` and
/// `image_gen.xai.model`; the legacy `plugins.image_gen.xai.model` is read by
/// nothing). Quality retired in turn on November 2, 2026, and xAI now serves
/// both retired ids as 2.0.
struct RetiredImagePick {
    /// Bare replacement model identifier.
    replacement: &'static str,
    /// Date this pick stopped serving.
    retires_on: &'static str,
    /// Address of the migration guide for this retirement.
    guide_url: &'static str,
}

/// Retired image-generation picks mapped to their replacements.
const RETIRED_IMAGE_PICKS: &[(&str, RetiredImagePick)] = &[
    (
        "grok-imagine-image-pro",
        RetiredImagePick {
            replacement: "grok-imagine-image-2.0",
            retires_on: RETIREMENT_DATE,
            guide_url: IMAGE_GUIDE_URL,
        },
    ),
    (
        "grok-imagine-image-quality",
        RetiredImagePick {
            replacement: "grok-imagine-image-2.0",
            retires_on: "November 2, 2026",
            guide_url: IMAGE_GUIDE_URL,
        },
    ),
];

/// A reference to a retired xAI model found in a Hermes config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetirementIssue {
    /// Dotted slot path the reference was found at (`model`, `model.default`,
    /// `auxiliary.vision.model`, ...).
    pub config_path: String,
    /// Exact value found in the config (preserves casing and provider prefix).
    pub current_model: String,
    /// Bare replacement model identifier.
    pub replacement: String,
    /// Reasoning effort that emulates a non-reasoning variant, when needed.
    pub reasoning_effort: Option<String>,
    /// Date the retired model stopped serving.
    pub retires_on: String,
    /// Address of the migration guide for this retirement.
    pub guide_url: String,
}

/// Outcome of an [`apply_migration`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplyResult {
    /// Path of the config file that was considered.
    pub file_path: PathBuf,
    /// Path of the backup copy, when one was written.
    pub backup_path: Option<PathBuf>,
    /// Issues resolved by the rewrite.
    pub issues_resolved: Vec<RetirementIssue>,
    /// Whether the config file changed.
    pub config_changed: bool,
    /// Slots left as-is, with what the user should do instead.
    pub notes: Vec<String>,
}

/// Host of the xAI API endpoint a slot's requests must reach for the slot to
/// count as routed to xAI.
const XAI_API_HOST: &str = "api.x.ai";

/// Split an optional provider prefix off a model id, returning the prefix as
/// written and the bare id. Accepted spellings: `x-ai/`, `xai/` (any case).
fn split_provider_prefix(model_id: &str) -> (&str, &str) {
    for prefix in ["x-ai/", "xai/"] {
        if let Some(head) = model_id.get(..prefix.len())
            && head.eq_ignore_ascii_case(prefix)
        {
            return (&model_id[..prefix.len()], &model_id[prefix.len()..]);
        }
    }
    ("", model_id)
}

/// Strip a provider prefix (`x-ai/grok-4` → `grok-4`) and lowercase.
fn normalize_model_id(model_id: &str) -> String {
    let normalized = model_id.trim().to_ascii_lowercase();
    split_provider_prefix(&normalized).1.to_owned()
}

/// Whether `model_id` names a grok model under any accepted spelling.
fn looks_like_xai(model_id: &str) -> bool {
    normalize_model_id(model_id).starts_with("grok-")
}

/// Resolve xAI provider aliases (including OAuth spellings) to canonical ids.
fn normalize_provider(name: &str) -> String {
    match name.trim().to_ascii_lowercase().as_str() {
        "x-ai" | "x.ai" | "grok" => "xai".to_owned(),
        "grok-oauth" | "xai-oauth" | "x-ai-oauth" | "xai-grok-oauth" => "xai-oauth".to_owned(),
        other => other.to_owned(),
    }
}

/// Whether `raw` opens with a URL scheme (`scheme:` per the RFC 3986 grammar).
fn has_url_scheme(raw: &str) -> bool {
    let Some((scheme, _)) = raw.split_once(':') else {
        return false;
    };
    let mut characters = scheme.chars();
    characters
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && characters.all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '+' | '-' | '.')
        })
}

/// Lowercased hostname of a base URL, parsed with `url::Url` exactly as the
/// runtime transport parses it.
///
/// The host is compared exactly against provider hosts instead of
/// substring-matching the raw URL, so `https://api.x.ai.example/v1` never
/// reads as xAI's endpoint. A bare `host[:port][/path]` (no scheme) is
/// retried with the https scheme. Backslash authority tricks, triple
/// slashes, and userinfo resolve exactly as the WHATWG URL parser resolves
/// them - matching where the transport actually connects - and an
/// unparseable URL (invalid port, non-http scheme, missing host) fails
/// closed to an empty host.
fn base_url_hostname(base_url: &str) -> String {
    let raw = base_url.trim();
    if raw.is_empty() {
        return String::new();
    }
    let attempt = if has_url_scheme(raw) {
        url::Url::parse(raw)
    } else {
        url::Url::parse(&format!("https://{raw}"))
    };
    let host = attempt
        .ok()
        .filter(|parsed| matches!(parsed.scheme(), "http" | "https"))
        .and_then(|parsed| parsed.host_str().map(str::to_owned))
        .unwrap_or_default();
    host.to_ascii_lowercase().trim_end_matches('.').to_owned()
}

/// Normalize a custom provider display name or key for matching.
fn normalize_custom_provider_name(value: &str) -> String {
    value.trim().to_ascii_lowercase().replace(' ', "-")
}

/// Whether `requested` (already normalized) is itself a canonical built-in
/// provider id, so it only ever means a `providers:` entry spelled the same.
fn is_canonical_builtin(requested: &str) -> bool {
    matches!(requested, "xai" | "xai-oauth")
}

/// Stable `custom:` identity for a configured provider entry.
fn custom_provider_slug(normalized: &str) -> String {
    if normalized.starts_with("custom:") {
        normalized.to_owned()
    } else {
        format!("custom:{normalized}")
    }
}

/// Every current and legacy identity accepted for one provider entry.
fn custom_provider_aliases(display_name: &str, provider_key: &str) -> Vec<String> {
    let mut aliases = Vec::new();
    for value in [display_name, provider_key] {
        let raw = value.trim().to_ascii_lowercase();
        if raw.is_empty() {
            continue;
        }
        let normalized = raw.replace(' ', "-");
        if normalized != raw {
            aliases.push(raw);
        }
        aliases.push(normalized.clone());
        aliases.push(custom_provider_slug(&normalized));
    }
    aliases
}

/// Whether a `providers.<name>` block is enabled: default true; only an
/// explicit false-y value hides it from the runtime resolver.
fn provider_entry_enabled(entry: &YamlValue) -> bool {
    match entry.get("enabled") {
        Some(YamlValue::Bool(enabled)) => *enabled,
        Some(YamlValue::String(flag)) => !matches!(
            flag.trim().to_ascii_lowercase().as_str(),
            "false" | "0" | "no" | "off"
        ),
        Some(YamlValue::Number(number)) => number.as_f64().is_some_and(|value| value != 0.0),
        _ => true,
    }
}

/// The endpoint a `providers:` entry declares for itself, when any.
fn entry_base_url(entry: &YamlValue) -> Option<String> {
    for key in ["api", "url", "base_url"] {
        if let Some(url) = entry
            .get(key)
            .and_then(YamlValue::as_str)
            .map(str::trim)
            .filter(|url| !url.is_empty())
        {
            return Some(url.to_owned());
        }
    }
    None
}

/// The `providers:` / legacy `custom_providers:` endpoint the runtime routes
/// `provider` (as written) through, when one owns the route.
///
/// Mirrors the upstream named-custom resolution: a bare canonical built-in
/// name (`xai`, `xai-oauth`) only ever means a `providers:` entry whose key
/// spells that name; an alias (`grok`) scans every entry by display name or
/// key; the first enabled entry that declares its own endpoint wins. Legacy
/// list entries are matched by display name (the upstream transport
/// compatibility filter is not applied; a legacy entry this port reports is
/// one the upstream resolver would have excluded, so the migration at worst
/// leaves a slot alone).
fn named_custom_base_url(provider: &str, doc: &YamlValue) -> Option<String> {
    let requested = normalize_custom_provider_name(provider);
    if requested.is_empty() || requested == "auto" {
        return None;
    }
    let shadowed = is_canonical_builtin(&requested);
    if let Some(providers) = doc.get("providers").and_then(YamlValue::as_mapping) {
        for (key, entry) in providers {
            let key_name = key.as_str().unwrap_or_default();
            let display_name = entry
                .get("name")
                .and_then(YamlValue::as_str)
                .filter(|name| !name.is_empty())
                .unwrap_or(key_name);
            if shadowed && normalize_custom_provider_name(key_name) != requested {
                continue;
            }
            if !shadowed && !custom_provider_aliases(display_name, key_name).contains(&requested) {
                continue;
            }
            if !entry.is_mapping() || !provider_entry_enabled(entry) {
                continue;
            }
            if let Some(base_url) = entry_base_url(entry) {
                return Some(base_url);
            }
        }
    }
    if shadowed {
        return None;
    }
    if let Some(entries) = doc.get("custom_providers").and_then(YamlValue::as_sequence) {
        for entry in entries {
            let Some(name) = entry.get("name").and_then(YamlValue::as_str) else {
                continue;
            };
            let Some(base_url) = entry.get("base_url").and_then(YamlValue::as_str) else {
                continue;
            };
            let provider_key = entry
                .get("provider_key")
                .and_then(YamlValue::as_str)
                .unwrap_or_default();
            if custom_provider_aliases(name, provider_key).contains(&requested) {
                return Some(base_url.trim().to_owned());
            }
        }
    }
    None
}

/// Provider and endpoint facts of one raw slot's route, as the runtime router
/// resolves them.
struct SlotRoute {
    /// Provider the slot's requests name, as written (`None` = no provider
    /// information anywhere).
    provider: Option<String>,
    /// The slot's own `base_url` override, when one is set.
    base_url: Option<String>,
    /// Whether the slot rides the primary transport when it overrides
    /// nothing, so the top-level `base_url` applies.
    inherits_primary_base_url: bool,
}

/// The top-level `provider`, trimmed, when set.
fn top_level_provider(doc: &YamlValue) -> Option<&str> {
    doc.get("provider")
        .and_then(YamlValue::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// The top-level `base_url`, trimmed, when set.
fn top_level_base_url(doc: &YamlValue) -> Option<String> {
    doc.get("base_url")
        .and_then(YamlValue::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

/// A mapping's trimmed string setting, when set.
fn string_setting(slot: &serde_yaml_ng::Mapping, key: &str) -> Option<String> {
    slot.get(key)
        .and_then(YamlValue::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

/// Route of the main model slot: the `model:` mapping's own `provider` unless
/// unset or `auto` (the loader drops `auto`, matching `config.rs`), else the
/// top-level `provider`. The mapping's `base_url` overrides the endpoint and
/// the slot always rides the primary transport.
fn primary_slot_route(main: &serde_yaml_ng::Mapping, doc: &YamlValue) -> SlotRoute {
    SlotRoute {
        provider: main
            .get("provider")
            .and_then(YamlValue::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("auto"))
            .or_else(|| top_level_provider(doc))
            .map(str::to_owned),
        base_url: string_setting(main, "base_url"),
        inherits_primary_base_url: true,
    }
}

/// Route of a section slot (`auxiliary.*:`, `delegation:`): the slot's own
/// `provider` unless unset or `auto` (the loader drops `auto`), else the
/// top-level `provider`. The slot rides the primary transport - so the
/// top-level `base_url` applies - only when it names the same provider the
/// primary does; a different provider builds its own transport from the
/// provider default.
fn section_slot_route(slot: &serde_yaml_ng::Mapping, doc: &YamlValue) -> SlotRoute {
    let top = top_level_provider(doc);
    let provider = slot
        .get("provider")
        .and_then(YamlValue::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("auto"))
        .or(top);
    let inherits_primary_base_url = match (provider, top) {
        (Some(slot_provider), Some(top_provider)) => {
            normalize_provider(slot_provider) == normalize_provider(top_provider)
        }
        (None, None) => true,
        _ => false,
    };
    SlotRoute {
        provider: provider.map(str::to_owned),
        base_url: string_setting(slot, "base_url"),
        inherits_primary_base_url,
    }
}

/// Whether a slot's model id routes to xAI's own endpoint as written.
///
/// Mirrors the runtime router: an explicit `x-ai/` or `xai/` id prefix routes
/// to xAI on its own; otherwise the endpoint the slot resolves - a
/// `providers:` entry under the provider name as written, then the slot's
/// `base_url`, then the top-level `base_url` when the slot rides the primary
/// transport - decides by its host alone. With no endpoint override, only a
/// provider that normalizes to xAI routes to xAI's default endpoint; a slot
/// with no provider information anywhere is decided by `unknown_is_xai` (the
/// main model is left alone, section slots keep the scan's report default).
fn slot_routes_to_xai(
    model: &str,
    route: &SlotRoute,
    doc: &YamlValue,
    unknown_is_xai: bool,
) -> bool {
    let lowered = model.trim().to_ascii_lowercase();
    if lowered.starts_with("x-ai/") || lowered.starts_with("xai/") {
        return true;
    }
    let endpoint = route
        .provider
        .as_deref()
        .and_then(|provider| named_custom_base_url(provider, doc))
        .or_else(|| route.base_url.clone())
        .or_else(|| {
            if route.inherits_primary_base_url {
                top_level_base_url(doc)
            } else {
                None
            }
        });
    if let Some(base_url) = endpoint {
        return base_url_hostname(&base_url) == XAI_API_HOST;
    }
    match route.provider.as_deref() {
        None => unknown_is_xai,
        Some(provider) => matches!(normalize_provider(provider).as_str(), "xai" | "xai-oauth"),
    }
}

/// Python-style truthiness for one raw YAML value.
fn yaml_truthy(value: Option<&YamlValue>) -> bool {
    match value {
        None | Some(YamlValue::Null) => false,
        Some(YamlValue::Bool(flag)) => *flag,
        Some(YamlValue::String(text)) => !text.is_empty(),
        Some(YamlValue::Number(number)) => number.as_f64() != Some(0.0),
        _ => true,
    }
}

/// Plain text of a scalar mapping key, when the key is one.
fn scalar_key_text(value: &YamlValue) -> Option<String> {
    match value {
        YamlValue::String(text) => Some(text.clone()),
        YamlValue::Number(number) => Some(number.to_string()),
        YamlValue::Bool(flag) => Some(flag.to_string()),
        _ => None,
    }
}

/// Record one slot's retired-model reference, when it is one.
fn check_slot(path: &str, model: Option<&str>, issues: &mut Vec<RetirementIssue>) {
    let Some(model) = model else {
        return;
    };
    if !looks_like_xai(model) {
        return;
    }
    let normalized = normalize_model_id(model);
    let Some((_, retired)) = RETIRED_MODELS
        .iter()
        .find(|(id, _)| *id == normalized.as_str())
    else {
        return;
    };
    issues.push(RetirementIssue {
        config_path: path.to_owned(),
        current_model: model.to_owned(),
        replacement: retired.replacement.to_owned(),
        reasoning_effort: retired.reasoning_effort.map(str::to_owned),
        retires_on: RETIREMENT_DATE.to_owned(),
        guide_url: MIGRATION_GUIDE_URL.to_owned(),
    });
}

/// Record one image-generation slot's retired pick, when it is one.
///
/// The image picks carry their own retirement date and guide: the May 15
/// table keeps pointing `grok-imagine-image-pro` at the now-retired quality
/// slug, while the keys image generation reads migrate straight to 2.0.
fn check_image_pick(path: &str, model: Option<&str>, issues: &mut Vec<RetirementIssue>) {
    let Some(model) = model else {
        return;
    };
    if !looks_like_xai(model) {
        return;
    }
    let normalized = normalize_model_id(model);
    let Some((_, pick)) = RETIRED_IMAGE_PICKS
        .iter()
        .find(|(id, _)| *id == normalized.as_str())
    else {
        return;
    };
    issues.push(RetirementIssue {
        config_path: path.to_owned(),
        current_model: model.to_owned(),
        replacement: pick.replacement.to_owned(),
        reasoning_effort: None,
        retires_on: pick.retires_on.to_owned(),
        guide_url: pick.guide_url.to_owned(),
    });
}

/// Walk the mapping at `keys`, requiring a mapping at every step.
fn mapping_at<'a>(doc: &'a YamlValue, keys: &[&str]) -> Option<&'a serde_yaml_ng::Mapping> {
    let mut node = doc;
    for key in keys {
        node = node.get(*key)?;
    }
    node.as_mapping()
}

/// Record one routed slot's retired-model reference, when its route reaches
/// xAI and the id is retired.
///
/// `unknown_is_xai` decides the no-provider-information default: the main
/// model slot is only judged when the config routes it to xAI, while section
/// slots named for a grok id keep the scan's report default (no provider
/// information is not evidence against xAI).
fn check_routed_slot(
    path: &str,
    model: Option<&str>,
    route: &SlotRoute,
    doc: &YamlValue,
    unknown_is_xai: bool,
    issues: &mut Vec<RetirementIssue>,
) {
    let Some(model) = model else {
        return;
    };
    if !slot_routes_to_xai(model, route, doc, unknown_is_xai) {
        return;
    }
    check_slot(path, Some(model), issues);
}

/// Scan the main model slot: a bare root `model: <id>` string, else the
/// `model:` mapping's `default` and `model` aliases - both when both hold
/// the id, so the rewrite keeps the aliases in parity instead of leaving a
/// stale alias behind that the loader would reject as conflicting.
fn scan_main_model(
    root: &serde_yaml_ng::Mapping,
    doc: &YamlValue,
    issues: &mut Vec<RetirementIssue>,
) {
    match root.get("model") {
        Some(YamlValue::String(model)) => {
            let route = SlotRoute {
                provider: top_level_provider(doc).map(str::to_owned),
                base_url: None,
                inherits_primary_base_url: true,
            };
            check_routed_slot("model", Some(model.as_str()), &route, doc, false, issues);
        }
        Some(YamlValue::Mapping(main)) => {
            let route = primary_slot_route(main, doc);
            for key in ["default", "model"] {
                check_routed_slot(
                    &format!("model.{key}"),
                    main.get(key).and_then(YamlValue::as_str),
                    &route,
                    doc,
                    false,
                    issues,
                );
            }
        }
        _ => {}
    }
}

/// Scan every `auxiliary.<name>.model` route (introspective, covering future
/// aux slots), honoring each route's `provider`/`base_url` overrides.
fn scan_auxiliary_routes(doc: &YamlValue, issues: &mut Vec<RetirementIssue>) {
    let Some(auxiliary) = doc.get("auxiliary").and_then(YamlValue::as_mapping) else {
        return;
    };
    for (slot_name, slot_cfg) in auxiliary {
        let Some(slot_cfg) = slot_cfg.as_mapping() else {
            continue;
        };
        let Some(label) = scalar_key_text(slot_name) else {
            continue;
        };
        let route = section_slot_route(slot_cfg, doc);
        check_routed_slot(
            &format!("auxiliary.{label}.model"),
            slot_cfg.get("model").and_then(YamlValue::as_str),
            &route,
            doc,
            true,
            issues,
        );
    }
}

/// Scan one fallback chain's entries (`fallbacks`, `fallback_providers`,
/// `delegation.fallbacks`, `delegation.fallback_providers`). Each entry
/// routes standalone through its own `provider` and `base_url`, exactly as
/// the runtime builds fallback transports.
fn scan_fallback_chain(
    prefix: &str,
    chain: Option<&YamlValue>,
    doc: &YamlValue,
    issues: &mut Vec<RetirementIssue>,
) {
    let Some(entries) = chain.and_then(YamlValue::as_sequence) else {
        return;
    };
    for (index, fallback) in entries.iter().enumerate() {
        let Some(fallback) = fallback.as_mapping() else {
            continue;
        };
        let route = SlotRoute {
            provider: string_setting(fallback, "provider"),
            base_url: string_setting(fallback, "base_url"),
            inherits_primary_base_url: false,
        };
        check_routed_slot(
            &format!("{prefix}[{index}].model"),
            fallback.get("model").and_then(YamlValue::as_str),
            &route,
            doc,
            true,
            issues,
        );
    }
}

/// Scan the delegation slot and its fallback chains, honoring the slot's
/// `provider`/`base_url` overrides.
fn scan_delegation(doc: &YamlValue, issues: &mut Vec<RetirementIssue>) {
    let Some(delegation) = doc.get("delegation").and_then(YamlValue::as_mapping) else {
        return;
    };
    let route = section_slot_route(delegation, doc);
    check_routed_slot(
        "delegation.model",
        delegation.get("model").and_then(YamlValue::as_str),
        &route,
        doc,
        true,
        issues,
    );
    for key in ["fallbacks", "fallback_providers"] {
        scan_fallback_chain(
            &format!("delegation.{key}"),
            delegation.get(key),
            doc,
            issues,
        );
    }
}

/// Scan the top-level fallback chains and the bare `fallback_model`
/// reference, which rides the primary transport.
fn scan_top_level_fallbacks(doc: &YamlValue, issues: &mut Vec<RetirementIssue>) {
    for key in ["fallbacks", "fallback_providers"] {
        scan_fallback_chain(key, doc.get(key), doc, issues);
    }
    let route = SlotRoute {
        provider: top_level_provider(doc).map(str::to_owned),
        base_url: None,
        inherits_primary_base_url: true,
    };
    check_routed_slot(
        "fallback_model",
        doc.get("fallback_model").and_then(YamlValue::as_str),
        &route,
        doc,
        true,
        issues,
    );
}

/// Scan the fixed xAI-named slots (`tts.xai.model`,
/// `plugins.image_gen.xai.model`): these route to xAI by construction.
fn scan_fixed_slots(doc: &YamlValue, issues: &mut Vec<RetirementIssue>) {
    for (path, keys) in [
        ("tts.xai.model", &["tts", "xai"][..]),
        (
            "plugins.image_gen.xai.model",
            &["plugins", "image_gen", "xai"][..],
        ),
    ] {
        if let Some(section) = mapping_at(doc, keys) {
            check_slot(
                path,
                section.get("model").and_then(YamlValue::as_str),
                issues,
            );
        }
    }
}

/// Scan the web search slot (`web.xai.model`).
///
/// Only the retired build model is reported here: other providers may still
/// serve it, and `auxiliary` can point at one, so no route judgment applies.
fn scan_web_search_pick(doc: &YamlValue, issues: &mut Vec<RetirementIssue>) {
    let Some(section) = mapping_at(doc, &["web", "xai"]) else {
        return;
    };
    let Some(model) = section.get("model").and_then(YamlValue::as_str) else {
        return;
    };
    if normalize_model_id(model) != RETIRED_WEB_SEARCH_MODEL {
        return;
    }
    issues.push(RetirementIssue {
        config_path: "web.xai.model".to_owned(),
        current_model: model.to_owned(),
        replacement: WEB_SEARCH_REPLACEMENT.to_owned(),
        reasoning_effort: None,
        retires_on: WEB_SEARCH_RETIREMENT_DATE.to_owned(),
        guide_url: WEB_SEARCH_GUIDE_URL.to_owned(),
    });
}

/// Scan the image-generation slots image generation actually reads: the
/// plugin's own `image_gen.xai.model` always, and `image_gen.model` (what
/// `hermes tools` writes) when the section's provider is xAI, matched
/// trimmed and case-insensitively.
fn scan_image_gen_picks(doc: &YamlValue, issues: &mut Vec<RetirementIssue>) {
    let Some(image_gen) = doc.get("image_gen").and_then(YamlValue::as_mapping) else {
        return;
    };
    check_image_pick(
        "image_gen.xai.model",
        image_gen
            .get("xai")
            .and_then(|xai| xai.get("model"))
            .and_then(YamlValue::as_str),
        issues,
    );
    let provider_is_xai = image_gen
        .get("provider")
        .and_then(YamlValue::as_str)
        .is_some_and(|provider| provider.trim().eq_ignore_ascii_case("xai"));
    if provider_is_xai {
        check_image_pick(
            "image_gen.model",
            image_gen.get("model").and_then(YamlValue::as_str),
            issues,
        );
    }
}

/// Walk all model slots in a raw config document and return retirement issues.
///
/// Slots scanned: the main model (a bare root `model: <id>` string, else both
/// `default`/`model` aliases inside the `model:` mapping - the aliases the
/// loader treats as spellings of one id), `web.xai.model` (the retired web
/// search build model only), `auxiliary.<any>.model` (introspective, covering
/// future aux slots), `delegation.model`, `tts.xai.model`,
/// `plugins.image_gen.xai.model`, the bare `fallback_model`, and every
/// `fallbacks`/`fallback_providers` entry model at the top level and under
/// `delegation:`, plus the image-generation picks `image_gen.xai.model` and
/// `image_gen.model` (the latter only when `image_gen.provider` is xAI).
/// Slot routes honor their own `provider` (with `auto` meaning unset,
/// matching the loader) and `base_url` overrides, so a slot pointed at a
/// relay host is left alone.
#[must_use]
pub fn find_retired_xai_refs(doc: &YamlValue) -> Vec<RetirementIssue> {
    let mut issues = Vec::new();
    let Some(root) = doc.as_mapping() else {
        return issues;
    };
    scan_main_model(root, doc, &mut issues);
    scan_web_search_pick(doc, &mut issues);
    scan_auxiliary_routes(doc, &mut issues);
    scan_delegation(doc, &mut issues);
    scan_top_level_fallbacks(doc, &mut issues);
    scan_fixed_slots(doc, &mut issues);
    scan_image_gen_picks(doc, &mut issues);
    issues
}

/// Scan the raw YAML config at `path` for retired xAI model references.
///
/// A missing or empty config holds no retired references, so the scan yields
/// no issues. The file is read with the same bounds, symlink refusal, and
/// alias pre-scan as [`crate::HermesConfig::load`].
///
/// # Errors
///
/// Returns an error when the file cannot be read safely or is not valid YAML.
pub fn find_retired_xai_refs_in_file(path: &Path) -> HermesResult<Vec<RetirementIssue>> {
    let Some(raw) = paths::read_regular_string_bounded(path, MAX_YAML_FILE_BYTES, "config file")?
    else {
        return Ok(Vec::new());
    };
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    reject_yaml_aliases(&raw)?;
    let doc: YamlValue = serde_yaml_ng::from_str(&raw)?;
    Ok(find_retired_xai_refs(&doc))
}

/// Whether `dotted_path` addresses the main model slot.
fn is_main_slot(dotted_path: &str) -> bool {
    dotted_path.split('.').next() == Some("model")
}

/// The id the migration writes for `issue`.
///
/// An explicit provider prefix on the current id (`x-ai/`, `xai/`, any case
/// spelling) is preserved on the replacement in every slot, so OpenRouter
/// and multi-provider routes stay routable (`x-ai/grok-4.3`).
fn written_model(issue: &RetirementIssue) -> String {
    let (prefix, _) = split_provider_prefix(issue.current_model.trim());
    format!("{prefix}{}", issue.replacement)
}

/// One-line human-readable rendering of a retirement issue.
#[must_use]
pub fn format_issue(issue: &RetirementIssue) -> String {
    let written = written_model(issue);
    let mut parts = vec![format!(
        "{}: '{}' → use '{}'",
        issue.config_path, issue.current_model, written
    )];
    if let Some(effort) = issue.reasoning_effort.as_deref()
        && is_main_slot(&issue.config_path)
    {
        // Main-model reasoning is read from agent.reasoning_overrides; the
        // migration writes none.
        parts.push(format!(
            "({written} reasons by default; to keep reasoning off for it add \
             agent.reasoning_overrides: {{{written}: {effort}}} (this also applies to any \
             other use of {written}))"
        ));
    } else if let Some(effort) = issue.reasoning_effort.as_deref() {
        parts.push(format!("(set reasoning_effort: \"{effort}\")"));
    }
    parts.push(format!("[xAI retirement: {}]", issue.retires_on));
    parts.join(" ")
}

/// Distinct migration-guide URLs among `issues`, sorted for stable output.
#[must_use]
pub fn guide_urls(issues: &[RetirementIssue]) -> Vec<String> {
    let mut urls: BTreeSet<&str> = BTreeSet::new();
    for issue in issues {
        if !issue.guide_url.is_empty() {
            urls.insert(issue.guide_url.as_str());
        }
    }
    urls.into_iter().map(str::to_owned).collect()
}

/// `VAR` from a `${VAR}` / `${VAR:-x}` reference (the upstream loader
/// expands these before routing).
fn env_var_name(raw: &str) -> String {
    let Some(start) = raw.find("${") else {
        return raw.to_owned();
    };
    let rest = &raw[start + 2..];
    let name = rest
        .split('}')
        .next()
        .unwrap_or_default()
        .split(':')
        .next()
        .unwrap_or_default()
        .trim();
    if name.is_empty() {
        raw.to_owned()
    } else {
        name.to_owned()
    }
}

/// Split a `key[index]` path segment into its mapping key and sequence
/// index; `None` when the segment is a plain mapping key or the bracketed
/// index is not a valid number.
fn split_indexed_segment(segment: &str) -> Option<(&str, usize)> {
    let (key, rest) = segment.split_once('[')?;
    let index = rest.strip_suffix(']')?.parse::<usize>().ok()?;
    Some((key, index))
}

/// Resolve a dotted slot path to (parent mapping, leaf key) in the raw document.
///
/// The main model is reported as the scan normalizes it (`model` or
/// `model.default`); its raw home is a root `model: <id>` string, else the
/// exact alias the issue names when it still holds a plain string - so a
/// dual-alias mapping rewrites the slot the scan reported - else the first
/// set of `default`/`model`/`name` (the order the loader's alias
/// normalization reads). A nested mapping under those keys migrates the
/// inner `model`/`default` string. Other paths walk mapping keys with
/// optional `[index]` sequence steps (`fallbacks[0].model`).
fn walk_to_parent<'a>(
    doc: &'a mut YamlValue,
    dotted_path: &str,
) -> Option<(&'a mut serde_yaml_ng::Mapping, String)> {
    if is_main_slot(dotted_path) {
        let root = doc.as_mapping_mut()?;
        if root.get("model").is_some_and(YamlValue::is_string) {
            return Some((root, "model".to_owned()));
        }
        let raw = root.get_mut("model")?.as_mapping_mut()?;
        if let Some((_, named)) = dotted_path.split_once('.')
            && raw.get(named).is_some_and(YamlValue::is_string)
        {
            return Some((raw, named.to_owned()));
        }
        for key in ["default", "model", "name"] {
            let Some(value) = raw.get(key) else {
                continue;
            };
            if value.is_mapping() {
                // A nested mapping carries the model under `model` or `default`.
                for inner in ["model", "default"] {
                    if value
                        .get(inner)
                        .and_then(YamlValue::as_str)
                        .is_some_and(|text| !text.is_empty())
                    {
                        let parent = raw.get_mut(key)?.as_mapping_mut()?;
                        return Some((parent, inner.to_owned()));
                    }
                }
            } else if yaml_truthy(Some(value)) {
                return Some((raw, key.to_owned()));
            }
        }
        return None;
    }
    let mut segments: Vec<&str> = dotted_path.split('.').collect();
    let leaf = segments.pop().unwrap_or_default();
    let mut node = doc;
    for segment in segments {
        node = match split_indexed_segment(segment) {
            Some((key, index)) => node.get_mut(key)?.as_sequence_mut()?.get_mut(index)?,
            None => node.get_mut(segment)?,
        };
    }
    Some((node.as_mapping_mut()?, leaf.to_owned()))
}

/// Read up to `max_bytes` from a regular, non-symlink file.
///
/// Opens the file via [`paths::open_regular_nofollow`] and bounds the read with
/// `.take(max_bytes + 1)` so symlink swaps, non-regular entries, and files
/// exceeding the byte limit fail closed without unbounded allocation.
fn read_regular_bytes_bounded(path: &Path, max_bytes: u64, label: &str) -> HermesResult<Vec<u8>> {
    use std::io::Read as _;

    let Some((file, meta)) = paths::open_regular_nofollow(path, label, false)? else {
        return Err(HermesError::NotFound(format!(
            "{label} not found: {}",
            path.display()
        )));
    };
    if meta.len() > max_bytes {
        return Err(HermesError::Security(format!(
            "{label} exceeds the {max_bytes}-byte limit: {}",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(HermesError::Security(format!(
            "{label} exceeds the {max_bytes}-byte limit: {}",
            path.display()
        )));
    }
    Ok(bytes)
}

/// Copy `config_path` to the profile's config-backup directory with the
/// migration reason in the name.
///
/// Returns `Ok(None)` when the newest backup for the reason already holds
/// identical bytes (no second copy needed). Every other failure - an
/// unreadable, oversized, or non-regular config, a backup directory that cannot
/// be created or tightened to owner-only `0700` permissions, an existing
/// destination (never write through a planted link), or a failed copy -
/// surfaces as an error, so a migration with backups enabled fails closed
/// instead of rewriting a config it failed to back up. The copy is written
/// with owner-only permissions regardless of the source's mode.
///
/// # Errors
///
/// Returns an error when any backup step fails, propagating I/O and
/// path-confinement errors from the filesystem helpers.
fn backup_config(config_path: &Path, reason: &str) -> HermesResult<Option<PathBuf>> {
    let current = read_regular_bytes_bounded(config_path, MAX_YAML_FILE_BYTES, "config file")?;
    if current.is_empty() {
        return Err(HermesError::NotFound(format!(
            "config file is empty: {}",
            config_path.display()
        )));
    }
    let Some(file_name) = config_path.file_name().and_then(|name| name.to_str()) else {
        return Err(HermesError::Config(format!(
            "config file name is not UTF-8: {}",
            config_path.display()
        )));
    };
    let root = config_path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .join("backups")
        .join("config");
    paths::ensure_private_dir(&root)?;
    let prefix = format!("{file_name}.{reason}.");
    let mut existing: Vec<PathBuf> = std::fs::read_dir(&root)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            std::fs::symlink_metadata(path).is_ok_and(|meta| meta.is_file())
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with(&prefix))
        })
        .collect();
    existing.sort();
    existing.reverse();

    if let Some(newest) = existing.first()
        && read_regular_bytes_bounded(newest, MAX_YAML_FILE_BYTES, "config backup")
            .is_ok_and(|previous| previous == current)
    {
        return Ok(None);
    }
    let now = time::OffsetDateTime::now_utc();
    let timestamp = format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        now.year(),
        u8::from(now.month()),
        now.day(),
        now.hour(),
        now.minute(),
        now.second()
    );
    let mut chosen = None;
    for seq in 0_u16..1000 {
        let candidate = if seq == 0 {
            root.join(format!("{prefix}{timestamp}"))
        } else {
            root.join(format!("{prefix}{timestamp}.{seq:03}"))
        };
        match std::fs::symlink_metadata(&candidate) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                chosen = Some(candidate);
                break;
            }
            Ok(meta) if meta.is_file() => {}
            Ok(_) => {
                return Err(HermesError::Security(format!(
                    "refusing to write backup next to non-regular path: {}",
                    candidate.display()
                )));
            }
            Err(error) => return Err(HermesError::Io(error)),
        }
    }
    let Some(dest) = chosen else {
        return Err(HermesError::Security(format!(
            "refusing to replace an existing backup file in {}",
            root.display()
        )));
    };
    paths::write_private_new(&dest, &current)?;
    let mut kept = Vec::with_capacity(KEEP_BACKUPS);
    kept.push(dest.clone());
    kept.extend(existing);
    for stale in kept.iter().skip(KEEP_BACKUPS) {
        let _ = std::fs::remove_file(stale);
    }
    Ok(Some(dest))
}

/// Atomically rewrite `config_path` with `bytes`.
///
/// The replacement is staged beside the config as a new owner-only file and
/// renamed over it, so a crash mid-write can never truncate the config. A
/// symlinked or non-regular config is refused rather than written through.
fn write_config_atomic(config_path: &Path, bytes: &[u8]) -> HermesResult<()> {
    let parent = config_path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    paths::ensure_private_dir(parent)?;
    match std::fs::symlink_metadata(config_path) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => {
            return Err(HermesError::Security(format!(
                "refusing to replace non-regular config file: {}",
                config_path.display()
            )));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(HermesError::NotFound(format!(
                "config file not found: {}",
                config_path.display()
            )));
        }
        Err(error) => return Err(error.into()),
    }
    let temp_path = parent.join(format!(".hermes-migrate-{}.tmp", uuid::Uuid::new_v4()));
    paths::write_private_new(&temp_path, bytes)?;
    let mut guard = TempFileGuard::new(&temp_path);
    std::fs::rename(&temp_path, config_path)?;
    guard.disarm();
    Ok(())
}

/// Rewrite `config_path` in place, migrating every issue the scan found.
///
/// The document round-trips through the raw YAML tree, so every unmodeled key
/// and the file's mapping order survive. Unless `backup` is `false`, a copy
/// goes to `backups/config/` stamped with the reason `pre-migrate-xai`; a
/// failed backup surfaces as an error and leaves the config untouched. A
/// slot whose raw value reads an environment variable is left as-is with a
/// note, and a slot whose raw value no longer matches the scanned id - any
/// slot, not only the main model - is skipped (a managed overlay supplies
/// it, or the file changed between scan and apply).
///
/// # Errors
///
/// Returns an error when the config is missing, unreadable, unsafe to parse
/// or rewrite, fails YAML round-tripping, or when backups are enabled and
/// the backup cannot be created.
pub fn apply_migration(
    config_path: &Path,
    issues: &[RetirementIssue],
    backup: bool,
) -> HermesResult<ApplyResult> {
    if issues.is_empty() {
        return Ok(ApplyResult {
            file_path: config_path.to_path_buf(),
            backup_path: None,
            issues_resolved: Vec::new(),
            config_changed: false,
            notes: Vec::new(),
        });
    }
    let Some(raw) =
        paths::read_regular_string_bounded(config_path, MAX_YAML_FILE_BYTES, "config file")?
    else {
        return Err(HermesError::NotFound(format!(
            "config file not found: {}",
            config_path.display()
        )));
    };
    if raw.trim().is_empty() {
        return Ok(ApplyResult {
            file_path: config_path.to_path_buf(),
            backup_path: None,
            issues_resolved: Vec::new(),
            config_changed: false,
            notes: Vec::new(),
        });
    }
    reject_yaml_aliases(&raw)?;
    let mut doc: YamlValue = serde_yaml_ng::from_str(&raw)?;

    let mut resolved: Vec<RetirementIssue> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    for issue in issues {
        let Some((parent_map, leaf)) = walk_to_parent(&mut doc, &issue.config_path) else {
            continue; // slot vanished between scan and apply
        };
        let raw_value = parent_map.get(leaf.as_str()).cloned();
        if let Some(text) = raw_value.as_ref().and_then(YamlValue::as_str)
            && text.contains("${")
        {
            // The file reads an env var: rewriting the literal would drop
            // that indirection.
            notes.push(format!(
                "{} reads {} (= {}): set {}={}",
                issue.config_path,
                text,
                issue.current_model,
                env_var_name(text),
                written_model(issue)
            ));
            continue;
        }
        if raw_value.as_ref().and_then(YamlValue::as_str) != Some(issue.current_model.as_str()) {
            continue; // the scanned slot is not this file's value any more
        }
        parent_map.insert(
            YamlValue::String(leaf),
            YamlValue::String(written_model(issue)),
        );
        if issue.reasoning_effort.is_some() && !is_main_slot(&issue.config_path) {
            parent_map.insert(
                YamlValue::String("reasoning_effort".to_owned()),
                YamlValue::String(issue.reasoning_effort.clone().unwrap_or_default()),
            );
        }
        resolved.push(issue.clone());
    }
    if resolved.is_empty() {
        return Ok(ApplyResult {
            file_path: config_path.to_path_buf(),
            backup_path: None,
            issues_resolved: Vec::new(),
            config_changed: false,
            notes,
        });
    }

    let backup_path = if backup {
        backup_config(config_path, BACKUP_REASON)?
    } else {
        None
    };
    let rendered = serde_yaml_ng::to_string(&doc)?;
    write_config_atomic(config_path, rendered.as_bytes())?;

    Ok(ApplyResult {
        file_path: config_path.to_path_buf(),
        backup_path,
        issues_resolved: resolved,
        config_changed: true,
        notes,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn doc(raw: &str) -> YamlValue {
        serde_yaml_ng::from_str(raw).unwrap()
    }

    fn paths(issues: &[RetirementIssue]) -> Vec<String> {
        issues
            .iter()
            .map(|issue| issue.config_path.clone())
            .collect()
    }

    #[test]
    fn retired_table_maps_every_replacement_and_effort() {
        let replacement = |id: &str| {
            RETIRED_MODELS
                .iter()
                .find(|(retired, _)| *retired == id)
                .map(|(_, model)| model)
        };
        assert_eq!(replacement("grok-3").unwrap().replacement, "grok-4.3");
        assert_eq!(replacement("grok-4-0709").unwrap().replacement, "grok-4.3");
        assert_eq!(
            replacement("grok-imagine-image-pro").unwrap().replacement,
            "grok-imagine-image-quality"
        );
        assert_eq!(
            replacement("grok-4-fast-non-reasoning")
                .unwrap()
                .reasoning_effort,
            Some("none")
        );
        assert_eq!(
            replacement("grok-4-1-fast-non-reasoning")
                .unwrap()
                .reasoning_effort,
            Some("none")
        );
        assert_eq!(
            replacement("grok-4-fast-reasoning")
                .unwrap()
                .reasoning_effort,
            None
        );
        assert!(replacement("grok-5").is_none());
    }

    #[test]
    fn scan_finds_main_model_slots_in_every_raw_home() {
        // Bare root string on an xAI route.
        let issues = find_retired_xai_refs(&doc("provider: xai\nmodel: grok-3\n"));
        assert_eq!(paths(&issues), vec!["model".to_owned()]);
        assert_eq!(issues[0].current_model, "grok-3");
        assert_eq!(issues[0].replacement, "grok-4.3");

        // Structured model mapping, `default` alias.
        let issues =
            find_retired_xai_refs(&doc("provider: grok\nmodel:\n  default: grok-4-0709\n"));
        assert_eq!(paths(&issues), vec!["model.default".to_owned()]);

        // Structured model mapping, `model` alias when default is unset.
        let issues = find_retired_xai_refs(&doc("provider: x-ai\nmodel:\n  model: grok-3\n"));
        assert_eq!(paths(&issues), vec!["model.model".to_owned()]);

        // A bare grok id on another provider may be served by that provider,
        // so it is left alone; the mapping's provider wins over the root's.
        assert_eq!(
            find_retired_xai_refs(&doc("provider: custom\nmodel: grok-3\n")).len(),
            0
        );
        assert_eq!(
            find_retired_xai_refs(&doc("model:\n  provider: local\n  default: grok-3\n")).len(),
            0
        );
        // An explicit x-ai/ or xai/ id prefix routes to xAI on its own.
        let issues = find_retired_xai_refs(&doc("provider: openrouter\nmodel: x-ai/grok-3\n"));
        assert_eq!(paths(&issues), vec!["model".to_owned()]);
        assert_eq!(issues[0].current_model, "x-ai/grok-3");

        // Every xAI provider alias is recognized.
        for alias in [
            "xai",
            "x-ai",
            "x.ai",
            "grok",
            "xai-oauth",
            "grok-oauth",
            "XAI",
            " Grok ",
        ] {
            assert_ne!(
                find_retired_xai_refs(&doc(&format!("provider: {alias}\nmodel: grok-3\n"))).len(),
                0,
                "alias {alias:?}"
            );
        }
        // A non-retired grok id on an xAI route is not an issue.
        assert_eq!(
            find_retired_xai_refs(&doc("provider: xai\nmodel: grok-4.3\n")).len(),
            0
        );
        // A missing, non-string, or non-mapping model is not an issue.
        assert_eq!(find_retired_xai_refs(&doc("provider: xai\n")).len(), 0);
        assert_eq!(
            find_retired_xai_refs(&doc("provider: xai\nmodel: 7\n")).len(),
            0
        );
        assert_eq!(find_retired_xai_refs(&YamlValue::Null).len(), 0);
    }

    #[test]
    fn scan_finds_auxiliary_delegation_tts_and_plugin_slots() {
        let issues = find_retired_xai_refs(&doc(
            "auxiliary:\n  vision:\n    model: grok-4-fast-reasoning\n  title:\n    model: gpt-4o-mini\n\ndelegation:\n  model: grok-4-1-fast-non-reasoning\n\ntts:\n  xai:\n    model: grok-3\n\nplugins:\n  image_gen:\n    xai:\n      model: grok-imagine-image-pro\n",
        ));
        assert_eq!(
            paths(&issues),
            vec![
                "auxiliary.vision.model".to_owned(),
                "delegation.model".to_owned(),
                "tts.xai.model".to_owned(),
                "plugins.image_gen.xai.model".to_owned(),
            ]
        );
        assert_eq!(
            issues
                .iter()
                .find(|issue| issue.config_path == "delegation.model")
                .unwrap()
                .reasoning_effort
                .as_deref(),
            Some("none")
        );
        // Non-dict sections are skipped without failing the scan.
        assert_eq!(
            find_retired_xai_refs(&doc("delegation: disabled\ntts: []\n")).len(),
            0
        );
    }

    #[test]
    fn scan_covers_the_image_gen_keys_the_picker_and_plugin_read() {
        // `hermes tools` writes `image_gen.model`; the plugin also reads
        // `image_gen.xai.model`; both migrate straight to 2.0 with their own
        // retirement date and guide.
        let picked = doc("image_gen:\n  provider: xai\n  model: grok-imagine-image-quality\n");
        let issues = find_retired_xai_refs(&picked);
        assert_eq!(paths(&issues), vec!["image_gen.model".to_owned()]);
        assert_eq!(issues[0].replacement, "grok-imagine-image-2.0");
        assert_eq!(issues[0].retires_on, "November 2, 2026");
        assert_eq!(issues[0].guide_url, IMAGE_GUIDE_URL);

        let nested =
            doc("image_gen:\n  provider: xai\n  xai:\n    model: grok-imagine-image-pro\n");
        let issues = find_retired_xai_refs(&nested);
        assert_eq!(paths(&issues), vec!["image_gen.xai.model".to_owned()]);
        assert_eq!(issues[0].replacement, "grok-imagine-image-2.0");
        assert_eq!(issues[0].retires_on, RETIREMENT_DATE);

        // Another provider's section is never scanned, and a provider value
        // with surrounding whitespace still matches xAI.
        assert_eq!(
            find_retired_xai_refs(&doc(
                "image_gen:\n  provider: fal\n  model: grok-imagine-image-quality\n"
            ))
            .len(),
            0
        );
        let spaced = doc("image_gen:\n  provider: ' xai '\n  model: grok-imagine-image-quality\n");
        assert_eq!(
            paths(&find_retired_xai_refs(&spaced)),
            vec!["image_gen.model".to_owned()]
        );
    }

    #[test]
    fn scan_reports_only_the_retired_web_search_build_model() {
        // The web search slot reports the retired build model only: the
        // replacement default and any other id stay quiet, and no other slot
        // reports the build model (other providers may still serve it).
        let retired = doc("web:\n  backend: xai\n  xai:\n    model: grok-build-0.1\n");
        let issues = find_retired_xai_refs(&retired);
        assert_eq!(paths(&issues), vec!["web.xai.model".to_owned()]);
        assert_eq!(issues[0].replacement, "grok-4.7");
        assert_eq!(issues[0].retires_on, "November 19, 2026");
        assert_eq!(issues[0].guide_url, WEB_SEARCH_GUIDE_URL);

        assert_eq!(
            find_retired_xai_refs(&doc("web:\n  xai:\n    model: grok-4.7\n")).len(),
            0
        );
        assert_eq!(
            find_retired_xai_refs(&doc("web:\n  xai:\n    model: grok-4.3\n")).len(),
            0
        );
        assert_eq!(
            find_retired_xai_refs(&doc(
                "auxiliary:\n  compression:\n    provider: opencode-zen\n    model: grok-build-0.1\n"
            ))
            .len(),
            0
        );
    }

    #[test]
    fn guide_urls_are_distinct_and_sorted() {
        let issues = find_retired_xai_refs(&doc(
            "provider: xai\nmodel: grok-3\nimage_gen:\n  provider: xai\n  model: grok-imagine-image-quality\nweb:\n  xai:\n    model: grok-build-0.1\n",
        ));
        assert_eq!(
            guide_urls(&issues),
            vec![
                "https://docs.x.ai/developers/migration/imagine-image-quality-nov-2".to_owned(),
                "https://docs.x.ai/developers/migration/may-15-retirement".to_owned(),
                "https://docs.x.ai/developers/release-notes".to_owned(),
            ]
        );
        // An issue without a guide contributes nothing.
        assert_eq!(guide_urls(&[]).len(), 0);
    }

    #[test]
    fn apply_leaves_a_pick_the_file_does_not_hold_alone() {
        // The scan reads the merged config: a retired pick from a managed
        // layer must not overwrite the user's own value.
        let dir = tempfile::tempdir().unwrap();
        let path = write_config(
            dir.path(),
            "image_gen:\n  provider: fal\n  model: fal-ai/x\n",
        );
        let issues = find_retired_xai_refs(&doc(
            "image_gen:\n  provider: xai\n  model: grok-imagine-image-quality\n",
        ));
        assert_ne!(issues.len(), 0);
        let result = apply_migration(&path, &issues, false).unwrap();
        assert!(!result.config_changed);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "image_gen:\n  provider: fal\n  model: fal-ai/x\n"
        );

        // Same for the web search pick: the file holds its own model, so the
        // scanned pick is left alone while the real one migrates.
        let raw = "web:\n  xai:\n    model: grok-build-0.1  # mine\nauxiliary:\n  compression:\n    provider: opencode-zen\n    model: grok-build-0.1\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        assert_eq!(
            issues
                .iter()
                .map(|issue| (issue.config_path.as_str(), issue.replacement.as_str()))
                .collect::<Vec<_>>(),
            vec![("web.xai.model", "grok-4.7")]
        );
        assert!(
            apply_migration(&path, &issues, false)
                .unwrap()
                .config_changed
        );
        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(saved.contains("model: grok-4.7"), "{saved}");
        assert!(saved.contains("model: grok-build-0.1"), "{saved}");
        assert_eq!(find_retired_xai_refs(&doc(&saved)).len(), 0);
    }

    #[test]
    fn user_defined_endpoints_under_the_provider_name_own_the_route() {
        // A providers: entry under the name as written wins at runtime: the
        // model is xAI's only when that endpoint is api.x.ai itself.
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: xai\nmodel: grok-3\nproviders:\n  xai:\n    base_url: https://my-relay.example/v1\n"
            ))
            .len(),
            0
        );
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\nmodel: grok-3\nproviders:\n  xai:\n    base_url: https://api.x.ai/v1\n"
            ))
            .len(),
            0
        );
        // Any case spelling of the canonical key applies, and a disabled or
        // endpoint-less entry keeps the built-in xAI route.
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\nmodel: grok-3\nproviders:\n  XAI:\n    base_url: https://api.x.ai/v1\n"
            ))
            .len(),
            0
        );
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\nmodel: grok-3\nproviders:\n  xai:\n    enabled: false\n    base_url: https://my-relay.example/v1\n"
            ))
            .len(),
            0
        );
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\nmodel: grok-3\nproviders:\n  xai:\n    key_env: XAI_API_KEY\n"
            ))
            .len(),
            0
        );
        // An alias spelling (grok) matches entries by name or key, including
        // the legacy list view; a relay endpoint leaves the model alone.
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: grok\nmodel: grok-3\nproviders:\n  grok-relay:\n    name: grok\n    base_url: https://relay.example/v1\n"
            ))
            .len(),
            0
        );
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: grok\nmodel: grok-3\ncustom_providers:\n  - name: grok\n    base_url: https://legacy-relay.example/v1\n"
            ))
            .len(),
            0
        );
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: grok\nmodel: grok-3\ncustom_providers:\n  - name: grok\n    base_url: https://api.x.ai/v1\n"
            ))
            .len(),
            0
        );
        // A malformed legacy entry is skipped, not fatal to the lookup.
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: grok\nmodel: grok-3\ncustom_providers:\n  - url: https://no-name.example/v1\n  - name: grok\n    base_url: https://api.x.ai/v1\n"
            ))
            .len(),
            0
        );
        // A provider that is not an xAI alias is left alone entirely.
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: custom\nmodel: grok-3\nproviders:\n  custom:\n    base_url: https://api.example/v1\n"
            ))
            .len(),
            0
        );
    }

    #[test]
    fn base_url_hostname_parses_hosts_not_substrings() {
        assert_eq!(base_url_hostname("https://api.x.ai/v1"), "api.x.ai");
        assert_eq!(base_url_hostname("http://api.x.ai/v1"), "api.x.ai");
        assert_eq!(base_url_hostname("api.x.ai"), "api.x.ai");
        assert_eq!(base_url_hostname("api.x.ai/v1"), "api.x.ai");
        assert_eq!(base_url_hostname("https://api.x.ai:443/v1"), "api.x.ai");
        assert_eq!(base_url_hostname("https://api.x.ai./v1"), "api.x.ai");
        assert_eq!(base_url_hostname("https://API.X.AI/v1"), "api.x.ai");
        assert_eq!(
            base_url_hostname("https://user:pass@api.x.ai/v1"),
            "api.x.ai"
        );
        assert_eq!(base_url_hostname("https://[::1]:8443/v1"), "[::1]");
        assert_eq!(base_url_hostname(""), "");
        // A host suffix or path fragment is not the provider host.
        assert_eq!(
            base_url_hostname("https://api.x.ai.example/v1"),
            "api.x.ai.example"
        );
        assert_eq!(
            base_url_hostname("https://proxy.test/api.x.ai/v1"),
            "proxy.test"
        );
    }

    #[test]
    fn base_url_hostname_resolves_spoofing_tricks_like_the_transport() {
        // A backslash ends the authority for http(s), so the transport
        // connects to the host before it and everything after is path:
        // the classification follows the real destination.
        assert_eq!(
            base_url_hostname("https://api.x.ai\\@evil.example/v1"),
            "api.x.ai"
        );
        assert_eq!(
            base_url_hostname("https://evil.example\\@api.x.ai/v1"),
            "evil.example"
        );
        // Triple slashes collapse into the authority-skipping state.
        assert_eq!(base_url_hostname("https:///api.x.ai/v1"), "api.x.ai");
        // An invalid or out-of-range port fails closed: the transport would
        // refuse the URL, so no host is reported.
        assert_eq!(base_url_hostname("https://api.x.ai:not-a-port/v1"), "");
        assert_eq!(base_url_hostname("https://api.x.ai:99999/v1"), "");
        // A non-http(s) scheme is never a provider endpoint.
        assert_eq!(base_url_hostname("ftp://api.x.ai/v1"), "");
        // A bare `::1` is not a DNS name and a missing host has none.
        assert_eq!(base_url_hostname("https://::1/v1"), "");
        assert_eq!(base_url_hostname("https://"), "");
    }

    #[test]
    fn written_model_preserves_provider_prefixes_on_every_slot() {
        let issue = |path: &str, current: &str| RetirementIssue {
            config_path: path.to_owned(),
            current_model: current.to_owned(),
            replacement: "grok-4.3".to_owned(),
            reasoning_effort: None,
            retires_on: RETIREMENT_DATE.to_owned(),
            guide_url: MIGRATION_GUIDE_URL.to_owned(),
        };
        assert_eq!(
            written_model(&issue("model", "grok-3")),
            "grok-4.3".to_owned()
        );
        for path in [
            "model.default",
            "model.model",
            "auxiliary.vision.model",
            "delegation.model",
            "tts.xai.model",
            "plugins.image_gen.xai.model",
            "fallback_model",
            "fallbacks[0].model",
            "delegation.fallbacks[1].model",
        ] {
            assert_eq!(
                written_model(&issue(path, "x-ai/grok-3")),
                "x-ai/grok-4.3".to_owned(),
                "{path}"
            );
        }
        // The prefix is preserved exactly as written, any case spelling.
        assert_eq!(
            written_model(&issue("model", "XAI/grok-3")),
            "XAI/grok-4.3".to_owned()
        );
        assert_eq!(
            written_model(&issue("delegation.model", "xai/grok-3")),
            "xai/grok-4.3".to_owned()
        );
    }

    #[test]
    fn format_issue_renders_effort_guidance_per_slot_kind() {
        let mut issue = RetirementIssue {
            config_path: "auxiliary.vision.model".to_owned(),
            current_model: "grok-4-fast-non-reasoning".to_owned(),
            replacement: "grok-4.3".to_owned(),
            reasoning_effort: Some("none".to_owned()),
            retires_on: RETIREMENT_DATE.to_owned(),
            guide_url: MIGRATION_GUIDE_URL.to_owned(),
        };
        assert_eq!(
            format_issue(&issue),
            "auxiliary.vision.model: 'grok-4-fast-non-reasoning' → use 'grok-4.3' (set reasoning_effort: \"none\") [xAI retirement: May 15, 2026]".to_owned()
        );
        issue.config_path = "model".to_owned();
        assert_eq!(
            format_issue(&issue),
            "model: 'grok-4-fast-non-reasoning' → use 'grok-4.3' (grok-4.3 reasons by default; to keep reasoning off for it add agent.reasoning_overrides: {grok-4.3: none} (this also applies to any other use of grok-4.3)) [xAI retirement: May 15, 2026]".to_owned()
        );
        issue.reasoning_effort = None;
        assert_eq!(
            format_issue(&issue),
            "model: 'grok-4-fast-non-reasoning' → use 'grok-4.3' [xAI retirement: May 15, 2026]"
                .to_owned()
        );
        // The web search retirement carries its own date in the notice.
        issue.config_path = "web.xai.model".to_owned();
        issue.current_model = "grok-build-0.1".to_owned();
        issue.replacement = "grok-4.7".to_owned();
        issue.retires_on = "November 19, 2026".to_owned();
        assert_eq!(
            format_issue(&issue),
            "web.xai.model: 'grok-build-0.1' → use 'grok-4.7' [xAI retirement: November 19, 2026]"
                .to_owned()
        );
    }

    #[test]
    fn env_var_name_extracts_the_reference() {
        assert_eq!(env_var_name("${GROK_MODEL}"), "GROK_MODEL".to_owned());
        assert_eq!(
            env_var_name("${GROK_MODEL:-grok-3}"),
            "GROK_MODEL".to_owned()
        );
        assert_eq!(env_var_name(" ${ SPACED } "), "SPACED".to_owned());
        assert_eq!(env_var_name("plain"), "plain".to_owned());
        assert_eq!(env_var_name("${}"), "${}".to_owned());
    }

    fn write_config(dir: &std::path::Path, raw: &str) -> std::path::PathBuf {
        let path = dir.join("config.yaml");
        std::fs::write(&path, raw).unwrap();
        path
    }

    #[test]
    fn apply_rewrites_every_raw_home_and_preserves_unmodeled_keys() {
        let dir = tempfile::tempdir().unwrap();
        let raw = "provider: xai\nmodel: grok-3\n# a comment survives the value rewrite\nkept:\n  nested: true\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        let result = apply_migration(&path, &issues, false).unwrap();
        assert!(result.config_changed);
        assert_eq!(result.notes.len(), 0);
        assert_eq!(result.backup_path, None);
        let rewritten = std::fs::read_to_string(&path).unwrap();
        assert!(rewritten.contains("model: grok-4.3"), "{rewritten}");
        assert!(rewritten.contains("provider: xai"), "{rewritten}");
        assert!(rewritten.contains("nested: true"), "{rewritten}");

        // A structured mapping migrates in place where the id lives.
        let raw = "provider: grok\nmodel:\n  default: grok-4-0709\n  provider: xai\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        assert_eq!(paths(&issues), vec!["model.default".to_owned()]);
        apply_migration(&path, &issues, false).unwrap();
        let rewritten = std::fs::read_to_string(&path).unwrap();
        assert!(rewritten.contains("default: grok-4.3"), "{rewritten}");
        assert!(rewritten.contains("provider: xai"), "{rewritten}");

        // A nested mapping under `default` is not a scanned slot (the model
        // id lives at `model.default`, not in a string there), but the walk
        // migrates its inner `model` when an issue names it.
        let raw = "provider: xai\nmodel:\n  default:\n    provider: xai\n    model: grok-3\n";
        let path = write_config(dir.path(), raw);
        assert_eq!(find_retired_xai_refs(&doc(raw)).len(), 0);
        let nested_issue = RetirementIssue {
            config_path: "model.default".to_owned(),
            current_model: "grok-3".to_owned(),
            replacement: "grok-4.3".to_owned(),
            reasoning_effort: None,
            retires_on: RETIREMENT_DATE.to_owned(),
            guide_url: MIGRATION_GUIDE_URL.to_owned(),
        };
        apply_migration(&path, &[nested_issue], false).unwrap();
        let rewritten = std::fs::read_to_string(&path).unwrap();
        assert!(rewritten.contains("model: grok-4.3"), "{rewritten}");

        // The root `model` alias is honored when `default` is unset.
        let raw = "provider: xai\nmodel:\n  model: grok-3\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        assert_eq!(paths(&issues), vec!["model.model".to_owned()]);
        apply_migration(&path, &issues, false).unwrap();
        assert!(
            std::fs::read_to_string(&path)
                .unwrap()
                .contains("model: grok-4.3")
        );

        // The provider prefix is preserved for routable ids.
        let raw = "provider: openrouter\nmodel: x-ai/grok-3\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        apply_migration(&path, &issues, false).unwrap();
        assert!(
            std::fs::read_to_string(&path)
                .unwrap()
                .contains("model: x-ai/grok-4.3")
        );

        // A non-reasoning variant sets reasoning_effort beside a non-main slot
        // and none beside the main model.
        let raw = "provider: xai\nmodel: grok-3\nauxiliary:\n  vision:\n    model: grok-4-fast-non-reasoning\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        assert_eq!(paths(&issues).len(), 2);
        apply_migration(&path, &issues, false).unwrap();
        let rewritten = std::fs::read_to_string(&path).unwrap();
        assert!(rewritten.contains("model: grok-4.3"), "{rewritten}");
        assert!(rewritten.contains("reasoning_effort: none"), "{rewritten}");
    }

    #[test]
    fn apply_leaves_env_references_alone_with_a_note() {
        let dir = tempfile::tempdir().unwrap();
        let raw = "provider: xai\nmodel: grok-3\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        // The file now reads an env var (edited between scan and apply).
        std::fs::write(&path, "provider: xai\nmodel: ${GROK_MODEL}\n").unwrap();
        let result = apply_migration(&path, &issues, false).unwrap();
        assert!(!result.config_changed);
        assert_eq!(
            result.notes,
            vec!["model reads ${GROK_MODEL} (= grok-3): set GROK_MODEL=grok-4.3".to_owned()]
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "provider: xai\nmodel: ${GROK_MODEL}\n"
        );
    }

    #[test]
    fn apply_skips_a_main_slot_the_scan_no_longer_matches() {
        let dir = tempfile::tempdir().unwrap();
        let raw = "provider: xai\nmodel: grok-3\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        // The file's main model changed between scan and apply (a managed
        // overlay supplies it).
        std::fs::write(&path, "provider: xai\nmodel: other-model\n").unwrap();
        let result = apply_migration(&path, &issues, false).unwrap();
        assert!(!result.config_changed);
        assert_eq!(result.notes.len(), 0);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "provider: xai\nmodel: other-model\n"
        );
    }

    #[test]
    fn scan_and_apply_keep_dual_model_aliases_in_parity() {
        // Both aliases hold the id: the scan reports both slots and the
        // rewrite updates both, so the loader never sees conflicting
        // aliases after a partial migration.
        let raw = "provider: xai\nmodel:\n  default: grok-3\n  model: grok-3\n";
        let issues = find_retired_xai_refs(&doc(raw));
        assert_eq!(
            paths(&issues),
            vec!["model.default".to_owned(), "model.model".to_owned()]
        );
        let dir = tempfile::tempdir().unwrap();
        let path = write_config(dir.path(), raw);
        let result = apply_migration(&path, &issues, false).unwrap();
        assert_eq!(result.issues_resolved.len(), 2);
        let rewritten = std::fs::read_to_string(&path).unwrap();
        assert!(rewritten.contains("default: grok-4.3"), "{rewritten}");
        assert!(rewritten.contains("model: grok-4.3"), "{rewritten}");
        // The migrated config loads: no conflicting-alias rejection, and no
        // retired reference is left stale in either alias.
        let loaded = crate::HermesConfig::load(&path).unwrap();
        assert_eq!(loaded.model, "grok-4.3");
        assert_eq!(loaded.provider, "xai");
        assert_eq!(find_retired_xai_refs(&doc(&rewritten)).len(), 0);

        // Conflicting retired aliases are both migrated too; the equal
        // replacements restore a loadable config.
        let raw = "provider: xai\nmodel:\n  default: grok-3\n  model: grok-4-0709\n";
        let issues = find_retired_xai_refs(&doc(raw));
        assert_eq!(
            paths(&issues),
            vec!["model.default".to_owned(), "model.model".to_owned()]
        );
        let path = write_config(dir.path(), raw);
        apply_migration(&path, &issues, false).unwrap();
        let loaded = crate::HermesConfig::load(&path).unwrap();
        assert_eq!(loaded.model, "grok-4.3");

        // Only the retired side of a conflict with a foreign id is rewritten.
        let raw = "provider: xai\nmodel:\n  default: grok-3\n  model: gpt-4o\n";
        let issues = find_retired_xai_refs(&doc(raw));
        assert_eq!(paths(&issues), vec!["model.default".to_owned()]);
        let path = write_config(dir.path(), raw);
        apply_migration(&path, &issues, false).unwrap();
        let rewritten = std::fs::read_to_string(&path).unwrap();
        assert!(rewritten.contains("default: grok-4.3"), "{rewritten}");
        assert!(rewritten.contains("model: gpt-4o"), "{rewritten}");
    }

    #[test]
    fn route_detection_follows_provider_auto_and_base_url_overrides() {
        // `provider: auto` inside a slot means unset: the top-level provider
        // decides, matching the loader.
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\nmodel:\n  provider: auto\n  default: grok-3\n"
            ))
            .len(),
            0
        );
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: custom\nmodel:\n  provider: auto\n  default: grok-3\n"
            ))
            .len(),
            0
        );
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\nauxiliary:\n  vision:\n    provider: auto\n    model: grok-3\n"
            ))
            .len(),
            0
        );
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: custom\nauxiliary:\n  vision:\n    provider: auto\n    model: grok-3\n"
            ))
            .len(),
            0
        );

        // A top-level base_url pointing at a relay keeps the main model
        // alone; pointing at xAI's own host keeps it reportable.
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: xai\nmodel: grok-3\nbase_url: https://relay.example/v1\n"
            ))
            .len(),
            0
        );
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\nmodel: grok-3\nbase_url: https://api.x.ai/v1\n"
            ))
            .len(),
            0
        );

        // The slot's own base_url decides for its slot.
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: xai\nmodel:\n  default: grok-3\n  base_url: https://relay.example/v1\n"
            ))
            .len(),
            0
        );
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\nmodel:\n  default: grok-3\n  base_url: https://api.x.ai/v1\n"
            ))
            .len(),
            0
        );

        // Auxiliary routes honor their own base_url, and ride the primary
        // transport (so the top-level base_url applies) only on the same
        // provider; a different auxiliary provider builds its own transport
        // from the provider default.
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: xai\nauxiliary:\n  vision:\n    model: grok-3\n    base_url: https://relay.example/v1\n"
            ))
            .len(),
            0
        );
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\nauxiliary:\n  vision:\n    model: grok-3\n    base_url: https://api.x.ai/v1\n"
            ))
            .len(),
            0
        );
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: xai\nbase_url: https://relay.example/v1\nauxiliary:\n  vision:\n    model: grok-3\n"
            ))
            .len(),
            0
        );
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\nbase_url: https://api.x.ai/v1\nauxiliary:\n  vision:\n    model: grok-3\n"
            ))
            .len(),
            0
        );
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: xai\nbase_url: https://api.x.ai/v1\nauxiliary:\n  vision:\n    provider: openai\n    model: grok-3\n"
            ))
            .len(),
            0
        );

        // Delegation routes honor the same overrides.
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: xai\ndelegation:\n  model: grok-3\n  base_url: https://relay.example/v1\n"
            ))
            .len(),
            0
        );
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: xai\ndelegation:\n  model: grok-3\n  base_url: https://api.x.ai/v1\n"
            ))
            .len(),
            0
        );
        // A slot whose endpoint is xAI's own host is xAI's route, whatever
        // provider name spells it.
        assert_ne!(
            find_retired_xai_refs(&doc(
                "provider: compatible\nmodel: grok-3\nbase_url: https://api.x.ai/v1\n"
            ))
            .len(),
            0
        );
        assert_eq!(
            find_retired_xai_refs(&doc(
                "provider: compatible\nmodel: grok-3\nbase_url: https://relay.example/v1\n"
            ))
            .len(),
            0
        );
    }

    #[test]
    fn scan_covers_fallback_chains_and_honors_entry_routes() {
        let issues = find_retired_xai_refs(&doc(
            "provider: xai\nmodel: grok-4.3\nfallback_model: grok-3\nfallbacks:\n  - provider: xai\n    model: grok-4-0709\n  - provider: openai\n    model: grok-3\n  - provider: xai\n    model: grok-3\n    base_url: https://relay.example/v1\n  - provider: openrouter\n    model: x-ai/grok-3\nfallback_providers:\n  - provider: xai\n    model: grok-4-fast-reasoning\ndelegation:\n  fallbacks:\n    - provider: xai\n      model: grok-4-1-fast-non-reasoning\n  fallback_providers:\n    - provider: xai\n      model: grok-code-fast-1\n",
        ));
        assert_eq!(
            paths(&issues),
            vec![
                "delegation.fallbacks[0].model".to_owned(),
                "delegation.fallback_providers[0].model".to_owned(),
                "fallbacks[0].model".to_owned(),
                "fallbacks[3].model".to_owned(),
                "fallback_providers[0].model".to_owned(),
                "fallback_model".to_owned(),
            ]
        );

        // The rewrite reaches into chain entries and preserves prefixes.
        let dir = tempfile::tempdir().unwrap();
        let raw = "fallbacks:\n  - provider: openrouter\n    model: x-ai/grok-3\n    base_url: https://openrouter.ai/api/v1\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        assert_eq!(paths(&issues), vec!["fallbacks[0].model".to_owned()]);
        apply_migration(&path, &issues, false).unwrap();
        let rewritten = std::fs::read_to_string(&path).unwrap();
        assert!(rewritten.contains("x-ai/grok-4.3"), "{rewritten}");

        // The bare fallback_model reference migrates in place.
        let raw = "provider: xai\nmodel: grok-4.3\nfallback_model: grok-3\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        assert_eq!(paths(&issues), vec!["fallback_model".to_owned()]);
        apply_migration(&path, &issues, false).unwrap();
        assert!(
            std::fs::read_to_string(&path)
                .unwrap()
                .contains("fallback_model: grok-4.3")
        );

        // Non-mapping chains and entries are skipped without failing.
        assert_eq!(
            find_retired_xai_refs(&doc("fallbacks: disabled\ndelegation: []\n")).len(),
            0
        );
    }

    #[test]
    fn apply_skips_any_slot_the_scan_no_longer_matches() {
        let dir = tempfile::tempdir().unwrap();
        let raw = "provider: xai\nauxiliary:\n  vision:\n    model: grok-3\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        assert_eq!(paths(&issues), vec!["auxiliary.vision.model".to_owned()]);
        // The slot changed between scan and apply (a managed overlay
        // supplies it): the rewrite refuses to touch it, like the main slot.
        std::fs::write(
            &path,
            "provider: xai\nauxiliary:\n  vision:\n    model: other-model\n",
        )
        .unwrap();
        let result = apply_migration(&path, &issues, false).unwrap();
        assert!(!result.config_changed);
        assert_eq!(result.notes.len(), 0);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "provider: xai\nauxiliary:\n  vision:\n    model: other-model\n"
        );
    }

    #[test]
    fn apply_fails_closed_when_the_backup_cannot_be_written() {
        let dir = tempfile::tempdir().unwrap();
        let raw = "provider: xai\nmodel: grok-3\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));
        // A planted regular file where the backup directory belongs makes
        // the backup fail: the rewrite is refused entirely.
        std::fs::create_dir(dir.path().join("backups")).unwrap();
        std::fs::write(dir.path().join("backups").join("config"), "not a directory").unwrap();
        let error = apply_migration(&path, &issues, true).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "provider: xai\nmodel: grok-3\n"
        );

        // With backups disabled the same config migrates fine.
        apply_migration(&path, &issues, false).unwrap();
        assert!(
            std::fs::read_to_string(&path)
                .unwrap()
                .contains("model: grok-4.3")
        );
    }

    #[test]
    fn apply_writes_a_pruned_owner_only_backup() {
        let dir = tempfile::tempdir().unwrap();
        let raw = "provider: xai\nmodel: grok-3\n";
        let path = write_config(dir.path(), raw);
        let issues = find_retired_xai_refs(&doc(raw));

        let result = apply_migration(&path, &issues, true).unwrap();
        assert!(result.config_changed);
        let backup = result.backup_path.as_ref().unwrap();
        assert!(backup.is_file());
        assert_eq!(
            std::fs::read_to_string(backup).unwrap(),
            "provider: xai\nmodel: grok-3\n"
        );
        assert_eq!(
            backup.parent().unwrap(),
            dir.path().join("backups").join("config")
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = std::fs::metadata(backup).unwrap().permissions().mode();
            assert_eq!(file_mode & 0o077, 0, "{file_mode:o}");
            // The backup directory itself is owner-only too.
            let backup_dir_mode = std::fs::metadata(backup.parent().unwrap())
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(backup_dir_mode & 0o077, 0, "{backup_dir_mode:o}");
        }

        // A second apply with unchanged source content adds no second backup:
        // the newest backup already holds the identical bytes.
        std::fs::write(&path, raw).unwrap();
        let result = apply_migration(&path, &issues, true).unwrap();
        assert_eq!(result.backup_path, None);

        // Rewriting repeatedly prunes to the newest KEEP_BACKUPS copies.
        let mut backups = 0;
        for generation in 0..(KEEP_BACKUPS + 3) {
            std::fs::write(
                &path,
                format!("provider: xai\nmodel: grok-3\ngeneration: {generation}\n"),
            )
            .unwrap();
            let issues = find_retired_xai_refs(&doc(&std::fs::read_to_string(&path).unwrap()));
            apply_migration(&path, &issues, true).unwrap();
            backups = std::fs::read_dir(dir.path().join("backups").join("config"))
                .unwrap()
                .count();
        }
        assert!(backups <= KEEP_BACKUPS, "{backups}");
    }

    #[test]
    fn apply_refuses_symlinked_configs_and_missing_files() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real-config.yaml");
        std::fs::write(&target, "provider: xai\nmodel: grok-3\n").unwrap();
        let link = dir.path().join("config.yaml");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let issue = RetirementIssue {
            config_path: "model".to_owned(),
            current_model: "grok-3".to_owned(),
            replacement: "grok-4.3".to_owned(),
            reasoning_effort: None,
            retires_on: RETIREMENT_DATE.to_owned(),
            guide_url: MIGRATION_GUIDE_URL.to_owned(),
        };
        #[cfg(unix)]
        {
            let error = apply_migration(&link, std::slice::from_ref(&issue), false).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error}");
        }

        let missing = dir.path().join("missing.yaml");
        let error = apply_migration(&missing, &[issue], false).unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error}");

        // Empty issues change nothing and report no backup.
        let result = apply_migration(&target, &[], true).unwrap();
        assert!(!result.config_changed);
        assert_eq!(result.backup_path, None);
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "provider: xai\nmodel: grok-3\n"
        );
    }

    #[test]
    fn backup_config_rejects_symlinks_and_oversized_configs() {
        let dir = tempfile::tempdir().unwrap();
        let limit = usize::try_from(MAX_YAML_FILE_BYTES).unwrap();

        // An oversized config file (> 1 MiB) is refused fail-closed without
        // writing a backup.
        let oversized = dir.path().join("oversized.yaml");
        std::fs::write(&oversized, vec![b'a'; limit + 1]).unwrap();
        let error = backup_config(&oversized, BACKUP_REASON).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(error.to_string().contains("exceeds"), "{error}");
        assert!(!dir.path().join("backups").exists());

        // A file exactly at the 1 MiB cap is accepted and backed up.
        let exact = dir.path().join("exact.yaml");
        std::fs::write(&exact, vec![b'b'; limit]).unwrap();
        let backup = backup_config(&exact, BACKUP_REASON).unwrap();
        assert!(backup.is_some());

        #[cfg(unix)]
        {
            let target = dir.path().join("real.yaml");
            std::fs::write(&target, "provider: xai\nmodel: grok-3\n").unwrap();
            let link = dir.path().join("linked.yaml");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            let error = backup_config(&link, BACKUP_REASON).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error}");

            // A symlink planted as the newest backup is ignored rather than
            // followed during deduplication.
            let backup_dir = dir.path().join("backups").join("config");
            paths::ensure_private_dir(&backup_dir).unwrap();
            let planted = backup_dir.join(format!("real.yaml.{BACKUP_REASON}.99999999-999999"));
            std::os::unix::fs::symlink(&target, &planted).unwrap();
            let written = backup_config(&target, BACKUP_REASON).unwrap();
            assert!(written.is_some());
        }
    }
}
