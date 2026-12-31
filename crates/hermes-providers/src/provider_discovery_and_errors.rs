//! Provider model catalog discovery, request shaping, and structured API error
//! handling.
//!
//! This module gathers the pure decision points behind several provider
//! compatibility fixes:
//!
//! - GPT-6.1 Terra keeps the full `none..max` effort ladder on direct OpenAI
//!   routes and appears in the offline curated catalog.
//! - Streamed Responses tool-call arguments survive a proxy that ends the call
//!   with an empty `.done` payload, while a real zero-argument call still
//!   settles as `{}`.
//! - Bedrock botocore `ClientError` objects expose their HTTP status and AWS
//!   error message, so a malformed request is a format error instead of a
//!   phantom context overflow.
//! - Tool schema sanitizing visits schema positions only, so parameters named
//!   `format` or `pattern` are never mistaken for JSON Schema keywords.
//! - A named Codex app-server provider rides on the launch argv as well as the
//!   thread request.
//! - models.dev catalog lookup retries the other single-digit version spelling
//!   while keeping the listed spelling authoritative.
//! - Custom-endpoint discovery shares a full 15 second budget, caps dead Ollama
//!   waits across both lists, stops after one timeout per host, refreshes slow
//!   catalogs in the background per account, and treats an empty Ollama catalog
//!   as never warm.
//! - Startup model/provider route resolution keeps a config-sourced provider
//!   pin over a vendor prefix (`hf:` on a named custom endpoint) while an
//!   explicit `-m` keeps the quick-switch prefix split.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use hermes_security::Redactor;
use reqwest::header::HeaderMap;
use serde_json::{Map, Value, json};
use url::Url;

use crate::catalog::find_provider_preset;
use crate::failure::{ProviderFailureClass, RateLimitWall, classify_rate_limit_wall};
use crate::fast_mode::is_official_openai_host;

/// Full discovery budget for a custom endpoint that is not the fast picker probe.
pub const CUSTOM_ENDPOINT_PROBE_TIMEOUT: Duration = Duration::from_secs(15);

/// First-paint picker budget for the current custom endpoint.
pub const FAST_CATALOG_PROBE_BUDGET: Duration = Duration::from_millis(1500);

/// Wait allowed for a dead endpoint (or an Ollama native catalog probe).
pub const DEAD_ENDPOINT_WAIT: Duration = Duration::from_secs(5);

/// Negative probe cache lifetime keyed by host and port, normalized endpoint path,
/// and account fingerprint.
pub const PROBE_NEGATIVE_TTL: Duration = Duration::from_secs(60);

/// Short cache lifetime for a local Ollama catalog.
pub const OLLAMA_LOCAL_MODELS_CACHE_TTL: Duration = Duration::from_secs(300);

/// Stale-while-revalidate window for non-empty provider catalog rows.
#[allow(clippy::duration_suboptimal_units)]
pub const PROVIDER_MODELS_STALE_SERVE_MAX: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// Canonical reasoning-effort ladder from weakest to strongest.
pub const EFFORT_LADDER: [&str; 9] = [
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "ultra",
    "persistent",
];

/// OpenAI/Codex Responses effort set for GPT-5.6 and GPT-6 tier models.
pub const CODEX_GPT56_EFFORTS: [&str; 6] = ["none", "low", "medium", "high", "xhigh", "max"];

/// OpenAI/Codex Responses effort set for legacy models.
pub const CODEX_LEGACY_EFFORTS: [&str; 5] = ["none", "low", "medium", "high", "xhigh"];

/// OpenAI/Codex Responses effort set for models that reject `none`.
pub const CODEX_ASTRA_EFFORTS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];

/// Effort ladder of bare `gpt-5`, `gpt-5-mini`, and `gpt-5-nano`.
///
/// These models start at `minimal` and reject `xhigh` and above.
pub const OPENAI_NARROW_GPT5_EFFORTS: [&str; 4] = ["minimal", "low", "medium", "high"];

/// Effort ladder of bare `gpt-5-pro`: it accepts only `high`.
pub const OPENAI_NARROW_GPT5_PRO_EFFORTS: [&str; 1] = ["high"];

/// Effort ladder of bare `gpt-5.1`: it can disable, but rejects `xhigh` and above.
pub const OPENAI_NARROW_GPT51_EFFORTS: [&str; 4] = ["none", "low", "medium", "high"];

/// Effort ladder of the `gpt-5.2-pro` through `gpt-5.5-pro` tiers.
///
/// They start at `medium` and stop at `xhigh`; the bare tiers keep the legacy
/// ladder.
pub const OPENAI_NARROW_GPT5_PRO_TIER_EFFORTS: [&str; 3] = ["medium", "high", "xhigh"];

/// Effort ladder of bare `o3` and `o3-pro`: `low` through `high`.
pub const OPENAI_NARROW_O3_EFFORTS: [&str; 3] = ["low", "medium", "high"];

/// Model families sharing the GPT-5.6 style ladder, including GPT-6.1 Terra.
pub const GPT6_TIER_PREFIXES: [&str; 3] = ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-terra"];

/// Model families that reject the `none` disable level.
pub const NO_DISABLE_TIER_PREFIXES: [&str; 1] = ["gpt-6.1-sol"];

/// Curated model ids for the direct OpenAI API picker.
pub const OPENAI_API_CURATED_MODELS: [&str; 25] = [
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6.1-sol",
    "gpt-6.1-sol-pro",
    "gpt-6.1-terra",
    "gpt-6-sol",
    "gpt-6-sol-pro",
    "gpt-6-luna",
    "gpt-6-luna-pro",
    "gpt-5.6-sol",
    "gpt-5.6-sol-pro",
    "gpt-5.6-terra",
    "gpt-5.6-terra-pro",
    "gpt-5.6-luna",
    "gpt-5.6-luna-pro",
    "gpt-5.5",
    "gpt-5.5-pro",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5-mini",
    "gpt-5.3-codex",
    "gpt-4.1",
    "gpt-4o",
    "gpt-4o-mini",
];

/// Return the bare model slug after stripping a vendor prefix and surrounding whitespace.
#[must_use]
pub fn bare_model_slug(model: &str) -> String {
    model
        .trim()
        .to_ascii_lowercase()
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_owned()
}

/// Strip one trailing `YYYY-MM-DD` dated snapshot from a bare OpenAI slug.
fn dated_snapshot_base(bare: &str) -> &str {
    let bytes = bare.as_bytes();
    let Some(split) = bytes.len().checked_sub(10) else {
        return bare;
    };
    if split < 2 || !bare.is_char_boundary(split) || !bare.is_char_boundary(split - 1) {
        return bare;
    }
    let date = &bytes[split..];
    let is_date = date[4] == b'-'
        && date[7] == b'-'
        && date[..4].iter().all(u8::is_ascii_digit)
        && date[5..7].iter().all(u8::is_ascii_digit)
        && date[8..].iter().all(u8::is_ascii_digit);
    if is_date && bytes[split - 1] == b'-' {
        &bare[..split - 1]
    } else {
        bare
    }
}

/// The live-verified narrow effort ladder of an older OpenAI model, if any.
///
/// Only a bare id or a dated snapshot matches. A `-codex` variant (and every
/// other suffix) keeps the legacy ladder, since `xhigh` launched with the
/// `gpt-5.1-codex-max` tier.
#[must_use]
pub fn openai_narrow_ladder(model: &str) -> Option<&'static [&'static str]> {
    let bare = bare_model_slug(model);
    match dated_snapshot_base(bare.as_str()) {
        "gpt-5" | "gpt-5-mini" | "gpt-5-nano" => Some(&OPENAI_NARROW_GPT5_EFFORTS),
        "gpt-5-pro" => Some(&OPENAI_NARROW_GPT5_PRO_EFFORTS),
        "gpt-5.1" => Some(&OPENAI_NARROW_GPT51_EFFORTS),
        "gpt-5.2-pro" | "gpt-5.3-pro" | "gpt-5.4-pro" | "gpt-5.5-pro" => {
            Some(&OPENAI_NARROW_GPT5_PRO_TIER_EFFORTS)
        }
        "o3" | "o3-pro" => Some(&OPENAI_NARROW_O3_EFFORTS),
        _ => None,
    }
}

/// Supported reasoning efforts for an OpenAI or Codex Responses model.
#[must_use]
pub fn codex_supported_efforts(model: &str) -> &'static [&'static str] {
    let bare = bare_model_slug(model);
    let no_disable = NO_DISABLE_TIER_PREFIXES
        .iter()
        .any(|prefix| bare.starts_with(prefix));
    if no_disable || bare == "gpt-6-astra" || bare == "gpt-6-astra-900k" {
        return &CODEX_ASTRA_EFFORTS;
    }
    let gpt6 = GPT6_TIER_PREFIXES
        .iter()
        .any(|prefix| bare.starts_with(prefix));
    if bare.contains("gpt-5.6") || gpt6 || bare == "gpt-daybreak-blue-latest" {
        return &CODEX_GPT56_EFFORTS;
    }
    openai_narrow_ladder(&bare).unwrap_or(&CODEX_LEGACY_EFFORTS)
}

/// The narrow OpenAI fallback ladder of an aggregator's `openai/<model>` route.
///
/// The same bare slug served by another vendor is left to that vendor's own
/// capability row, so only a vendor-qualified OpenAI route returns a ladder.
#[must_use]
pub fn openrouter_openai_fallback_efforts(model: &str) -> Option<&'static [&'static str]> {
    let (vendor, _) = model.trim().split_once('/')?;
    if !vendor.eq_ignore_ascii_case("openai") {
        return None;
    }
    openai_narrow_ladder(model)
}

/// Clamp an OpenRouter reasoning effort against the route's cached catalog row.
///
/// `catalog` is the cached capability object for `model`, or `None` before the
/// catalog is cached. A row that does not advertise a reasoning channel leaves
/// the effort untouched. When a row is silent about `supported_efforts`, and
/// when no row is cached yet, an `openai/<model>` route falls back to the
/// live-verified narrow OpenAI ladder: an unsupported `xhigh` or `max` then
/// reaches the wire as the nearest weaker supported level instead of an
/// upstream 400.
#[must_use]
pub fn clamp_openrouter_reasoning_effort(
    model: &str,
    effort: &str,
    catalog: Option<&Value>,
) -> String {
    if let Some(catalog) = catalog {
        if !catalog
            .get("supports_reasoning")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return effort.to_owned();
        }
        if let Some(levels) = catalog
            .get("supported_efforts")
            .and_then(Value::as_array)
            .map(|levels| levels.iter().filter_map(Value::as_str).collect::<Vec<_>>())
            .filter(|levels| !levels.is_empty())
        {
            return clamp_effort(effort, &levels);
        }
    }
    openrouter_openai_fallback_efforts(model).map_or_else(
        || effort.to_owned(),
        |supported| clamp_effort(effort, supported),
    )
}

/// Clamp `effort` onto `supported` without escalating cost.
///
/// An unsupported request resolves to the nearest weaker supported level, or
/// the provider's weakest supported level when nothing weaker exists. `none`
/// is never chosen as a degradation target for an enabled request.
#[must_use]
pub fn clamp_effort(effort: &str, supported: &[&str]) -> String {
    let requested = effort.trim().to_ascii_lowercase();
    if requested.is_empty() || supported.is_empty() {
        return effort.to_owned();
    }
    let normalized: Vec<String> = supported
        .iter()
        .map(|level| level.trim().to_ascii_lowercase())
        .filter(|level| EFFORT_LADDER.contains(&level.as_str()))
        .collect();
    if normalized.is_empty() {
        return effort.to_owned();
    }
    if normalized.iter().any(|level| level == &requested) {
        return requested;
    }
    let Some(requested_index) = EFFORT_LADDER
        .iter()
        .position(|level| *level == requested.as_str())
    else {
        return effort.to_owned();
    };
    let candidates: Vec<&str> = normalized
        .iter()
        .map(String::as_str)
        .filter(|level| *level != "none")
        .collect();
    if candidates.is_empty() {
        return effort.to_owned();
    }
    let weaker = candidates
        .iter()
        .copied()
        .filter(|level| {
            EFFORT_LADDER
                .iter()
                .position(|ladder| ladder == level)
                .is_some_and(|index| index < requested_index)
        })
        .max_by_key(|level| {
            EFFORT_LADDER
                .iter()
                .position(|ladder| ladder == level)
                .unwrap_or(0)
        });
    let chosen = weaker.unwrap_or_else(|| {
        candidates
            .iter()
            .copied()
            .min_by_key(|level| {
                EFFORT_LADDER
                    .iter()
                    .position(|ladder| ladder == level)
                    .unwrap_or(usize::MAX)
            })
            .unwrap_or("minimal")
    });
    chosen.to_owned()
}

/// Whether the offline OpenAI API picker catalog lists `model`.
#[must_use]
pub fn openai_api_picker_lists(model: &str) -> bool {
    OPENAI_API_CURATED_MODELS.contains(&model)
}

/// Exact public API slugs of the GPT-6.3 Astra family.
///
/// The family is account scoped on the official OpenAI API, so the offline
/// curated picker catalog never lists it and only an account's own `/models`
/// answer may advertise it. Membership is exact: a vendor prefix is stripped
/// before the comparison, while the Codex-only `-900k` alias is not a public API
/// slug and never matches.
pub const GPT63_ASTRA_MODEL_IDS: [&str; 2] = ["gpt-6.3-astra", "gpt-6.3-astra-pro"];

/// OpenAI API root used when a picker row names no endpoint of its own.
const OPENAI_API_DISCOVERY_BASE_URL: &str = "https://api.openai.com/v1";

/// Whether `model` is an exact public GPT-6.3 Astra API slug.
///
/// The comparison is on the bare, lowercased final slug, so
/// `openai/gpt-6.3-astra` matches while the lookalikes `gpt-6.3-astra-900k`
/// and `gpt-6.2-astra` do not.
#[must_use]
pub fn is_openai_astra63_model(model: &str) -> bool {
    let slug = bare_model_slug(model);
    GPT63_ASTRA_MODEL_IDS.contains(&slug.as_str())
}

/// The OpenAI API picker rows a live `/models` answer confirmed.
///
/// A curated id appears only when the account's own listing returned it, and a
/// live GPT-6.3 Astra slug is added although no offline catalog carries it.
/// Blank live ids are ignored, so an empty catalog entry never becomes a row.
/// When the account confirms nothing, the curated list is the whole catalog.
#[must_use]
pub fn openai_api_picker_models(live: &[String]) -> Vec<String> {
    let mut models = OPENAI_API_CURATED_MODELS
        .iter()
        .filter(|curated| live_catalog_lists(live, curated))
        .map(|curated| (*curated).to_owned())
        .collect::<Vec<_>>();
    for entry in live {
        let entry = entry.trim();
        if entry.is_empty() || !is_openai_astra63_model(entry) {
            continue;
        }
        if !models.iter().any(|known| known.eq_ignore_ascii_case(entry)) {
            models.push(entry.to_owned());
        }
    }
    if models.is_empty() {
        return OPENAI_API_CURATED_MODELS
            .iter()
            .map(|curated| (*curated).to_owned())
            .collect();
    }
    models
}

fn live_catalog_lists(live: &[String], model: &str) -> bool {
    live.iter()
        .any(|entry| entry.trim().eq_ignore_ascii_case(model))
}

/// Whether only a verified account listing may advertise `model` on a route.
///
/// Codex rows carry their own account-scoped families and are not judged here.
/// On an `openai` or `openai-api` row the answer depends on the row's own
/// route: a GPT-6.3 Astra slug is account scoped on the official OpenAI API and
/// offered freely by any other endpoint, while every other slug is already in
/// the offline curated catalog. An unknown route is judged as the provider's own
/// discovery endpoint.
#[must_use]
pub fn model_requires_account_discovery(provider: &str, model: &str, base_url: &str) -> bool {
    let provider = provider.trim().to_ascii_lowercase();
    if !matches!(provider.as_str(), "openai" | "openai-api") || !is_openai_astra63_model(model) {
        return false;
    }
    let route = base_url.trim();
    is_official_openai_host(if route.is_empty() {
        OPENAI_API_DISCOVERY_BASE_URL
    } else {
        route
    })
}

/// The route a picker row's saved model is judged on.
///
/// The session's own endpoint wins, then the row's own `api_url`, then the base
/// URL of the named provider entry behind the row. An empty result means no
/// route is known, so the provider's own discovery endpoint decides.
#[must_use]
pub fn picker_row_route<'a>(
    current_base_url: &'a str,
    row_api_url: &'a str,
    named_entry_base_url: &'a str,
) -> &'a str {
    [current_base_url, row_api_url, named_entry_base_url]
        .into_iter()
        .map(str::trim)
        .find(|route| !route.is_empty())
        .unwrap_or("")
}

/// The saved model a picker row may re-offer, or `None` when only a verified
/// account listing may advertise it.
///
/// The saved model is judged on the row's own route (see
/// [`picker_row_route`]), never on whichever route opened the picker, so a
/// GPT-6.3 Astra slug is re-offered on a proxy row and withheld on the official
/// API row until discovery confirms it. An empty model is never re-offered.
#[must_use]
pub fn saved_picker_model<'a>(provider: &str, model: &'a str, route: &str) -> Option<&'a str> {
    if model.trim().is_empty() || model_requires_account_discovery(provider, model, route) {
        return None;
    }
    Some(model)
}

/// One in-flight streamed Responses function call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingToolCall {
    /// Provider item id for the call.
    pub item_id: String,
    /// Stable call id when the provider announced one.
    pub call_id: Option<String>,
    /// Output index for id-rotating hosts.
    pub output_index: Option<u64>,
    /// Function name when known.
    pub name: Option<String>,
    /// Arguments accumulated from streamed deltas or a non-blank `.done` event.
    pub arguments: String,
}

/// One settled Responses function call ready for tool dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettledToolCall {
    /// Provider item id for the call.
    pub item_id: String,
    /// Stable call id when the provider announced one.
    pub call_id: Option<String>,
    /// Function name when known.
    pub name: Option<String>,
    /// Final JSON arguments text, with a blank zero-argument call normalized to `{}`.
    pub arguments: String,
}

/// Assemble streamed Responses function-call arguments across delta and done events.
#[derive(Debug, Default, Clone)]
pub struct ResponsesToolCallAssembler {
    pending: Vec<PendingToolCall>,
    settled: Vec<SettledToolCall>,
}

fn nonblank_call_id(call_id: Option<&str>) -> Option<&str> {
    call_id.filter(|value| !value.trim().is_empty())
}

fn pending_matches(
    pending: &PendingToolCall,
    item_id: Option<&str>,
    call_id: Option<&str>,
    output_index: Option<u64>,
) -> bool {
    let pending_call_id = nonblank_call_id(pending.call_id.as_deref());
    let event_call_id = nonblank_call_id(call_id);
    if let (Some(pending_call_id), Some(event_call_id)) = (pending_call_id, event_call_id) {
        return pending_call_id == event_call_id;
    }
    if let Some(item_id) = item_id.filter(|value| !value.trim().is_empty())
        && pending.item_id == item_id
    {
        return true;
    }
    output_index.is_some() && pending.output_index == output_index
}

fn bind_call_id(pending: &mut PendingToolCall, call_id: Option<&str>) {
    let Some(call_id) = nonblank_call_id(call_id) else {
        return;
    };
    if nonblank_call_id(pending.call_id.as_deref()).is_none() {
        pending.call_id = Some(call_id.to_owned());
    }
}

impl ResponsesToolCallAssembler {
    /// Create an empty assembler.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record an announced function-call item.
    pub fn added(
        &mut self,
        item_id: impl Into<String>,
        call_id: Option<&str>,
        name: Option<&str>,
        output_index: Option<u64>,
        initial_arguments: Option<&str>,
    ) {
        let pending = PendingToolCall {
            item_id: item_id.into(),
            call_id: nonblank_call_id(call_id).map(ToOwned::to_owned),
            output_index,
            name: name.map(ToOwned::to_owned),
            arguments: initial_arguments.unwrap_or_default().to_owned(),
        };
        if let Some(existing) = self.pending.iter_mut().find(|candidate| {
            candidate.item_id == pending.item_id
                || (candidate.output_index.is_some()
                    && candidate.output_index == pending.output_index)
        }) {
            *existing = pending;
        } else {
            self.pending.push(pending);
        }
    }

    /// Append one streamed argument fragment to the matching pending call.
    pub fn arguments_delta(
        &mut self,
        item_id: Option<&str>,
        call_id: Option<&str>,
        output_index: Option<u64>,
        delta: &str,
    ) {
        if let Some(pending) = self
            .pending
            .iter_mut()
            .find(|pending| pending_matches(pending, item_id, call_id, output_index))
        {
            bind_call_id(pending, call_id);
            pending.arguments.push_str(delta);
        }
    }

    /// Apply a `function_call_arguments.done` payload only when it is non-blank.
    pub fn arguments_done(
        &mut self,
        item_id: Option<&str>,
        call_id: Option<&str>,
        output_index: Option<u64>,
        arguments: Option<&str>,
    ) {
        let Some(arguments) = arguments.filter(|value| !value.trim().is_empty()) else {
            return;
        };
        if let Some(pending) = self
            .pending
            .iter_mut()
            .find(|pending| pending_matches(pending, item_id, call_id, output_index))
        {
            bind_call_id(pending, call_id);
            arguments.clone_into(&mut pending.arguments);
        }
    }

    /// Settle an `output_item.done` function call, preserving streamed arguments
    /// when the final item's payload is blank or missing.
    pub fn output_item_done(
        &mut self,
        item_id: &str,
        call_id: Option<&str>,
        output_index: Option<u64>,
        final_arguments: Option<&str>,
    ) {
        let Some(position) = self
            .pending
            .iter()
            .position(|pending| pending_matches(pending, Some(item_id), call_id, output_index))
        else {
            let arguments = settle_arguments("", final_arguments);
            self.settled.push(SettledToolCall {
                item_id: item_id.to_owned(),
                call_id: nonblank_call_id(call_id).map(ToOwned::to_owned),
                name: None,
                arguments,
            });
            return;
        };
        let mut pending = self.pending.remove(position);
        bind_call_id(&mut pending, call_id);
        let arguments = settle_arguments(&pending.arguments, final_arguments);
        self.settled.push(SettledToolCall {
            item_id: pending.item_id,
            call_id: pending.call_id,
            name: pending.name,
            arguments,
        });
    }

    /// Settled function calls in completion order.
    #[must_use]
    pub fn settled_calls(&self) -> &[SettledToolCall] {
        &self.settled
    }
}

/// Resolve final arguments from streamed text and a final item payload.
///
/// A non-blank final payload wins. Otherwise non-blank streamed text wins. A
/// call with neither is a zero-argument call and settles as `{}`.
#[must_use]
pub fn settle_arguments(streamed: &str, final_arguments: Option<&str>) -> String {
    if let Some(final_arguments) = final_arguments
        && !final_arguments.trim().is_empty()
    {
        return final_arguments.to_owned();
    }
    if !streamed.trim().is_empty() {
        return streamed.to_owned();
    }
    "{}".to_owned()
}

/// JSON Schema map keywords whose values map names to child schemas.
const SCHEMA_MAP_KEYS: [&str; 5] = [
    "properties",
    "$defs",
    "definitions",
    "patternProperties",
    "dependentSchemas",
];

/// JSON Schema keywords whose values are child schemas or schema arrays.
const SCHEMA_CHILD_KEYS: [&str; 16] = [
    "items",
    "additionalItems",
    "additionalProperties",
    "unevaluatedItems",
    "unevaluatedProperties",
    "contains",
    "propertyNames",
    "not",
    "if",
    "then",
    "else",
    "anyOf",
    "oneOf",
    "allOf",
    "prefixItems",
    "dependencies",
];

fn strip_schema_node(node: &mut Value) -> usize {
    if let Value::Array(items) = node {
        return items.iter_mut().map(strip_schema_node).sum();
    }
    let Value::Object(map) = node else {
        return 0;
    };
    let mut removed = usize::from(map.remove("pattern").is_some());
    removed += usize::from(map.remove("format").is_some());
    let keys: Vec<String> = map.keys().cloned().collect();
    for key in keys {
        let map_child = SCHEMA_MAP_KEYS.contains(&key.as_str())
            || (key == "dependencies" && map.get(&key).is_some_and(Value::is_object));
        if map_child {
            if let Some(Value::Object(children)) = map.get_mut(&key) {
                for child in children.values_mut() {
                    removed += strip_schema_node(child);
                }
            }
        } else if SCHEMA_CHILD_KEYS.contains(&key.as_str())
            && let Some(child) = map.get_mut(&key)
        {
            removed += strip_schema_node(child);
        }
    }
    removed
}

/// Strip `pattern` and `format` keywords from tool schemas in place.
///
/// Both OpenAI chat (`{"function": {"parameters": ...}}`) and Responses
/// (`{"parameters": ...}`) tool shapes are supported. Only schema positions are
/// visited: property names and literal data under `default` or `examples` are
/// never interpreted as keywords. Returns the number of removed keywords.
pub fn strip_pattern_and_format(tools: &mut [Value]) -> usize {
    let mut removed = 0;
    for tool in tools {
        let function_params = tool
            .get_mut("function")
            .and_then(|function| function.get_mut("parameters"));
        if let Some(params) = function_params {
            removed += strip_schema_node(params);
            continue;
        }
        if let Some(params) = tool.get_mut("parameters") {
            removed += strip_schema_node(params);
        }
    }
    removed
}

/// A provider API exception shape, including botocore `ClientError` responses.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StructuredApiError {
    /// The exception's rendered message.
    pub message: String,
    /// Direct `status_code` attribute when the SDK exposes one.
    pub status_code: Option<i64>,
    /// Alternative `status` attribute used by some SDKs.
    pub status: Option<i64>,
    /// Structured body attribute (OpenAI-style error object).
    pub body: Option<Value>,
    /// botocore-style response mapping with `Error` and `ResponseMetadata`.
    pub response: Option<Value>,
    /// Response object's numeric status code when modeled separately.
    pub response_status_code: Option<i64>,
    /// Parsed JSON body returned by a response object.
    pub response_json: Option<Value>,
}

fn valid_http_status(value: i64) -> Option<u16> {
    if (100..600).contains(&value) {
        u16::try_from(value).ok()
    } else {
        None
    }
}

impl StructuredApiError {
    /// Build a botocore `ClientError` stand-in with the given status, code, and detail.
    #[must_use]
    pub fn botocore(status: u16, code: &str, detail: &str) -> Self {
        let message = format!(
            "An error occurred ({code}) when calling the ConverseStream operation: {detail}"
        );
        Self {
            message,
            response: Some(json!({
                "Error": {"Code": code, "Message": detail},
                "ResponseMetadata": {"HTTPStatusCode": status},
            })),
            ..Self::default()
        }
    }

    /// Build an SDK-style error carrying a status and structured body.
    #[must_use]
    pub fn with_body(status: Option<i64>, body: Value) -> Self {
        Self {
            message: String::new(),
            status_code: status,
            body: Some(body),
            ..Self::default()
        }
    }

    /// Extract the structured error body from this error.
    #[must_use]
    pub fn error_body(&self) -> Option<Value> {
        if let Some(Value::Object(body)) = &self.body {
            return Some(Value::Object(body.clone()));
        }
        if let Some(Value::Object(response)) = &self.response
            && let Some(Value::Object(error)) = response.get("Error")
        {
            let message = error.get("Message").cloned().unwrap_or(Value::Null);
            return Some(json!({"error": {"message": message}}));
        }
        if let Some(Value::Object(body)) = &self.response_json {
            return Some(Value::Object(body.clone()));
        }
        None
    }

    /// Extract the HTTP status from attributes, response metadata, or a body numeric code.
    #[must_use]
    pub fn extracted_status_code(&self) -> Option<u16> {
        let direct = self
            .status_code
            .and_then(valid_http_status)
            .or_else(|| self.status.and_then(valid_http_status))
            .or_else(|| {
                self.response
                    .as_ref()
                    .and_then(|response| response.get("ResponseMetadata"))
                    .and_then(|meta| meta.get("HTTPStatusCode"))
                    .and_then(Value::as_i64)
                    .and_then(valid_http_status)
            })
            .or_else(|| self.response_status_code.and_then(valid_http_status));
        if direct.is_some() {
            return direct;
        }
        self.body
            .as_ref()
            .and_then(status_code_from_body)
            .or_else(|| self.response_json.as_ref().and_then(status_code_from_body))
    }

    /// Extract the human-readable error message from the structured body.
    #[must_use]
    pub fn extracted_message(&self) -> String {
        if let Some(body) = self.error_body() {
            let candidates = [
                body.get("error")
                    .and_then(|error| error.get("message"))
                    .and_then(Value::as_str),
                body.get("message").and_then(Value::as_str),
                body.get("errorMessage").and_then(Value::as_str),
                body.get("errorArgs")
                    .and_then(|args| args.get("reason"))
                    .and_then(Value::as_str),
                body.get("detail").and_then(Value::as_str),
                body.get("detail")
                    .and_then(|detail| detail.get("message"))
                    .and_then(Value::as_str),
            ];
            if let Some(message) = candidates.into_iter().flatten().next()
                && !message.trim().is_empty()
            {
                return message.to_owned();
            }
        }
        self.message.clone()
    }

    /// The OpenRouter upstream provider and reason, when this error is
    /// OpenRouter's "Provider returned error" wrapper.
    #[must_use]
    pub fn openrouter_upstream_text(&self) -> Option<String> {
        let body = self.error_body()?;
        let error = body
            .get("error")
            .filter(|nested| nested.is_object())
            .unwrap_or(&body);
        openrouter_upstream_text(error)
    }

    /// Format the user-facing error line, prefixed with the HTTP status when known.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let message = match self.openrouter_upstream_text() {
            Some(upstream) => upstream,
            None => Redactor::redact_text(&self.extracted_message(), None),
        };
        match self.extracted_status_code() {
            Some(status) => format!("HTTP {status}: {message}"),
            None => message,
        }
    }
}

/// Extract a numeric HTTP 400-599 code carried in a structured error body.
#[must_use]
pub fn status_code_from_body(body: &Value) -> Option<u16> {
    let object = body.as_object()?;
    let error_object = object
        .get("error")
        .and_then(Value::as_object)
        .unwrap_or(object);
    let mut candidates = ["status_code", "status", "http_status", "code"]
        .into_iter()
        .filter_map(|key| error_object.get(key))
        .chain(object.get("code"));
    candidates.find_map(|candidate| {
        let code = candidate.as_i64()?;
        if (400..600).contains(&code) {
            u16::try_from(code).ok()
        } else {
            None
        }
    })
}

/// Closed recovery verdict for a structured provider error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredErrorVerdict {
    /// HTTP status code when extracted.
    pub status_code: Option<u16>,
    /// Closed provider failure class.
    pub failure_class: ProviderFailureClass,
    /// Whether the conversation may be compressed to recover.
    pub should_compress: bool,
    /// User-facing summary carrying the status and AWS/provider error text.
    pub summary: String,
    /// Structured 429 wall when the response names one.
    pub rate_limit_wall: Option<RateLimitWall>,
}

impl StructuredErrorVerdict {
    /// Whether the identical request may be replayed.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        self.rate_limit_wall
            .as_ref()
            .map_or(self.failure_class.is_retryable(), |wall| wall.retryable)
    }

    /// Whether the failure judged the credential, so rotation or a bench may help.
    #[must_use]
    pub fn credential_was_judged(&self) -> bool {
        self.rate_limit_wall
            .as_ref()
            .map_or(self.failure_class.credential_was_judged(), |wall| {
                wall.credential_judged
            })
    }
}

fn is_context_overflow_message(lower: &str) -> bool {
    [
        "context length",
        "context size",
        "context window",
        "maximum context",
        "token limit",
        "too many tokens",
        "too long for requested model",
        "input is too long",
        "input too long",
        "prompt is too long",
        "maximum allowed input length",
        "exceeds maximum input length",
        "maximum model length",
        "reduce the length",
        "exceeds the limit",
    ]
    .iter()
    .any(|pattern| lower.contains(pattern))
}

/// Classify a structured provider error and produce its status-bearing summary.
#[must_use]
pub fn classify_structured_error(error: &StructuredApiError) -> StructuredErrorVerdict {
    classify_structured_error_with_headers(error, None)
}

/// Classify a structured provider error with the response headers a 429
/// carries, and produce its status-bearing summary.
///
/// A Google quota wall or a Mistral plan that leaves the model out is refused
/// immediately instead of burning a short-wait retry budget.
#[must_use]
pub fn classify_structured_error_with_headers(
    error: &StructuredApiError,
    headers: Option<&HeaderMap>,
) -> StructuredErrorVerdict {
    let status = error.extracted_status_code();
    let message = error.extracted_message();
    let lower = message.to_ascii_lowercase();
    let body = error.body.as_ref();
    let rate_limit_wall = if status == Some(429) {
        classify_rate_limit_wall(
            body_error_code(body),
            headers,
            body_error_payload(body),
            &lower,
        )
    } else {
        None
    };
    let failure_class =
        if matches!(status, Some(400 | 413 | 422)) && is_context_overflow_message(&lower) {
            ProviderFailureClass::ContextOverflow
        } else if let Some(wall) = rate_limit_wall.as_ref() {
            wall.class
        } else {
            match status {
                Some(402) => ProviderFailureClass::Billing,
                Some(408) => ProviderFailureClass::Timeout,
                Some(413) => ProviderFailureClass::ContextOverflow,
                Some(429) => ProviderFailureClass::RateLimit,
                Some(500..=599) => ProviderFailureClass::ServerError,
                Some(400..=499) => ProviderFailureClass::Format,
                _ => ProviderFailureClass::Unknown,
            }
        };
    StructuredErrorVerdict {
        status_code: status,
        failure_class,
        should_compress: failure_class == ProviderFailureClass::ContextOverflow,
        summary: error.summary_line(),
        rate_limit_wall,
    }
}

/// The error object of a structured body, reading through the wrapper.
fn body_error_payload(body: Option<&Value>) -> Option<&Value> {
    let body = body?;
    Some(
        body.get("error")
            .filter(|nested| nested.is_object())
            .unwrap_or(body),
    )
}

/// The string error code of a structured body, reading through the wrapper.
fn body_error_code(body: Option<&Value>) -> Option<&str> {
    let payload = body_error_payload(body)?;
    payload.get("code").and_then(Value::as_str)
}

/// Extract the OpenRouter upstream provider and reason from an error object.
///
/// OpenRouter's message says only "Provider returned error"; its `metadata`
/// carries the upstream's name and its own body (JSON or text). The result is
/// `message:\nprovider_name:\nreason`, masked, or `None` for any other error.
#[must_use]
pub fn openrouter_upstream_text(error: &Value) -> Option<String> {
    let message = error.get("message").and_then(Value::as_str)?;
    if message.is_empty() {
        return None;
    }
    let metadata = error.get("metadata")?.as_object()?;
    if !metadata.contains_key("raw") && !metadata.contains_key("provider_name") {
        return None;
    }
    let name = metadata
        .get("provider_name")
        .and_then(Value::as_str)
        .map_or("", str::trim);
    let raw = match metadata.get("raw") {
        Some(Value::String(text)) => {
            serde_json::from_str::<Value>(text).unwrap_or_else(|_| Value::String(text.clone()))
        }
        Some(other) => other.clone(),
        None => Value::Null,
    };
    let raw = crate::oauth_resilience_refusals_and_rebrand::unwrap_error_list(&raw);
    let reason_source = if raw.is_object() {
        raw.get("error")
            .filter(|nested| !nested.is_null())
            .unwrap_or(raw)
    } else {
        raw
    };
    let reason = coerce_api_error_detail(reason_source);
    let name = crate::oauth_resilience_refusals_and_rebrand::redacted_head(name, 60);
    let text = [message, name.as_str(), reason.as_str()]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(":\n");
    let masked = crate::oauth_resilience_refusals_and_rebrand::redacted_head(&text, 300);
    Some(masked.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// Render one structured error detail as text, reading a nested message first.
fn coerce_api_error_detail(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Object(object) => {
            for key in ["message", "detail", "reason", "error"] {
                if let Some(nested) = object.get(key)
                    && let Some(text) = nested.as_str()
                    && !text.trim().is_empty()
                {
                    return text.to_owned();
                }
            }
            value.to_string()
        }
        other => other.to_string(),
    }
}

/// Discovery budget for one custom endpoint row.
#[must_use]
pub const fn endpoint_discovery_timeout(fast_custom_probe: bool, is_current: bool) -> Duration {
    if fast_custom_probe {
        FAST_CATALOG_PROBE_BUDGET
    } else if is_current {
        CUSTOM_ENDPOINT_PROBE_TIMEOUT
    } else {
        DEAD_ENDPOINT_WAIT
    }
}

/// Whether a shorter foreground budget should schedule a full-budget background load.
#[must_use]
pub fn should_load_slow_catalog_in_background(timeout: Duration) -> bool {
    timeout < CUSTOM_ENDPOINT_PROBE_TIMEOUT
}

/// Budget for the native Ollama tag list within a total discovery budget.
#[must_use]
pub fn native_catalog_budget(timeout: Duration) -> Duration {
    timeout.min(DEAD_ENDPOINT_WAIT)
}

/// Remaining generic-list budget after a failed native probe consumed `elapsed`.
///
/// The generic list keeps at least the native floor, so a fast failure leaves
/// the full generic budget while a dead native probe shares one total wait.
#[must_use]
pub fn generic_catalog_budget_after_native_wait(
    total_timeout: Duration,
    elapsed: Duration,
    native_budget: Duration,
) -> Duration {
    total_timeout.saturating_sub(elapsed).max(native_budget)
}

/// Timeout for one `/models` URL candidate, sharing one wait across fallback URLs.
#[must_use]
pub fn probe_candidate_timeout(
    total_timeout: Duration,
    elapsed: Duration,
    is_fallback: bool,
) -> Duration {
    if is_fallback {
        total_timeout
            .saturating_sub(elapsed)
            .max(total_timeout.min(DEAD_ENDPOINT_WAIT))
    } else {
        total_timeout
    }
}

/// Normalize a base URL and produce its ordered `/models` candidates.
#[must_use]
pub fn probe_candidate_urls(base_url: &str) -> Vec<String> {
    let normalized = base_url.trim().trim_end_matches('/');
    if normalized.is_empty() {
        return Vec::new();
    }
    let alternate = if let Some(stripped) = normalized.strip_suffix("/v1") {
        stripped.trim_end_matches('/').to_owned()
    } else {
        format!("{normalized}/v1")
    };
    let mut candidates = vec![format!("{normalized}/models")];
    if alternate != normalized {
        candidates.push(format!("{alternate}/models"));
    }
    candidates
}

/// Result of one candidate `/models` fetch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeResult {
    /// The endpoint answered with model ids.
    Success(Vec<String>),
    /// The request timed out.
    Timeout,
    /// A non-timeout failure occurred.
    Failure,
}

/// One attempted candidate URL and its budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeAttempt {
    /// URL that was probed.
    pub url: String,
    /// Timeout passed to the probe.
    pub timeout: Duration,
    /// Observed result.
    pub result: ProbeResult,
}

/// Result of probing all candidate URLs for a host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeOutcome {
    /// Candidate attempts in order.
    pub attempts: Vec<ProbeAttempt>,
    /// Model ids from the first successful candidate.
    pub models: Option<Vec<String>>,
    /// Whether every attempted candidate timed out.
    pub all_timed_out: bool,
    /// Resolved URL on success.
    pub resolved_url: Option<String>,
}

/// Probe candidates sequentially, stopping after the first timeout on a host.
pub fn probe_models_with<F>(base_url: &str, timeout: Duration, mut fetch: F) -> ProbeOutcome
where
    F: FnMut(&str, Duration) -> (ProbeResult, Duration),
{
    let candidates = probe_candidate_urls(base_url);
    let mut attempts = Vec::new();
    let mut elapsed = Duration::ZERO;
    let mut all_timed_out = true;
    for (index, url) in candidates.into_iter().enumerate() {
        let budget = probe_candidate_timeout(timeout, elapsed, index > 0);
        let (result, duration) = fetch(&url, budget);
        elapsed = elapsed.saturating_add(duration);
        match result {
            ProbeResult::Success(models) => {
                attempts.push(ProbeAttempt {
                    url: url.clone(),
                    timeout: budget,
                    result: ProbeResult::Success(models.clone()),
                });
                return ProbeOutcome {
                    attempts,
                    models: Some(models),
                    all_timed_out: false,
                    resolved_url: Some(url),
                };
            }
            result @ ProbeResult::Timeout => {
                attempts.push(ProbeAttempt {
                    url,
                    timeout: budget,
                    result,
                });
                break;
            }
            result => {
                attempts.push(ProbeAttempt {
                    url,
                    timeout: budget,
                    result,
                });
                all_timed_out = false;
            }
        }
    }
    ProbeOutcome {
        attempts,
        models: None,
        all_timed_out,
        resolved_url: None,
    }
}

fn normalized_endpoint_path(url: &Url) -> String {
    let trimmed = url.path().trim_end_matches('/');
    if trimmed.is_empty() {
        "/".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Host, port, normalized endpoint path, and account key for a base URL.
///
/// Trailing slashes and the default port do not split one endpoint scope, but
/// distinct paths or accounts never share a negative probe entry.
#[must_use]
pub fn probe_negative_key(base_url: &str, account_fingerprint: &str) -> Option<String> {
    let url = Url::parse(base_url.trim()).ok()?;
    let host = url.host_str()?;
    let port = url.port_or_known_default()?;
    let path = normalized_endpoint_path(&url);
    Some(format!("{host}:{port}|{path}|{account_fingerprint}"))
}

/// Bounded negative cache for timed-out model discovery hosts.
#[derive(Debug, Clone)]
pub struct ProbeNegativeCache {
    entries: BTreeMap<String, Duration>,
    ttl: Duration,
}

impl Default for ProbeNegativeCache {
    fn default() -> Self {
        Self::new(PROBE_NEGATIVE_TTL)
    }
}

impl ProbeNegativeCache {
    /// Create a cache with a custom lifetime.
    #[must_use]
    pub fn new(ttl: Duration) -> Self {
        Self {
            entries: BTreeMap::new(),
            ttl,
        }
    }

    /// Whether `base_url` for this account was recently marked as timing out.
    #[must_use]
    pub fn is_suppressed(&self, base_url: &str, account_fingerprint: &str, now: Duration) -> bool {
        let Some(key) = probe_negative_key(base_url, account_fingerprint) else {
            return false;
        };
        self.entries
            .get(&key)
            .is_some_and(|seen| now.saturating_sub(*seen) < self.ttl)
    }

    /// Record an all-timeout probe for `base_url` and this account.
    pub fn record_timeout(&mut self, base_url: &str, account_fingerprint: &str, now: Duration) {
        if let Some(key) = probe_negative_key(base_url, account_fingerprint) {
            self.entries.insert(key, now);
        }
    }

    /// Clear any negative entry for `base_url` and this account after a success.
    pub fn clear(&mut self, base_url: &str, account_fingerprint: &str) {
        if let Some(key) = probe_negative_key(base_url, account_fingerprint) {
            self.entries.remove(&key);
        }
    }
}

/// Serve decision for one valid cached provider catalog row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogServeDecision {
    /// Serve the cached row without background work.
    Serve,
    /// Serve the cached row now and refresh it off-thread.
    ServeAndRefresh,
    /// The catalog is due and must be fetched before serving.
    Fetch,
}

/// Decide how a valid cached catalog row is served.
///
/// An empty catalog inside its TTL is served only for cache-only reads (which
/// warm the next open off-thread) or for command-issued keys that must not mint
/// a new credential per open. Every probing read re-asks an empty native catalog
/// so a model pulled into Ollama appears on the next open.
#[must_use]
pub fn catalog_serve_decision(
    models: &[String],
    age: Duration,
    ttl: Duration,
    stale_serve_max: Duration,
    cache_only: bool,
    command_issued_key: bool,
) -> CatalogServeDecision {
    let non_empty = !models.is_empty();
    if age < ttl && (non_empty || command_issued_key) {
        return CatalogServeDecision::Serve;
    }
    if (non_empty && age < stale_serve_max) || (cache_only && age < ttl) {
        return CatalogServeDecision::ServeAndRefresh;
    }
    CatalogServeDecision::Fetch
}

/// Whether a local Ollama probe cache entry is a warm answer.
///
/// An empty model list is never warm, so the next read asks again.
#[must_use]
pub fn ollama_probe_cache_is_warm(
    cached: Option<&(Vec<String>, Duration)>,
    now: Duration,
    ttl: Duration,
) -> bool {
    cached.is_some_and(|(models, at)| !models.is_empty() && now.saturating_sub(*at) < ttl)
}

/// Disk serve tier for a catalog row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskServeTier {
    /// Inside the fresh TTL.
    Fresh,
    /// Inside the stale-serve window and due for a background refresh.
    Stale,
}

/// Classify a non-empty catalog row as fresh or stale; an empty row is never fresh.
#[must_use]
pub fn disk_serve_tier(
    models: &[String],
    age: Duration,
    ttl: Duration,
    is_ollama: bool,
    is_fallback: bool,
    fallback_ttl: Duration,
) -> Option<DiskServeTier> {
    if models.is_empty() {
        return None;
    }
    let effective_ttl = if is_ollama {
        ttl.min(OLLAMA_LOCAL_MODELS_CACHE_TTL)
    } else {
        ttl
    };
    let fresh_window = if is_fallback {
        fallback_ttl
    } else {
        effective_ttl
    };
    if age < fresh_window {
        Some(DiskServeTier::Fresh)
    } else if age < PROVIDER_MODELS_STALE_SERVE_MAX {
        Some(DiskServeTier::Stale)
    } else {
        None
    }
}

/// Per-account SWR refresh key for a slow custom-endpoint catalog.
#[must_use]
pub fn slow_catalog_refresh_key(api_url: &str, account_fingerprint: &str) -> String {
    format!("slow-catalog:{api_url}#{account_fingerprint}")
}

/// Stable non-reversible fingerprint for the credential scope of an endpoint.
#[must_use]
pub fn custom_endpoint_fingerprint(
    api_key: Option<&str>,
    api_mode: Option<&str>,
    headers: &[(String, String)],
) -> String {
    let mut material = String::new();
    material.push_str(api_key.unwrap_or_default());
    material.push('\u{1f}');
    material.push_str(api_mode.unwrap_or_default());
    let mut sorted = headers.to_vec();
    sorted.sort();
    for (name, value) in sorted {
        material.push('\u{1f}');
        material.push_str(&name.to_ascii_lowercase());
        material.push('=');
        material.push_str(&value);
    }
    let digest = Redactor::sha256_hex(material.as_bytes());
    digest.chars().take(16).collect()
}

/// Extra argv for launching a Codex app-server on a named provider.
#[must_use]
pub fn codex_app_server_extra_args(model_provider: Option<&str>) -> Option<Vec<String>> {
    let provider = model_provider.filter(|value| !value.is_empty())?;
    let quoted = serde_json::to_string(provider).ok()?;
    Some(vec!["-c".to_owned(), format!("model_provider={quoted}")])
}

/// Return the other single-digit version spelling of a model id, if any.
///
/// Only a version separator between single digits is respelled, so sizes and
/// dates such as `qwen3-235b` or `-20241022` are never rewritten.
#[must_use]
pub fn version_spelling_alias(model: &str) -> Option<String> {
    let chars: Vec<char> = model.chars().collect();
    let dotted = model.contains('.');
    let mut output = String::with_capacity(model.len());
    for (index, character) in chars.iter().copied().enumerate() {
        let previous_is_digit = index > 0 && chars[index - 1].is_ascii_digit();
        let next = chars.get(index + 1).copied();
        let next_next = chars.get(index + 2).copied();
        let single_digit_right = next.is_some_and(|value| value.is_ascii_digit())
            && next_next.is_none_or(|value| !value.is_ascii_digit());
        let replace = if dotted {
            character == '.' && previous_is_digit && single_digit_right
        } else {
            character == '-' && previous_is_digit && single_digit_right
        };
        if replace {
            output.push(if dotted { '-' } else { '.' });
        } else {
            output.push(character);
        }
    }
    (output != model).then_some(output)
}

fn find_exact_or_case_insensitive<'a, T>(
    models: &'a BTreeMap<String, T>,
    name: &str,
) -> Option<(&'a str, &'a T)> {
    if let Some((key, entry)) = models.get_key_value(name) {
        return Some((key.as_str(), entry));
    }
    models
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(key, entry)| (key.as_str(), entry))
}

fn collect_models_dev_entries<'a, T>(
    models: &'a BTreeMap<String, T>,
    model: &str,
    suffix_fallback: bool,
    output: &mut Vec<(&'a str, &'a T)>,
) {
    let spelled = version_spelling_alias(model);
    let bases: Vec<&str> = spelled
        .as_deref()
        .map_or_else(|| vec![model], |alias| vec![model, alias]);
    for base in bases {
        let mut names = vec![base.to_owned()];
        if suffix_fallback {
            names.push(format!("{base}:cloud"));
            names.push(format!("{base}-cloud"));
        }
        for name in names {
            if let Some(entry) = find_exact_or_case_insensitive(models, &name) {
                output.push(entry);
            }
        }
    }
}

/// Find the authoritative models.dev entry for `model`.
///
/// Lookup order is exact spelling, case-insensitive spelling, optional
/// `:cloud`/`-cloud` suffixes, then the other single-digit version spelling.
/// A listed spelling therefore always wins over its alias.
#[must_use]
pub fn find_models_dev_entry<'a, T>(
    models: &'a BTreeMap<String, T>,
    model: &str,
    suffix_fallback: bool,
) -> Option<(&'a str, &'a T)> {
    let mut entries = Vec::new();
    collect_models_dev_entries(models, model, suffix_fallback, &mut entries);
    entries.into_iter().next()
}

/// Look up a positive context window for `model` in a models.dev provider catalog.
#[must_use]
pub fn lookup_models_dev_context(
    models: &BTreeMap<String, Value>,
    model: &str,
    suffix_fallback: bool,
) -> Option<u64> {
    let mut entries = Vec::new();
    collect_models_dev_entries(models, model, suffix_fallback, &mut entries);
    entries.into_iter().find_map(|(_, entry)| {
        entry
            .get("limit")
            .and_then(|limit| limit.get("context"))
            .and_then(Value::as_u64)
            .filter(|context| *context > 0)
    })
}

/// Return whether a JSON object is a non-empty secret envelope (`encoding` + `value`).
#[must_use]
pub fn is_secret_envelope_map(map: &Map<String, Value>) -> bool {
    map.len() == 2
        && map.contains_key("encoding")
        && map
            .get("value")
            .and_then(Value::as_str)
            .is_some_and(|value| !value.is_empty())
}

// ============================================================================
// Startup model/provider route resolution (upstream #125578 / #179749)
// ============================================================================

/// A plugin-declared provider alias and the canonical provider id that owns it.
///
/// The upstream plugin registry resolves a name through the owning profile, so a
/// plugin alias (`or` -> `openrouter`) routes exactly like the provider it names.
/// The Rust port has no global plugin registry, so callers supply the aliases the
/// bound home's plugins declare.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginProviderAlias {
    /// Alias spelling a plugin declares, compared trimmed and ASCII-case-insensitively.
    pub alias: String,
    /// Canonical provider id the alias resolves to.
    pub owner: String,
}

impl PluginProviderAlias {
    /// Build an alias mapping `alias` to `owner`.
    #[must_use]
    pub fn new(alias: impl Into<String>, owner: impl Into<String>) -> Self {
        Self {
            alias: alias.into(),
            owner: owner.into(),
        }
    }
}

/// Static provider alias spellings mapped to their canonical provider id.
///
/// The union of the upstream models.dev alias table, the Hermes overlay alias
/// groups, and the Rust port's provider normalization tables. A name not listed
/// here keeps its normalized (trimmed, ASCII-lowercased) form.
const PROVIDER_ALIASES: &[(&str, &str)] = &[
    ("claude", "anthropic"),
    ("claude-code", "anthropic"),
    ("chatgpt", "openai-codex"),
    ("chatgpt-codex", "openai-codex"),
    ("codex", "openai-codex"),
    ("openai_codex", "openai-codex"),
    ("openai codex", "openai-codex"),
    ("vertex-ai", "vertex"),
    ("vertexai", "vertex"),
    ("google-vertex", "vertex"),
    ("gcp-vertex", "vertex"),
    ("glm", "zai"),
    ("z-ai", "zai"),
    ("z.ai", "zai"),
    ("zhipu", "zai"),
    ("x-ai", "xai"),
    ("x.ai", "xai"),
    ("grok", "xai"),
    ("grok-oauth", "xai-oauth"),
    ("x-ai-oauth", "xai-oauth"),
    ("xai-grok-oauth", "xai-oauth"),
    ("nim", "nvidia"),
    ("nvidia-nim", "nvidia"),
    ("build-nvidia", "nvidia"),
    ("nemotron", "nvidia"),
    ("kimi", "kimi-coding"),
    ("moonshot", "kimi-coding"),
    ("kimi-cn", "kimi-coding-cn"),
    ("moonshot-cn", "kimi-coding-cn"),
    ("step", "stepfun"),
    ("stepfun-coding-plan", "stepfun"),
    ("minimax-china", "minimax-cn"),
    ("minimax_cn", "minimax-cn"),
    ("minimax-portal", "minimax-oauth"),
    ("minimax-global", "minimax-oauth"),
    ("minimax_oauth", "minimax-oauth"),
    ("opencode", "opencode-zen"),
    ("zen", "opencode-zen"),
    ("go", "opencode-go"),
    ("opencode-go-sub", "opencode-go"),
    ("aigateway", "ai-gateway"),
    ("vercel", "ai-gateway"),
    ("vercel-ai-gateway", "ai-gateway"),
    ("kilo", "kilocode"),
    ("kilo-code", "kilocode"),
    ("kilo-gateway", "kilocode"),
    ("deep-seek", "deepseek"),
    ("dashscope", "alibaba"),
    ("aliyun", "alibaba"),
    ("qwen", "alibaba"),
    ("alibaba-cloud", "alibaba"),
    ("qwen-portal", "qwen-oauth"),
    ("hf", "huggingface"),
    ("hugging-face", "huggingface"),
    ("huggingface-hub", "huggingface"),
    ("novita-ai", "novita"),
    ("novitaai", "novita"),
    ("mimo", "xiaomi"),
    ("xiaomi-mimo", "xiaomi"),
    ("tencent", "tencent-tokenhub"),
    ("tokenhub", "tencent-tokenhub"),
    ("tencent-cloud", "tencent-tokenhub"),
    ("tencentmaas", "tencent-tokenhub"),
    ("tokenplan", "tencent-tokenplan"),
    ("tencent-lkeap", "tencent-tokenplan"),
    ("aws", "bedrock"),
    ("aws-bedrock", "bedrock"),
    ("amazon-bedrock", "bedrock"),
    ("amazon", "bedrock"),
    ("arcee-ai", "arcee"),
    ("arceeai", "arcee"),
    ("gmi-cloud", "gmi"),
    ("gmicloud", "gmi"),
    ("fireworks-ai", "fireworks"),
    ("fw", "fireworks"),
    ("actual-computer", "actual"),
    ("actualcomputer", "actual"),
    ("aci", "actual"),
    ("nebius", "nebius-token-factory"),
    ("nebius-tokenfactory", "nebius-token-factory"),
    ("nebius-tf", "nebius-token-factory"),
    ("token-factory", "nebius-token-factory"),
    ("tokenfactory", "nebius-token-factory"),
    ("lm-studio", "lmstudio"),
    ("lm_studio", "lmstudio"),
    ("ollama", "custom"),
    ("local", "custom"),
    ("vllm", "custom"),
    ("llamacpp", "custom"),
    ("llama.cpp", "custom"),
    ("llama-cpp", "custom"),
    ("ollama_cloud", "ollama-cloud"),
    ("nous-portal", "nous"),
    ("nousresearch", "nous"),
    ("nous portal", "nous"),
    ("together-ai", "together"),
];

/// Canonical provider ids that carry no alias spelling of their own.
const PROVIDER_CANONICAL_IDS: &[&str] = &[
    "openai",
    "openai-api",
    "openrouter",
    "nous",
    "moa",
    "custom",
    "groq",
    "deepinfra",
    "together",
    "minimax",
    "ollama-cloud",
    "deepseek",
    "xai",
    "zai",
    "kimi-coding",
    "kimi-coding-cn",
    "stepfun",
    "minimax-oauth",
    "minimax-cn",
    "arcee",
    "gmi",
    "kilocode",
    "opencode-zen",
    "opencode-go",
    "bedrock",
    "azure-foundry",
    "ai-gateway",
    "qwen-oauth",
    "nvidia",
    "huggingface",
    "vertex",
    "xiaomi",
    "tencent-tokenhub",
    "tencent-tokenplan",
    "novita",
    "fireworks",
    "anthropic",
    "openai-codex",
    "alibaba",
    "xai-oauth",
    "lmstudio",
    "actual",
    "upstage",
    "nebius-token-factory",
    "commandcode",
];

/// The provider id `name` resolves to, as the runtime looks it up.
///
/// Unifies the static alias table, the curated overlay presets, and the
/// plugin-declared aliases the caller supplies (`or` -> `openrouter`,
/// `azure` -> `azure-foundry`, `ollama`/`vllm`/`local`/`llamacpp` -> `custom`).
/// A `custom:<name>` id keeps its own identity.
#[must_use]
pub fn provider_identity(name: &str, plugin_aliases: &[PluginProviderAlias]) -> String {
    let key = name.trim();
    if key.is_empty() {
        return String::new();
    }
    if let Some((prefix, _)) = key.split_once(':')
        && prefix.eq_ignore_ascii_case("custom")
    {
        // A named custom endpoint is its own identity, never a built-in alias.
        return key.to_ascii_lowercase();
    }
    let normalized = static_provider_identity(key);
    plugin_alias_owner(&normalized, plugin_aliases).unwrap_or(normalized)
}

/// Resolve a name through the static alias table and the curated overlay presets.
fn static_provider_identity(key: &str) -> String {
    let lowered = key.to_ascii_lowercase();
    if let Some(canonical) = static_provider_alias(&lowered) {
        return canonical.to_owned();
    }
    // Overlay profiles: a curated preset id or alias resolves to the preset id.
    if let Some(preset) = find_provider_preset(&lowered) {
        return preset.id.to_owned();
    }
    lowered
}

/// Look up a static alias spelling, already ASCII-lowercased.
fn static_provider_alias(lowered: &str) -> Option<&'static str> {
    PROVIDER_ALIASES
        .iter()
        .find(|(alias, _)| *alias == lowered)
        .map(|(_, canonical)| *canonical)
}

/// The plugin profile's id when `normalized` is only one of its aliases.
///
/// A built-in canonical id is never renamed by a plugin alias, so a plugin
/// cannot shadow a provider the static tables already name.
fn plugin_alias_owner(normalized: &str, plugin_aliases: &[PluginProviderAlias]) -> Option<String> {
    if is_static_canonical_id(normalized) {
        return None;
    }
    plugin_aliases
        .iter()
        .find(|alias| alias.alias.trim().eq_ignore_ascii_case(normalized))
        .map(|alias| alias.owner.trim().to_owned())
        .filter(|owner| !owner.is_empty())
}

/// Whether `name` is a built-in canonical provider id.
fn is_static_canonical_id(name: &str) -> bool {
    PROVIDER_CANONICAL_IDS
        .iter()
        .any(|id| id.eq_ignore_ascii_case(name))
        || PROVIDER_ALIASES
            .iter()
            .any(|(_, canonical)| canonical.eq_ignore_ascii_case(name))
}

/// Whether `name` is a known provider id or alias spelling.
fn is_known_provider_name(name: &str, plugin_aliases: &[PluginProviderAlias]) -> bool {
    is_static_canonical_id(name)
        || PROVIDER_ALIASES
            .iter()
            .any(|(alias, _)| alias.eq_ignore_ascii_case(name))
        || plugin_aliases
            .iter()
            .any(|alias| alias.alias.trim().eq_ignore_ascii_case(name))
}

/// The provider/model pair resolved before an agent is constructed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupModelRoute {
    /// Resolved model identifier.
    pub model: String,
    /// Resolved provider id, when the input carried or resolved one.
    pub provider: Option<String>,
}

/// Inputs to [`resolve_startup_model_route`].
///
/// Every source is supplied by the caller so the resolver stays pure: the
/// process environment, the profile's secret scope, and the config sections are
/// read once at the call site and passed in.
#[derive(Debug, Clone, Copy, Default)]
pub struct StartupRouteRequest<'a> {
    /// Raw model string, from config or an explicit `-m` override.
    pub raw_model: &'a str,
    /// Explicit `--provider` override, empty when absent.
    pub explicit_provider: &'a str,
    /// Ambient current provider, empty when absent.
    pub current_provider: &'a str,
    /// Config-sourced provider pin, empty for an explicit `-m` model.
    pub pinned_provider: &'a str,
    /// Configured `providers:` entries, keyed by config key.
    pub user_providers: Option<&'a Map<String, Value>>,
    /// Legacy `custom_providers:` entries.
    pub custom_providers: Option<&'a [Value]>,
    /// Plugin-declared provider aliases.
    pub plugin_aliases: &'a [PluginProviderAlias],
    /// `CUSTOM_BASE_URL` environment value, when set.
    pub custom_base_url_env: Option<&'a str>,
    /// `model.base_url` configuration value, when set.
    pub model_base_url: Option<&'a str>,
}

/// Resolve aliases, `provider:model` and configured `provider/model` input at startup.
///
/// `pinned_provider` is a config-sourced model's provider: a prefix naming
/// another provider (not `custom:`/`moa:`) stays in the model id, as `hf:` must
/// on some endpoints, and the runtime refuses an unknown pin (#125578). A bare
/// `custom` pin without a configured endpoint is the credential ladder's
/// OpenRouter rung, not a pinned endpoint (#179749). An explicit
/// `explicit_provider` wins outright: the caller keeps its own route.
#[must_use]
pub fn resolve_startup_model_route(request: &StartupRouteRequest<'_>) -> Option<StartupModelRoute> {
    let raw = request.raw_model.trim();
    if raw.is_empty() {
        return None;
    }
    if !request.explicit_provider.trim().is_empty() {
        return None;
    }
    let custom_ids = configured_custom_ids(request.user_providers, request.custom_providers);
    if let Some((qualified_provider, qualified_model)) =
        parse_model_input(raw, &custom_ids, request.plugin_aliases)
    {
        let pin = startup_provider_pin(request);
        if pin != "auto"
            && !raw_prefix_is_routing_syntax(raw)
            && provider_identity(&qualified_provider, request.plugin_aliases) != pin
        {
            // The prefix names another provider: keep the raw string so the
            // vendor prefix reaches the pinned endpoint on the wire (#125578).
            return Some(StartupModelRoute {
                model: raw.to_owned(),
                provider: None,
            });
        }
        return Some(StartupModelRoute {
            model: qualified_model,
            provider: Some(qualified_provider),
        });
    }
    resolve_slash_route(raw, request)
}

/// The normalized pin, or `auto` when no pin holds.
///
/// Only a pin spelled exactly `custom` falls back when no custom endpoint is
/// configured: `ollama`/`vllm`/`local`/`llamacpp` normalize to `custom` but
/// name a local server the runtime must refuse by name (#179749).
fn startup_provider_pin(request: &StartupRouteRequest<'_>) -> String {
    let pinned = request.pinned_provider.trim();
    if pinned.is_empty() {
        return "auto".to_owned();
    }
    if pinned.eq_ignore_ascii_case("custom") && custom_endpoint_source(request).is_none() {
        return "auto".to_owned();
    }
    provider_identity(pinned, request.plugin_aliases)
}

/// The endpoint that backs a bare `custom` pin, when one is configured.
///
/// `CUSTOM_BASE_URL` wins, then `model.base_url`, then a `providers.custom`
/// entry carrying a URL (#179749).
fn custom_endpoint_source(request: &StartupRouteRequest<'_>) -> Option<String> {
    if let Some(env_url) = request
        .custom_base_url_env
        .map(str::trim)
        .filter(|url| !url.is_empty())
    {
        return Some(env_url.to_owned());
    }
    if let Some(model_url) = request
        .model_base_url
        .map(str::trim)
        .filter(|url| !url.is_empty())
    {
        return Some(model_url.to_owned());
    }
    resolve_user_provider_url("custom", request.user_providers).map(str::to_owned)
}

/// The endpoint URL of a configured `providers:` entry, when it carries one.
///
/// A `providers.<name>` block without an endpoint is tuning for a built-in
/// provider, not a custom-endpoint definition, so it resolves to `None`.
fn resolve_user_provider_url<'a>(
    name: &str,
    user_providers: Option<&'a Map<String, Value>>,
) -> Option<&'a str> {
    let providers = user_providers?;
    let key = providers
        .keys()
        .find(|key| key.trim().eq_ignore_ascii_case(name))?;
    let object = providers.get(key)?.as_object()?;
    for field in ["api", "url", "base_url"] {
        if let Some(url) = object.get(field).and_then(Value::as_str).map(str::trim)
            && !url.is_empty()
        {
            return Some(url);
        }
    }
    None
}

/// Parse `provider:model` input into `(provider, model)`, consuming a known prefix.
///
/// The colon is a provider delimiter only when the left side is a known
/// provider/alias, so `anthropic/claude-3.5-sonnet:beta` stays a model.
/// `custom_ids` is the caller's configured `custom:<name>` ids so one decision
/// never consults two config sources.
fn parse_model_input(
    raw: &str,
    custom_ids: &BTreeSet<String>,
    plugin_aliases: &[PluginProviderAlias],
) -> Option<(String, String)> {
    let stripped = raw.trim();
    let colon = stripped.find(':')?;
    if colon == 0 {
        return None;
    }
    let provider_part = stripped[..colon].trim().to_ascii_lowercase();
    let model_part = stripped[colon + 1..].trim();
    if provider_part.is_empty()
        || model_part.is_empty()
        || !is_known_provider_name(&provider_part, plugin_aliases)
    {
        return None;
    }
    if provider_part == "custom" {
        return Some(parse_custom_qualified(stripped, model_part, custom_ids));
    }
    let provider = provider_identity(&provider_part, plugin_aliases);
    Some((provider, model_part.to_owned()))
}

/// Split a `custom:<name>:<model>` input against the configured custom ids.
fn parse_custom_qualified(
    stripped: &str,
    model_part: &str,
    custom_ids: &BTreeSet<String>,
) -> (String, String) {
    // Longest configured custom:<name> id that prefixes the input wins.
    let lowered = stripped.to_ascii_lowercase();
    let mut configured: Vec<&String> = custom_ids
        .iter()
        .filter(|id| id.as_str() != "custom")
        .collect();
    configured.sort_by_key(|id| std::cmp::Reverse(id.len()));
    for custom_id in configured {
        let prefix = format!("{}:", custom_id.to_ascii_lowercase());
        if lowered.starts_with(&prefix) {
            return (
                custom_id.clone(),
                stripped[prefix.len()..].trim().to_owned(),
            );
        }
    }
    // custom:local:qwen -> ("custom:local", "qwen") for a configured named
    // provider; single-colon custom:qwen -> ("custom", "qwen").
    if let Some((custom_name, actual_model)) = model_part.split_once(':') {
        let custom_name = custom_name.trim();
        let actual_model = actual_model.trim();
        if !custom_name.is_empty() && !actual_model.is_empty() {
            let candidate = format!("custom:{}", custom_name.to_ascii_lowercase());
            if custom_ids.contains(&candidate) {
                return (candidate, actual_model.to_owned());
            }
            return ("custom".to_owned(), model_part.to_owned());
        }
    }
    ("custom".to_owned(), model_part.to_owned())
}

/// Whether the raw prefix before the first colon is `custom:`/`moa:` routing
/// syntax, which outranks a provider pin (#73943).
fn raw_prefix_is_routing_syntax(raw: &str) -> bool {
    let Some((prefix, _)) = raw.split_once(':') else {
        return false;
    };
    matches!(
        prefix.trim().to_ascii_lowercase().as_str(),
        "custom" | "moa"
    )
}

/// The `provider/model` branch: consume a configured provider prefix.
///
/// An aggregator-native slug (`anthropic/claude-opus-4.6` on OpenRouter) stays
/// on the ambient aggregator: a configured `providers:` block for the same
/// vendor must not steal the route. The upstream slug catalog is not consulted,
/// so the guard keys on the prefix being a known provider name.
fn resolve_slash_route(raw: &str, request: &StartupRouteRequest<'_>) -> Option<StartupModelRoute> {
    let (prefix, model) = raw.split_once('/')?;
    let prefix = prefix.trim();
    let model = model.trim();
    if prefix.is_empty() || model.is_empty() {
        return None;
    }
    if is_aggregator(&static_provider_identity(request.current_provider.trim()))
        && is_known_provider_name(prefix, request.plugin_aliases)
    {
        return None;
    }
    let configured = configured_provider_names(request.user_providers, request.custom_providers);
    let canonical = static_provider_identity(prefix);
    if is_aggregator(&canonical) {
        return None;
    }
    let provider = if configured.contains(&prefix.to_ascii_lowercase()) {
        prefix.to_owned()
    } else if configured.contains(&canonical) {
        canonical
    } else {
        return None;
    };
    Some(StartupModelRoute {
        model: model.to_owned(),
        provider: Some(provider),
    })
}

/// Configured provider keys plus `custom:<name>` ids, lowercased.
fn configured_provider_names(
    user_providers: Option<&Map<String, Value>>,
    custom_providers: Option<&[Value]>,
) -> BTreeSet<String> {
    let mut names: BTreeSet<String> = user_providers
        .into_iter()
        .flatten()
        .map(|(key, _)| key.trim().to_ascii_lowercase())
        .filter(|key| !key.is_empty())
        .collect();
    for entry in custom_providers.into_iter().flatten() {
        if let Some(name) = entry.get("name").and_then(Value::as_str).map(str::trim)
            && !name.is_empty()
        {
            names.insert(format!("custom:{}", name.to_ascii_lowercase()));
        }
    }
    names
}

/// The configured `custom:<name>` ids a `custom:` prefix can name.
fn configured_custom_ids(
    user_providers: Option<&Map<String, Value>>,
    custom_providers: Option<&[Value]>,
) -> BTreeSet<String> {
    let mut ids: BTreeSet<String> = BTreeSet::from([String::from("custom")]);
    for (key, entry) in user_providers.into_iter().flatten() {
        if entry.is_object() {
            let name = entry
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .unwrap_or(key);
            ids.insert(custom_provider_slug(name, key));
        }
    }
    for entry in custom_providers.into_iter().flatten() {
        if let Some(name) = entry.get("name").and_then(Value::as_str).map(str::trim)
            && !name.is_empty()
        {
            ids.insert(custom_provider_slug(name, ""));
        }
    }
    ids
}

/// Stable `custom:` identity for a configured provider.
fn custom_provider_slug(display_name: &str, provider_key: &str) -> String {
    let key = provider_key.trim();
    let identity = if key.is_empty() {
        display_name.trim()
    } else {
        key
    };
    let normalized = identity.to_ascii_lowercase().replace(' ', "-");
    if normalized.starts_with("custom:") {
        normalized
    } else {
        format!("custom:{normalized}")
    }
}

/// Whether a canonical provider id is a multi-model routing aggregator.
fn is_aggregator(provider: &str) -> bool {
    matches!(provider, "openrouter" | "nous" | "ai-gateway" | "kilocode")
        || provider.starts_with("custom:")
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;
    use crate::failure::RateLimitWallKind;

    fn provider_models() -> BTreeMap<String, Value> {
        let mut models = BTreeMap::new();
        models.insert(
            "qwen2-5-vl-72b-instruct".to_owned(),
            json!({"id": "qwen2-5-vl-72b-instruct", "limit": {"context": 131_072}}),
        );
        models.insert(
            "qwen9.1-max".to_owned(),
            json!({"id": "qwen9.1-max", "limit": {"context": 1_000_000}}),
        );
        models.insert(
            "qwen9-1-max".to_owned(),
            json!({"id": "qwen9-1-max", "limit": {"context": 32_768}}),
        );
        models.insert(
            "qwen3-235b-a22b".to_owned(),
            json!({"id": "qwen3-235b-a22b", "limit": {"context": 131_072}}),
        );
        models.insert(
            "GLM-5.3-Flash".to_owned(),
            json!({"id": "GLM-5.3-Flash", "limit": {"context": 1_000_000}}),
        );
        models
    }

    #[test]
    fn gpt61_terra_keeps_max_and_none_on_openai_routes() {
        for model in ["gpt-6.1-terra", "openai/gpt-6.1-terra"] {
            let efforts = codex_supported_efforts(model);
            assert_eq!(clamp_effort("max", efforts), "max");
            assert!(efforts.contains(&"none"));
            assert_eq!(clamp_effort("ultra", efforts), "max");
        }
        assert_eq!(
            codex_supported_efforts("gpt-6.1-sol"),
            &CODEX_ASTRA_EFFORTS[..]
        );
        assert_eq!(
            codex_supported_efforts("gpt-5.5"),
            &CODEX_LEGACY_EFFORTS[..]
        );
        assert_eq!(clamp_effort("minimal", &CODEX_GPT56_EFFORTS), "low");
        assert_eq!(clamp_effort("none", &CODEX_ASTRA_EFFORTS), "low");
        assert!(openai_api_picker_lists("gpt-6.1-terra"));
    }

    #[test]
    fn older_openai_models_get_their_own_narrower_ladder() {
        // api.openai.com rejects `xhigh` (and `none` for gpt-5/o3) on these,
        // so the shared clamp snaps the request to the nearest weaker level.
        for (model, requested, expected) in [
            ("gpt-5.1", "xhigh", "high"),
            ("openai/gpt-5.1-2025-11-13", "max", "high"),
            ("gpt-5", "xhigh", "high"),
            ("o3", "max", "high"),
            ("o3-pro", "minimal", "low"),
            ("gpt-5-pro", "medium", "high"),
            ("gpt-5.5-pro", "low", "medium"),
            ("gpt-5-nano-2025-08-07", "xhigh", "high"),
            // Wider ladders are untouched.
            ("gpt-5.2", "xhigh", "xhigh"),
            ("gpt-5.1-codex-max", "xhigh", "xhigh"),
            ("gpt-5.6", "max", "max"),
        ] {
            assert_eq!(
                clamp_effort(requested, codex_supported_efforts(model)),
                expected,
                "{model}"
            );
        }
        assert_eq!(
            openai_narrow_ladder("openai/gpt-5-mini-2025-08-07"),
            Some(&OPENAI_NARROW_GPT5_EFFORTS[..])
        );
        assert_eq!(
            openai_narrow_ladder("gpt-5.2-pro-2025-12-11"),
            Some(&OPENAI_NARROW_GPT5_PRO_TIER_EFFORTS[..])
        );
        for model in [
            "gpt-5-codex",
            "gpt-5.1-codex",
            "gpt-5.2-codex-max",
            "o3-mini",
            "gpt-5.5",
            "gpt-5.6",
            "gpt-6.1-terra",
        ] {
            assert_eq!(openai_narrow_ladder(model), None, "{model}");
        }
    }

    #[test]
    fn openrouter_openai_ladder_fills_only_what_the_catalog_leaves_open() {
        for (catalog, model, effort, expected) in [
            // Nothing cached yet: the first request of a fresh install.
            (None, "openai/o3", "xhigh", "high"),
            // Cached row, but the catalog publishes no ladder.
            (
                Some(json!({"supports_reasoning": true, "supported_efforts": null})),
                "openai/o3",
                "xhigh",
                "high",
            ),
            // A published ladder always wins over the fallback.
            (
                Some(json!({"supports_reasoning": true, "supported_efforts": ["low"]})),
                "openai/o3",
                "xhigh",
                "low",
            ),
            // The row denies reasoning, so the effort is never clamped.
            (
                Some(json!({"supports_reasoning": false})),
                "openai/o3",
                "xhigh",
                "xhigh",
            ),
            (None, "openai/gpt-6.1-sol", "max", "max"),
            (None, "openai/gpt-5.5", "xhigh", "xhigh"),
            // Another vendor's `o3` route is not given OpenAI's ladder.
            (None, "acme/o3", "xhigh", "xhigh"),
        ] {
            assert_eq!(
                clamp_openrouter_reasoning_effort(model, effort, catalog.as_ref()),
                expected,
                "{model}"
            );
        }
    }

    #[test]
    fn gpt63_astra_is_account_scoped_on_the_official_api_only() {
        for model in [
            "gpt-6.3-astra",
            "gpt-6.3-astra-pro",
            "openai/gpt-6.3-astra",
            " GPT-6.3-ASTRA-PRO ",
        ] {
            assert!(is_openai_astra63_model(model), "{model}");
        }
        for model in [
            "gpt-6.3-astra-900k",
            "openai/gpt-6.3-astra-900k",
            "gpt-6.2-astra",
            "gpt-6-astra",
            "gpt-6.3-astra-mini",
            "gpt-6.3",
            "",
            "   ",
            "/",
        ] {
            assert!(!is_openai_astra63_model(model), "{model}");
        }
        // No offline curated row may advertise the family on its own.
        for curated in OPENAI_API_CURATED_MODELS {
            assert!(!is_openai_astra63_model(curated), "{curated}");
        }

        for (provider, route) in [
            ("openai", "https://api.openai.com/v1"),
            ("openai-api", "https://us.api.openai.com/v1"),
            (" OpenAI ", "https://api.openai.com"),
            ("openai", ""),
        ] {
            assert!(
                model_requires_account_discovery(provider, "gpt-6.3-astra", route),
                "{provider} {route}"
            );
            // Every other slug is already in the curated catalog.
            assert!(
                !model_requires_account_discovery(provider, "gpt-6.1-terra", route),
                "{provider} {route}"
            );
        }

        // The picker row's own route decides: a proxy endpoint may list the
        // slug without the official account listing, and a non-OpenAI provider
        // is never gated on the OpenAI account.
        for (provider, route) in [
            ("openai", "https://relay.example.com/v1"),
            ("openai-api", "https://api.example.com/openai/v1"),
            ("openai-api", "http://api.openai.com/v1"),
            ("custom", "https://api.openai.com/v1"),
            ("openrouter", "https://api.openai.com/v1"),
            ("openai-codex", "https://api.openai.com/v1"),
        ] {
            assert!(
                !model_requires_account_discovery(provider, "gpt-6.3-astra", route),
                "{provider} {route}"
            );
        }
    }

    #[test]
    fn openai_api_picker_rows_show_astra_63_only_after_discovery() {
        let live = [
            "gpt-6.1-terra",
            "GPT-5.5",
            "gpt-6.3-astra",
            "gpt-6.3-astra-900k",
            "gpt-4o-mini",
            "",
            "   ",
        ]
        .map(str::to_owned);
        // Curated rows keep their curated spelling and catalog order; the live
        // GPT-6.3 Astra slug follows because no offline catalog carries it.
        assert_eq!(
            openai_api_picker_models(&live),
            ["gpt-6.1-terra", "gpt-5.5", "gpt-4o-mini", "gpt-6.3-astra"]
        );

        // An account that confirms nothing, or returns only blank ids, keeps
        // the curated offline catalog.
        let curated = OPENAI_API_CURATED_MODELS.map(str::to_owned);
        assert_eq!(openai_api_picker_models(&[]), curated);
        assert_eq!(
            openai_api_picker_models(&[String::new(), "   ".to_owned()]),
            curated
        );
        assert!(!curated.iter().any(|row| is_openai_astra63_model(row)));
    }

    #[test]
    fn a_saved_astra_63_row_is_judged_on_its_own_route() {
        // Session route first, then the row's own endpoint, then the named
        // provider entry behind the row.
        assert_eq!(
            picker_row_route(
                " https://proxy.example.com/v1 ",
                "https://api.openai.com/v1",
                "https://relay.example.com/v1"
            ),
            "https://proxy.example.com/v1"
        );
        assert_eq!(
            picker_row_route(
                "",
                " https://api.openai.com/v1 ",
                "https://relay.example.com/v1"
            ),
            "https://api.openai.com/v1"
        );
        assert_eq!(
            picker_row_route("", "", " https://relay.example.com/v1 "),
            "https://relay.example.com/v1"
        );
        assert_eq!(picker_row_route("", "", ""), "");

        let official = picker_row_route("", "https://api.openai.com/v1", "");
        assert_eq!(
            saved_picker_model("openai", "gpt-6.3-astra", official),
            None
        );
        // Without a known route the provider's own discovery endpoint decides.
        assert_eq!(saved_picker_model("openai", "gpt-6.3-astra", ""), None);

        let proxy = picker_row_route("", "https://relay.example.com/v1", "");
        for (provider, route) in [
            ("openai", proxy),
            ("openai", "https://relay.example.com/v1"),
            ("custom", official),
        ] {
            assert_eq!(
                saved_picker_model(provider, "gpt-6.3-astra", route),
                Some("gpt-6.3-astra"),
                "{provider} {route}"
            );
        }

        // A different saved model is never withheld, and an empty one is never
        // re-offered.
        assert_eq!(
            saved_picker_model("openai", "gpt-6.1-terra", official),
            Some("gpt-6.1-terra")
        );
        assert_eq!(saved_picker_model("openai", "  ", official), None);
        assert_eq!(saved_picker_model("openai", "", ""), None);
    }

    #[test]
    fn blank_terminal_arguments_keep_streamed_arguments() {
        let cases: [(Option<&str>, &str, &str); 4] = [
            (Some(""), "", r#"{"city": "SF"}"#),
            (None, "", r#"{"city": "SF"}"#),
            (Some(r#"{"city": "SF"}"#), "", r#"{"city": "SF"}"#),
            (Some(""), r#"{"city": "LA"}"#, r#"{"city": "LA"}"#),
        ];
        for (done, item, want) in cases {
            let mut assembler = ResponsesToolCallAssembler::new();
            assembler.added(
                "fc_1",
                Some("call_1"),
                Some("get_weather"),
                Some(0),
                Some(""),
            );
            assembler.arguments_delta(Some("fc_1"), None, Some(0), r#"{"city": "SF"}"#);
            assembler.arguments_done(Some("fc_1"), None, Some(0), done);
            assembler.output_item_done("fc_1", Some("call_1"), Some(0), Some(item));
            let calls = assembler.settled_calls();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].arguments, want);
        }
    }

    #[test]
    fn non_blank_done_is_authoritative_and_zero_argument_call_settles_empty_object() {
        let mut assembler = ResponsesToolCallAssembler::new();
        assembler.added("fc_1", Some("call_1"), Some("lookup"), Some(0), Some(""));
        assembler.arguments_delta(Some("fc_1"), None, Some(0), r#"{"q":"#);
        assembler.arguments_done(Some("fc_1"), None, Some(0), Some(r#"{"q":"final"}"#));
        assembler.output_item_done("fc_1", Some("call_1"), Some(0), None);
        assert_eq!(assembler.settled_calls()[0].arguments, r#"{"q":"final"}"#);

        let mut zero = ResponsesToolCallAssembler::new();
        zero.added("fc_2", Some("call_2"), Some("list"), Some(0), Some(""));
        zero.arguments_done(Some("fc_2"), None, Some(0), Some("   "));
        zero.output_item_done("fc_2", Some("call_2"), Some(0), Some(""));
        assert_eq!(zero.settled_calls()[0].arguments, "{}");
        assert_eq!(settle_arguments("", None), "{}");
    }

    #[test]
    fn bedrock_client_error_status_and_message_reach_classifier_and_summary() {
        let malformed = StructuredApiError::botocore(
            400,
            "ValidationException",
            "malformed input request: #/messages/3: extraneous key [foo] is not permitted",
        );
        let verdict = classify_structured_error(&malformed);
        assert_eq!(verdict.status_code, Some(400));
        assert_eq!(verdict.failure_class, ProviderFailureClass::Format);
        assert!(!verdict.should_compress);
        assert!(verdict.summary.starts_with("HTTP 400: "));
        assert!(verdict.summary.contains("extraneous key [foo]"));

        let overflow = StructuredApiError::botocore(
            400,
            "ValidationException",
            "Input is too long for requested model.",
        );
        let verdict = classify_structured_error(&overflow);
        assert_eq!(verdict.failure_class, ProviderFailureClass::ContextOverflow);
        assert!(verdict.should_compress);
        assert!(verdict.summary.starts_with("HTTP 400: "));
        assert!(
            verdict
                .summary
                .contains("Input is too long for requested model.")
        );
    }

    #[test]
    fn structured_status_extraction_handles_body_codes_and_ignores_booleans_and_invalid_ranges() {
        let body = json!({"error": {"code": 429, "message": "slow down"}});
        assert_eq!(status_code_from_body(&body), Some(429));
        assert_eq!(
            status_code_from_body(&json!({"error": {"code": true}})),
            None
        );
        assert_eq!(
            status_code_from_body(&json!({"error": {"code": 200}})),
            None
        );
        let err = StructuredApiError::with_body(None, body);
        assert_eq!(err.extracted_status_code(), Some(429));
        assert_eq!(err.extracted_message(), "slow down");
        assert_eq!(err.summary_line(), "HTTP 429: slow down");
        let invalid = StructuredApiError {
            status_code: Some(99),
            status: Some(700),
            response_status_code: Some(1000),
            ..StructuredApiError::default()
        };
        assert_eq!(invalid.extracted_status_code(), None);
    }

    #[test]
    fn schema_sanitizer_keeps_properties_named_like_keywords() {
        let mut tools = vec![json!({
            "type": "function",
            "function": {
                "name": "export",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["png", "jpg"]},
                        "format": {"type": "string", "pattern": "^[a-z]+$"},
                        "pattern": {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string"},
                                "format": {"type": "string", "format": "uri"}
                            }
                        }
                    },
                    "required": ["type", "format", "pattern"],
                    "default": {"format": "literal", "pattern": "literal"}
                }
            }
        })];
        let removed = strip_pattern_and_format(&mut tools);
        assert_eq!(removed, 2);
        let params = &tools[0]["function"]["parameters"];
        let props = params["properties"].as_object().unwrap();
        assert_eq!(props.len(), 3);
        assert!(props.contains_key("format"));
        assert!(props.contains_key("pattern"));
        assert_eq!(props["format"], json!({"type": "string"}));
        assert_eq!(
            props["pattern"]["properties"]["format"],
            json!({"type": "string"})
        );
        assert_eq!(
            props["pattern"]["properties"]["type"],
            json!({"type": "string"})
        );
        assert_eq!(
            params["default"],
            json!({"format": "literal", "pattern": "literal"})
        );
    }

    #[test]
    fn schema_sanitizer_strips_nested_combinations_and_visits_responses_shape() {
        let mut tools = vec![json!({
            "parameters": {
                "type": "object",
                "anyOf": [
                    {"type": "string", "pattern": "x", "format": "date"},
                    {"type": "array", "items": {"type": "string", "format": "uuid"}}
                ],
                "$defs": {"inner": {"type": "string", "pattern": "y"}}
            }
        })];
        assert_eq!(strip_pattern_and_format(&mut tools), 4);
        assert_eq!(
            tools[0]["parameters"]["anyOf"][0],
            json!({"type": "string"})
        );
        assert_eq!(
            tools[0]["parameters"]["anyOf"][1]["items"],
            json!({"type": "string"})
        );
        assert_eq!(
            tools[0]["parameters"]["$defs"]["inner"],
            json!({"type": "string"})
        );
    }

    #[test]
    fn codex_launch_override_is_only_added_for_a_named_provider() {
        assert_eq!(
            codex_app_server_extra_args(Some("my-gateway")),
            Some(vec![
                "-c".to_owned(),
                "model_provider=\"my-gateway\"".to_owned()
            ])
        );
        assert_eq!(
            codex_app_server_extra_args(Some("weird\"name\\x")),
            Some(vec![
                "-c".to_owned(),
                "model_provider=\"weird\\\"name\\\\x\"".to_owned()
            ])
        );
        assert_eq!(codex_app_server_extra_args(None), None);
        assert_eq!(codex_app_server_extra_args(Some("")), None);
    }

    #[test]
    fn version_spelling_alias_resolves_both_directions_and_keeps_listed_spelling() {
        assert_eq!(
            version_spelling_alias("qwen2.5-vl-72b-instruct"),
            Some("qwen2-5-vl-72b-instruct".to_owned())
        );
        assert_eq!(
            version_spelling_alias("glm-5-3-flash"),
            Some("glm-5.3-flash".to_owned())
        );
        assert_eq!(version_spelling_alias("qwen3-235b-a22b"), None);
        assert_eq!(version_spelling_alias("model-20241022"), None);
        assert_eq!(version_spelling_alias("plain"), None);

        let models = provider_models();
        assert_eq!(
            lookup_models_dev_context(&models, "qwen2.5-vl-72b-instruct", true),
            Some(131_072)
        );
        assert_eq!(
            lookup_models_dev_context(&models, "glm-5.3-flash", true),
            Some(1_000_000)
        );
        assert_eq!(
            lookup_models_dev_context(&models, "glm-5-3-flash", true),
            Some(1_000_000)
        );
        assert_eq!(
            lookup_models_dev_context(&models, "qwen9.1-max", true),
            Some(1_000_000)
        );
        assert_eq!(
            lookup_models_dev_context(&models, "qwen9-1-max", true),
            Some(32_768)
        );
        assert_eq!(
            lookup_models_dev_context(&models, "qwen3.235b-a22b", true),
            None
        );
        assert_eq!(
            lookup_models_dev_context(&models, "qwen2.6-vl-72b-instruct", true),
            None
        );
        let (model_id, _) =
            find_models_dev_entry(&models, "qwen2.5-vl-72b-instruct", true).unwrap();
        assert_eq!(model_id, "qwen2-5-vl-72b-instruct");
        assert!(is_secret_envelope_map(
            json!({"encoding": "plain", "value": "x"})
                .as_object()
                .unwrap()
        ));
        assert!(!is_secret_envelope_map(
            json!({"encoding": "plain", "value": ""})
                .as_object()
                .unwrap()
        ));
    }

    #[test]
    fn discovery_budgets_and_background_thresholds_match_slow_catalog_rules() {
        assert_eq!(
            endpoint_discovery_timeout(false, true),
            CUSTOM_ENDPOINT_PROBE_TIMEOUT
        );
        assert_eq!(
            endpoint_discovery_timeout(true, true),
            FAST_CATALOG_PROBE_BUDGET
        );
        assert_eq!(endpoint_discovery_timeout(false, false), DEAD_ENDPOINT_WAIT);
        assert!(should_load_slow_catalog_in_background(
            FAST_CATALOG_PROBE_BUDGET
        ));
        assert!(should_load_slow_catalog_in_background(DEAD_ENDPOINT_WAIT));
        assert!(!should_load_slow_catalog_in_background(
            CUSTOM_ENDPOINT_PROBE_TIMEOUT
        ));
    }

    #[test]
    fn sleeping_ollama_shares_one_wait_across_native_and_generic_lists() {
        let native = native_catalog_budget(CUSTOM_ENDPOINT_PROBE_TIMEOUT);
        assert_eq!(native, DEAD_ENDPOINT_WAIT);
        let remaining = generic_catalog_budget_after_native_wait(
            CUSTOM_ENDPOINT_PROBE_TIMEOUT,
            DEAD_ENDPOINT_WAIT,
            native,
        );
        assert_eq!(remaining, Duration::from_secs(10));
        assert_eq!(
            native_catalog_budget(FAST_CATALOG_PROBE_BUDGET),
            FAST_CATALOG_PROBE_BUDGET
        );
        assert_eq!(
            generic_catalog_budget_after_native_wait(
                CUSTOM_ENDPOINT_PROBE_TIMEOUT,
                Duration::ZERO,
                native
            ),
            CUSTOM_ENDPOINT_PROBE_TIMEOUT
        );
    }

    #[test]
    fn probe_timeout_stops_before_alternate_url_and_fallback_shares_budget() {
        let outcome = probe_models_with(
            "http://asleep.example.test:9999/v1",
            CUSTOM_ENDPOINT_PROBE_TIMEOUT,
            |_, timeout| (ProbeResult::Timeout, timeout),
        );
        assert_eq!(outcome.attempts.len(), 1);
        assert!(outcome.all_timed_out);
        assert_eq!(
            outcome.attempts[0].url,
            "http://asleep.example.test:9999/v1/models"
        );

        let outcome = probe_models_with(
            "http://host.example.test:9999",
            CUSTOM_ENDPOINT_PROBE_TIMEOUT,
            |url, _timeout| {
                if url.ends_with("/models") && url.contains(":9999/models") {
                    (ProbeResult::Failure, Duration::from_secs(2))
                } else {
                    (
                        ProbeResult::Success(vec!["m".to_owned()]),
                        Duration::from_secs(1),
                    )
                }
            },
        );
        assert_eq!(outcome.models, Some(vec!["m".to_owned()]));
        assert_eq!(outcome.attempts.len(), 2);
        assert_eq!(outcome.attempts[0].timeout, CUSTOM_ENDPOINT_PROBE_TIMEOUT);
        assert_eq!(outcome.attempts[1].timeout, Duration::from_secs(13));
    }

    #[test]
    fn negative_cache_suppresses_within_ttl_and_clears_on_success() {
        let mut cache = ProbeNegativeCache::default();
        let base = "http://asleep.example.test:9000/v1";
        let account = "acct-a";
        assert!(!cache.is_suppressed(base, account, Duration::from_secs(10)));
        cache.record_timeout(base, account, Duration::from_secs(10));
        assert!(cache.is_suppressed(base, account, Duration::from_secs(11)));
        assert!(!cache.is_suppressed(base, account, Duration::from_secs(71)));
        assert_eq!(
            probe_negative_key(base, account).as_deref(),
            Some("asleep.example.test:9000|/v1|acct-a")
        );
        assert_eq!(
            probe_negative_key("http://asleep.example.test/v1", account).as_deref(),
            Some("asleep.example.test:80|/v1|acct-a")
        );
        cache.record_timeout(base, account, Duration::from_secs(100));
        cache.clear(base, account);
        assert!(!cache.is_suppressed(base, account, Duration::from_secs(101)));
        assert_eq!(probe_candidate_urls(""), Vec::<String>::new());
        assert_eq!(
            probe_candidate_urls("https://example.test/v1/"),
            vec![
                "https://example.test/v1/models".to_owned(),
                "https://example.test/models".to_owned()
            ]
        );
        assert_eq!(
            probe_candidate_timeout(CUSTOM_ENDPOINT_PROBE_TIMEOUT, Duration::from_secs(20), true),
            DEAD_ENDPOINT_WAIT
        );
    }

    #[test]
    fn negative_cache_is_scoped_by_endpoint_path_and_account() {
        let mut cache = ProbeNegativeCache::default();
        let account_a = custom_endpoint_fingerprint(Some("account-a"), None, &[]);
        let account_b = custom_endpoint_fingerprint(Some("account-b"), None, &[]);
        let base = "https://api.example.test:8443/tenant-a/v1";
        cache.record_timeout(base, &account_a, Duration::from_secs(10));
        assert!(cache.is_suppressed(base, &account_a, Duration::from_secs(11)));
        assert!(cache.is_suppressed(
            "https://api.example.test:8443/tenant-a/v1/",
            &account_a,
            Duration::from_secs(11)
        ));
        assert!(!cache.is_suppressed(
            "https://api.example.test:8443/tenant-b/v1",
            &account_a,
            Duration::from_secs(11)
        ));
        assert!(!cache.is_suppressed(base, &account_b, Duration::from_secs(11)));
        assert!(!cache.is_suppressed(
            "https://api.example.test:8443/tenant-a/v1beta",
            &account_a,
            Duration::from_secs(11)
        ));
    }

    #[test]
    fn late_call_id_binds_pending_call_without_losing_streamed_arguments() {
        for added_call_id in [None, Some(""), Some("   ")] {
            let mut assembler = ResponsesToolCallAssembler::new();
            assembler.added(
                "fc_1",
                added_call_id,
                Some("get_weather"),
                Some(0),
                Some(""),
            );
            assembler.arguments_delta(
                Some("fc_1"),
                Some("call_late"),
                Some(0),
                r#"{"city": "SF"}"#,
            );
            assembler.arguments_done(Some("fc_1"), Some("call_late"), Some(0), Some(""));
            assembler.output_item_done("fc_1", Some("call_late"), Some(0), None);
            let calls = assembler.settled_calls();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].call_id.as_deref(), Some("call_late"));
            assert_eq!(calls[0].arguments, r#"{"city": "SF"}"#);
        }

        let mut conflicting = ResponsesToolCallAssembler::new();
        conflicting.added(
            "fc_2",
            Some("call_original"),
            Some("lookup"),
            Some(1),
            Some(""),
        );
        conflicting.arguments_delta(
            Some("fc_2"),
            Some("call_other"),
            Some(1),
            r#"{"q": "wrong"}"#,
        );
        conflicting.output_item_done("fc_2", Some("call_original"), Some(1), Some(""));
        let calls = conflicting.settled_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].call_id.as_deref(), Some("call_original"));
        assert_eq!(calls[0].arguments, "{}");
    }

    #[test]
    fn empty_catalog_is_never_warm_and_refreshes_immediately_after_ollama_pull() {
        let empty: Vec<String> = Vec::new();
        let models = vec!["back:latest".to_owned()];
        assert_eq!(
            catalog_serve_decision(
                &empty,
                Duration::from_secs(10),
                OLLAMA_LOCAL_MODELS_CACHE_TTL,
                PROVIDER_MODELS_STALE_SERVE_MAX,
                false,
                false
            ),
            CatalogServeDecision::Fetch
        );
        assert_eq!(
            catalog_serve_decision(
                &empty,
                Duration::from_secs(10),
                OLLAMA_LOCAL_MODELS_CACHE_TTL,
                PROVIDER_MODELS_STALE_SERVE_MAX,
                true,
                false
            ),
            CatalogServeDecision::ServeAndRefresh
        );
        assert_eq!(
            catalog_serve_decision(
                &empty,
                Duration::from_secs(10),
                OLLAMA_LOCAL_MODELS_CACHE_TTL,
                PROVIDER_MODELS_STALE_SERVE_MAX,
                false,
                true
            ),
            CatalogServeDecision::Serve
        );
        assert_eq!(
            catalog_serve_decision(
                &models,
                Duration::from_secs(10),
                OLLAMA_LOCAL_MODELS_CACHE_TTL,
                PROVIDER_MODELS_STALE_SERVE_MAX,
                false,
                false
            ),
            CatalogServeDecision::Serve
        );
        assert_eq!(
            catalog_serve_decision(
                &models,
                OLLAMA_LOCAL_MODELS_CACHE_TTL + Duration::from_secs(1),
                OLLAMA_LOCAL_MODELS_CACHE_TTL,
                PROVIDER_MODELS_STALE_SERVE_MAX,
                false,
                false
            ),
            CatalogServeDecision::ServeAndRefresh
        );
        assert!(!ollama_probe_cache_is_warm(
            Some(&(Vec::new(), Duration::ZERO)),
            Duration::from_secs(1),
            OLLAMA_LOCAL_MODELS_CACHE_TTL
        ));
        assert!(ollama_probe_cache_is_warm(
            Some(&(models.clone(), Duration::ZERO)),
            Duration::from_secs(1),
            OLLAMA_LOCAL_MODELS_CACHE_TTL
        ));
        assert_eq!(
            disk_serve_tier(
                &empty,
                Duration::from_secs(1),
                OLLAMA_LOCAL_MODELS_CACHE_TTL,
                true,
                false,
                OLLAMA_LOCAL_MODELS_CACHE_TTL
            ),
            None
        );
        assert_eq!(
            disk_serve_tier(
                &models,
                Duration::from_secs(60),
                OLLAMA_LOCAL_MODELS_CACHE_TTL,
                true,
                true,
                Duration::from_secs(30)
            ),
            Some(DiskServeTier::Stale)
        );
    }

    #[test]
    fn slow_catalog_refresh_is_keyed_per_account_and_fingerprint_is_stable() {
        let headers = vec![
            ("X-Client".to_owned(), "a".to_owned()),
            ("X-Other".to_owned(), "b".to_owned()),
        ];
        let first = custom_endpoint_fingerprint(Some("account-one"), None, &headers);
        let second = custom_endpoint_fingerprint(Some("account-two"), None, &headers);
        let reordered = custom_endpoint_fingerprint(
            Some("account-one"),
            None,
            &[headers[1].clone(), headers[0].clone()],
        );
        assert_eq!(first, reordered);
        assert_ne!(first, second);
        assert_eq!(first.len(), 16);
        assert_ne!(
            slow_catalog_refresh_key("https://endpoint.test/v1", &first),
            slow_catalog_refresh_key("https://endpoint.test/v1", &second)
        );
        assert_eq!(
            slow_catalog_refresh_key("https://endpoint.test/v1", &first),
            format!("slow-catalog:https://endpoint.test/v1#{first}")
        );
    }

    fn startup_route(raw: &str, pinned: &str) -> Option<StartupModelRoute> {
        resolve_startup_model_route(&StartupRouteRequest {
            raw_model: raw,
            pinned_provider: pinned,
            ..StartupRouteRequest::default()
        })
    }

    fn startup_route_with(request: StartupRouteRequest<'_>) -> Option<(String, Option<String>)> {
        resolve_startup_model_route(&request).map(|route| (route.model, route.provider))
    }

    fn providers_map(entries: &[(&str, &str)]) -> Map<String, Value> {
        let mut providers = Map::new();
        for (key, url) in entries {
            providers.insert((*key).to_owned(), json!({"base_url": url}));
        }
        providers
    }

    #[test]
    fn provider_identity_resolves_static_aliases_and_keeps_named_custom() {
        assert_eq!(provider_identity("hf", &[]), "huggingface");
        assert_eq!(provider_identity("ollama", &[]), "custom");
        assert_eq!(provider_identity("vllm", &[]), "custom");
        assert_eq!(provider_identity("local", &[]), "custom");
        assert_eq!(provider_identity("llamacpp", &[]), "custom");
        assert_eq!(provider_identity("llama.cpp", &[]), "custom");
        assert_eq!(provider_identity("glm", &[]), "zai");
        assert_eq!(provider_identity("grok", &[]), "xai");
        assert_eq!(provider_identity("openai", &[]), "openai");
        assert_eq!(
            provider_identity("custom:jetson-vllm", &[]),
            "custom:jetson-vllm"
        );
        assert_eq!(provider_identity("  Custom:Named  ", &[]), "custom:named");
        assert_eq!(provider_identity("", &[]), "");
        assert_eq!(provider_identity("   ", &[]), "");
    }

    #[test]
    fn provider_identity_applies_plugin_aliases_without_shadowing_canonicals() {
        let aliases = [
            PluginProviderAlias::new("or", "openrouter"),
            PluginProviderAlias::new("azure", "azure-foundry"),
        ];
        assert_eq!(provider_identity("or", &aliases), "openrouter");
        assert_eq!(provider_identity("azure", &aliases), "azure-foundry");
        assert_eq!(provider_identity("OR", &aliases), "openrouter");
        // Without the plugin alias the spelling keeps its own identity.
        assert_eq!(provider_identity("or", &[]), "or");
        assert_eq!(provider_identity("azure", &[]), "azure");
        // A plugin alias cannot rename a built-in canonical id.
        let shadow = [PluginProviderAlias::new("openrouter", "impostor")];
        assert_eq!(provider_identity("openrouter", &shadow), "openrouter");
        // A plugin alias with a blank owner is ignored.
        let blank = [PluginProviderAlias::new("or", "  ")];
        assert_eq!(provider_identity("or", &blank), "or");
    }

    #[test]
    fn config_pinned_provider_survives_hf_prefixed_default_model() {
        // CLI startup and profile/delegation routes both pass the config-sourced
        // provider as the pin (#125578): the vendor prefix stays in the model id.
        let providers = providers_map(&[("synthetic", "https://api.synthetic.new/openai/v1")]);
        let resolved = startup_route_with(StartupRouteRequest {
            raw_model: "hf:zai-org/GLM-5.3-Flash",
            current_provider: "custom:synthetic",
            pinned_provider: "custom:synthetic",
            user_providers: Some(&providers),
            ..StartupRouteRequest::default()
        });
        assert_eq!(
            resolved,
            Some(("hf:zai-org/GLM-5.3-Flash".to_owned(), None))
        );
    }

    #[test]
    fn legacy_custom_providers_entries_name_qualified_custom_routes() {
        let custom_providers =
            [json!({"name": "Jetson VLLM", "base_url": "http://127.0.0.1:8000/v1"})];
        let resolved = startup_route_with(StartupRouteRequest {
            raw_model: "custom:jetson-vllm:nemotron-nano-30b",
            custom_providers: Some(custom_providers.as_slice()),
            ..StartupRouteRequest::default()
        });
        assert_eq!(
            resolved,
            Some((
                "nemotron-nano-30b".to_owned(),
                Some("custom:jetson-vllm".to_owned())
            ))
        );
    }

    #[test]
    fn prefix_matching_the_pin_is_still_consumed() {
        assert_eq!(
            startup_route("hf:zai-org/GLM-5.3-Flash", "huggingface")
                .map(|route| (route.model, route.provider)),
            Some((
                "zai-org/GLM-5.3-Flash".to_owned(),
                Some("huggingface".to_owned())
            ))
        );
    }

    #[test]
    fn unpinned_prefix_alias_keeps_inference() {
        for pin in ["", "auto"] {
            assert_eq!(
                startup_route("hf:zai-org/GLM-5.3-Flash", pin)
                    .map(|route| (route.model, route.provider)),
                Some((
                    "zai-org/GLM-5.3-Flash".to_owned(),
                    Some("huggingface".to_owned())
                )),
                "pin {pin:?}"
            );
        }
    }

    #[test]
    fn routing_syntax_prefixes_are_exempt_from_the_pin() {
        // moa:<preset> is routing syntax, never a vendor prefix.
        assert_eq!(
            startup_route("moa:default", "openrouter").map(|route| (route.model, route.provider)),
            Some(("default".to_owned(), Some("moa".to_owned())))
        );
        // A literal custom: prefix is exempt.
        assert_eq!(
            startup_route("custom:qwen", "custom:synthetic")
                .map(|route| (route.model, route.provider)),
            Some(("qwen".to_owned(), Some("custom".to_owned())))
        );
        // ollama:/vllm:/local: normalize to custom but are vendor prefixes, not
        // custom: syntax, so the pin keeps them intact.
        for raw in ["ollama:qwen2.5:7b", "vllm:qwen", "local:qwen"] {
            assert_eq!(
                startup_route(raw, "custom:synthetic").map(|route| (route.model, route.provider)),
                Some((raw.to_owned(), None)),
                "raw {raw}"
            );
        }
    }

    #[test]
    fn custom_qualified_syntax_outranks_the_pin() {
        let providers = providers_map(&[("jetson-vllm", "http://127.0.0.1:8000/v1")]);
        let resolved = startup_route_with(StartupRouteRequest {
            raw_model: "custom:jetson-vllm:nemotron-nano-30b",
            pinned_provider: "anthropic",
            user_providers: Some(&providers),
            ..StartupRouteRequest::default()
        });
        assert_eq!(
            resolved,
            Some((
                "nemotron-nano-30b".to_owned(),
                Some("custom:jetson-vllm".to_owned())
            ))
        );
    }

    #[test]
    fn plugin_alias_pin_matches_the_provider_it_names() {
        let aliases = [PluginProviderAlias::new("or", "openrouter")];
        let resolved = startup_route_with(StartupRouteRequest {
            raw_model: "openrouter:openai/gpt-4o",
            pinned_provider: "or",
            plugin_aliases: &aliases,
            ..StartupRouteRequest::default()
        });
        assert_eq!(
            resolved,
            Some(("openai/gpt-4o".to_owned(), Some("openrouter".to_owned())))
        );
    }

    #[test]
    fn bare_custom_pin_counts_only_with_a_configured_endpoint() {
        // Without an endpoint the prefix keeps routing.
        assert_eq!(
            startup_route("deepseek:deepseek-chat", "custom")
                .map(|route| (route.model, route.provider)),
            Some(("deepseek-chat".to_owned(), Some("deepseek".to_owned())))
        );
        // CUSTOM_BASE_URL holds the pin.
        assert_eq!(
            startup_route_with(StartupRouteRequest {
                raw_model: "deepseek:deepseek-chat",
                pinned_provider: "custom",
                custom_base_url_env: Some("http://127.0.0.1:9/v1"),
                ..StartupRouteRequest::default()
            }),
            Some(("deepseek:deepseek-chat".to_owned(), None))
        );
        // model.base_url holds the pin.
        assert_eq!(
            startup_route_with(StartupRouteRequest {
                raw_model: "deepseek:deepseek-chat",
                pinned_provider: "custom",
                model_base_url: Some("http://127.0.0.1:9/v1"),
                ..StartupRouteRequest::default()
            }),
            Some(("deepseek:deepseek-chat".to_owned(), None))
        );
        // A providers.custom entry carrying a URL holds the pin.
        let providers = providers_map(&[("custom", "http://127.0.0.1:9/v1")]);
        assert_eq!(
            startup_route_with(StartupRouteRequest {
                raw_model: "deepseek:deepseek-chat",
                pinned_provider: "custom",
                user_providers: Some(&providers),
                ..StartupRouteRequest::default()
            }),
            Some(("deepseek:deepseek-chat".to_owned(), None))
        );
        // A providers.custom entry without a URL is tuning, not an endpoint.
        let tuning = Map::from_iter([("custom".to_owned(), json!({"stale_timeout_seconds": 600}))]);
        assert_eq!(
            startup_route_with(StartupRouteRequest {
                raw_model: "deepseek:deepseek-chat",
                pinned_provider: "custom",
                user_providers: Some(&tuning),
                ..StartupRouteRequest::default()
            }),
            Some(("deepseek-chat".to_owned(), Some("deepseek".to_owned())))
        );
    }

    #[test]
    fn local_server_pins_stay_pinned_without_an_endpoint() {
        for pin in ["ollama", "vllm", "local", "llamacpp"] {
            assert_eq!(
                startup_route("hf:zai-org/GLM-5.3-Flash", pin)
                    .map(|route| (route.model, route.provider)),
                Some(("hf:zai-org/GLM-5.3-Flash".to_owned(), None)),
                "pin {pin}"
            );
        }
    }

    #[test]
    fn unknown_pin_still_keeps_the_prefix() {
        let providers = providers_map(&[("synthetic", "https://api.synthetic.new/openai/v1")]);
        let resolved = startup_route_with(StartupRouteRequest {
            raw_model: "hf:zai-org/GLM-5.3-Flash",
            pinned_provider: "custom:typ0",
            user_providers: Some(&providers),
            ..StartupRouteRequest::default()
        });
        assert_eq!(
            resolved,
            Some(("hf:zai-org/GLM-5.3-Flash".to_owned(), None))
        );
    }

    #[test]
    fn every_pin_shape_keeps_the_prefix() {
        let providers = providers_map(&[("synthetic", "https://api.synthetic.new/openai/v1")]);
        for pin in [
            "custom:synthetic",
            "synthetic",
            "anthropic",
            "gemini",
            "openai",
        ] {
            let hf = startup_route_with(StartupRouteRequest {
                raw_model: "hf:zai-org/GLM-5.3-Flash",
                pinned_provider: pin,
                user_providers: Some(&providers),
                ..StartupRouteRequest::default()
            });
            assert_eq!(
                hf,
                Some(("hf:zai-org/GLM-5.3-Flash".to_owned(), None)),
                "pin {pin}"
            );
            let api = startup_route_with(StartupRouteRequest {
                raw_model: "openai-api:gpt-4o",
                pinned_provider: pin,
                ..StartupRouteRequest::default()
            });
            assert_eq!(
                api,
                Some(("openai-api:gpt-4o".to_owned(), None)),
                "pin {pin}"
            );
        }
    }

    #[test]
    fn explicit_provider_wins_over_route_resolution() {
        let resolved = startup_route_with(StartupRouteRequest {
            raw_model: "hf:zai-org/GLM-5.3-Flash",
            explicit_provider: "anthropic",
            pinned_provider: "custom:synthetic",
            ..StartupRouteRequest::default()
        });
        assert_eq!(resolved, None);
    }

    #[test]
    fn configured_provider_slash_prefix_is_consumed() {
        let providers = providers_map(&[("deepseek", "https://api.deepseek.com/v1")]);
        let resolved = startup_route_with(StartupRouteRequest {
            raw_model: "deepseek/deepseek-chat",
            user_providers: Some(&providers),
            ..StartupRouteRequest::default()
        });
        assert_eq!(
            resolved,
            Some(("deepseek-chat".to_owned(), Some("deepseek".to_owned())))
        );
    }

    #[test]
    fn aggregator_native_slug_stays_on_the_aggregator() {
        let providers = providers_map(&[("anthropic", "https://api.anthropic.com/v1")]);
        let resolved = startup_route_with(StartupRouteRequest {
            raw_model: "anthropic/claude-opus-4.6",
            current_provider: "openrouter",
            user_providers: Some(&providers),
            ..StartupRouteRequest::default()
        });
        assert_eq!(resolved, None);
    }

    #[test]
    fn custom_provider_slug_is_stable_and_prefixed() {
        assert_eq!(
            custom_provider_slug("Jetson VLLM", "jetson"),
            "custom:jetson"
        );
        assert_eq!(
            custom_provider_slug("Jetson VLLM", ""),
            "custom:jetson-vllm"
        );
        assert_eq!(
            custom_provider_slug("ignored", "custom:already"),
            "custom:already"
        );
    }

    #[test]
    fn openrouter_errors_name_the_upstream_provider_and_its_reason() {
        let body = json!({
            "error": {
                "message": "Provider returned error",
                "metadata": {
                    "provider_name": "upstream-provider/model-a",
                    "raw": "{\"error\":{\"message\":\"upstream is overloaded\"}}",
                },
            }
        });
        let error = StructuredApiError::with_body(Some(502), body);
        let upstream = error.openrouter_upstream_text().unwrap();
        assert!(upstream.contains("Provider returned error"), "{upstream}");
        assert!(upstream.contains("upstream-provider/model-a"), "{upstream}");
        assert!(upstream.contains("upstream is overloaded"), "{upstream}");
        let verdict = classify_structured_error(&error);
        assert_eq!(verdict.status_code, Some(502));
        assert!(
            verdict.summary.contains("upstream-provider/model-a"),
            "{}",
            verdict.summary
        );

        let plain = StructuredApiError::with_body(Some(500), json!({"error": {"message": "boom"}}));
        assert_eq!(plain.openrouter_upstream_text(), None);
        assert_eq!(plain.summary_line(), "HTTP 500: boom");
    }

    #[test]
    fn a_google_429_wall_and_a_mistral_zero_allowance_refuse_without_retry() {
        let google = StructuredApiError::with_body(
            Some(429),
            json!({
                "error": {
                    "code": 429,
                    "message": "Quota exceeded for quota metric",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [{
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": "aiplatform.googleapis.com/PerDay", "quotaValue": 1}],
                    }],
                }
            }),
        );
        let verdict = classify_structured_error_with_headers(&google, None);
        assert_eq!(verdict.failure_class, ProviderFailureClass::RateLimit);
        let wall = verdict.rate_limit_wall.as_ref().unwrap();
        assert_eq!(wall.kind, RateLimitWallKind::GooglePerDay);
        assert_eq!(wall.class, ProviderFailureClass::RateLimit);
        assert!(!wall.retryable);
        assert!(wall.model_only);
        assert!(!wall.credential_judged);
        assert!(wall.reset_at.is_some());
        assert!(!verdict.is_retryable());
        assert!(!verdict.credential_was_judged());
        assert!(!verdict.should_compress);

        let zero_allowance = StructuredApiError::with_body(
            Some(429),
            json!({
                "error": {
                    "code": 429,
                    "message": "Quota exceeded for quota metric",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [{
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": "aiplatform.googleapis.com/PerModel", "quotaValue": 0}],
                    }],
                }
            }),
        );
        let verdict = classify_structured_error_with_headers(&zero_allowance, None);
        assert_eq!(verdict.failure_class, ProviderFailureClass::Billing);
        let wall = verdict.rate_limit_wall.as_ref().unwrap();
        assert_eq!(wall.kind, RateLimitWallKind::GoogleZeroAllowance);
        assert!(!wall.retryable);
        assert!(wall.model_only);
        assert!(!wall.credential_judged);
        assert!(wall.reset_at.is_some());
        assert!(!verdict.is_retryable());
        assert!(!verdict.credential_was_judged());

        let spending_cap = StructuredApiError::with_body(
            Some(429),
            json!({
                "error": {
                    "code": 429,
                    "message": "Your project has exceeded its monthly spending cap.",
                    "status": "RESOURCE_EXHAUSTED",
                }
            }),
        );
        let verdict = classify_structured_error_with_headers(&spending_cap, None);
        assert_eq!(verdict.failure_class, ProviderFailureClass::Billing);
        let wall = verdict.rate_limit_wall.as_ref().unwrap();
        assert_eq!(wall.kind, RateLimitWallKind::GoogleSpendingCap);
        assert!(!wall.retryable);
        assert!(!wall.model_only);
        assert!(wall.credential_judged);
        assert_eq!(wall.reset_at, None);
        assert!(!verdict.is_retryable());
        assert!(verdict.credential_was_judged());

        let mut headers = HeaderMap::new();
        headers.insert("x-ratelimit-limit-req-minute", "0".parse().unwrap());
        let mistral = StructuredApiError::with_body(
            Some(429),
            json!({"error": {"code": "1300", "message": "slow down"}}),
        );
        let verdict = classify_structured_error_with_headers(&mistral, Some(&headers));
        assert_eq!(verdict.failure_class, ProviderFailureClass::Billing);
        let wall = verdict.rate_limit_wall.as_ref().unwrap();
        assert_eq!(wall.kind, RateLimitWallKind::MistralZeroAllowance);
        assert!(!wall.retryable);
        assert!(wall.model_only);
        assert!(!wall.credential_judged);
        assert_eq!(wall.reset_at, None);
        assert!(!verdict.is_retryable());
        assert!(!verdict.credential_was_judged());
        let verdict = classify_structured_error_with_headers(&mistral, None);
        assert_eq!(verdict.failure_class, ProviderFailureClass::RateLimit);
        assert_eq!(verdict.rate_limit_wall, None);
        assert!(verdict.is_retryable());
    }
}
