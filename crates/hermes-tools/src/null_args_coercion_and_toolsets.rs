//! Null tool arguments, structured JSON errors, plugin state, image preparation, and launch flags.
//!
//! A JSON `null` argument has two deliberately different meanings by boundary: a complete call to
//! a parameterless tool receives `{}`, while an unterminated stream which ends at `null` is still a
//! dropped call. Bedrock's non-streaming path changes only actual null input. Broken container text
//! remains visible to structured-argument validation, which reports parser details without echoing
//! the payload. Plugin toolsets use the editor's displayed rows as the source of opt-out intent.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use serde_json::{Map, Value};
use thiserror::Error;

/// Whether a model supplied one of the recognized spellings of no tool arguments.
///
/// This predicate is case-sensitive like JSON itself: `null` is empty, while `NULL`, `[]`, `0`,
/// and malformed JSON remain input for the executor to judge.
#[must_use]
pub fn is_no_arguments(raw: Option<&str>) -> bool {
    raw.is_none_or(|text| matches!(text.trim(), "" | "null"))
}

/// Normalize no-argument spellings to an empty JSON object at a completed-call boundary.
#[must_use]
pub fn normalize_tool_arguments(raw: Option<&str>) -> String {
    if is_no_arguments(raw) {
        "{}".to_owned()
    } else {
        raw.unwrap_or_default().to_owned()
    }
}

/// Disposition of a tool call assembled from a response stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamToolCall {
    /// The assembled call can proceed with these normalized arguments.
    Execute {
        /// Original JSON text, or `{}` for a completed no-argument call.
        arguments: String,
    },
    /// The response ended before a finish reason and carries no usable argument bytes.
    Dropped,
}

/// Assemble one streamed tool call without turning an unterminated `null` into an execution.
#[must_use]
pub fn assemble_stream_tool_call(raw: Option<&str>, finish_reason: Option<&str>) -> StreamToolCall {
    if finish_reason.is_none() && is_no_arguments(raw) {
        StreamToolCall::Dropped
    } else {
        StreamToolCall::Execute {
            arguments: normalize_tool_arguments(raw),
        }
    }
}

/// Shared shared-metrics classification for one tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCallIssue {
    /// Valid arguments which required no repair.
    None,
    /// Missing arguments for a tool with required parameters.
    EmptyArguments,
    /// Arguments accepted only after an explicit repair.
    Repaired,
    /// Non-empty malformed JSON text.
    InvalidJson,
    /// Valid JSON which does not match the tool's required object shape.
    SchemaMismatch,
}

/// Classify `null` exactly like blank arguments so metrics agree with execution assembly.
///
/// Non-empty valid JSON must be an object containing every required parameter name; arrays,
/// scalars, and objects missing a required key are reported as a schema mismatch.
#[must_use]
pub fn tool_call_issue(
    raw: Option<&str>,
    required_parameters: &[&str],
    repaired: bool,
) -> ToolCallIssue {
    if is_no_arguments(raw) {
        if !required_parameters.is_empty() {
            ToolCallIssue::EmptyArguments
        } else if repaired {
            ToolCallIssue::Repaired
        } else {
            ToolCallIssue::None
        }
    } else {
        let Some(text) = raw else {
            return ToolCallIssue::InvalidJson;
        };
        match serde_json::from_str::<Value>(text) {
            Err(_) => ToolCallIssue::InvalidJson,
            Ok(Value::Object(fields))
                if required_parameters
                    .iter()
                    .all(|name| fields.contains_key(*name)) =>
            {
                if repaired {
                    ToolCallIssue::Repaired
                } else {
                    ToolCallIssue::None
                }
            }
            Ok(_) => ToolCallIssue::SchemaMismatch,
        }
    }
}

/// Convert only Bedrock Converse's null or absent input to an object.
///
/// Strings which contain JSON, malformed strings, arrays, numbers, booleans, and objects all pass
/// through byte-for-byte as JSON values. The executor, not this adapter, judges those values.
#[must_use]
pub fn bedrock_nonstreaming_input(input: Option<Value>) -> Value {
    match input {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(other) => other,
    }
}

/// Convert a streamed Bedrock input buffer at block completion.
///
/// Empty and `null` buffers use the shared no-arguments rule. Other buffers retain the established
/// streaming behavior: valid JSON is decoded, and malformed text becomes an empty object.
#[must_use]
pub fn bedrock_streaming_input(raw: &str) -> Value {
    if is_no_arguments(Some(raw)) {
        Value::Object(Map::new())
    } else {
        serde_json::from_str(raw).unwrap_or_else(|_| Value::Object(Map::new()))
    }
}

/// Structured JSON container kinds named in a parse refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonContainerKind {
    /// JSON array.
    Array,
    /// JSON object.
    Object,
}

impl JsonContainerKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Array => "array",
            Self::Object => "object",
        }
    }
}

/// A payload-free explanation of broken JSON supplied for a structured argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokenJsonArgument {
    /// Top-level argument name, never its value.
    pub argument: String,
    /// Container kinds accepted by the offered schema.
    pub expected: Vec<JsonContainerKind>,
    /// Serde's syntax error and position, not any input substring.
    pub parse_error: String,
    /// One-based parser line.
    pub line: usize,
    /// One-based parser column.
    pub column: usize,
}

impl fmt::Display for BrokenJsonArgument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kinds = self
            .expected
            .iter()
            .map(|kind| kind.as_str())
            .collect::<Vec<_>>()
            .join(" or ");
        write!(
            formatter,
            "{} must be a JSON {}, but the text sent for it is not valid JSON ({}). Fix the JSON syntax and send {} as a native {}, not a quoted string.",
            self.argument, kinds, self.parse_error, self.argument, kinds,
        )
    }
}

/// Whether one value is text which opens like an array or object but is not valid JSON.
#[must_use]
pub fn looks_like_broken_json(value: &Value) -> bool {
    let Some(text) = value.as_str() else {
        return false;
    };
    let trimmed = text.trim();
    (trimmed.starts_with('[') || trimmed.starts_with('{'))
        && serde_json::from_str::<Value>(trimmed).is_err()
}

const MAX_SCHEMA_DEPTH: usize = 16;
const MAX_SCHEMA_VISITS: usize = 512;

fn local_schema_pointer<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    let remainder = pointer.strip_prefix('#')?;
    if remainder.is_empty() {
        return Some(root);
    }
    if !remainder.starts_with('/') {
        return None;
    }
    let mut current = root;
    for token in remainder.split('/').skip(1) {
        let token = token.replace("~1", "/").replace("~0", "~");
        current = match current {
            Value::Object(fields) => fields.get(&token)?,
            Value::Array(items) => items.get(token.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(current)
}

fn resolved_schema<'a>(schema: &'a Value, root: &'a Value, depth: usize) -> &'a Value {
    if depth == 0 {
        return schema;
    }
    let Some(reference) = schema.get("$ref").and_then(Value::as_str) else {
        return schema;
    };
    let Some(target) = local_schema_pointer(root, reference) else {
        return schema;
    };
    resolved_schema(target, root, depth - 1)
}

fn schema_accepts_kind(
    schema: &Value,
    kind: &str,
    root: &Value,
    depth: usize,
    visits: &mut usize,
) -> bool {
    if depth == 0 || *visits == 0 {
        return false;
    }
    *visits -= 1;
    let schema = resolved_schema(schema, root, MAX_SCHEMA_DEPTH);
    match schema {
        Value::Bool(allowed) => *allowed,
        Value::Object(fields) => {
            let mut constrained = false;
            if let Some(declared) = fields.get("type").filter(|kind| !kind.is_null()) {
                constrained = true;
                let matches = match declared {
                    Value::String(declared) => declared == kind,
                    Value::Array(kinds) => kinds.iter().any(|value| value.as_str() == Some(kind)),
                    _ => false,
                };
                if !matches {
                    return false;
                }
            }
            let mut saw_combinator = false;
            let mut combinator_accepts = false;
            for branch_key in ["allOf", "anyOf", "oneOf"] {
                let Some(branches) = fields.get(branch_key) else {
                    continue;
                };
                constrained = true;
                saw_combinator = true;
                let Some(branches) = branches.as_array() else {
                    return false;
                };
                if branches
                    .iter()
                    .any(|branch| schema_accepts_kind(branch, kind, root, depth - 1, visits))
                {
                    combinator_accepts = true;
                }
            }
            if saw_combinator && !combinator_accepts {
                return false;
            }
            constrained
        }
        _ => false,
    }
}

fn schema_has_container(schema: &Value, root: &Value, kind: &str) -> bool {
    let mut visits = MAX_SCHEMA_VISITS;
    schema_accepts_kind(schema, kind, root, MAX_SCHEMA_DEPTH, &mut visits)
}

/// False only when a schema rules every string out. Unconstrained and cyclic branches fail open.
fn schema_may_accept_string(
    schema: &Value,
    root: &Value,
    depth: usize,
    visits: &mut usize,
) -> bool {
    if depth == 0 || *visits == 0 {
        return true;
    }
    *visits -= 1;
    let schema = resolved_schema(schema, root, MAX_SCHEMA_DEPTH);
    let Value::Object(fields) = schema else {
        return schema.as_bool().unwrap_or(true);
    };
    if let Some(declared) = fields.get("type") {
        let accepts = match declared {
            Value::String(kind) => kind == "string",
            Value::Array(kinds) => kinds.iter().any(|kind| kind.as_str() == Some("string")),
            _ => false,
        };
        if !accepts {
            return false;
        }
    }
    if fields.get("const").is_some_and(|value| !value.is_string()) {
        return false;
    }
    if fields
        .get("enum")
        .and_then(Value::as_array)
        .is_some_and(|choices| !choices.iter().any(Value::is_string))
    {
        return false;
    }
    let mut saw_combinator = false;
    let mut combinator_accepts = false;
    for branch_key in ["allOf", "anyOf", "oneOf"] {
        let Some(branches) = fields.get(branch_key).and_then(Value::as_array) else {
            continue;
        };
        saw_combinator = true;
        if branches
            .iter()
            .any(|branch| schema_may_accept_string(branch, root, depth - 1, visits))
        {
            combinator_accepts = true;
        }
    }
    !saw_combinator || combinator_accepts
}

/// Find a broken structured argument against the exact schema offered to the model.
///
/// Const, enum, and unconstrained string branches are respected. No argument value is copied into
/// the result, so this error is safe to return directly to the model and to logs.
#[must_use]
pub fn broken_json_arg(parameters: &Value, args: &Value) -> Option<BrokenJsonArgument> {
    let properties = parameters.get("properties")?.as_object()?;
    let arguments = args.as_object()?;
    for (name, value) in arguments {
        let Some(schema) = properties.get(name).filter(|schema| schema.is_object()) else {
            continue;
        };
        if !looks_like_broken_json(value) {
            continue;
        }
        let expected = [
            (JsonContainerKind::Array, "array"),
            (JsonContainerKind::Object, "object"),
        ]
        .into_iter()
        .filter(|(_, kind)| schema_has_container(schema, parameters, kind))
        .map(|(kind, _)| kind)
        .collect::<Vec<_>>();
        let mut visits = MAX_SCHEMA_VISITS;
        if expected.is_empty()
            || schema_may_accept_string(schema, parameters, MAX_SCHEMA_DEPTH, &mut visits)
        {
            continue;
        }
        let text = value.as_str()?.trim();
        let Err(error) = serde_json::from_str::<Value>(text) else {
            continue;
        };
        return Some(BrokenJsonArgument {
            argument: name.clone(),
            expected,
            line: error.line(),
            column: error.column(),
            parse_error: error.to_string(),
        });
    }
    None
}

/// The model-facing parse refusal for direct and bridged tool calls.
#[must_use]
pub fn broken_json_arg_error(parameters: &Value, args: &Value) -> Option<String> {
    broken_json_arg(parameters, args).map(|broken| broken.to_string())
}

/// Refuse broken structured text before invoking a direct or deferred tool.
pub fn validate_structured_tool_arguments(parameters: &Value, args: &Value) -> Result<(), String> {
    broken_json_arg_error(parameters, args).map_or(Ok(()), |error| {
        Err(format!("{error} The tool was NOT invoked."))
    })
}

/// Coerce arguments while leaving unparseable container-shaped strings unwrapped.
///
/// This composes the workspace's schema-guided coercer with the upstream invariant: wrapping such
/// text in an array would turn malformed model output into a valid argument and bypass a tool's
/// strict parser. Parseable wrong-kind JSON and bare scalar strings retain legacy coercion.
#[must_use]
pub fn coerce_tool_args(args: &Value, parameters: &Value, strict: bool) -> Value {
    let Some(fields) = args.as_object() else {
        return crate::arg_validation::coerce_tool_args(args, parameters, strict);
    };
    let properties = parameters.get("properties").and_then(Value::as_object);
    let preserved = fields
        .iter()
        .filter(|(name, value)| {
            looks_like_broken_json(value)
                && properties
                    .and_then(|properties| properties.get(*name))
                    .is_some_and(|schema| {
                        schema_has_container(schema, parameters, "array")
                            || schema_has_container(schema, parameters, "object")
                    })
        })
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect::<Vec<_>>();
    let legacy_array_items = if strict {
        Vec::new()
    } else {
        fields
            .iter()
            .filter(|(name, value)| {
                value.as_str().is_some_and(|text| {
                    serde_json::from_str::<Value>(text).is_ok_and(|parsed| !parsed.is_array())
                }) && properties
                    .and_then(|properties| properties.get(*name))
                    .is_some_and(|schema| schema_has_container(schema, parameters, "array"))
            })
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect()
    };
    let mut coerced = crate::arg_validation::coerce_tool_args(args, parameters, strict);
    if let Some(result) = coerced.as_object_mut() {
        for (name, original) in preserved {
            result.insert(name, original);
        }
        for (name, original) in legacy_array_items {
            if result
                .get(&name)
                .and_then(Value::as_array)
                .is_some_and(|items| items.len() == 1)
            {
                result.insert(name, Value::Array(vec![original]));
            }
        }
    }
    coerced
}

/// Upstream plugin toolsets which stay off until explicitly selected.
const DEFAULT_OFF_TOOLSETS: &[&str] = &[
    "spotify",
    "discord",
    "discord_admin",
    "video",
    "video_gen",
    "x_search",
    "a2a",
    "kanban",
];

/// Display and persisted state of plugin toolsets for one platform.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginToolsetConfig {
    enabled: BTreeSet<String>,
    known: BTreeSet<String>,
}

impl PluginToolsetConfig {
    /// Construct from persisted selected and known plugin rows.
    #[must_use]
    pub fn from_saved(enabled: BTreeSet<String>, known: BTreeSet<String>) -> Self {
        Self { enabled, known }
    }

    /// Persisted selected toolsets, including built-ins.
    #[must_use]
    pub const fn enabled(&self) -> &BTreeSet<String> {
        &self.enabled
    }

    /// Rows which have actually been offered to the user at least once.
    #[must_use]
    pub const fn known(&self) -> &BTreeSet<String> {
        &self.known
    }

    /// Save an editor selection using the plugin snapshot that editor displayed.
    ///
    /// `discovered` is allowed to differ after the editor opened. A newly discovered, unoffered
    /// plugin is not marked known and therefore stays default-on unless it is default-off. An
    /// offered but unchecked plugin becomes a persistent opt-out. An unoffered previously selected
    /// or newly selected row is preserved.
    pub fn save_displayed(
        &mut self,
        selected: &BTreeSet<String>,
        discovered: &BTreeSet<String>,
        offered: &BTreeSet<String>,
    ) {
        let previous = self.enabled.clone();
        let all_plugins = discovered
            .union(offered)
            .cloned()
            .collect::<BTreeSet<_>>()
            .union(&self.known)
            .cloned()
            .collect::<BTreeSet<_>>();
        let mut enabled = selected
            .difference(&all_plugins)
            .cloned()
            .collect::<BTreeSet<_>>();
        for plugin in &all_plugins {
            let keep = if offered.contains(plugin) {
                selected.contains(plugin)
            } else {
                previous.contains(plugin) || selected.contains(plugin)
            };
            if keep {
                enabled.insert(plugin.clone());
            }
        }
        self.known.extend(offered.iter().cloned());
        self.enabled = enabled;
    }

    /// Resolve effective rows at runtime, defaulting genuinely unknown plugins on.
    #[must_use]
    pub fn effective(&self, discovered: &BTreeSet<String>) -> BTreeSet<String> {
        let plugin_names = discovered
            .union(&self.known)
            .cloned()
            .collect::<BTreeSet<_>>();
        let mut effective = self
            .enabled
            .difference(&plugin_names)
            .cloned()
            .collect::<BTreeSet<_>>();
        for plugin in plugin_names {
            let discovered_now = discovered.contains(&plugin);
            let auto_enable = discovered_now
                && !self.known.contains(&plugin)
                && !DEFAULT_OFF_TOOLSETS.contains(&plugin.as_str());
            if self.enabled.contains(&plugin) || auto_enable {
                effective.insert(plugin);
            }
        }
        effective
    }

    /// Rows and enabled states used when an editor is reopened.
    #[must_use]
    pub fn editor_rows(&self, discovered: &BTreeSet<String>) -> Vec<ToolsetEditorRow> {
        let effective = self.effective(discovered);
        discovered
            .iter()
            .map(|name| ToolsetEditorRow {
                name: name.clone(),
                enabled: effective.contains(name),
            })
            .collect()
    }
}

/// One toolset checkbox as an editor must reopen it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolsetEditorRow {
    /// Toolset key.
    pub name: String,
    /// Effective runtime-enabled state, not merely persisted membership.
    pub enabled: bool,
}

#[derive(Debug, Default)]
struct ActivationState {
    disposed: AtomicBool,
}

#[derive(Debug, Default)]
struct ServiceState {
    calls: AtomicU64,
}

/// Error returned by a disposed plugin service or a disconnected chat adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum PluginServiceError {
    /// The activation was unloaded and no connected transport holds this service view.
    #[error("plugin activation has been disposed")]
    Disposed,
    /// The chat has no live connection attempt or established connection.
    #[error("chat transport is not connected")]
    NotConnected,
}

/// One independently held service view. Ordinary providers and each transport get different views.
#[derive(Debug, Clone)]
pub struct PluginServices {
    activation: Arc<ActivationState>,
    state: Arc<ServiceState>,
    transport_hold: Option<Arc<AtomicBool>>,
}

impl PluginServices {
    fn active(&self) -> bool {
        !self.activation.disposed.load(Ordering::Acquire)
            || self
                .transport_hold
                .as_ref()
                .is_some_and(|held| held.load(Ordering::Acquire))
    }

    /// Exercise service state, failing after unload unless this transport is still held.
    pub fn use_state(&self) -> Result<u64, PluginServiceError> {
        if !self.active() {
            return Err(PluginServiceError::Disposed);
        }
        Ok(self
            .state
            .calls
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1))
    }
}

/// In-process plugin activation whose reload disposes ordinary services immediately.
#[derive(Debug, Clone, Default)]
pub struct PluginActivation {
    state: Arc<ActivationState>,
}

impl PluginActivation {
    /// Services for an ordinary provider, which end with this activation.
    #[must_use]
    pub fn services(&self) -> PluginServices {
        PluginServices {
            activation: Arc::clone(&self.state),
            state: Arc::new(ServiceState::default()),
            transport_hold: None,
        }
    }

    /// A fresh service view for one chat transport, held from connection attempt until release.
    #[must_use]
    pub fn transport_services(&self) -> PluginServices {
        PluginServices {
            activation: Arc::clone(&self.state),
            state: Arc::new(ServiceState::default()),
            transport_hold: Some(Arc::new(AtomicBool::new(false))),
        }
    }

    /// Unload this activation. Held chat transports retain only their own service views.
    pub fn unload(&self) {
        self.state.disposed.store(true, Ordering::Release);
    }
}

/// Synchronous lifecycle core for a connected chat plugin across arbitrary plugin reloads.
#[derive(Debug)]
pub struct ChatPluginAdapter {
    services: PluginServices,
    held: Arc<AtomicBool>,
    connected: bool,
}

impl ChatPluginAdapter {
    /// Build an adapter with its own transport services, never the activation-wide provider view.
    #[must_use]
    pub fn new(activation: &PluginActivation) -> Self {
        let services = activation.transport_services();
        let held = services
            .transport_hold
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        Self {
            services,
            held,
            connected: false,
        }
    }

    /// Hold services for the whole connection attempt and release immediately on refusal.
    pub fn connect(&mut self, accepted: bool) -> Result<bool, PluginServiceError> {
        self.held.store(true, Ordering::Release);
        if accepted {
            self.connected = true;
            Ok(true)
        } else {
            self.connected = false;
            self.held.store(false, Ordering::Release);
            Ok(false)
        }
    }

    /// Send through transport-owned services, which survive arbitrary activation unloads.
    pub fn send(&self) -> Result<u64, PluginServiceError> {
        self.services.use_state()
    }

    /// Disconnect, allowing final service work before releasing the transport hold.
    pub fn disconnect<FinalWork>(&mut self, final_work: FinalWork) -> Result<(), PluginServiceError>
    where
        FinalWork: FnOnce(&PluginServices) -> Result<(), PluginServiceError>,
    {
        let result = if self.connected {
            final_work(&self.services)
        } else {
            Err(PluginServiceError::NotConnected)
        };
        self.let_go();
        result
    }

    /// Give up on this adapter even if its asynchronous disconnect has hung.
    pub fn let_go(&mut self) {
        self.connected = false;
        self.held.store(false, Ordering::Release);
    }
}

/// Largest encoded GIF accepted by the pure-Rust transcoder (10 MiB).
pub const MAX_GIF_BYTES: usize = 10 * 1024 * 1024;
/// Largest first-frame canvas accepted by the transcoder.
pub const MAX_GIF_PIXELS: usize = 16 * 1024 * 1024;
/// Largest encoded PNG emitted by the transcoder (96 MiB).
pub const MAX_PNG_BYTES: usize = 96 * 1024 * 1024;

/// Why an inline GIF could not be prepared for xAI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ImagePrepError {
    /// The value was not a base64 `data:image/gif` URL.
    #[error("expected a base64 image/gif data URL")]
    NotGifDataUrl,
    /// The standard base64 payload was malformed or exceeded the input bound.
    #[error("malformed or oversized base64 image payload")]
    Base64,
    /// GIF framing, palette, dimensions, or first-frame LZW data was invalid.
    #[error("invalid GIF image: {0}")]
    Gif(&'static str),
    /// The safe output representation would exceed its byte bound.
    #[error("prepared PNG exceeds the output limit")]
    PngTooLarge,
}

/// Convert a GIF data URL to a PNG data URL for the xAI Responses route.
///
/// Other issuers receive the original URL unchanged. Only the first animation frame is emitted, as
/// in the upstream native image preparation path. Malformed input returns an error rather than a
/// partial image, placeholder success, or panic.
pub fn prepare_inline_image_for_issuer(url: &str, issuer: &str) -> Result<String, ImagePrepError> {
    if issuer != "xai_responses" {
        return Ok(url.to_owned());
    }
    let Some((header, payload)) = url.split_once(',') else {
        let is_gif = url
            .split(';')
            .next()
            .is_some_and(|media_type| media_type.eq_ignore_ascii_case("data:image/gif"));
        return if is_gif {
            Err(ImagePrepError::NotGifDataUrl)
        } else {
            Ok(url.to_owned())
        };
    };
    let normalized = header.to_ascii_lowercase();
    if normalized.split(';').next() != Some("data:image/gif") {
        return Ok(url.to_owned());
    }
    if header.len() > 128 {
        return Err(ImagePrepError::NotGifDataUrl);
    }
    if !normalized.split(';').any(|part| part == "base64") {
        return Err(ImagePrepError::NotGifDataUrl);
    }
    let gif = decode_base64(payload)?;
    let png = gif_to_png(&gif)?;
    Ok(format!("data:image/png;base64,{}", encode_base64(&png)))
}

fn decode_base64_value(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_base64(text: &str) -> Result<Vec<u8>, ImagePrepError> {
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(ImagePrepError::Base64);
    }
    let capacity = bytes
        .len()
        .checked_div(4)
        .and_then(|groups| groups.checked_mul(3))
        .ok_or(ImagePrepError::Base64)?;
    if capacity > MAX_GIF_BYTES.saturating_add(2) {
        return Err(ImagePrepError::Base64);
    }
    let mut output = Vec::with_capacity(capacity);
    let group_count = bytes.len() / 4;
    for (group_index, group) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let last = group_index + 1 == group_count;
        let first = decode_base64_value(group[0]).ok_or(ImagePrepError::Base64)?;
        let second = decode_base64_value(group[1]).ok_or(ImagePrepError::Base64)?;
        let third = if group[2] == b'=' {
            0
        } else {
            decode_base64_value(group[2]).ok_or(ImagePrepError::Base64)?
        };
        let fourth = if group[3] == b'=' {
            0
        } else {
            decode_base64_value(group[3]).ok_or(ImagePrepError::Base64)?
        };
        let padding = match (group[2] == b'=', group[3] == b'=') {
            (false, false) => 0,
            (false, true) => 1,
            (true, true) => 2,
            (true, false) => return Err(ImagePrepError::Base64),
        };
        if (padding > 0 && !last)
            || (padding == 2 && second & 0x0f != 0)
            || (padding == 1 && third & 0x03 != 0)
        {
            return Err(ImagePrepError::Base64);
        }
        let packed = (u32::from(first) << 18)
            | (u32::from(second) << 12)
            | (u32::from(third) << 6)
            | u32::from(fourth);
        let [_, high, middle, low] = packed.to_be_bytes();
        output.push(high);
        if padding < 2 {
            output.push(middle);
        }
        if padding == 0 {
            output.push(low);
        }
        if output.len() > MAX_GIF_BYTES {
            return Err(ImagePrepError::Base64);
        }
    }
    Ok(output)
}

fn encode_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut output = String::with_capacity(bytes.len().saturating_add(2) / 3 * 4);
    for group in bytes.chunks(3) {
        let first = u32::from(group[0]);
        let second = u32::from(*group.get(1).unwrap_or(&0));
        let third = u32::from(*group.get(2).unwrap_or(&0));
        let packed = first << 16 | second << 8 | third;
        output.push(ALPHABET[((packed >> 18) & 63) as usize] as char);
        output.push(ALPHABET[((packed >> 12) & 63) as usize] as char);
        output.push(if group.len() > 1 {
            ALPHABET[((packed >> 6) & 63) as usize] as char
        } else {
            '='
        });
        output.push(if group.len() > 2 {
            ALPHABET[(packed & 63) as usize] as char
        } else {
            '='
        });
    }
    output
}

#[derive(Clone, Copy)]
struct ByteCursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> ByteCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], ImagePrepError> {
        let end = self
            .position
            .checked_add(count)
            .ok_or(ImagePrepError::Gif("truncated byte range"))?;
        let value = self
            .bytes
            .get(self.position..end)
            .ok_or(ImagePrepError::Gif("truncated structure"))?;
        self.position = end;
        Ok(value)
    }

    fn byte(&mut self) -> Result<u8, ImagePrepError> {
        Ok(self.take(1)?[0])
    }

    fn little_endian_u16(&mut self) -> Result<u16, ImagePrepError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn skip_sub_blocks(&mut self) -> Result<(), ImagePrepError> {
        loop {
            let length = usize::from(self.byte()?);
            if length == 0 {
                return Ok(());
            }
            self.take(length)?;
        }
    }

    fn sub_blocks(&mut self) -> Result<Vec<u8>, ImagePrepError> {
        let mut output = Vec::new();
        loop {
            let length = usize::from(self.byte()?);
            if length == 0 {
                return Ok(output);
            }
            output
                .len()
                .checked_add(length)
                .filter(|length| *length <= MAX_GIF_BYTES)
                .ok_or(ImagePrepError::Gif("LZW data exceeds the input bound"))?;
            output.extend_from_slice(self.take(length)?);
        }
    }
}

fn color_table<'a>(
    cursor: &mut ByteCursor<'a>,
    packed: u8,
) -> Result<Option<&'a [u8]>, ImagePrepError> {
    if packed & 0x80 == 0 {
        return Ok(None);
    }
    let colors = 1_usize << (usize::from(packed & 0x07) + 1);
    let bytes = colors
        .checked_mul(3)
        .ok_or(ImagePrepError::Gif("palette length overflow"))?;
    cursor.take(bytes).map(Some)
}

/// Decode the first GIF frame and encode it as an RGBA PNG.
pub fn gif_to_png(bytes: &[u8]) -> Result<Vec<u8>, ImagePrepError> {
    if bytes.len() > MAX_GIF_BYTES {
        return Err(ImagePrepError::Gif("input exceeds the byte bound"));
    }
    let mut cursor = ByteCursor::new(bytes);
    let signature = cursor.take(6)?;
    if signature != b"GIF87a" && signature != b"GIF89a" {
        return Err(ImagePrepError::Gif("unknown header"));
    }
    let canvas_width = cursor.little_endian_u16()?;
    let canvas_height = cursor.little_endian_u16()?;
    let packed = cursor.byte()?;
    let background_index = cursor.byte()?;
    cursor.byte()?;
    checked_pixel_count(canvas_width, canvas_height)?;
    let global_palette = color_table(&mut cursor, packed)?;
    let mut transparent = None;

    loop {
        match cursor.byte()? {
            0x21 => {
                let label = cursor.byte()?;
                if label == 0xf9 {
                    if cursor.byte()? != 4 {
                        return Err(ImagePrepError::Gif("invalid graphic control extension"));
                    }
                    let control = cursor.take(4)?;
                    transparent = (control[0] & 1 != 0).then_some(control[3]);
                    if cursor.byte()? != 0 {
                        return Err(ImagePrepError::Gif(
                            "unterminated graphic control extension",
                        ));
                    }
                } else {
                    cursor.skip_sub_blocks()?;
                }
            }
            0x2c => {
                let left = cursor.little_endian_u16()?;
                let top = cursor.little_endian_u16()?;
                let width = cursor.little_endian_u16()?;
                let height = cursor.little_endian_u16()?;
                let descriptor = cursor.byte()?;
                if width == 0 || height == 0 {
                    return Err(ImagePrepError::Gif("empty frame"));
                }
                let right = left
                    .checked_add(width)
                    .filter(|right| *right <= canvas_width)
                    .ok_or(ImagePrepError::Gif("frame exceeds the canvas"))?;
                let bottom = top
                    .checked_add(height)
                    .filter(|bottom| *bottom <= canvas_height)
                    .ok_or(ImagePrepError::Gif("frame exceeds the canvas"))?;
                let _ = (right, bottom);
                let palette = color_table(&mut cursor, descriptor)?.or(global_palette);
                let palette = palette.ok_or(ImagePrepError::Gif("missing color table"))?;
                let minimum_code_size = cursor.byte()?;
                let indices = decode_gif_lzw(
                    &cursor.sub_blocks()?,
                    minimum_code_size,
                    checked_pixel_count(width, height)?,
                )?;
                let rgba = compose_first_frame(
                    canvas_width,
                    canvas_height,
                    left,
                    top,
                    width,
                    height,
                    descriptor & 0x40 != 0,
                    palette,
                    usize::from(background_index),
                    transparent.map(usize::from),
                    &indices,
                )?;
                // A frame with no background colour leaves canvas pixels
                // transparent, and a transparent PNG can read as black-on-black
                // to the model that receives it: flatten onto the backdrop its
                // visible pixels contrast with before the PNG is encoded.
                let rgba = flatten_transparent_frame(
                    &rgba,
                    usize::from(canvas_width),
                    usize::from(canvas_height),
                )?;
                return encode_png(canvas_width, canvas_height, &rgba);
            }
            0x3b => return Err(ImagePrepError::Gif("image contains no frame")),
            _ => return Err(ImagePrepError::Gif("unknown block introducer")),
        }
    }
}

fn checked_pixel_count(width: u16, height: u16) -> Result<usize, ImagePrepError> {
    let pixels = usize::from(width)
        .checked_mul(usize::from(height))
        .filter(|pixels| *pixels > 0 && *pixels <= MAX_GIF_PIXELS)
        .ok_or(ImagePrepError::Gif(
            "canvas dimensions exceed the pixel bound",
        ))?;
    pixels
        .checked_mul(4)
        .filter(|bytes| *bytes <= MAX_PNG_BYTES)
        .ok_or(ImagePrepError::Gif("canvas byte length overflow"))?;
    Ok(pixels)
}

#[allow(clippy::too_many_arguments)]
fn compose_first_frame(
    canvas_width: u16,
    canvas_height: u16,
    left: u16,
    top: u16,
    width: u16,
    height: u16,
    interlaced: bool,
    palette: &[u8],
    background_index: usize,
    transparent: Option<usize>,
    indices: &[u8],
) -> Result<Vec<u8>, ImagePrepError> {
    let mut rgba = vec![0_u8; checked_pixel_count(canvas_width, canvas_height)? * 4];
    if let Some(background) = palette.get(background_index * 3..background_index * 3 + 3) {
        for pixel in rgba.as_chunks_mut::<4>().0 {
            pixel.copy_from_slice(&[background[0], background[1], background[2], 255]);
        }
    }
    let row_order = if interlaced {
        let mut rows = Vec::with_capacity(usize::from(height));
        for (start, step) in [(0_u16, 8_u16), (4, 8), (2, 4), (1, 2)] {
            let mut row = start;
            while row < height {
                rows.push(row);
                row = row.saturating_add(step);
            }
        }
        rows
    } else {
        (0..height).collect()
    };
    if row_order.len() != usize::from(height) {
        return Err(ImagePrepError::Gif("invalid interlaced row plan"));
    }
    for (source_row, destination_row) in row_order.into_iter().enumerate() {
        for column in 0..width {
            let index = source_row
                .checked_mul(usize::from(width))
                .and_then(|row| row.checked_add(usize::from(column)))
                .ok_or(ImagePrepError::Gif("frame index overflow"))?;
            let color_index = usize::from(*indices.get(index).ok_or(ImagePrepError::Gif(
                "first frame has too few palette indices",
            ))?);
            if transparent == Some(color_index) {
                continue;
            }
            let palette_offset = color_index
                .checked_mul(3)
                .ok_or(ImagePrepError::Gif("palette index overflow"))?;
            let color = palette
                .get(palette_offset..palette_offset + 3)
                .ok_or(ImagePrepError::Gif("palette index is out of range"))?;
            let x = left
                .checked_add(column)
                .filter(|x| *x < canvas_width)
                .ok_or(ImagePrepError::Gif("frame column is outside the canvas"))?;
            let y = top
                .checked_add(destination_row)
                .filter(|y| *y < canvas_height)
                .ok_or(ImagePrepError::Gif("frame row is outside the canvas"))?;
            let pixel = (usize::from(y) * usize::from(canvas_width) + usize::from(x)) * 4;
            let output = rgba
                .get_mut(pixel..pixel + 4)
                .ok_or(ImagePrepError::Gif("output pixel is outside the canvas"))?;
            output.copy_from_slice(&[color[0], color[1], color[2], 255]);
        }
    }
    Ok(rgba)
}

struct LeastSignificantBits<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl LeastSignificantBits<'_> {
    fn read(&mut self, width: u8) -> Option<u16> {
        let mut code = 0_u16;
        for shift in 0..width {
            let byte = self.bit / 8;
            let offset = self.bit % 8;
            let bit = (*self.bytes.get(byte)? >> offset) & 1;
            code |= u16::from(bit) << shift;
            self.bit = self.bit.checked_add(1)?;
        }
        Some(code)
    }
}

fn dictionary_first(
    mut code: u16,
    clear: u16,
    next: u16,
    prefixes: &[u16; 4096],
    suffixes: &[u8; 4096],
) -> Result<u8, ImagePrepError> {
    for _ in 0..4096 {
        if code < clear {
            return suffixes
                .get(usize::from(code))
                .copied()
                .ok_or(ImagePrepError::Gif("invalid dictionary root"));
        }
        if code >= next {
            return Err(ImagePrepError::Gif("dictionary code is not defined"));
        }
        code = prefixes[usize::from(code)];
    }
    Err(ImagePrepError::Gif("cyclic LZW dictionary"))
}

fn emit_dictionary_entry(
    code: u16,
    clear: u16,
    next: u16,
    prefixes: &[u16; 4096],
    suffixes: &[u8; 4096],
    output: &mut Vec<u8>,
    expected: usize,
) -> Result<(), ImagePrepError> {
    let mut stack = Vec::with_capacity(4096);
    let mut current = code;
    let mut reached_root = false;
    for _ in 0..4096 {
        if current >= next {
            return Err(ImagePrepError::Gif("dictionary code is not defined"));
        }
        stack.push(suffixes[usize::from(current)]);
        if current < clear {
            reached_root = true;
            break;
        }
        current = prefixes[usize::from(current)];
    }
    if !reached_root {
        return Err(ImagePrepError::Gif("cyclic LZW dictionary"));
    }
    if stack
        .len()
        .checked_add(output.len())
        .is_none_or(|length| length > expected)
    {
        return Err(ImagePrepError::Gif("LZW output exceeds the frame bound"));
    }
    output.extend(stack.into_iter().rev());
    Ok(())
}

fn decode_gif_lzw(
    bytes: &[u8],
    minimum_code_size: u8,
    expected: usize,
) -> Result<Vec<u8>, ImagePrepError> {
    if !(2..=8).contains(&minimum_code_size) {
        return Err(ImagePrepError::Gif("invalid LZW minimum code size"));
    }
    let clear = 1_u16 << minimum_code_size;
    let end = clear + 1;
    let mut prefixes = [0_u16; 4096];
    let mut suffixes = [0_u8; 4096];
    for (code, suffix) in suffixes.iter_mut().enumerate().take(usize::from(clear)) {
        let Ok(byte) = u8::try_from(code) else {
            return Err(ImagePrepError::Gif("invalid LZW minimum code size"));
        };
        *suffix = byte;
    }
    let mut next = end + 1;
    let mut code_size = minimum_code_size + 1;
    let mut previous = None;
    let mut bits = LeastSignificantBits { bytes, bit: 0 };
    let mut output = Vec::with_capacity(expected);

    while output.len() < expected {
        let code = bits
            .read(code_size)
            .ok_or(ImagePrepError::Gif("truncated LZW code stream"))?;
        if code == clear {
            next = end + 1;
            code_size = minimum_code_size + 1;
            previous = None;
            continue;
        }
        if code == end {
            break;
        }
        let current = match code.cmp(&next) {
            std::cmp::Ordering::Less => code,
            std::cmp::Ordering::Equal => previous.ok_or(ImagePrepError::Gif(
                "LZW stream starts with an undefined code",
            ))?,
            std::cmp::Ordering::Greater => {
                return Err(ImagePrepError::Gif("LZW code exceeds the dictionary"));
            }
        };
        let first = dictionary_first(current, clear, next, &prefixes, &suffixes)?;
        emit_dictionary_entry(
            current,
            clear,
            next,
            &prefixes,
            &suffixes,
            &mut output,
            expected,
        )?;
        if code == next {
            if output.len() >= expected {
                return Err(ImagePrepError::Gif("LZW output exceeds the frame bound"));
            }
            output.push(first);
        }
        if let Some(previous) = previous
            && next < 4096
        {
            prefixes[usize::from(next)] = previous;
            suffixes[usize::from(next)] = first;
            next += 1;
            if next == (1_u16 << code_size) && code_size < 12 {
                code_size += 1;
            }
        }
        previous = Some(code);
    }
    if output.len() == expected {
        Ok(output)
    } else {
        Err(ImagePrepError::Gif("first frame is truncated"))
    }
}

/// Flatten a composed frame's transparency onto its chosen backdrop.
///
/// An opaque frame is returned unchanged. A transparent one is composited by
/// [`crate::vision::flatten_transparency`], which yields packed RGB, and
/// re-expanded to the RGBA layout [`encode_png`] writes.
fn flatten_transparent_frame(
    rgba: &[u8],
    width: usize,
    height: usize,
) -> Result<Vec<u8>, ImagePrepError> {
    if !crate::vision::image_has_transparency(rgba) {
        return Ok(rgba.to_owned());
    }
    let rgb = crate::vision::flatten_transparency(rgba, width, height).ok_or(
        ImagePrepError::Gif("composed frame does not fill the canvas"),
    )?;
    let mut opaque = Vec::with_capacity(rgb.len() / 3 * 4);
    for pixel in rgb.as_chunks::<3>().0 {
        opaque.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
    }
    Ok(opaque)
}

fn encode_png(width: u16, height: u16, rgba: &[u8]) -> Result<Vec<u8>, ImagePrepError> {
    let raw_row = usize::from(width)
        .checked_mul(4)
        .and_then(|row| row.checked_add(1))
        .ok_or(ImagePrepError::PngTooLarge)?;
    let raw_len = raw_row
        .checked_mul(usize::from(height))
        .filter(|length| *length <= MAX_PNG_BYTES)
        .ok_or(ImagePrepError::PngTooLarge)?;
    let mut raw = Vec::with_capacity(raw_len);
    for row in rgba.chunks(usize::from(width) * 4) {
        if row.len() != usize::from(width) * 4 {
            return Err(ImagePrepError::Gif("RGBA buffer length mismatch"));
        }
        raw.push(0);
        raw.extend_from_slice(row);
    }
    if raw.len() != raw_len {
        return Err(ImagePrepError::Gif("RGBA row count mismatch"));
    }

    let blocks = raw.len().div_ceil(65_535);
    let zlib_capacity = raw
        .len()
        .checked_add(blocks.saturating_mul(5))
        .and_then(|length| length.checked_add(6))
        .filter(|length| *length <= MAX_PNG_BYTES)
        .ok_or(ImagePrepError::PngTooLarge)?;
    let mut zlib = Vec::with_capacity(zlib_capacity);
    zlib.extend_from_slice(&[0x78, 0x01]);
    for (index, block) in raw.chunks(65_535).enumerate() {
        let final_block = index + 1 == blocks;
        zlib.push(u8::from(final_block));
        let length = u16::try_from(block.len()).map_err(|_| ImagePrepError::PngTooLarge)?;
        zlib.extend_from_slice(&length.to_le_bytes());
        zlib.extend_from_slice(&(!length).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len().saturating_add(128));
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&u32::from(width).to_be_bytes());
    header.extend_from_slice(&u32::from(height).to_be_bytes());
    header.extend_from_slice(&[8, 6, 0, 0, 0]);
    push_png_chunk(&mut png, *b"IHDR", &header)?;
    push_png_chunk(&mut png, *b"IDAT", &zlib)?;
    push_png_chunk(&mut png, *b"IEND", &[])?;
    Ok(png)
}

fn push_png_chunk(output: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) -> Result<(), ImagePrepError> {
    let length = u32::try_from(data.len()).map_err(|_| ImagePrepError::PngTooLarge)?;
    let additional = data
        .len()
        .checked_add(12)
        .filter(|additional| output.len().saturating_add(*additional) <= MAX_PNG_BYTES)
        .ok_or(ImagePrepError::PngTooLarge)?;
    output.reserve(additional);
    output.extend_from_slice(&length.to_be_bytes());
    output.extend_from_slice(&kind);
    output.extend_from_slice(data);
    let checksum_start = output.len() - data.len() - 4;
    let checksum = crc32(&output[checksum_start..]);
    output.extend_from_slice(&checksum.to_be_bytes());
    Ok(())
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            let polynomial = if crc & 1 == 1 { 0xedb8_8320 } else { 0 };
            crc = (crc >> 1) ^ polynomial;
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    const MODULUS: u32 = 65_521;
    let mut a = 1_u32;
    let mut b = 0_u32;
    for byte in bytes {
        a = (a + u32::from(*byte)) % MODULUS;
        b = (b + a) % MODULUS;
    }
    b << 16 | a
}

/// Desktop and terminal settings understood by the pre-window launch reader.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DesktopLaunchConfig {
    /// Additional Electron command-line switches.
    pub electron_flags: Vec<String>,
    /// Optional renderer heap size in MiB.
    pub renderer_max_old_space_mb: Option<u32>,
    /// Optional renderer accessibility override.
    pub renderer_accessibility: Option<bool>,
    /// Optional desktop SSH executable path from `desktop.ssh_path`.
    pub terminal_ssh_path: Option<String>,
}

/// Default V8 heap-growth policy used when the user did not select one.
pub const DEFAULT_HEAP_GROWING_FLAG: &str = "--heap-growing-percent=50";

/// Parse the small, deliberately supported pre-window YAML subset.
///
/// Blank and comment-only lines are removed once while cutting each top-level block. Only
/// two-space keys and four-space `- ` list items are recognized. This function performs no I/O and
/// never falls back to evaluating arbitrary YAML tags or aliases.
#[must_use]
pub fn read_desktop_launch_config(yaml_text: &str) -> DesktopLaunchConfig {
    let lines = yaml_text.lines().collect::<Vec<_>>();
    let mut config = DesktopLaunchConfig::default();
    let desktop_lines = top_level_block(&lines, "desktop");
    for (index, line) in desktop_lines.iter().enumerate() {
        let Some((key, raw_value)) = launch_key_value(line) else {
            continue;
        };
        let value = strip_yaml_comment(raw_value).trim();
        match key {
            "electron_flags" => {
                if value.starts_with('[') && value.ends_with(']') && value.len() >= 2 {
                    config.electron_flags = split_flow_list(&value[1..value.len() - 1]);
                } else if !value.is_empty() {
                    config.electron_flags = unquote_yaml(value)
                        .split_whitespace()
                        .filter(|part| !part.is_empty())
                        .map(str::to_owned)
                        .collect();
                } else {
                    config.electron_flags = desktop_lines[index + 1..]
                        .iter()
                        .take_while(|line| line.starts_with("    - "))
                        .map(|line| {
                            unquote_yaml(strip_yaml_comment(&line["    - ".len()..]).trim())
                                .to_owned()
                        })
                        .filter(|item| !item.is_empty())
                        .collect();
                }
            }
            "renderer_max_old_space_mb" => {
                let plain = unquote_yaml(value);
                config.renderer_max_old_space_mb = plain.parse::<u32>().ok().filter(|mb| *mb > 0);
            }
            "renderer_accessibility" => {
                let plain = unquote_yaml(value);
                config.renderer_accessibility = match plain.to_ascii_lowercase().as_str() {
                    "false" | "off" | "no" | "0" | "disabled" => Some(false),
                    "true" | "on" | "yes" | "1" | "enabled" => Some(true),
                    _ => None,
                };
            }
            "ssh_path" => {
                let path = decode_ssh_path(value);
                config.terminal_ssh_path = (!path.is_empty()).then_some(path);
            }
            _ => {}
        }
    }
    config
}

fn is_blank_or_comment(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.is_empty() || trimmed.starts_with('#')
}

fn top_level_block<'a>(lines: &[&'a str], section: &str) -> Vec<&'a str> {
    let Some(start) = lines
        .iter()
        .position(|line| is_top_level_section(line, section))
    else {
        return Vec::new();
    };
    lines[start + 1..]
        .iter()
        .copied()
        .filter(|line| !is_blank_or_comment(line))
        .take_while(|line| line.chars().next().is_some_and(char::is_whitespace))
        .collect()
}

fn is_top_level_section(line: &str, section: &str) -> bool {
    if line.starts_with(char::is_whitespace) {
        return false;
    }
    let Some(remainder) = line
        .strip_prefix(section)
        .and_then(|line| line.strip_prefix(':'))
    else {
        return false;
    };
    let remainder = remainder.trim_start();
    remainder.is_empty() || remainder.starts_with('#')
}

fn launch_key_value(line: &str) -> Option<(&str, &str)> {
    let body = line.strip_prefix("  ")?;
    let (key, value) = body.split_once(':')?;
    if key.is_empty()
        || !key
            .chars()
            .all(|character| character.is_ascii_lowercase() || character == '_')
    {
        return None;
    }
    Some((key, value))
}

/// Strip a YAML comment only when `#` starts a scalar or follows whitespace outside a quoted scalar.
fn strip_yaml_comment(raw: &str) -> &str {
    let flow = raw.trim_start().starts_with('[');
    let mut quote = None;
    let mut may_open_quote = true;
    let mut characters = raw.char_indices().peekable();
    while let Some((index, character)) = characters.next() {
        if let Some(active) = quote {
            match active {
                '"' if character == '\\' => {
                    characters.next();
                }
                '\'' if character == '\''
                    && characters.peek().is_some_and(|(_, next)| *next == '\'') =>
                {
                    characters.next();
                }
                _ if character == active => {
                    quote = None;
                    may_open_quote = false;
                }
                _ => {}
            }
            continue;
        }
        let previous_is_whitespace = raw[..index]
            .chars()
            .next_back()
            .is_none_or(char::is_whitespace);
        match character {
            '#' if previous_is_whitespace => return raw[..index].trim_end(),
            '\'' | '"' if may_open_quote => {
                quote = Some(character);
                may_open_quote = false;
            }
            '[' if flow && raw[..index].trim().is_empty() => may_open_quote = true,
            ',' if flow => may_open_quote = true,
            character if character.is_whitespace() && may_open_quote => {}
            _ => may_open_quote = false,
        }
    }
    raw
}

fn unquote_yaml(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    }
}

fn split_flow_list(raw: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut quote = None;
    let mut may_open_quote = true;
    let mut characters = raw.char_indices().peekable();
    while let Some((index, character)) = characters.next() {
        if let Some(active) = quote {
            match active {
                '"' if character == '\\' => {
                    characters.next();
                }
                '\'' if character == '\''
                    && characters.peek().is_some_and(|(_, next)| *next == '\'') =>
                {
                    characters.next();
                }
                _ if character == active => {
                    quote = None;
                    may_open_quote = false;
                }
                _ => {}
            }
        } else {
            match character {
                '\'' | '"' if may_open_quote => {
                    quote = Some(character);
                    may_open_quote = false;
                }
                '[' => may_open_quote = true,
                ',' => {
                    let value = unquote_yaml(&raw[start..index]);
                    if !value.is_empty() {
                        parts.push(value.to_owned());
                    }
                    start = index + 1;
                    may_open_quote = true;
                }
                character if character.is_whitespace() && may_open_quote => {}
                _ => may_open_quote = false,
            }
        }
    }
    let value = unquote_yaml(&raw[start..]);
    if !value.is_empty() {
        parts.push(value.to_owned());
    }
    parts
}

fn decode_ssh_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        let mut decoded = String::new();
        let mut characters = trimmed[1..trimmed.len() - 1].chars().peekable();
        while let Some(character) = characters.next() {
            if character == '\\' {
                match characters.peek().copied() {
                    Some('\\') => {
                        characters.next();
                        decoded.push('\\');
                    }
                    Some('"') => {
                        characters.next();
                        decoded.push('"');
                    }
                    _ => decoded.push('\\'),
                }
            } else {
                decoded.push(character);
            }
        }
        decoded
    } else {
        unquote_yaml(trimmed).to_owned()
    }
}

/// Canonical V8 flag name: one or two leading dashes and `_`/`-` spellings are equivalent.
#[must_use]
pub fn canonical_v8_flag_name(flag: &str) -> String {
    let without_value = flag.split('=').next().unwrap_or_default();
    let without_dashes = without_value
        .strip_prefix("--")
        .or_else(|| without_value.strip_prefix('-'))
        .unwrap_or(without_value);
    without_dashes.replace('_', "-")
}

/// Plan V8 flags from launch args and configuration without appending an overridden default.
///
/// Only `js-flags` arguments contribute to this V8-specific vector. A user's one-dash opt-out is
/// preserved verbatim, and its canonical name suppresses `--heap-growing-percent=50` just as the
/// two-dash and underscore spellings do.
#[must_use]
pub fn plan_renderer_js_flags(
    config: &DesktopLaunchConfig,
    existing_switches: &[String],
) -> Vec<String> {
    let mut parts = Vec::new();
    collect_js_flag_parts(existing_switches, &mut parts);
    collect_js_flag_parts(&config.electron_flags, &mut parts);
    let chosen = parts
        .iter()
        .map(|flag| canonical_v8_flag_name(flag))
        .collect::<BTreeSet<_>>();
    if !chosen.contains("heap-growing-percent") {
        parts.push(DEFAULT_HEAP_GROWING_FLAG.to_owned());
    }
    if let Some(max_old_space) = config.renderer_max_old_space_mb
        && max_old_space > 0
        && !chosen.contains("max-old-space-size")
    {
        parts.push(format!("--max-old-space-size={max_old_space}"));
    }
    parts
}

fn collect_js_flag_parts(arguments: &[String], parts: &mut Vec<String>) {
    let mut index: usize = 0;
    while let Some(argument) = arguments.get(index) {
        if let Some(js_flags) = argument
            .strip_prefix("--js-flags=")
            .or_else(|| argument.strip_prefix("-js-flags="))
        {
            parts.extend(
                js_flags
                    .split_whitespace()
                    .filter(|flag| !flag.is_empty())
                    .map(str::to_owned),
            );
        } else if matches!(argument.as_str(), "--js-flags" | "-js-flags")
            && let Some(value) = arguments.get(index + 1)
        {
            parts.extend(
                value
                    .split_whitespace()
                    .filter(|flag| !flag.is_empty())
                    .map(str::to_owned),
            );
            index += 1;
        }
        index += 1;
    }
}

/// Complete `js-flags` value for one packaged renderer launch.
#[must_use]
pub fn planned_js_flags_value(
    config: &DesktopLaunchConfig,
    existing_switches: &[String],
) -> String {
    plan_renderer_js_flags(config, existing_switches).join(" ")
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn names(values: &[&str]) -> BTreeSet<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn null_runs_parameterless_tools_but_not_malformed_values() {
        for raw in [None, Some(""), Some("  \n"), Some("null"), Some(" null ")] {
            assert!(is_no_arguments(raw), "{raw:?}");
            assert_eq!(normalize_tool_arguments(raw), "{}");
        }
        for raw in [
            Some("[]"),
            Some("0"),
            Some("NULL"),
            Some("{"),
            Some("false"),
        ] {
            assert!(!is_no_arguments(raw), "{raw:?}");
            assert_eq!(normalize_tool_arguments(raw), raw.unwrap());
        }
    }

    #[test]
    fn an_unterminated_null_stream_is_dropped_while_metrics_and_bedrock_agree() {
        for raw in [None, Some(""), Some("null")] {
            assert_eq!(
                assemble_stream_tool_call(raw, None),
                StreamToolCall::Dropped
            );
            assert_eq!(
                assemble_stream_tool_call(raw, Some("stop")),
                StreamToolCall::Execute {
                    arguments: "{}".to_owned(),
                }
            );
            assert_eq!(tool_call_issue(raw, &[], false), ToolCallIssue::None);
            assert_eq!(
                tool_call_issue(raw, &["required"], false),
                ToolCallIssue::EmptyArguments
            );
        }
        assert_eq!(
            tool_call_issue(Some("{"), &["required"], false),
            ToolCallIssue::InvalidJson
        );
        assert_eq!(
            tool_call_issue(Some("{}"), &[], true),
            ToolCallIssue::Repaired
        );
    }

    #[test]
    fn non_object_json_and_missing_required_keys_are_schema_mismatches() {
        for raw in ["[]", "0", "\"text\"", "false"] {
            assert_eq!(
                tool_call_issue(Some(raw), &[], false),
                ToolCallIssue::SchemaMismatch,
                "{raw}"
            );
        }
        assert_eq!(
            tool_call_issue(Some("{}"), &["id"], false),
            ToolCallIssue::SchemaMismatch
        );
        assert_eq!(tool_call_issue(Some("{}"), &[], false), ToolCallIssue::None);
        assert_eq!(
            tool_call_issue(Some(r#"{"id":1}"#), &["id"], false),
            ToolCallIssue::None
        );
        assert_eq!(
            tool_call_issue(Some(r#"{"id":1}"#), &["id", "path"], false),
            ToolCallIssue::SchemaMismatch
        );
    }

    #[test]
    fn bedrock_nonstreaming_changes_only_null_input() {
        assert_eq!(bedrock_nonstreaming_input(None), json!({}));
        assert_eq!(bedrock_nonstreaming_input(Some(Value::Null)), json!({}));
        for value in [
            json!("null"),
            json!("{broken"),
            json!("[1,2]"),
            json!([]),
            json!(0),
            json!(false),
            json!({"kept": "exactly"}),
        ] {
            assert_eq!(bedrock_nonstreaming_input(Some(value.clone())), value);
        }
        assert_eq!(bedrock_streaming_input("null"), json!({}));
        assert_eq!(bedrock_streaming_input("  "), json!({}));
        assert_eq!(bedrock_streaming_input("[]"), json!([]));
        assert_eq!(bedrock_streaming_input("{broken"), json!({}));
    }

    fn structured_parameters() -> Value {
        json!({
            "type": "object",
            "properties": {
                "items": {"type": "array", "items": {"type": "object"}},
                "options": {"type": "object"}
            }
        })
    }

    #[test]
    fn unparseable_container_strings_remain_unwrapped_in_both_coercion_modes() {
        let raw = r#"[{"content":Read config and pins","id":"1"}]"#;
        for strict in [false, true] {
            let result = coerce_tool_args(&json!({"items": raw}), &structured_parameters(), strict);
            assert_eq!(result["items"], json!(raw), "strict={strict}");
            let object_shaped = r#"{"content":broken"#;
            let result = coerce_tool_args(
                &json!({"items": object_shaped}),
                &structured_parameters(),
                strict,
            );
            assert_eq!(result["items"], json!(object_shaped));
        }
    }

    #[test]
    fn scalar_and_parseable_wrong_kind_strings_keep_legacy_coercion() {
        let bare = coerce_tool_args(
            &json!({"items": "single task"}),
            &structured_parameters(),
            false,
        );
        assert_eq!(bare["items"], json!(["single task"]));
        let object = r#"{"a":1}"#;
        let wrong_kind =
            coerce_tool_args(&json!({"items": object}), &structured_parameters(), false);
        assert_eq!(wrong_kind["items"], json!([object]));
        let valid = coerce_tool_args(
            &json!({"items": r#"[{"id":"1"}]"#}),
            &structured_parameters(),
            false,
        );
        assert_eq!(valid["items"], json!([{"id": "1"}]));
    }

    #[test]
    fn broken_json_error_names_argument_parser_position_and_never_payload() {
        let secret_content = "private-payload-marker";
        let raw = format!(r#"[{{"action":"create","content":"{secret_content}"#);
        let error =
            validate_structured_tool_arguments(&structured_parameters(), &json!({"items": raw}))
                .unwrap_err();
        assert!(error.contains("items must be a JSON array"), "{error}");
        assert!(error.contains("not valid JSON"), "{error}");
        assert!(error.contains("EOF while parsing a string"), "{error}");
        assert!(error.contains("line 1 column"), "{error}");
        assert!(error.contains("The tool was NOT invoked."), "{error}");
        assert!(!error.contains(secret_content), "{error}");
        let broken = broken_json_arg(
            &structured_parameters(),
            &json!({"options": "{\"x\":broken}"}),
        )
        .unwrap();
        assert_eq!(broken.expected, [JsonContainerKind::Object]);
        assert_eq!(broken.argument, "options");
        assert_eq!((broken.line, broken.column), (1, 6));
    }

    #[test]
    fn string_const_enum_and_unconstrained_branches_are_not_refused() {
        for schema in [
            json!({"anyOf": [{"type": "array"}, {"const": "[all]"}]}),
            json!({"anyOf": [{"type": "array"}, {"enum": ["[all]", 1]}]}),
            json!({"anyOf": [{"type": "array"}, {"description": "anything"}]}),
            json!({"type": ["array", "string"]}),
        ] {
            let parameters = json!({"properties": {"items": schema}});
            assert_eq!(
                validate_structured_tool_arguments(&parameters, &json!({"items": "[all]"})),
                Ok(())
            );
        }
        let null_union = json!({
            "properties": {"items": {"anyOf": [{"type": "array"}, {"type": "null"}]}}
        });
        assert!(
            validate_structured_tool_arguments(&null_union, &json!({"items": "[all]"})).is_err()
        );

        let dynamic = json!({
            "properties": {"items": {"type": "string"}},
            "$defs": {"list": {"type": "array"}}
        });
        assert_eq!(
            validate_structured_tool_arguments(&dynamic, &json!({"items": "[all]"})),
            Ok(())
        );
        let referenced = json!({
            "properties": {"items": {"$ref": "#/$defs/list"}},
            "$defs": {"list": {"type": "array"}}
        });
        assert!(
            validate_structured_tool_arguments(&referenced, &json!({"items": "[all]"})).is_err()
        );
    }

    #[test]
    fn both_union_keywords_are_checked_and_any_all_of_branch_can_accept() {
        for schema in [
            json!({"anyOf": [{"type": "object"}], "oneOf": [{"type": "array"}]}),
            json!({"anyOf": [{"type": "array"}], "oneOf": [{"type": "object"}]}),
            json!({"allOf": [{"type": "object"}, {"type": "array"}]}),
        ] {
            let parameters = json!({"properties": {"items": schema}});
            assert!(
                validate_structured_tool_arguments(&parameters, &json!({"items": "[all]"}))
                    .is_err()
            );
        }
        let string_branch = json!({
            "properties": {"items": {"allOf": [{"type": "array"}, {"enum": ["[all]"]}]}}
        });
        assert_eq!(
            validate_structured_tool_arguments(&string_branch, &json!({"items": "[all]"})),
            Ok(())
        );
    }

    #[test]
    fn recursive_schemas_terminate_without_turning_string_permissive_checks_into_refusals() {
        let parameters = json!({
            "properties": {"items": {"$ref": "#/$defs/recursive"}},
            "$defs": {"recursive": {"$ref": "#/$defs/recursive"}}
        });
        assert_eq!(
            validate_structured_tool_arguments(&parameters, &json!({"items": "[broken"})),
            Ok(())
        );
    }

    #[test]
    fn a_save_which_never_offered_a_plugin_leaves_it_default_on() {
        let plugins = names(&["homeassistant"]);
        let mut config = PluginToolsetConfig::default();
        config.save_displayed(&names(&["web", "terminal"]), &plugins, &BTreeSet::new());
        let effective = config.effective(&plugins);
        config.save_displayed(&effective, &plugins, &BTreeSet::new());
        assert!(config.effective(&plugins).contains("homeassistant"));
        assert!(!config.known().contains("homeassistant"));
    }

    #[test]
    fn offered_unchecked_plugins_stay_off_and_unoffered_selections_survive() {
        let plugins = names(&["offered_plugin", "late_plugin"]);
        let mut config = PluginToolsetConfig::from_saved(
            names(&["hermes-telegram", "offered_plugin", "late_plugin"]),
            BTreeSet::new(),
        );
        config.save_displayed(
            &names(&["hermes-telegram"]),
            &plugins,
            &names(&["offered_plugin"]),
        );
        assert_eq!(config.known(), &names(&["offered_plugin"]));
        assert!(!config.enabled().contains("offered_plugin"));
        assert!(config.enabled().contains("late_plugin"));
        assert!(config.effective(&plugins).contains("late_plugin"));
        assert!(!config.effective(&plugins).contains("offered_plugin"));

        config.save_displayed(&names(&["hermes-telegram"]), &plugins, &BTreeSet::new());
        assert!(!config.effective(&plugins).contains("offered_plugin"));
        let rows = config.editor_rows(&plugins);
        assert!(
            rows.iter()
                .find(|row| row.name == "late_plugin")
                .is_some_and(|row| row.enabled)
        );
        assert!(
            rows.iter()
                .find(|row| row.name == "offered_plugin")
                .is_some_and(|row| !row.enabled)
        );
    }

    #[test]
    fn default_off_plugins_are_never_auto_enabled_but_keep_explicit_selection() {
        let plugins = names(&[
            "spotify",
            "discord",
            "discord_admin",
            "video",
            "video_gen",
            "x_search",
            "a2a",
            "kanban",
            "homeassistant",
        ]);
        let mut config = PluginToolsetConfig::default();
        let effective = config.effective(&plugins);
        assert!(effective.contains("homeassistant"));
        for plugin in [
            "spotify",
            "discord",
            "discord_admin",
            "video",
            "video_gen",
            "x_search",
            "a2a",
            "kanban",
        ] {
            assert!(!effective.contains(plugin), "{plugin}");
        }
        let explicit = PluginToolsetConfig::from_saved(names(&["spotify"]), BTreeSet::new());
        assert!(explicit.effective(&plugins).contains("spotify"));

        config.save_displayed(&names(&["discord"]), &plugins, &names(&["discord"]));
        assert!(config.effective(&plugins).contains("discord"));
        assert!(!config.effective(&plugins).contains("video"));
    }

    #[test]
    fn save_preserves_selected_discovered_but_unoffered_plugins() {
        let plugins = names(&["homeassistant"]);
        let mut config = PluginToolsetConfig::default();
        config.save_displayed(&names(&["homeassistant"]), &plugins, &BTreeSet::new());
        assert!(config.enabled().contains("homeassistant"));
        assert!(config.effective(&plugins).contains("homeassistant"));
        assert!(!config.known().contains("homeassistant"));
    }

    #[test]
    fn reopened_editor_uses_runtime_state_for_unoffered_plugins() {
        let displayed_at_open = BTreeSet::new();
        let discovered_at_save = names(&["web", "homeassistant"]);
        let mut config = PluginToolsetConfig::default();
        config.save_displayed(&names(&["web"]), &discovered_at_save, &displayed_at_open);
        let rows = config.editor_rows(&discovered_at_save);
        assert_eq!(
            rows,
            vec![
                ToolsetEditorRow {
                    name: "homeassistant".to_owned(),
                    enabled: true,
                },
                ToolsetEditorRow {
                    name: "web".to_owned(),
                    enabled: true,
                },
            ]
        );
        let displayed = rows
            .iter()
            .map(|row| row.name.clone())
            .collect::<BTreeSet<_>>();
        let enabled = rows
            .iter()
            .filter(|row| row.enabled)
            .map(|row| row.name.clone())
            .chain(std::iter::once("file".to_owned()))
            .collect::<BTreeSet<_>>();
        config.save_displayed(&enabled, &discovered_at_save, &displayed);
        assert!(
            config
                .effective(&discovered_at_save)
                .contains("homeassistant")
        );
    }

    #[test]
    fn connected_chat_keeps_only_its_own_services_after_reload_until_disconnect() {
        let activation = PluginActivation::default();
        let engine = activation.services();
        let mut chat = ChatPluginAdapter::new(&activation);
        assert_eq!(chat.connect(true), Ok(true));
        for expected in 1..=3 {
            activation.unload();
            assert_eq!(chat.send(), Ok(expected));
            assert_eq!(engine.use_state(), Err(PluginServiceError::Disposed));
        }
        chat.disconnect(|services| services.use_state().map(|_| ()))
            .unwrap();
        assert_eq!(chat.send(), Err(PluginServiceError::Disposed));
    }

    #[test]
    fn never_connected_failed_connect_and_hung_teardown_release_transport_services() {
        for case in ["never connected", "failed connect", "hung disconnect"] {
            let activation = PluginActivation::default();
            let mut chat = ChatPluginAdapter::new(&activation);
            if case != "never connected" {
                assert_eq!(
                    chat.connect(case == "hung disconnect"),
                    Ok(case == "hung disconnect")
                );
            }
            activation.unload();
            if case == "hung disconnect" {
                assert_eq!(chat.send(), Ok(1));
                chat.let_go();
            }
            assert_eq!(chat.send(), Err(PluginServiceError::Disposed), "{case}");
        }
    }

    /// A valid 1x1 GIF89a whose global palette entry zero is blue.
    fn blue_gif() -> Vec<u8> {
        vec![
            b'G', b'I', b'F', b'8', b'9', b'a', 1, 0, 1, 0, 0x80, 0, 0, 0, 0, 255, 0, 0, 0, 0x2c,
            0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 0x01, 0, 0x3b,
        ]
    }

    #[test]
    fn xai_gif_becomes_real_png_and_other_routes_keep_the_original() {
        let encoded = format!("data:image/gif;base64,{}", encode_base64(&blue_gif()));
        let prepared = prepare_inline_image_for_issuer(&encoded, "xai_responses").unwrap();
        assert!(prepared.starts_with("data:image/png;base64,"));
        let payload = prepared.split_once(',').unwrap().1;
        let png = decode_base64(payload).unwrap();
        assert_png_is_blue_one_by_one(&png);
        assert_eq!(
            prepare_inline_image_for_issuer(&encoded, "codex_backend").unwrap(),
            encoded
        );
        assert_eq!(
            prepare_inline_image_for_issuer("https://example.invalid/frame.gif", "xai_responses")
                .unwrap(),
            "https://example.invalid/frame.gif"
        );
    }

    fn assert_png_is_blue_one_by_one(png: &[u8]) {
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        let mut position = 8;
        let mut idat = None;
        while position < png.len() {
            let length =
                u32::from_be_bytes(png[position..position + 4].try_into().unwrap()) as usize;
            let kind = &png[position + 4..position + 8];
            let data_end = position + 8 + length;
            let data = &png[position + 8..data_end];
            let expected_crc = u32::from_be_bytes(png[data_end..data_end + 4].try_into().unwrap());
            assert_eq!(crc32(&png[position + 4..data_end]), expected_crc);
            if kind == b"IHDR" {
                assert_eq!(data, &[0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0]);
            } else if kind == b"IDAT" {
                idat = Some(data);
            }
            position = data_end + 4;
        }
        let zlib = idat.unwrap();
        assert_eq!(&zlib[..2], &[0x78, 0x01]);
        assert_eq!(zlib[2], 1);
        assert_eq!(u16::from_le_bytes([zlib[3], zlib[4]]), 5);
        assert_eq!(u16::from_le_bytes([zlib[5], zlib[6]]), !5_u16);
        assert_eq!(&zlib[7..12], &[0, 0, 0, 255, 255]);
        let adler_offset = zlib.len() - 4;
        assert_eq!(
            u32::from_be_bytes(zlib[adler_offset..].try_into().unwrap()),
            adler32(&zlib[7..12])
        );
    }

    #[test]
    fn corrupt_gif_headers_and_lzw_streams_fail_without_panics() {
        let mut malformed = Vec::new();
        for byte in 0..=255 {
            malformed.extend(gif_to_png(&[byte, 0, 1, 2]));
        }
        let truncated = blue_gif();
        let complete_frame_len = truncated.len().saturating_sub(1);
        for length in 0..complete_frame_len {
            malformed.extend(gif_to_png(&truncated[..length]));
        }
        assert!(gif_to_png(&truncated).is_ok());
        let mut bad_code_size = blue_gif();
        bad_code_size[29] = 9;
        malformed.extend(gif_to_png(&bad_code_size));
        let mut bad_header = blue_gif();
        bad_header[0] = b'X';
        malformed.extend(gif_to_png(&bad_header));
        assert_eq!(malformed, [] as [Vec<u8>; 0]);

        for url in [
            "data:image/gif;base64,*",
            "data:image/gif;base64,A",
            "data:image/gif;base64,AA=A",
            "data:image/gif;base64,AB==",
            "data:image/gif,not-base64",
        ] {
            assert!(
                prepare_inline_image_for_issuer(url, "xai_responses").is_err(),
                "{url}"
            );
        }
    }

    #[test]
    fn a_transparent_composed_frame_is_flattened_and_an_opaque_one_is_kept() {
        // Opaque frames pass through byte for byte.
        let opaque = vec![0, 0, 255, 255];
        assert_eq!(
            flatten_transparent_frame(&opaque, 1, 1).unwrap(),
            vec![0, 0, 255, 255]
        );
        // A transparent canvas pixel is composited onto the chosen backdrop
        // and re-expanded to the RGBA layout the PNG encoder writes.
        let transparent = vec![10, 20, 30, 0];
        let flattened = flatten_transparent_frame(&transparent, 1, 1).unwrap();
        assert_eq!(flattened.len(), 4);
        assert_eq!(flattened[3], 255);
    }

    #[test]
    fn long_non_gif_headers_pass_through_and_comma_less_gifs_are_rejected() {
        for media_type in ["png", "jpeg", "webp"] {
            let parameter = "x".repeat(200);
            let url = format!("data:image/{media_type};charset={parameter},AAAA");
            assert_eq!(
                prepare_inline_image_for_issuer(&url, "xai_responses").unwrap(),
                url
            );
        }
        for url in [
            "data:image/gif",
            "data:image/gif;base64",
            "DATA:IMAGE/GIF;base64",
        ] {
            assert_eq!(
                prepare_inline_image_for_issuer(url, "xai_responses"),
                Err(ImagePrepError::NotGifDataUrl),
                "{url}"
            );
        }
        let long_gif_header = format!("data:image/gif;charset={},AAAA", "x".repeat(200));
        assert_eq!(
            prepare_inline_image_for_issuer(&long_gif_header, "xai_responses"),
            Err(ImagePrepError::NotGifDataUrl)
        );
    }

    #[test]
    fn base64_roundtrip_and_padding_are_canonical() {
        for bytes in [vec![], vec![0], vec![0, 1], vec![0, 1, 2], blue_gif()] {
            let encoded = encode_base64(&bytes);
            assert_eq!(decode_base64(&encoded).unwrap(), bytes);
        }
        for invalid in ["A", "AAA", "AA=A", "A===", "AA==AAAA", "AB==", "AAB="] {
            assert!(decode_base64(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn comments_and_blank_lines_never_hide_a_heap_opt_out() {
        let config = read_desktop_launch_config(concat!(
            "desktop:\n",
            "# memory before the section keys\n",
            "  electron_flags: # memory\n",
            "\n",
            "    # use the runtime default\n",
            "    - --disable-gpu\n",
            "    - \"--js-flags=--heap-growing-percent=0\"  # off\n",
            "  # another list must not be consumed\n",
            "  extra_args:\n",
            "    - --not-an-electron-flag\n",
            "  renderer_max_old_space_mb: 2048\n"
        ));
        assert_eq!(
            config.electron_flags,
            [
                "--disable-gpu".to_owned(),
                "--js-flags=--heap-growing-percent=0".to_owned(),
            ]
        );
        assert_eq!(config.renderer_max_old_space_mb, Some(2048));
        let flags = plan_renderer_js_flags(&config, &[]);
        assert_eq!(
            flags,
            [
                "--heap-growing-percent=0".to_owned(),
                "--max-old-space-size=2048".to_owned(),
            ]
        );
    }

    #[test]
    fn zero_heap_mb_and_zero_two_token_flags_are_handled() {
        let config = read_desktop_launch_config("desktop:\n  renderer_max_old_space_mb: 0\n");
        assert_eq!(config.renderer_max_old_space_mb, None);
        let explicit = DesktopLaunchConfig {
            renderer_max_old_space_mb: Some(0),
            ..DesktopLaunchConfig::default()
        };
        assert_eq!(
            plan_renderer_js_flags(&explicit, &[]),
            [DEFAULT_HEAP_GROWING_FLAG]
        );
        let configured =
            read_desktop_launch_config("desktop:\n  renderer_max_old_space_mb: 1024\n");
        assert_eq!(configured.renderer_max_old_space_mb, Some(1024));
        assert_eq!(
            plan_renderer_js_flags(&configured, &[]),
            [
                DEFAULT_HEAP_GROWING_FLAG.to_owned(),
                "--max-old-space-size=1024".to_owned(),
            ]
        );
    }

    #[test]
    fn two_token_js_flags_arguments_suppress_the_default() {
        for switch in ["--js-flags", "-js-flags"] {
            let arguments = vec![switch.to_owned(), "--heap-growing-percent=0".to_owned()];
            assert_eq!(
                plan_renderer_js_flags(&DesktopLaunchConfig::default(), &arguments),
                ["--heap-growing-percent=0"]
            );
            let config = DesktopLaunchConfig {
                electron_flags: arguments,
                ..DesktopLaunchConfig::default()
            };
            assert_eq!(
                plan_renderer_js_flags(&config, &[]),
                ["--heap-growing-percent=0"]
            );
        }
        let extra = vec![
            "--js-flags".to_owned(),
            "--max-old-space-size=768".to_owned(),
        ];
        assert_eq!(
            plan_renderer_js_flags(&DesktopLaunchConfig::default(), &extra),
            [
                "--max-old-space-size=768".to_owned(),
                DEFAULT_HEAP_GROWING_FLAG.to_owned(),
            ]
        );
    }

    #[test]
    fn desktop_section_header_is_anchored_and_ssh_path_comes_from_desktop() {
        let config = read_desktop_launch_config(concat!(
            "desktop: # main\n",
            "  electron_flags: [--disable-gpu]\n",
            "  ssh_path: /desktop/bin/ssh\n",
            "terminal:\n",
            "  ssh_path: /terminal/bin/ssh\n"
        ));
        assert_eq!(config.electron_flags, ["--disable-gpu"]);
        assert_eq!(
            config.terminal_ssh_path.as_deref(),
            Some("/desktop/bin/ssh")
        );

        for nested in [
            concat!(
                "other:\n",
                "  desktop:\n",
                "    electron_flags: [--nested]\n",
                "    ssh_path: /nested/bin/ssh\n"
            ),
            concat!(
                "other:\n",
                "  ssh_path: /other/bin/ssh\n",
                "  desktop:not-a-section\n",
                "desktop:\n",
                "  electron_flags: [--ok]\n",
                "  portal:\n",
                "    desktop:\n",
                "      ssh_path: /deep/wrong\n"
            ),
        ] {
            let parsed = read_desktop_launch_config(nested);
            assert!(
                parsed
                    .terminal_ssh_path
                    .as_deref()
                    .is_none_or(|path| path != "/nested/bin/ssh" && path != "/deep/wrong"),
                "{nested}"
            );
        }
        let nested_only = read_desktop_launch_config(concat!(
            "other:\n",
            "  desktop:\n",
            "    electron_flags: [--nested]\n",
            "    ssh_path: /nested/bin/ssh\n"
        ));
        assert_eq!(nested_only.electron_flags, [] as [String; 0]);
        assert_eq!(nested_only.terminal_ssh_path, None);
    }

    #[test]
    fn hashes_inside_quotes_or_words_are_values_not_comments() {
        let config = read_desktop_launch_config(concat!(
            "desktop:\n",
            "  electron_flags:\n",
            "    - \"--user-agent=a #b\" # ua\n",
            "    - --foo=a#b\n"
        ));
        assert_eq!(config.electron_flags, ["--user-agent=a #b", "--foo=a#b"]);
        assert_eq!(
            read_desktop_launch_config("desktop:\n  electron_flags: --foo=a#b # note\n")
                .electron_flags,
            ["--foo=a#b"]
        );
    }

    #[test]
    fn apostrophes_and_escaped_quotes_keep_values_while_comments_are_stripped() {
        let config = read_desktop_launch_config(concat!(
            "desktop:\n",
            "  electron_flags: [--user-agent=O'Brien, --js-flags=--heap-growing-percent=0] # memory\n",
            "  ssh_path: C:\\Work\\O'Brien\\ssh.exe # note\n",
            "terminal:\n",
            "  ssh_path: /ignored/terminal/ssh\n"
        ));
        assert_eq!(
            config.electron_flags,
            [
                "--user-agent=O'Brien".to_owned(),
                "--js-flags=--heap-growing-percent=0".to_owned(),
            ]
        );
        assert_eq!(
            config.terminal_ssh_path.as_deref(),
            Some("C:\\Work\\O'Brien\\ssh.exe")
        );

        let quoted_commas = read_desktop_launch_config(concat!(
            "desktop:\n",
            "  electron_flags: [\"--user-agent=a,b\", '--js-flags=--x=1,--y=2'] # quoted\n"
        ));
        assert_eq!(
            quoted_commas.electron_flags,
            ["--user-agent=a,b", "--js-flags=--x=1,--y=2"]
        );

        let plain = read_desktop_launch_config(
            "desktop:\n  electron_flags: --user-agent=O'Brien # replacement\n",
        );
        assert_eq!(plain.electron_flags, ["--user-agent=O'Brien"]);
        let quoted = read_desktop_launch_config(concat!(
            "desktop:\n",
            "  electron_flags:\n",
            "    - \"--user-agent=Team \\\"Alpha #1\\\"\" # ua\n",
            "    - '--user-agent=it''s #1' # ua\n"
        ));
        assert_eq!(
            quoted.electron_flags,
            [
                "--user-agent=Team \\\"Alpha #1\\\"".to_owned(),
                "--user-agent=it''s #1".to_owned(),
            ]
        );
    }

    #[test]
    fn double_quoted_paths_unescape_without_reading_other_sections_as_desktop() {
        let config = read_desktop_launch_config(concat!(
            "desktop:\n",
            "  renderer_accessibility: \"off\" # perf\n",
            "  ssh_path: \"C:\\\\Git\\\\usr\\\\bin\\\\ssh.exe\" # escaped\n",
            "terminal:\n",
            "  ssh_path: \"C:\\\\ignored\\\\terminal\\\\ssh.exe\"\n"
        ));
        assert_eq!(config.renderer_accessibility, Some(false));
        assert_eq!(
            config.terminal_ssh_path.as_deref(),
            Some("C:\\Git\\usr\\bin\\ssh.exe")
        );
        assert_eq!(config.electron_flags, [] as [String; 0]);
        let terminal_only = read_desktop_launch_config("terminal:\n  ssh_path: C:\\x.exe\n");
        assert_eq!(terminal_only.electron_flags, [] as [String; 0]);
        assert_eq!(terminal_only.terminal_ssh_path, None);
    }

    #[test]
    fn accessibility_accepts_disabled_and_enabled_and_windows_paths_keep_single_backslashes() {
        for (raw, expected) in [("disabled", Some(false)), ("enabled", Some(true))] {
            let config =
                read_desktop_launch_config(&format!("desktop:\n  renderer_accessibility: {raw}\n"));
            assert_eq!(config.renderer_accessibility, expected, "{raw}");
        }
        for yaml_path in [
            "  ssh_path: \"C:\\\\Data\\\\me\\\\ssh.exe\"\n",
            "  ssh_path: \"C:\\Data\\me\\ssh.exe\"\n",
        ] {
            let config = read_desktop_launch_config(&format!("desktop:\n{yaml_path}"));
            assert_eq!(
                config.terminal_ssh_path.as_deref(),
                Some("C:\\Data\\me\\ssh.exe"),
                "{yaml_path}"
            );
        }
        let quoted = read_desktop_launch_config(
            r#"desktop:
  ssh_path: "C:\\a\"b\\c"
"#,
        );
        assert_eq!(quoted.terminal_ssh_path.as_deref(), Some(r#"C:\a"b\c"#));
    }

    #[test]
    fn one_dash_and_underscore_heap_flags_suppress_the_default_verbatim() {
        for (argument, expected) in [
            (
                "--js-flags=-heap-growing-percent=0",
                "-heap-growing-percent=0",
            ),
            (
                "--js-flags=--heap_growing_percent=0",
                "--heap_growing_percent=0",
            ),
            (
                "--js-flags=-heap_growing_percent=0",
                "-heap_growing_percent=0",
            ),
        ] {
            let config = read_desktop_launch_config(&format!(
                "desktop:\n  electron_flags: [\"{argument}\"]\n"
            ));
            assert_eq!(plan_renderer_js_flags(&config, &[]), [expected]);
            assert_eq!(
                plan_renderer_js_flags(&DesktopLaunchConfig::default(), &[argument.to_owned()]),
                [expected]
            );
        }
        assert_eq!(
            plan_renderer_js_flags(&DesktopLaunchConfig::default(), &[]),
            [DEFAULT_HEAP_GROWING_FLAG]
        );
    }
}
