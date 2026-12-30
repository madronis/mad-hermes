#![forbid(unsafe_code)]
#![allow(
    clippy::collapsible_if,
    clippy::manual_let_else,
    clippy::map_unwrap_or,
    clippy::needless_pass_by_value,
    clippy::option_if_let_else,
    clippy::redundant_closure_for_method_calls,
    clippy::similar_names
)]

//! MCP tool isolation, root-union schema lifting, OAuth callback binding,
//! screenshot retention, and bounded web/error handling.
//!
//! The helpers here are deliberately pure: they model the deterministic parts
//! of the MCP listing guard, the provider-facing schema sanitizer, OAuth
//! callback admission, failed-call rendering, and provider error
//! classification. Network I/O and process management stay in their owning
//! layers.
//!
//! Security invariants:
//!
//! * a malformed tool costs only that tool, never the server's whole catalog;
//! * a schema that only lacks `"type": "object"` is completed, never trusted
//!   blindly;
//! * an OAuth callback is admitted only when its state matches this login,
//!   compared in constant time, and secrets never reach `Debug`;
//! * failed MCP calls retain screenshots as bounded `MEDIA:` paths beside the
//!   error, never inside the bounded error text;
//! * every keyed Firecrawl request carries a per-request deadline well below
//!   the tool dispatch deadline.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::Duration;

use hermes_core::ImageInput;
use hermes_security::{Redactor, ToolImageStore};
use serde_json::{Map, Value};

/// MCP JSON-RPC method whose result carries a tool catalog.
pub const TOOLS_LIST_METHOD: &str = "tools/list";

/// MCP JSON-RPC method names that carry the negotiated protocol version.
pub const HANDSHAKE_METHODS: &[&str] = &["initialize", "server/discover"];

/// Protocol version used when a peer has not announced one yet.
pub const DEFAULT_MCP_PROTOCOL_VERSION: &str = "2025-11-25";

/// First protocol version that accepts an untyped `outputSchema`.
pub const UNTYPED_OUTPUT_SCHEMA_VERSION: &str = "2026-07-28";

/// Maximum number of outbound JSON-RPC request ids remembered by the listing
/// guard. A response retires its id, so this only grows when a peer never
/// answers.
pub const MAX_PENDING_TOOL_REQUESTS: usize = 4_096;

/// Maximum number of schema nesting levels walked while lifting a root union.
pub const MAX_SCHEMA_DEPTH: usize = 64;

/// Maximum number of local `$ref` hops followed for one schema node.
pub const MAX_SCHEMA_REF_HOPS: usize = 32;

/// Maximum number of rewrite passes applied to one schema node.
pub const MAX_SCHEMA_REWRITE_PASSES: usize = 8;

/// Maximum length of a tool name retained in a status row.
pub const MAX_TOOL_NAME_BYTES: usize = 256;

/// Maximum length of a dropped-tool reason retained in a status row.
pub const MAX_TOOL_REASON_BYTES: usize = 1_024;

/// Hard cap on MCP result text, in characters, before middle truncation.
pub const MCP_RESULT_CAP_CHARS: usize = 32_768;

/// Maximum number of content blocks inspected in one MCP result.
pub const MAX_MCP_CONTENT_BLOCKS: usize = 1_024;

/// Maximum OAuth redirect query length accepted from a paste or listener.
pub const MAX_OAUTH_QUERY_BYTES: usize = 8_192;

/// Maximum number of query parameters accepted in one OAuth redirect.
pub const MAX_OAUTH_QUERY_PARAMETERS: usize = 64;

/// Loopback OAuth callback status for an admitted redirect.
pub const OAUTH_CALLBACK_ACCEPTED_STATUS: u16 = 200;

/// Loopback OAuth callback status for a foreign or malformed redirect.
pub const OAUTH_CALLBACK_REJECTED_STATUS: u16 = 400;

/// Loopback OAuth callback status for a redirect after the flow completed.
pub const OAUTH_CALLBACK_CONFLICT_STATUS: u16 = 409;

/// Words a user may paste to abandon an interactive OAuth login.
pub const OAUTH_SKIP_TOKENS: &[&str] = &["skip", "cancel", "s", "n", "no", "q", "quit"];

/// Per-request deadline for every Firecrawl client mode, in seconds.
///
/// The keyless client already used this bound; the keyed and self-hosted SDK
/// clients previously defaulted to no timeout, so a socket that accepted and
/// then stalled held a web tool until the 420 second dispatch deadline.
pub const FIRECRAWL_REQUEST_TIMEOUT_SECONDS: u64 = 60;

/// Per-request Firecrawl deadline as a `Duration`.
pub const FIRECRAWL_REQUEST_TIMEOUT: Duration =
    Duration::from_secs(FIRECRAWL_REQUEST_TIMEOUT_SECONDS);

/// Whole-tool dispatch deadline that a keyed Firecrawl call must stay inside.
pub const TOOL_DISPATCH_DEADLINE: Duration = Duration::from_secs(420);

/// Why one tool was removed from a `tools/list` page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DroppedTool {
    /// Tool name, or a positional placeholder when the tool had no usable name.
    pub name: String,
    /// Short schema-validation reason safe to surface in a status row.
    pub reason: String,
}

impl DroppedTool {
    fn new(name: String, reason: String) -> Self {
        let name = bounded_utf8(&name, MAX_TOOL_NAME_BYTES);
        let reason = bounded_utf8(&reason, MAX_TOOL_REASON_BYTES);
        Self { name, reason }
    }
}

/// Status fields a server reports for a tool listing that dropped invalid
/// definitions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct McpToolListingStatus {
    /// Number of tools retained for the model.
    pub tool_count: usize,
    /// Names of offered tools discarded by the listing guard.
    pub dropped_tools: Vec<String>,
}

/// Per-server tool-listing guard.
///
/// It records the negotiated protocol version from a handshake and isolates
/// each `tools/list` page independently. A custom JSON-RPC method whose result
/// happens to carry a `tools` key is never inspected: only the response whose
/// request method is exactly [`TOOLS_LIST_METHOD`] is touched.
#[derive(Debug, Clone)]
pub struct McpToolListingGuard {
    server_name: String,
    announced_version: Option<String>,
    reported: BTreeSet<(String, String)>,
    last_dropped: BTreeSet<String>,
}

impl McpToolListingGuard {
    /// Build a guard for one MCP server.
    #[must_use]
    pub fn new(server_name: impl Into<String>) -> Self {
        Self {
            server_name: bounded_utf8(&server_name.into(), MAX_TOOL_NAME_BYTES),
            announced_version: None,
            reported: BTreeSet::new(),
            last_dropped: BTreeSet::new(),
        }
    }

    /// Server name used in diagnostics.
    #[must_use]
    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    /// Record the `protocolVersion` a handshake result announced.
    pub fn observe_handshake_result(&mut self, result: &Value) -> bool {
        let Some(version) = result.get("protocolVersion").and_then(Value::as_str) else {
            return false;
        };
        let version = bounded_utf8(version, MAX_TOOL_NAME_BYTES);
        if version.is_empty() {
            return false;
        }
        self.announced_version = Some(version);
        true
    }

    /// Guard one JSON-RPC response, but only when it answers `tools/list`.
    ///
    /// Returns the tools dropped from this page. Any other method is left
    /// byte-identical, so a custom extension result is never mistaken for a
    /// catalog page.
    pub fn guard_response(
        &mut self,
        request_method: &str,
        result: &mut Value,
        negotiated_version: Option<&str>,
    ) -> Vec<DroppedTool> {
        if HANDSHAKE_METHODS.contains(&request_method) {
            self.observe_handshake_result(result);
            return Vec::new();
        }
        if request_method != TOOLS_LIST_METHOD {
            return Vec::new();
        }
        self.guard_tools_page(result, negotiated_version)
    }

    /// Guard one `tools/list` result page and return its dropped tools.
    pub fn guard_tools_page(
        &mut self,
        page: &mut Value,
        negotiated_version: Option<&str>,
    ) -> Vec<DroppedTool> {
        let version = negotiated_version
            .filter(|version| !version.is_empty())
            .or(self.announced_version.as_deref())
            .unwrap_or(DEFAULT_MCP_PROTOCOL_VERSION)
            .to_owned();
        let dropped = drop_invalid_tools(page, &version);
        self.last_dropped = dropped.iter().map(|tool| tool.name.clone()).collect();
        for tool in &dropped {
            let first_time = self
                .reported
                .insert((tool.name.clone(), tool.reason.clone()));
            if first_time {
                tracing::warn!(
                    server = %self.server_name,
                    tool = %tool.name,
                    version = %version,
                    reason = %tool.reason,
                    "dropping a tool whose definition fails MCP wire validation; the server's other tools remain available"
                );
            } else {
                tracing::debug!(
                    server = %self.server_name,
                    tool = %tool.name,
                    version = %version,
                    "tool-listing guard skipped the same invalid tool again"
                );
            }
        }
        dropped
    }

    /// Names dropped from the most recent `tools/list` page.
    #[must_use]
    pub fn dropped_tool_names(&self) -> Vec<String> {
        self.last_dropped.iter().cloned().collect()
    }

    /// Whether a name was dropped from the most recent `tools/list` page.
    #[must_use]
    pub fn was_dropped(&self, name: &str) -> bool {
        self.last_dropped.contains(name)
    }
}

/// Remove tools that fail the negotiated protocol's wire shape.
///
/// Each tool is validated alone. A tool whose only defect is a missing
/// `"type"` at the root of its input or output schema is completed and kept.
/// All other invalid tools are removed, and the page's `tools` array is
/// replaced only when at least one tool was dropped.
#[must_use]
pub fn drop_invalid_tools(result: &mut Value, version: &str) -> Vec<DroppedTool> {
    let Some(page) = result.as_object_mut() else {
        return Vec::new();
    };
    let Some(tools) = page.get("tools").and_then(Value::as_array).cloned() else {
        return Vec::new();
    };

    let mut kept = Vec::with_capacity(tools.len());
    let mut dropped = Vec::new();
    for (index, tool) in tools.into_iter().enumerate() {
        let mut candidate = tool;
        if tool_rejection(&candidate, version).is_some()
            && !repair_missing_schema_types(&mut candidate, version)
        {
            let label = candidate
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .map_or_else(|| format!("<tools[{index}]>"), str::to_owned);
            let reason = tool_rejection(&candidate, version)
                .unwrap_or_else(|| "invalid tool definition".to_owned());
            dropped.push(DroppedTool::new(label, reason));
            continue;
        }
        if let Some(reason) = tool_rejection(&candidate, version) {
            let label = candidate
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .map_or_else(|| format!("<tools[{index}]>"), str::to_owned);
            dropped.push(DroppedTool::new(label, reason));
            continue;
        }
        kept.push(candidate);
    }

    if !dropped.is_empty() {
        page.insert("tools".to_owned(), Value::Array(kept));
    }
    dropped
}

/// Validate one tool definition against the wire shape the Rust port models.
///
/// This is intentionally structural and bounded: object identity, a usable
/// name, object schemas, an array `icons` field, and a root `type` unless the
/// negotiated version accepts an untyped output schema. It never executes or
/// resolves remote references.
fn tool_rejection(tool: &Value, version: &str) -> Option<String> {
    let Some(object) = tool.as_object() else {
        return Some("tool must be a JSON object".to_owned());
    };

    match object.get("name") {
        Some(Value::String(name)) if !name.is_empty() => {}
        Some(Value::String(_)) | None => return Some("name: field required".to_owned()),
        Some(_) => return Some("name: must be a string".to_owned()),
    }

    if object
        .get("description")
        .is_some_and(|description| !description.is_string())
    {
        return Some("description: must be a string".to_owned());
    }
    if object.get("icons").is_some_and(|icons| !icons.is_array()) {
        return Some("icons: must be a list".to_owned());
    }

    let Some(input_schema) = object.get("inputSchema") else {
        return Some("inputSchema: field required".to_owned());
    };
    if !input_schema.is_object() {
        return Some("inputSchema: must be an object".to_owned());
    }
    if input_schema.get("type").is_none() {
        return Some("inputSchema.type: field required".to_owned());
    }
    if input_schema
        .get("type")
        .is_some_and(|schema_type| !schema_type.is_string())
    {
        return Some("inputSchema.type: must be a string".to_owned());
    }
    if input_schema
        .get("properties")
        .is_some_and(|properties| !properties.is_object())
    {
        return Some("inputSchema.properties: must be an object".to_owned());
    }
    if input_schema
        .get("required")
        .is_some_and(|required| !required.is_array())
    {
        return Some("inputSchema.required: must be a list".to_owned());
    }

    if let Some(output_schema) = object.get("outputSchema") {
        if !output_schema.is_object() {
            return Some("outputSchema: must be an object".to_owned());
        }
        if !version_accepts_untyped_output_schema(version) && output_schema.get("type").is_none() {
            return Some("outputSchema.type: field required".to_owned());
        }
        if output_schema
            .get("type")
            .is_some_and(|schema_type| !schema_type.is_string())
        {
            return Some("outputSchema.type: must be a string".to_owned());
        }
    }

    None
}

/// Fill only the missing root schema types when doing so resolves every error.
///
/// Returns `true` when the tool was repaired. A tool that has any other defect
/// is left untouched and will be dropped by the caller.
fn repair_missing_schema_types(tool: &mut Value, version: &str) -> bool {
    let Some(object) = tool.as_object() else {
        return false;
    };
    let mut repaired = object.clone();
    let mut changed = false;

    for key in ["inputSchema", "outputSchema"] {
        let needs_type = repaired
            .get(key)
            .and_then(Value::as_object)
            .is_some_and(|schema| schema.get("type").is_none());
        let allowed = key == "inputSchema" || !version_accepts_untyped_output_schema(version);
        if needs_type && allowed {
            if let Some(schema) = repaired.get_mut(key).and_then(Value::as_object_mut) {
                schema.insert("type".to_owned(), Value::String("object".to_owned()));
                changed = true;
            }
        }
    }

    if !changed {
        return false;
    }
    let candidate = Value::Object(repaired);
    if tool_rejection(&candidate, version).is_some() {
        return false;
    }
    *tool = candidate;
    true
}

/// Whether a protocol version accepts an `outputSchema` without a root type.
fn version_accepts_untyped_output_schema(version: &str) -> bool {
    version >= UNTYPED_OUTPUT_SCHEMA_VERSION
}

fn bounded_utf8(value: &str, max_bytes: usize) -> String {
    let end = value.len().min(max_bytes);
    let end = value.floor_char_boundary(end);
    value.get(..end).map_or_else(String::new, str::to_owned)
}

// ---------------------------------------------------------------------------
// Root-union schema lifting
// ---------------------------------------------------------------------------

const ROOT_COMBINATORS: [&str; 3] = ["allOf", "anyOf", "oneOf"];

/// Sanitize one property key to provider-safe `[A-Za-z0-9_]`.
///
/// Empty keys become `arg`; a leading digit is prefixed with `_` so the key is
/// always a safe JSON object member for strict providers.
#[must_use]
pub fn sanitize_property_key(name: &str) -> String {
    let mut out = String::with_capacity(name.len().min(256));
    for character in name.chars().take(MAX_TOOL_NAME_BYTES) {
        if character.is_ascii_alphanumeric() || character == '_' {
            out.push(character);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("arg");
    }
    if out.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        out.insert(0, '_');
    }
    out
}

/// Arguments collected from one schema node and its nested combinators.
#[derive(Debug, Clone, Default)]
struct CollectedArguments {
    variants: BTreeMap<String, Vec<Value>>,
    required: Vec<String>,
    sets: Vec<String>,
}

fn push_unique_string(values: &mut Vec<String>, value: String) {
    if !values.contains(&value) {
        values.push(value);
    }
}

fn push_unique_value(values: &mut Vec<Value>, value: Value) {
    if !values.contains(&value) {
        values.push(value);
    }
}

/// Return a single-value `enum` as the equivalent `const`.
fn as_const(schema: &Value) -> Value {
    let Some(object) = schema.as_object() else {
        return schema.clone();
    };
    let Some(enum_values) = object.get("enum").and_then(Value::as_array) else {
        return schema.clone();
    };
    if enum_values.len() != 1 || object.contains_key("const") {
        return schema.clone();
    }
    let mut converted = object.clone();
    converted.remove("enum");
    if let Some(value) = enum_values.first() {
        converted.insert("const".to_owned(), value.clone());
    }
    Value::Object(converted)
}

/// Union keys whose same-typed `const` branches collapse to one `enum`.
const UNION_KEYS: [&str; 2] = ["anyOf", "oneOf"];

/// Outer-union metadata copied onto a collapsed replacement where absent.
const UNION_META_KEYS: [&str; 4] = ["title", "description", "default", "examples"];

/// Primitive JSON-Schema type of a pure `const` branch (a declared `type`, if any,
/// must match; only `title`/`description` may accompany it), else `None`.
fn const_branch_type(branch: &Value) -> Option<&'static str> {
    let object = branch.as_object()?;
    let value = object.get("const")?;
    if object
        .keys()
        .any(|key| !matches!(key.as_str(), "const" | "type" | "title" | "description"))
    {
        return None;
    }
    let json_type = match value {
        Value::Bool(_) => "boolean",
        Value::Number(number) => {
            if number.is_i64() || number.is_u64() {
                "integer"
            } else {
                "number"
            }
        }
        Value::String(_) => "string",
        _ => return None,
    };
    match object.get("type") {
        None | Some(Value::Null) => Some(json_type),
        Some(Value::String(declared)) => (declared == json_type).then_some(json_type),
        _ => None,
    }
}

/// Collapse same-typed `const` branches into one `enum`.
///
/// Only when every non-null branch is a pure `const` of one primitive type
/// (`bool` never merges with `integer`); one `{"type": "null"}` branch is
/// tolerated as `nullable: true`. Branch order is kept, outer metadata is
/// carried, and the input is never mutated.
fn collapse_const_unions(schema: &Value) -> Value {
    let Some(object) = schema.as_object() else {
        return schema.clone();
    };
    for key in UNION_KEYS {
        let Some(variants) = object.get(key).and_then(Value::as_array) else {
            continue;
        };
        if variants.is_empty() {
            continue;
        }
        let null_branches: Vec<&Value> = variants
            .iter()
            .filter(|item| is_null_branch(item) && item.get("const").is_none())
            .collect();
        let const_branches: Vec<&Value> = variants
            .iter()
            .filter(|item| !is_null_branch(item) || item.get("const").is_some())
            .collect();
        if null_branches.len() > 1 || const_branches.is_empty() {
            continue;
        }
        let branch_types: Vec<Option<&'static str>> = const_branches
            .iter()
            .map(|item| const_branch_type(item))
            .collect();
        let Some(kind) = branch_types.first().copied().flatten() else {
            continue;
        };
        if branch_types
            .iter()
            .any(|branch_kind| *branch_kind != Some(kind))
        {
            continue;
        }
        let mut replacement = Map::new();
        replacement.insert("type".to_owned(), Value::String(kind.to_owned()));
        replacement.insert(
            "enum".to_owned(),
            Value::Array(
                const_branches
                    .iter()
                    .map(|item| item.get("const").cloned().unwrap_or(Value::Null))
                    .collect(),
            ),
        );
        if !null_branches.is_empty() || object.get("nullable") == Some(&Value::Bool(true)) {
            replacement.insert("nullable".to_owned(), Value::Bool(true));
        }
        for meta_key in UNION_META_KEYS {
            if let Some(meta) = object.get(meta_key)
                && !replacement.contains_key(meta_key)
            {
                replacement.insert(meta_key.to_owned(), meta.clone());
            }
        }
        let mut converted = object.clone();
        converted.remove(key);
        for (name, value) in replacement {
            converted.insert(name, value);
        }
        return Value::Object(converted);
    }
    schema.clone()
}

fn argument_set(variants: &BTreeMap<String, Vec<Value>>, required: &[String]) -> String {
    let mut parts = Vec::with_capacity(required.len());
    for name in required {
        let Some(schemas) = variants.get(name) else {
            parts.push(name.clone());
            continue;
        };
        let consts: Vec<Value> = schemas.iter().map(as_const).collect();
        let fixed = (consts.len() == 1)
            .then_some(consts.first())
            .flatten()
            .and_then(Value::as_object)
            .and_then(|schema| schema.get("const"));
        match fixed {
            Some(value) => {
                let rendered = serde_json::to_string(value)
                    .unwrap_or_else(|_| Value::String("<unprintable>".to_owned()).to_string());
                parts.push(format!("{name}={rendered}"));
            }
            None => parts.push(name.clone()),
        }
    }
    parts.join(", ")
}

fn is_null_branch(schema: &Value) -> bool {
    let Some(object) = schema.as_object() else {
        return false;
    };
    match object.get("type") {
        Some(Value::String(kind)) => kind == "null",
        Some(Value::Array(kinds)) => {
            !kinds.is_empty() && kinds.iter().all(|kind| kind.as_str() == Some("null"))
        }
        _ => false,
    }
}

fn lookup_local_ref(reference: &str, root: &Value) -> Option<Value> {
    if reference == "#" {
        return Some(root.clone());
    }
    let pointer = reference.strip_prefix("#/")?;
    if pointer.len() > 4_096 || pointer.split('/').count() > MAX_SCHEMA_DEPTH {
        return None;
    }
    let mut current = root;
    for raw_token in pointer.split('/') {
        let token = raw_token.replace("~1", "/").replace("~0", "~");
        current = match token.parse::<usize>() {
            Ok(index) => current.get(index)?,
            Err(_) => current.get(token.as_str())?,
        };
    }
    Some(current.clone())
}

fn resolve_local_schema_ref(schema: &Value, root: &Value) -> Value {
    let mut current = schema.clone();
    let mut seen = BTreeSet::new();
    for _ in 0..MAX_SCHEMA_REF_HOPS {
        let Some(reference) = current.get("$ref").and_then(Value::as_str) else {
            break;
        };
        if !seen.insert(reference.to_owned()) {
            break;
        }
        let Some(target) = lookup_local_ref(reference, root) else {
            break;
        };
        current = target;
    }
    current
}

fn is_root_combinator_ref(reference: &str) -> bool {
    ["#/allOf/", "#/anyOf/", "#/oneOf/"]
        .iter()
        .any(|prefix| reference.starts_with(*prefix))
}

/// Rewrite every object node until `transform` reaches a fixed point, then
/// recurse into its children. The pass cap makes a misbehaving transform
/// finite.
fn rewrite_objects<F>(value: &Value, transform: &F) -> Value
where
    F: Fn(&Value) -> Option<Value>,
{
    let mut current = value.clone();
    for _ in 0..MAX_SCHEMA_REWRITE_PASSES {
        let Some(next) = transform(&current) else {
            break;
        };
        if next == current {
            break;
        }
        current = next;
    }
    match current {
        Value::Object(object) => {
            let mut rewritten = Map::new();
            for (key, child) in &object {
                rewritten.insert(key.clone(), rewrite_objects(child, transform));
            }
            Value::Object(rewritten)
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| rewrite_objects(item, transform))
                .collect(),
        ),
        other => other,
    }
}

/// Read a node with a `$ref` plus its own properties/required as the
/// equivalent `allOf`. The target alone would otherwise win and those
/// arguments would disappear before lifting.
fn ref_as_all_of(node: &Value) -> Option<Value> {
    let object = node.as_object()?;
    let reference = object.get("$ref")?.as_str()?;
    if !object.contains_key("properties") && !object.contains_key("required") {
        return None;
    }
    let mut rest = object.clone();
    rest.remove("$ref");
    let mut parts = rest
        .get("allOf")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    parts.push(Value::Object(Map::from_iter([(
        "$ref".to_owned(),
        Value::String(reference.to_owned()),
    )])));
    rest.insert("allOf".to_owned(), Value::Array(parts));
    Some(Value::Object(rest))
}

fn collect_arguments(node: &Value, root: &Value, depth: usize) -> CollectedArguments {
    if depth > MAX_SCHEMA_DEPTH {
        return CollectedArguments::default();
    }
    let resolved = resolve_local_schema_ref(node, root);
    let Some(object) = resolved.as_object() else {
        return CollectedArguments::default();
    };

    let own = object
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut found: BTreeMap<String, Vec<Value>> = own
        .iter()
        .map(|(name, schema)| (name.clone(), vec![schema.clone()]))
        .collect();
    let mut required: Vec<String> = object
        .get("required")
        .and_then(Value::as_array)
        .map(|names| {
            names
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let mut sets = Vec::new();

    for key in ROOT_COMBINATORS {
        let Some(raw) = object.get(key).and_then(Value::as_array) else {
            continue;
        };
        if raw.is_empty() {
            continue;
        }
        let branches: Vec<CollectedArguments> = raw
            .iter()
            .filter(|branch| !is_null_branch(branch))
            .map(|branch| collect_arguments(branch, root, depth.saturating_add(1)))
            .collect();

        for branch in &branches {
            for (name, schemas) in &branch.variants {
                if own.contains_key(name) {
                    continue;
                }
                let entry = found.entry(name.clone()).or_default();
                for schema in schemas {
                    push_unique_value(entry, schema.clone());
                }
            }
        }

        if key == "allOf" {
            for branch in &branches {
                for name in &branch.required {
                    push_unique_string(&mut required, name.clone());
                }
                for set in &branch.sets {
                    push_unique_string(&mut sets, set.clone());
                }
            }
        } else {
            if let Some(first) = branches.first() {
                for name in &first.required {
                    if branches.iter().all(|branch| branch.required.contains(name)) {
                        push_unique_string(&mut required, name.clone());
                    }
                }
            }
            if !branches.is_empty()
                && branches.iter().all(|branch| !branch.required.is_empty())
                && branches.iter().any(|branch| !branch.variants.is_empty())
            {
                for branch in &branches {
                    push_unique_string(&mut sets, argument_set(&branch.variants, &branch.required));
                }
            }
        }
    }

    CollectedArguments {
        variants: found,
        required,
        sets,
    }
}

fn repoint_into_defs(
    node: &Value,
    source: &Value,
    names: &mut BTreeMap<String, String>,
    defs: &mut Map<String, Value>,
    depth: usize,
) -> Value {
    if depth > MAX_SCHEMA_DEPTH {
        return node.clone();
    }
    if let Some(object) = node.as_object() {
        if let Some(reference) = object
            .get("$ref")
            .and_then(Value::as_str)
            .filter(|reference| is_root_combinator_ref(reference))
        {
            let target = resolve_local_schema_ref(node, source);
            let dangling = target.get("$ref").and_then(Value::as_str) == Some(reference);
            if !dangling {
                let name = if let Some(existing) = names.get(reference).cloned() {
                    existing
                } else {
                    let mut name = sanitize_property_key(
                        &reference.get(2..).unwrap_or(reference).replace('/', "_"),
                    );
                    while defs.contains_key(&name) {
                        name.push('_');
                    }
                    names.insert(reference.to_owned(), name.clone());
                    defs.insert(name.clone(), Value::Object(Map::new()));
                    let rewritten =
                        repoint_into_defs(&target, source, names, defs, depth.saturating_add(1));
                    defs.insert(name.clone(), rewritten);
                    name
                };
                let mut rewritten = Map::new();
                for (key, value) in object {
                    if key == "$ref" {
                        rewritten.insert(key.clone(), Value::String(format!("#/$defs/{name}")));
                    } else {
                        rewritten.insert(
                            key.clone(),
                            repoint_into_defs(value, source, names, defs, depth.saturating_add(1)),
                        );
                    }
                }
                return Value::Object(rewritten);
            }
        }
    }

    match node {
        Value::Object(object) => {
            let mut rewritten = Map::new();
            for (key, value) in object {
                rewritten.insert(
                    key.clone(),
                    repoint_into_defs(value, source, names, defs, depth.saturating_add(1)),
                );
            }
            Value::Object(rewritten)
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| repoint_into_defs(item, source, names, defs, depth.saturating_add(1)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Move every `$ref` into a root combinator (`#/anyOf/0/...`) to a copy under
/// `$defs`, because the root combinator itself is stripped from the
/// provider-visible schema.
fn move_combinator_refs_to_defs(params: &Value, source: &Value) -> Value {
    let Some(object) = params.as_object() else {
        return params.clone();
    };
    let mut defs = object
        .get("$defs")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut names = BTreeMap::new();

    let existing: Vec<(String, Value)> = defs
        .iter()
        .map(|(name, schema)| (name.clone(), schema.clone()))
        .collect();
    for (name, schema) in existing {
        let rewritten = repoint_into_defs(&schema, source, &mut names, &mut defs, 0);
        defs.insert(name, rewritten);
    }

    let mut rewritten = object.clone();
    if let Some(properties) = object.get("properties") {
        rewritten.insert(
            "properties".to_owned(),
            repoint_into_defs(properties, source, &mut names, &mut defs, 0),
        );
    }
    if !defs.is_empty() {
        rewritten.insert("$defs".to_owned(), Value::Object(defs));
    }
    Value::Object(rewritten)
}

/// Lift arguments declared inside a root `anyOf`/`oneOf`/`allOf` into root
/// `properties`, so a provider that strips root combinators still shows them.
///
/// A name declared by several alternatives becomes an `anyOf`; same-typed
/// constants collapse to an `enum`. A name is required only when every
/// `anyOf`/`oneOf` alternative, or any `allOf` part, requires it. References
/// into the stripped union move to `$defs`. A schema whose branches add no
/// argument is returned byte-identical. The input is never mutated.
///
/// The second return value lists each alternative's argument set when the
/// alternatives differ.
#[must_use]
pub fn lift_root_union_properties(params: &Value) -> (Value, Vec<String>) {
    let Some(object) = params.as_object() else {
        return (params.clone(), Vec::new());
    };
    if !ROOT_COMBINATORS.iter().any(|key| object.contains_key(*key)) {
        return (params.clone(), Vec::new());
    }

    let original = params.clone();
    let rewritten = rewrite_objects(params, &ref_as_all_of);
    let collected = collect_arguments(&rewritten, &rewritten, 0);
    let own = rewritten
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if !collected
        .variants
        .keys()
        .any(|name| !own.contains_key(name))
    {
        return (original, Vec::new());
    }

    let mut properties = Map::new();
    for (name, schemas) in &collected.variants {
        if own.contains_key(name) {
            if let Some(schema) = schemas.first() {
                properties.insert(name.clone(), schema.clone());
            }
            continue;
        }
        let mut resolved: Vec<Value> = Vec::new();
        for schema in schemas {
            let schema = if schema
                .get("$ref")
                .and_then(Value::as_str)
                .is_some_and(is_root_combinator_ref)
            {
                resolve_local_schema_ref(schema, &rewritten)
            } else {
                schema.clone()
            };
            push_unique_value(&mut resolved, schema);
        }
        let value = if resolved.len() == 1 {
            resolved.first().cloned().unwrap_or(Value::Null)
        } else {
            let branches: Vec<Value> = resolved.iter().map(as_const).collect();
            let union = Value::Object(Map::from_iter([(
                "anyOf".to_owned(),
                Value::Array(branches),
            )]));
            collapse_const_unions(&union)
        };
        properties.insert(name.clone(), value);
    }

    let mut required = Vec::new();
    for name in &collected.required {
        if properties.contains_key(name) {
            push_unique_string(&mut required, name.clone());
        }
    }

    let mut lifted = rewritten;
    if let Some(lifted_object) = lifted.as_object_mut() {
        lifted_object.insert("properties".to_owned(), Value::Object(properties));
        lifted_object.insert(
            "required".to_owned(),
            Value::Array(required.into_iter().map(Value::String).collect()),
        );
    }
    let lifted = move_combinator_refs_to_defs(&lifted, &lifted);
    let argument_sets = if collected.sets.len() > 1 {
        collected.sets
    } else {
        Vec::new()
    };
    (lifted, argument_sets)
}

fn strip_top_level_combinators(params: &Value) -> Value {
    let Some(object) = params.as_object() else {
        return params.clone();
    };
    let mut stripped = object.clone();
    for key in ["allOf", "anyOf", "oneOf", "enum", "not"] {
        stripped.remove(key);
    }
    Value::Object(stripped)
}

fn sanitize_schema_tree(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut rewritten = Map::new();
            let mut rename = BTreeMap::new();
            if let Some(properties) = object.get("properties").and_then(Value::as_object) {
                let mut sanitized_properties = Map::new();
                let mut used = BTreeSet::new();
                for (name, schema) in properties {
                    let mut sanitized = sanitize_property_key(name);
                    while used.contains(&sanitized) {
                        sanitized.push('_');
                    }
                    used.insert(sanitized.clone());
                    rename.insert(name.clone(), sanitized.clone());
                    sanitized_properties.insert(sanitized, sanitize_schema_tree(schema));
                }
                rewritten.insert("properties".to_owned(), Value::Object(sanitized_properties));
            }
            for (key, child) in object {
                if key == "properties" {
                    continue;
                }
                if key == "required" {
                    if let Some(names) = child.as_array() {
                        let required: Vec<Value> = names
                            .iter()
                            .filter_map(Value::as_str)
                            .map(|name| {
                                Value::String(
                                    rename.get(name).cloned().unwrap_or_else(|| name.to_owned()),
                                )
                            })
                            .collect();
                        rewritten.insert(key.clone(), Value::Array(required));
                    } else {
                        rewritten.insert(key.clone(), child.clone());
                    }
                    continue;
                }
                rewritten.insert(key.clone(), sanitize_schema_tree(child));
            }
            Value::Object(rewritten)
        }
        Value::Array(items) => Value::Array(items.iter().map(sanitize_schema_tree).collect()),
        other => other.clone(),
    }
}

fn sanitize_parameters_with_hint(params: &Value) -> (Value, Vec<String>) {
    let (lifted, argument_sets) = lift_root_union_properties(params);
    let stripped = strip_top_level_combinators(&lifted);
    let mut sanitized = sanitize_schema_tree(&stripped);
    let Some(object) = sanitized.as_object_mut() else {
        return (Value::Object(Map::new()), argument_sets);
    };
    object.insert("type".to_owned(), Value::String("object".to_owned()));
    if !object.get("properties").is_some_and(Value::is_object) {
        object.insert("properties".to_owned(), Value::Object(Map::new()));
    }
    if !object.get("required").is_some_and(Value::is_array) {
        object.insert("required".to_owned(), Value::Array(Vec::new()));
    }
    (sanitized, argument_sets)
}

/// Return the provider-visible parameters for one tool schema.
///
/// The result has a root object type, sanitized property names, no root
/// combinators, and lifted union arguments. It never mutates the input.
#[must_use]
pub fn sanitize_model_parameters(params: &Value) -> Value {
    sanitize_parameters_with_hint(params).0
}

/// Sanitize one tool definition, including its description's argument-set
/// hint.
#[must_use]
pub fn sanitize_tool_schema(tool: &Value) -> Value {
    if let Some(function) = tool.get("function") {
        let mut envelope = tool.as_object().cloned().unwrap_or_default();
        envelope.insert("function".to_owned(), sanitize_function(function));
        return Value::Object(envelope);
    }
    sanitize_function(tool)
}

fn sanitize_function(function: &Value) -> Value {
    let parameters = function
        .get("parameters")
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    let (sanitized, argument_sets) = sanitize_parameters_with_hint(&parameters);
    let mut output = function.as_object().cloned().unwrap_or_default();
    output.insert("parameters".to_owned(), sanitized);
    if !argument_sets.is_empty() {
        let hint = format!("Argument sets (provide one): {}", argument_sets.join(" | "));
        let description = function
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let combined = if description.is_empty() {
            hint
        } else {
            format!("{description}\n\n{hint}")
        };
        output.insert("description".to_owned(), Value::String(combined));
    }
    Value::Object(output)
}

fn schema_type_names(schema: &Value, root: &Value, depth: usize, output: &mut Vec<String>) {
    if depth > MAX_SCHEMA_DEPTH {
        return;
    }
    let resolved = resolve_local_schema_ref(schema, root);
    let Some(object) = resolved.as_object() else {
        return;
    };
    if let Some(schema_type) = object.get("type") {
        match schema_type {
            Value::String(kind) => push_unique_string(output, kind.clone()),
            Value::Array(kinds) => {
                for kind in kinds.iter().filter_map(Value::as_str) {
                    push_unique_string(output, kind.to_owned());
                }
            }
            _ => {}
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = object.get(key).and_then(Value::as_array) {
            for branch in branches {
                schema_type_names(branch, root, depth.saturating_add(1), output);
            }
        }
    }
}

fn schema_accepts_kind(schema: &Value, kind: &str, root: &Value) -> bool {
    if schema.as_bool() == Some(true) {
        return true;
    }
    let resolved = resolve_local_schema_ref(schema, root);
    let Some(object) = resolved.as_object() else {
        return false;
    };
    if let Some(schema_type) = object.get("type") {
        match schema_type {
            Value::String(schema_kind) if schema_kind == kind => return true,
            Value::Array(kinds) if kinds.iter().any(|item| item.as_str() == Some(kind)) => {
                return true;
            }
            _ => {}
        }
    }
    if let Some(branches) = object.get("anyOf").and_then(Value::as_array) {
        if branches
            .iter()
            .any(|branch| schema_accepts_kind(branch, kind, root))
        {
            return true;
        }
    }
    if let Some(branches) = object.get("oneOf").and_then(Value::as_array) {
        if branches
            .iter()
            .any(|branch| schema_accepts_kind(branch, kind, root))
        {
            return true;
        }
    }
    if let Some(branches) = object.get("allOf").and_then(Value::as_array) {
        if !branches.is_empty()
            && branches
                .iter()
                .all(|branch| schema_accepts_kind(branch, kind, root))
        {
            return true;
        }
    }
    false
}

fn coerce_string(value: &str, expected: &[String]) -> Option<Value> {
    if expected.is_empty() || expected.iter().any(|kind| kind == "string") {
        return None;
    }
    if expected.iter().all(|kind| kind == "integer") {
        return value.trim().parse::<i64>().ok().map(Value::from);
    }
    if expected.iter().all(|kind| kind == "number") {
        return value
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|number| number.is_finite())
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number);
    }
    if expected.iter().all(|kind| kind == "boolean") {
        return match value.trim().to_ascii_lowercase().as_str() {
            "true" => Some(Value::Bool(true)),
            "false" => Some(Value::Bool(false)),
            _ => None,
        };
    }
    if expected.iter().any(|kind| kind == "array") && value.trim_start().starts_with('[') {
        if let Ok(parsed @ Value::Array(_)) = serde_json::from_str::<Value>(value) {
            return Some(parsed);
        }
    }
    if expected.iter().any(|kind| kind == "object") && value.trim_start().starts_with('{') {
        if let Ok(parsed @ Value::Object(_)) = serde_json::from_str::<Value>(value) {
            return Some(parsed);
        }
    }
    None
}

/// Coerce model-emitted argument strings to the types a schema accepts.
///
/// A lifted union argument is left as a string when any alternative accepts a
/// string, so `"00123"` for `string | integer` is sent unchanged. Arguments
/// the schema does not know are never rewritten.
pub fn coerce_argument_map(registered_parameters: &Value, args: &mut Map<String, Value>) -> usize {
    let (lifted, _) = lift_root_union_properties(registered_parameters);
    let Some(properties) = lifted.get("properties").and_then(Value::as_object) else {
        return 0;
    };
    let own_properties = registered_parameters
        .get("properties")
        .and_then(Value::as_object);
    let keys: Vec<String> = args.keys().cloned().collect();
    let mut changed: usize = 0;

    for key in keys {
        let Some(value) = args.get(&key).cloned() else {
            continue;
        };
        let Some(property_schema) = properties.get(&key) else {
            continue;
        };
        let resolved = resolve_local_schema_ref(property_schema, &lifted);
        let lifted_key = !own_properties.is_some_and(|own| own.contains_key(&key));
        if lifted_key && value.is_string() && schema_accepts_kind(&resolved, "string", &lifted) {
            continue;
        }
        let mut expected = Vec::new();
        schema_type_names(&resolved, &lifted, 0, &mut expected);
        if expected.iter().any(|kind| kind == "string") {
            continue;
        }
        let Some(coerced) = value
            .as_str()
            .and_then(|text| coerce_string(text, &expected))
        else {
            continue;
        };
        if coerced != value {
            args.insert(key, coerced);
            changed = changed.saturating_add(1);
        }
    }
    changed
}

/// Coerce a whole JSON argument object in place.
pub fn coerce_tool_args(registered_parameters: &Value, args: &mut Value) -> usize {
    let Some(object) = args.as_object_mut() else {
        return 0;
    };
    coerce_argument_map(registered_parameters, object)
}

/// Return a coerced copy of a JSON argument object.
#[must_use]
pub fn coerced_tool_args(registered_parameters: &Value, args: Value) -> Value {
    let mut copy = args;
    let _ = coerce_tool_args(registered_parameters, &mut copy);
    copy
}

fn schema_nodes_with_branches(
    schema: &Value,
    root: &Value,
    depth: usize,
    expanded_refs: &mut BTreeSet<String>,
) -> Vec<Value> {
    if depth > MAX_SCHEMA_DEPTH {
        return Vec::new();
    }
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        if !expanded_refs.insert(reference.to_owned()) {
            return Vec::new();
        }
    }
    let resolved = resolve_local_schema_ref(schema, root);
    if !resolved.is_object() {
        return Vec::new();
    }
    let mut nodes = vec![resolved.clone()];
    for key in ROOT_COMBINATORS {
        if let Some(branches) = resolved.get(key).and_then(Value::as_array) {
            for branch in branches {
                nodes.extend(schema_nodes_with_branches(
                    branch,
                    root,
                    depth.saturating_add(1),
                    expanded_refs,
                ));
            }
        }
    }
    nodes
}

/// Map sanitized keys in model-emitted arguments back to their wire names.
///
/// Unlike a plain object walk, this follows every `anyOf`/`oneOf`/`allOf`
/// branch and local `$ref`, because a merged union argument may declare the
/// same argument with different object keys in each alternative. Unknown keys
/// pass through.
#[must_use]
pub fn unrename_tool_args(
    params_schema: &Value,
    args: &Value,
    root_schema: Option<&Value>,
) -> Value {
    unrename_with_depth(params_schema, args, root_schema, 0)
}

fn unrename_with_depth(
    params_schema: &Value,
    args: &Value,
    root_schema: Option<&Value>,
    depth: usize,
) -> Value {
    if depth > MAX_SCHEMA_DEPTH {
        return args.clone();
    }
    let root = root_schema.unwrap_or(params_schema);
    let mut expanded_refs = BTreeSet::new();
    let nodes = schema_nodes_with_branches(params_schema, root, 0, &mut expanded_refs);

    if let Some(items) = args.as_array() {
        let item_schemas: Vec<Value> = nodes
            .iter()
            .filter_map(|node| node.get("items"))
            .filter(|item| item.is_object())
            .cloned()
            .collect();
        let items_schema = Value::Object(Map::from_iter([(
            "anyOf".to_owned(),
            Value::Array(item_schemas),
        )]));
        return Value::Array(
            items
                .iter()
                .map(|item| {
                    unrename_with_depth(&items_schema, item, Some(root), depth.saturating_add(1))
                })
                .collect(),
        );
    }
    let Some(object) = args.as_object() else {
        return args.clone();
    };

    let mut schemas_by_name: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for node in &nodes {
        if let Some(properties) = node.get("properties").and_then(Value::as_object) {
            for (name, schema) in properties {
                schemas_by_name
                    .entry(name.clone())
                    .or_default()
                    .push(schema.clone());
            }
        }
    }

    let mut used = BTreeSet::new();
    let mut reverse = BTreeMap::new();
    for name in schemas_by_name.keys() {
        let mut sanitized = sanitize_property_key(name);
        while used.contains(&sanitized) {
            sanitized.push('_');
        }
        used.insert(sanitized.clone());
        reverse.insert(sanitized, name.clone());
    }

    let mut rewritten = Map::new();
    for (key, value) in object {
        let original = reverse.get(key).cloned().unwrap_or_else(|| key.clone());
        let sub_schemas = schemas_by_name.get(&original).cloned().unwrap_or_default();
        let sub_schema = Value::Object(Map::from_iter([(
            "anyOf".to_owned(),
            Value::Array(sub_schemas),
        )]));
        rewritten.insert(
            original,
            unrename_with_depth(&sub_schema, value, Some(root), depth.saturating_add(1)),
        );
    }
    Value::Object(rewritten)
}

// ---------------------------------------------------------------------------
// OAuth callback binding and token request headers
// ---------------------------------------------------------------------------

/// OAuth redirect parsing or admission failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OAuthCallbackError {
    /// The query string exceeded [`MAX_OAUTH_QUERY_BYTES`].
    #[error("OAuth redirect query is too large")]
    QueryTooLarge,
    /// A percent escape was truncated or was not hexadecimal.
    #[error("OAuth redirect query contains malformed percent encoding")]
    MalformedPercentEncoding,
    /// A decoded value was not valid UTF-8.
    #[error("OAuth redirect query is not valid UTF-8")]
    InvalidUtf8,
    /// The same parameter appeared twice with different values.
    #[error("OAuth redirect query repeats a parameter with a different value")]
    AmbiguousParameter,
    /// The query carried too many parameters.
    #[error("OAuth redirect query carries too many parameters")]
    TooManyParameters,
    /// A decoded key or value carried a control character.
    #[error("OAuth redirect query contains a control character")]
    ControlCharacter,
    /// The pasted input was not an absolute authorization URL.
    #[error("OAuth authorization URL is invalid")]
    InvalidAuthorizationUrl,
}

/// Parsed OAuth redirect parameters.
///
/// The values are secrets for `Debug` purposes and are therefore redacted.
#[derive(Clone, PartialEq, Eq)]
pub struct OAuthRedirectParams {
    code: Option<String>,
    state: Option<String>,
    error: Option<String>,
    iss: Option<String>,
}

impl fmt::Debug for OAuthRedirectParams {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OAuthRedirectParams")
            .field("code", &self.code.as_ref().map(|_| "<redacted>"))
            .field("state", &self.state.as_ref().map(|_| "<redacted>"))
            .field("error", &self.error.as_ref().map(|_| "<redacted>"))
            .field("iss", &self.iss.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl OAuthRedirectParams {
    /// Authorization code, when the redirect carried one.
    #[must_use]
    pub fn code(&self) -> Option<&str> {
        self.code.as_deref()
    }

    /// OAuth state, when the redirect carried one.
    #[must_use]
    pub fn state(&self) -> Option<&str> {
        self.state.as_deref()
    }

    /// OAuth error, when the redirect carried one.
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// Authorization server issuer, when the redirect carried one.
    #[must_use]
    pub fn issuer(&self) -> Option<&str> {
        self.iss.as_deref()
    }

    /// Whether the redirect carried a code or an error.
    #[must_use]
    pub fn is_actionable(&self) -> bool {
        self.code.is_some() || self.error.is_some()
    }
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte.saturating_sub(b'0')),
        b'a'..=b'f' => Some(byte.saturating_sub(b'a').saturating_add(10)),
        b'A'..=b'F' => Some(byte.saturating_sub(b'A').saturating_add(10)),
        _ => None,
    }
}

fn percent_decode(input: &str) -> Result<String, OAuthCallbackError> {
    let bytes = input.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes.get(index).copied() {
            Some(b'+') => {
                decoded.push(b' ');
                index = index.saturating_add(1);
            }
            Some(b'%') => {
                let high = bytes
                    .get(index.saturating_add(1))
                    .copied()
                    .and_then(hex_digit)
                    .ok_or(OAuthCallbackError::MalformedPercentEncoding)?;
                let low = bytes
                    .get(index.saturating_add(2))
                    .copied()
                    .and_then(hex_digit)
                    .ok_or(OAuthCallbackError::MalformedPercentEncoding)?;
                decoded.push(high.saturating_mul(16).saturating_add(low));
                index = index.saturating_add(3);
            }
            Some(byte) => {
                decoded.push(byte);
                index = index.saturating_add(1);
            }
            None => break,
        }
    }
    String::from_utf8(decoded).map_err(|_| OAuthCallbackError::InvalidUtf8)
}

/// Parse an OAuth redirect query (`code=...&state=...`).
///
/// Duplicate parameters with different values are rejected rather than
/// silently first-wins: a forged duplicate must not be able to shadow the
/// authenticated callback. A parameter with an empty value (`code=`) counts
/// as absent, so a blank code or error never makes a redirect actionable.
pub fn parse_redirect_query(query: &str) -> Result<OAuthRedirectParams, OAuthCallbackError> {
    let query = query.strip_prefix('?').unwrap_or(query);
    if query.len() > MAX_OAUTH_QUERY_BYTES {
        return Err(OAuthCallbackError::QueryTooLarge);
    }
    let mut parameters = BTreeMap::new();
    let mut count = 0_usize;
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        count = count.saturating_add(1);
        if count > MAX_OAUTH_QUERY_PARAMETERS {
            return Err(OAuthCallbackError::TooManyParameters);
        }
        let (raw_key, raw_value) = pair.split_once('=').unwrap_or((pair, ""));
        let key = percent_decode(raw_key)?;
        let value = percent_decode(raw_value)?;
        if key.is_empty()
            || key.chars().any(char::is_control)
            || value.chars().any(char::is_control)
        {
            return Err(OAuthCallbackError::ControlCharacter);
        }
        if value.is_empty() {
            continue;
        }
        match parameters.entry(key) {
            Entry::Vacant(vacant) => {
                vacant.insert(value);
            }
            Entry::Occupied(existing) => {
                if existing.get() != &value {
                    return Err(OAuthCallbackError::AmbiguousParameter);
                }
            }
        }
    }

    Ok(OAuthRedirectParams {
        code: parameters.remove("code"),
        state: parameters.remove("state"),
        error: parameters.remove("error"),
        iss: parameters.remove("iss"),
    })
}

/// Compare two OAuth states in constant time.
///
/// `expected == None` disables binding for legacy flows that never recorded a
/// state. A missing received state never matches a known expected state.
#[must_use]
pub fn state_mismatch(expected: Option<&str>, received: Option<&str>) -> bool {
    let Some(expected) = expected else {
        return false;
    };
    let Some(received) = received else {
        return true;
    };
    !Redactor::constant_time_eq(expected.as_bytes(), received.as_bytes())
}

/// What the callback listener or paste reader decided about one redirect.
#[derive(Clone, PartialEq, Eq)]
pub struct OAuthCallbackOutcome {
    status: u16,
    completed: bool,
    redirect: Option<OAuthRedirectParams>,
}

impl fmt::Debug for OAuthCallbackOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OAuthCallbackOutcome")
            .field("status", &self.status)
            .field("completed", &self.completed)
            .field("redirect", &self.redirect.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl OAuthCallbackOutcome {
    fn rejected() -> Self {
        Self {
            status: OAUTH_CALLBACK_REJECTED_STATUS,
            completed: false,
            redirect: None,
        }
    }

    fn conflict() -> Self {
        Self {
            status: OAUTH_CALLBACK_CONFLICT_STATUS,
            completed: true,
            redirect: None,
        }
    }

    /// HTTP status the loopback listener answers with.
    #[must_use]
    pub fn status(&self) -> u16 {
        self.status
    }

    /// Whether this redirect completed the flow.
    #[must_use]
    pub fn flow_completed(&self) -> bool {
        self.completed
    }

    /// Admitted redirect parameters.
    #[must_use]
    pub fn redirect(&self) -> Option<&OAuthRedirectParams> {
        self.redirect.as_ref()
    }
}

/// Admit one loopback callback for a login that expects `expected_state`.
///
/// A malformed query, a missing code/error, or any state mismatch (including an
/// error-shaped callback from a foreign login) answers 400 and leaves the flow
/// pending. Only the matching redirect completes it.
#[must_use]
pub fn classify_callback(expected_state: Option<&str>, query: &str) -> OAuthCallbackOutcome {
    let Ok(redirect) = parse_redirect_query(query) else {
        return OAuthCallbackOutcome::rejected();
    };
    if !redirect.is_actionable() || state_mismatch(expected_state, redirect.state()) {
        return OAuthCallbackOutcome::rejected();
    }
    OAuthCallbackOutcome {
        status: OAUTH_CALLBACK_ACCEPTED_STATUS,
        completed: true,
        redirect: Some(redirect),
    }
}

/// One interactive OAuth login bound to its authorization state.
#[derive(Clone)]
pub struct OAuthLoginFlow {
    expected_state: Option<String>,
    completed: bool,
    outcome: Option<OAuthCallbackOutcome>,
}

impl fmt::Debug for OAuthLoginFlow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OAuthLoginFlow")
            .field(
                "expected_state",
                &self.expected_state.as_ref().map(|_| "<redacted>"),
            )
            .field("completed", &self.completed)
            .field("outcome", &self.outcome.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl OAuthLoginFlow {
    /// Build a login that binds callbacks to the state in its authorization
    /// URL.
    #[must_use]
    pub fn new() -> Self {
        Self {
            expected_state: None,
            completed: false,
            outcome: None,
        }
    }

    /// Record the state from the authorization URL shown to the user.
    pub fn record_authorization_url(
        &mut self,
        authorization_url: &str,
    ) -> Result<(), OAuthCallbackError> {
        let parsed = url::Url::parse(authorization_url)
            .map_err(|_| OAuthCallbackError::InvalidAuthorizationUrl)?;
        if parsed.scheme() != "https" && parsed.scheme() != "http" {
            return Err(OAuthCallbackError::InvalidAuthorizationUrl);
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(OAuthCallbackError::InvalidAuthorizationUrl);
        }
        let params = parse_redirect_query(parsed.query().unwrap_or_default())?;
        self.expected_state = params.state().map(str::to_owned);
        Ok(())
    }

    /// State this login expects, when known.
    #[must_use]
    pub fn expected_state(&self) -> Option<&str> {
        self.expected_state.as_deref()
    }

    /// Whether this login has completed.
    #[must_use]
    pub fn is_completed(&self) -> bool {
        self.completed
    }

    /// Whether the flow is still waiting for its matching callback.
    #[must_use]
    pub fn is_pending(&self) -> bool {
        !self.completed
    }

    /// Admitted callback outcome, if any.
    #[must_use]
    pub fn outcome(&self) -> Option<&OAuthCallbackOutcome> {
        self.outcome.as_ref()
    }

    /// Handle one callback without letting a foreign login end this one.
    pub fn handle_callback(&mut self, query: &str) -> OAuthCallbackOutcome {
        if self.completed {
            return OAuthCallbackOutcome::conflict();
        }
        let outcome = classify_callback(self.expected_state.as_deref(), query);
        if outcome.completed {
            self.completed = true;
            self.outcome = Some(outcome.clone());
        }
        outcome
    }
}

impl Default for OAuthLoginFlow {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of reading pasted OAuth redirect lines.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PasteCallbackOutcome {
    /// No line was pasted before the input ended.
    NoInput,
    /// The user asked to skip this login.
    Skipped,
    /// A redirect matching this login was admitted.
    Accepted(OAuthRedirectParams),
}

/// Read pasted redirect lines until one belongs to this login.
///
/// Foreign callbacks (including error-shaped ones), malformed lines, and lines
/// without `code=`/`error=` are ignored; the reader keeps waiting for the
/// matching state. A skip word ends the wait without authentication.
#[must_use]
pub fn read_paste_callbacks<'a>(
    expected_state: Option<&str>,
    lines: impl IntoIterator<Item = &'a str>,
) -> PasteCallbackOutcome {
    for raw_line in lines {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if OAUTH_SKIP_TOKENS
            .iter()
            .any(|token| line.eq_ignore_ascii_case(token))
        {
            return PasteCallbackOutcome::Skipped;
        }
        let query = line.split_once('?').map_or(line, |(_, query)| query);
        let Ok(parsed) = parse_redirect_query(query) else {
            continue;
        };
        if !parsed.is_actionable() || state_mismatch(expected_state, parsed.state()) {
            continue;
        }
        return PasteCallbackOutcome::Accepted(parsed);
    }
    PasteCallbackOutcome::NoInput
}

/// Headers for one OAuth token request.
///
/// All header values are secrets for `Debug` purposes.
#[derive(Clone, PartialEq, Eq)]
pub struct TokenRequestHeaders {
    headers: BTreeMap<String, String>,
}

impl fmt::Debug for TokenRequestHeaders {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.headers.keys().map(String::as_str).collect();
        formatter
            .debug_struct("TokenRequestHeaders")
            .field("names", &names)
            .field("values", &"<redacted>")
            .finish()
    }
}

impl TokenRequestHeaders {
    /// Build token request headers from existing entries.
    #[must_use]
    pub fn new(headers: impl IntoIterator<Item = (String, String)>) -> Self {
        let mut map: BTreeMap<String, String> = headers.into_iter().collect();
        prepare_token_request_headers(&mut map);
        Self { headers: map }
    }

    /// Whether a header is present, compared case-insensitively.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.headers
            .keys()
            .any(|existing| existing.eq_ignore_ascii_case(name))
    }

    /// Header value by case-insensitive name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(existing, _)| existing.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    /// Borrow the underlying map.
    #[must_use]
    pub fn as_map(&self) -> &BTreeMap<String, String> {
        &self.headers
    }

    /// Consume the wrapper and return the underlying map.
    #[must_use]
    pub fn into_map(self) -> BTreeMap<String, String> {
        self.headers
    }
}

/// Ensure an OAuth token request accepts a JSON response.
///
/// GitHub's token endpoint answers form-encoded unless the request carries
/// `Accept: application/json`, and the token parser accepts only JSON. An
/// explicit caller-supplied `Accept` value is preserved.
pub fn prepare_token_request_headers(headers: &mut BTreeMap<String, String>) {
    if !headers
        .keys()
        .any(|name| name.eq_ignore_ascii_case("accept"))
    {
        headers.insert("Accept".to_owned(), "application/json".to_owned());
    }
}

/// Build token request headers that ask for JSON.
#[must_use]
pub fn token_request_headers(
    existing: impl IntoIterator<Item = (String, String)>,
) -> BTreeMap<String, String> {
    let mut headers: BTreeMap<String, String> = existing.into_iter().collect();
    prepare_token_request_headers(&mut headers);
    headers
}

// ---------------------------------------------------------------------------
// Failed tool-call screenshots
// ---------------------------------------------------------------------------

fn is_failed_result(result: &Value) -> bool {
    result
        .get("isError")
        .or_else(|| result.get("is_error"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn error_text(result: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(blocks) = result.get("content").and_then(Value::as_array) {
        for block in blocks.iter().take(MAX_MCP_CONTENT_BLOCKS) {
            if block.get("type").and_then(Value::as_str) == Some("text") {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        parts.push(text.to_owned());
                    }
                }
            }
        }
    }
    if parts.is_empty() {
        "MCP tool returned an error".to_owned()
    } else {
        parts.join("\n")
    }
}

fn truncate_middle_chars(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_owned();
    }
    let marker = " ... [truncated] ... ";
    let budget = max_chars.saturating_sub(marker.chars().count());
    let head = budget / 2;
    let tail = budget.saturating_sub(head);
    let head_text: String = text.chars().take(head).collect();
    let mut tail_chars: Vec<char> = text.chars().rev().take(tail).collect();
    tail_chars.reverse();
    let tail_text: String = tail_chars.into_iter().collect();
    format!("{head_text}{marker}{tail_text}")
}

/// Retain the images attached to a failed MCP call and return their `MEDIA:`
/// paths.
fn cache_failed_images(result: &Value, store: &ToolImageStore) -> Vec<String> {
    let mut images = Vec::new();
    let Some(blocks) = result.get("content").and_then(Value::as_array) else {
        return images;
    };
    for block in blocks.iter().take(MAX_MCP_CONTENT_BLOCKS) {
        if block.get("type").and_then(Value::as_str) != Some("image") {
            continue;
        }
        let Some(media_type) = block
            .get("mimeType")
            .or_else(|| block.get("mime_type"))
            .and_then(Value::as_str)
        else {
            continue;
        };
        let Some(data) = block.get("data").and_then(Value::as_str) else {
            continue;
        };
        let Ok(image) = ImageInput::new(media_type, data, None) else {
            continue;
        };
        let Ok(Some(retained)) = store.retain(&image) else {
            continue;
        };
        images.push(format!("MEDIA:{}", retained.path().display()));
    }
    images
}

fn tool_error_payload(message: String, images: Vec<String>) -> Value {
    let mut payload = Map::new();
    payload.insert("error".to_owned(), Value::String(message));
    if !images.is_empty() {
        payload.insert(
            "images".to_owned(),
            Value::Array(images.into_iter().map(Value::String).collect()),
        );
    }
    Value::Object(payload)
}

/// Render one MCP tool result for the executor.
///
/// A failed result keeps its error under the top-level `error` key (which the
/// executor and display read) and lists retained screenshots beside it under
/// `images`, never appended to the bounded error text. A successful result is
/// rendered as text plus retained image paths.
#[must_use]
pub fn render_call_tool_result(result: &Value, server_name: &str, store: &ToolImageStore) -> Value {
    if is_failed_result(result) {
        let text = Redactor::redact_text(&error_text(result), None);
        let bounded = truncate_middle_chars(&text, MCP_RESULT_CAP_CHARS);
        let images = cache_failed_images(result, store);
        return tool_error_payload(bounded, images);
    }
    let text = Redactor::redact_text(&error_text(result), None);
    let images = cache_failed_images(result, store);
    let mut payload = Map::new();
    payload.insert("result".to_owned(), Value::String(text));
    if !images.is_empty() {
        payload.insert(
            "images".to_owned(),
            Value::Array(images.into_iter().map(Value::String).collect()),
        );
    }
    let _ = server_name;
    Value::Object(payload)
}

// ---------------------------------------------------------------------------
// Firecrawl request deadline
// ---------------------------------------------------------------------------

/// Firecrawl client transport mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirecrawlClientMode {
    /// A cloud client with an API key.
    Keyed,
    /// A keyless managed or self-hosted gateway.
    Keyless,
}

/// Firecrawl client configuration error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FirecrawlConfigError {
    /// The API URL was not an absolute HTTP(S) URL.
    #[error("Firecrawl API URL must be an absolute HTTP(S) URL")]
    InvalidUrl,
    /// The API URL embedded a username or password.
    #[error("Firecrawl API URL must not embed credentials")]
    EmbeddedCredentials,
    /// A keyed client was constructed without a key.
    #[error("Firecrawl keyed client requires an API key")]
    MissingApiKey,
}

/// Bounded Firecrawl client configuration.
///
/// Every mode carries the same per-request deadline. The API key and endpoint
/// are redacted from `Debug`, and the key is zeroized on drop.
pub struct FirecrawlClientConfig {
    mode: FirecrawlClientMode,
    api_key: Option<zeroize::Zeroizing<String>>,
    api_url: String,
    timeout: Duration,
}

impl fmt::Debug for FirecrawlClientConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FirecrawlClientConfig")
            .field("mode", &self.mode)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("api_url", &redacted_url_text(&self.api_url))
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl FirecrawlClientConfig {
    /// Build a bounded keyed client configuration.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid URL, embedded URL credentials, or a
    /// missing key.
    pub fn keyed(
        api_key: impl Into<String>,
        api_url: impl AsRef<str>,
    ) -> Result<Self, FirecrawlConfigError> {
        let api_key = api_key.into();
        if api_key.trim().is_empty() {
            return Err(FirecrawlConfigError::MissingApiKey);
        }
        Self::build(FirecrawlClientMode::Keyed, Some(api_key), api_url.as_ref())
    }

    /// Build a bounded keyless client configuration.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid URL or embedded URL credentials.
    pub fn keyless(api_url: impl AsRef<str>) -> Result<Self, FirecrawlConfigError> {
        Self::build(FirecrawlClientMode::Keyless, None, api_url.as_ref())
    }

    fn build(
        mode: FirecrawlClientMode,
        api_key: Option<String>,
        api_url: &str,
    ) -> Result<Self, FirecrawlConfigError> {
        let raw = api_url.trim();
        if raw.is_empty() || raw.chars().any(char::is_control) {
            return Err(FirecrawlConfigError::InvalidUrl);
        }
        let parsed = url::Url::parse(raw).map_err(|_| FirecrawlConfigError::InvalidUrl)?;
        if parsed.scheme() != "https" && parsed.scheme() != "http" {
            return Err(FirecrawlConfigError::InvalidUrl);
        }
        if parsed.host().is_none() {
            return Err(FirecrawlConfigError::InvalidUrl);
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(FirecrawlConfigError::EmbeddedCredentials);
        }
        Ok(Self {
            mode,
            api_key: api_key.map(zeroize::Zeroizing::new),
            api_url: parsed.as_str().trim_end_matches('/').to_owned(),
            timeout: FIRECRAWL_REQUEST_TIMEOUT,
        })
    }

    /// Transport mode.
    #[must_use]
    pub fn mode(&self) -> FirecrawlClientMode {
        self.mode
    }

    /// Per-request deadline.
    #[must_use]
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Whether the configuration carries a key, without exposing it.
    #[must_use]
    pub fn has_api_key(&self) -> bool {
        self.api_key.is_some()
    }

    /// Redacted endpoint safe for logs.
    #[must_use]
    pub fn redacted_endpoint(&self) -> String {
        redacted_url_text(&self.api_url)
    }
}

/// Per-request Firecrawl deadline for a client mode.
#[must_use]
pub fn firecrawl_request_timeout(mode: FirecrawlClientMode) -> Duration {
    match mode {
        FirecrawlClientMode::Keyed | FirecrawlClientMode::Keyless => FIRECRAWL_REQUEST_TIMEOUT,
    }
}

fn redacted_url_text(raw: &str) -> String {
    match url::Url::parse(raw) {
        Ok(parsed) => {
            let host = parsed.host_str().unwrap_or("<unknown>");
            let port = parsed
                .port()
                .map_or_else(String::new, |port| format!(":{port}"));
            let path = parsed.path();
            format!("{}://{host}{port}{path}", parsed.scheme())
        }
        Err(_) => "<invalid-url>".to_owned(),
    }
}

// ---------------------------------------------------------------------------
// Context overflow classification
// ---------------------------------------------------------------------------

/// Provider recovery class for one failed HTTP response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorRecovery {
    /// The request exceeded the model's input context.
    ContextOverflow,
    /// The request was malformed, including an impossible output budget.
    FormatError,
    /// Another, non-size-related failure.
    Other,
}

/// Classification result for one provider HTTP error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorClassification {
    /// Recovery class.
    pub recovery: ErrorRecovery,
    /// Whether history compaction can help.
    pub should_compress: bool,
}

/// Input-shortening wordings that route into compression recovery.
const CONTEXT_OVERFLOW_PATTERNS: &[&str] = &[
    "exceeds the context limit",
    "input exceeds the context limit",
    "exceeds the maximum allowed input length",
    "range of input length should be",
    "input too long: model context limit",
    "configured input limit",
    "input length",
    "context_length_exceeded",
    "maximum context length",
    "prompt is too long",
    "reduce the length of the input",
    "must be less than max_seq_len",
];

/// Whether an error blames the requested output budget rather than the input.
///
/// Compacting history cannot fix these, so they must stay format errors even
/// though they contain a "context limit" phrase.
#[must_use]
pub fn is_output_limit_complaint(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    let names_output = lower.contains("output")
        || lower.contains("max_completion_tokens")
        || lower.contains("completion_tokens")
        || lower.contains("max_tokens");
    names_output
        && lower.contains("exceed")
        && (lower.contains("context limit")
            || lower.contains("output limit")
            || lower.contains("max_tokens")
            || lower.contains("completion_tokens"))
}

/// Classify a provider HTTP error.
///
/// A 400/413/422 response that blames the input on a known overflow wording is
/// [`ErrorRecovery::ContextOverflow`] with `should_compress = true`. An output
/// budget complaint is a format error with `should_compress = false`.
#[must_use]
pub fn classify_http_error(status: u16, message: &str) -> ErrorClassification {
    let overflow_status = matches!(status, 400 | 413 | 422);
    let lower = message.to_ascii_lowercase();
    if is_output_limit_complaint(message) {
        return ErrorClassification {
            recovery: ErrorRecovery::FormatError,
            should_compress: false,
        };
    }
    if overflow_status
        && CONTEXT_OVERFLOW_PATTERNS
            .iter()
            .any(|pattern| lower.contains(*pattern))
    {
        return ErrorClassification {
            recovery: ErrorRecovery::ContextOverflow,
            should_compress: true,
        };
    }
    if overflow_status {
        ErrorClassification {
            recovery: ErrorRecovery::FormatError,
            should_compress: false,
        }
    } else {
        ErrorClassification {
            recovery: ErrorRecovery::Other,
            should_compress: false,
        }
    }
}

/// Whether a response is an input-context overflow.
#[must_use]
pub fn is_context_overflow_response(status: u16, message: &str) -> bool {
    classify_http_error(status, message).recovery == ErrorRecovery::ContextOverflow
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;

    use serde_json::json;
    use tempfile::TempDir;

    use super::*;

    fn tool(name: &str, schema: Value) -> Value {
        json!({"name": name, "inputSchema": schema})
    }

    #[test]
    fn malformed_tool_is_dropped_by_name_and_the_rest_load() {
        let mut page = json!({
            "tools": [
                tool("good", json!({"type": "object", "properties": {"q": {"type": "string"}}})),
                json!({"name": "broken", "description": "no input schema"}),
                tool("union", json!({"anyOf": [{"properties": {"id": {"type": "string"}}, "required": ["id"]}]})),
                json!({"name": "bad_icon", "inputSchema": {"type": "object"}, "icons": "a.png"})
            ]
        });

        let dropped = drop_invalid_tools(&mut page, DEFAULT_MCP_PROTOCOL_VERSION);
        let names: Vec<&str> = page["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
            .collect();

        assert_eq!(names, vec!["good", "union"]);
        assert_eq!(
            dropped
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>(),
            vec!["broken", "bad_icon"]
        );
        assert!(dropped[0].reason.contains("inputSchema"));
        assert_eq!(
            page["tools"][1]["inputSchema"],
            json!({"anyOf": [{"properties": {"id": {"type": "string"}}, "required": ["id"]}], "type": "object"})
        );
    }

    #[test]
    fn a_tool_whose_only_defect_is_a_missing_type_is_completed() {
        let union =
            json!({"anyOf": [{"properties": {"id": {"type": "string"}}, "required": ["id"]}]});
        let mut page = json!({
            "tools": [
                {"name": "union", "inputSchema": union.clone()},
                {"name": "bad_icon", "inputSchema": union, "icons": "a.png"}
            ]
        });

        let dropped = drop_invalid_tools(&mut page, DEFAULT_MCP_PROTOCOL_VERSION);
        assert_eq!(
            dropped
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>(),
            vec!["bad_icon"]
        );
        assert_eq!(page["tools"].as_array().unwrap().len(), 1);
        assert_eq!(page["tools"][0]["inputSchema"]["type"], "object");
    }

    #[test]
    fn only_the_tools_list_page_is_guarded() {
        let mut guard = McpToolListingGuard::new("fake");
        guard.observe_handshake_result(&json!({"protocolVersion": "2025-11-25"}));
        let original = json!({
            "tools": [{"name": "broken", "description": "custom payload"}],
            "note": "extension payload"
        });
        let mut result = original.clone();

        let dropped = guard.guard_response("x/tools_like", &mut result, None);
        assert_eq!(dropped, [] as [DroppedTool; 0]);
        assert_eq!(result, original);
        assert!(!guard.was_dropped("broken"));
    }

    #[test]
    fn a_clean_relist_clears_the_dropped_tool_status() {
        let mut guard = McpToolListingGuard::new("fake");
        let mut broken_page = json!({
            "tools": [
                tool("good", json!({"type": "object", "properties": {}})),
                {"name": "broken", "description": "no input schema"}
            ]
        });
        let dropped = guard.guard_tools_page(&mut broken_page, None);
        assert_eq!(
            dropped
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>(),
            vec!["broken"]
        );
        assert_eq!(guard.dropped_tool_names(), vec!["broken"]);

        let mut clean_page = json!({
            "tools": [tool("good", json!({"type": "object", "properties": {}}))]
        });
        assert_eq!(
            guard.guard_tools_page(&mut clean_page, None),
            [] as [DroppedTool; 0]
        );
        assert_eq!(guard.dropped_tool_names(), [] as [String; 0]);
        assert!(!guard.was_dropped("broken"));
    }

    #[test]
    fn root_union_lifts_arguments_argument_sets_and_required_names() {
        let params = json!({
            "type": "object",
            "anyOf": [
                {"properties": {"action": {"type": "string", "const": "get"}, "record id": {"type": "string"}},
                 "required": ["action", "record id"], "additionalProperties": false},
                {"properties": {"action": {"type": "string", "const": "search"}, "query": {"type": "string"},
                                "limit": {"type": "integer"}},
                 "required": ["action", "query"], "additionalProperties": false}
            ]
        });

        let (lifted, sets) = lift_root_union_properties(&params);
        assert_eq!(lifted["required"], json!(["action"]));
        assert_eq!(
            lifted["properties"]["action"],
            json!({"type": "string", "enum": ["get", "search"]})
        );
        assert_eq!(lifted["properties"]["record id"], json!({"type": "string"}));
        assert_eq!(lifted["properties"]["query"], json!({"type": "string"}));
        assert_eq!(lifted["properties"]["limit"], json!({"type": "integer"}));
        assert_eq!(
            sets,
            vec![
                r#"action="get", record id"#.to_owned(),
                r#"action="search", query"#.to_owned()
            ]
        );

        let tool = sanitize_tool_schema(&json!({
            "name": "t",
            "description": "Records.",
            "parameters": params
        }));
        assert_eq!(
            tool["description"],
            "Records.\n\nArgument sets (provide one): action=\"get\", record id | action=\"search\", query"
        );
        assert_eq!(
            tool["parameters"]["properties"]["record_id"],
            json!({"type": "string"})
        );
    }

    #[test]
    fn collapsing_const_unions_keeps_the_nullable_hint_and_null_branch() {
        let union = json!({
            "anyOf": [{"const": "alice"}, {"const": "bob"}],
            "nullable": true
        });
        assert_eq!(
            collapse_const_unions(&union),
            json!({"type": "string", "enum": ["alice", "bob"], "nullable": true})
        );

        let with_null = json!({"oneOf": [{"const": "alice"}, {"const": "bob"}, {"type": "null"}]});
        assert_eq!(
            collapse_const_unions(&with_null),
            json!({"type": "string", "enum": ["alice", "bob"], "nullable": true})
        );

        let two_nulls = json!({"anyOf": [{"const": "alice"}, {"type": "null"}, {"type": "null"}]});
        assert_eq!(collapse_const_unions(&two_nulls), two_nulls);

        let mixed = json!({"anyOf": [{"const": "alice"}, {"const": 1}]});
        assert_eq!(collapse_const_unions(&mixed), mixed);

        let typed =
            json!({"anyOf": [{"type": "integer", "const": 1}, {"type": "integer", "const": 2}]});
        assert_eq!(
            collapse_const_unions(&typed),
            json!({"type": "integer", "enum": [1, 2]})
        );

        let bool_vs_integer = json!({"anyOf": [{"const": true}, {"const": 1}]});
        assert_eq!(collapse_const_unions(&bool_vs_integer), bool_vs_integer);

        let meta = json!({
            "anyOf": [{"const": "a"}, {"const": "b"}],
            "title": "Letters",
            "description": "Two letters",
            "default": "a",
            "examples": ["a"]
        });
        assert_eq!(
            collapse_const_unions(&meta),
            json!({
                "type": "string",
                "enum": ["a", "b"],
                "title": "Letters",
                "description": "Two letters",
                "default": "a",
                "examples": ["a"]
            })
        );
    }

    #[test]
    fn a_string_a_union_accepts_is_sent_unchanged() {
        let rows =
            json!({"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "object"}]}});
        let parameters = json!({
            "type": "object",
            "anyOf": [
                {"properties": {"code": {"type": ["string", "integer"]}, "rows": rows}},
                {"properties": {"n": {"type": "integer"}}}
            ]
        });
        let mut args = json!({"code": "00123", "rows": ["{\"x\": 1}"], "n": "7"});

        let changed = coerce_tool_args(&parameters, &mut args);
        assert_eq!(changed, 1);
        assert_eq!(args["code"], "00123");
        assert_eq!(args["rows"], json!(["{\"x\": 1}"]));
        assert_eq!(args["n"], 7);
    }

    #[test]
    fn a_union_without_new_arguments_is_left_byte_identical() {
        let params = json!({
            "type": "object",
            "properties": {"m": {"type": "string"}},
            "oneOf": [{"required": ["m"]}, {"required": ["n"]}]
        });
        let (lifted, sets) = lift_root_union_properties(&params);
        assert_eq!(lifted, params);
        assert_eq!(sets, [] as [String; 0]);
    }

    #[test]
    fn properties_beside_a_ref_are_lifted_and_refs_resolve() {
        let params = json!({
            "type": "object",
            "$defs": {
                "Base": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
                "Mid": {"$ref": "#/$defs/Base", "properties": {"mid key": {"type": "string"}},
                        "required": ["mid key"]}
            },
            "anyOf": [
                {"$ref": "#/$defs/Mid", "properties": {"extra": {"type": "object"}}, "required": ["extra"]},
                {"properties": {"id": {"type": "string"},
                                "more": {"$ref": "#/anyOf/0/properties/extra"}},
                 "required": ["id", "more"]}
            ]
        });

        let (lifted, _) = lift_root_union_properties(&params);
        let properties = lifted["properties"].as_object().unwrap();
        assert!(properties.contains_key("id"));
        assert!(properties.contains_key("mid key"));
        assert!(properties.contains_key("extra"));
        assert!(properties.contains_key("more"));
        assert_eq!(lifted["required"], json!(["id"]));
        assert!(lifted["properties"]["more"].is_object());
    }

    #[test]
    fn renamed_keys_inside_a_merged_argument_are_restored() {
        let parameters = json!({
            "type": "object",
            "anyOf": [
                {"properties": {"filter": {"type": "object", "properties": {"owner name": {"type": "string"}},
                                            "required": ["owner name"]}}},
                {"properties": {"filter": {"type": "object", "properties": {"team/id": {"type": "string"}},
                                            "required": ["team/id"]}}}
            ]
        });
        let args = json!({"filter": {"owner_name": "x"}});
        let restored = unrename_tool_args(&parameters, &args, None);
        assert_eq!(restored, json!({"filter": {"owner name": "x"}}));
    }

    #[test]
    fn token_requests_ask_for_json_and_preserve_an_explicit_accept() {
        let headers = token_request_headers([("User-Agent".to_owned(), "hermes".to_owned())]);
        assert_eq!(headers.get("Accept"), Some(&"application/json".to_owned()));

        let explicit = token_request_headers([("accept".to_owned(), "text/plain".to_owned())]);
        assert_eq!(explicit.get("accept"), Some(&"text/plain".to_owned()));
        assert!(!explicit.keys().any(|name| name == "Accept"));
    }

    #[test]
    fn a_foreign_callback_leaves_the_login_pending() {
        let mut flow = OAuthLoginFlow::new();
        flow.record_authorization_url(
            "https://auth.example.invalid/authorize?response_type=code&state=st-real",
        )
        .unwrap();

        for forged in [
            "?error=access_denied&state=forged",
            "?code=evil&state=forged",
            "?error=access_denied",
            "?code=evil&state=caf%C3%A9",
        ] {
            let outcome = flow.handle_callback(forged);
            assert_eq!(outcome.status(), OAUTH_CALLBACK_REJECTED_STATUS);
            assert!(!outcome.flow_completed());
            assert!(flow.is_pending());
        }

        let outcome = flow.handle_callback("?code=good&state=st-real");
        assert_eq!(outcome.status(), OAUTH_CALLBACK_ACCEPTED_STATUS);
        assert!(outcome.flow_completed());
        assert!(flow.is_completed());
        assert_eq!(
            (
                outcome.redirect().unwrap().code(),
                outcome.redirect().unwrap().state()
            ),
            (Some("good"), Some("st-real"))
        );
    }

    #[test]
    fn paste_reader_skips_foreign_state_and_takes_the_matching_line() {
        let lines = [
            "?error=access_denied&state=other",
            "?code=c-other&state=other",
            "?code=c-mine&state=mine",
        ];
        let outcome = read_paste_callbacks(Some("mine"), lines);
        let PasteCallbackOutcome::Accepted(redirect) = outcome else {
            panic!("expected an accepted pasted callback");
        };
        assert_eq!(redirect.code(), Some("c-mine"));
        assert_eq!(redirect.state(), Some("mine"));
    }

    #[test]
    fn oauth_debug_redacts_state_and_codes() {
        let params = parse_redirect_query("code=code-value&state=state-value").unwrap();
        let debug = format!("{params:?}");
        assert!(!debug.contains("code-value"));
        assert!(!debug.contains("state-value"));
        assert!(debug.contains("<redacted>"));

        let config =
            FirecrawlClientConfig::keyed("placeholder-key", "https://firecrawl.example.invalid")
                .unwrap();
        let debug = format!("{config:?}");
        assert!(!debug.contains("placeholder-key"));
        assert!(debug.contains("firecrawl.example.invalid"));
    }

    #[test]
    fn paste_reader_honours_every_skip_word() {
        let words = ["skip", "cancel", "s", "n", "no", "q", "quit"];
        assert_eq!(OAUTH_SKIP_TOKENS, words.as_slice());
        for word in words {
            let outcome = read_paste_callbacks(Some("st-real"), [word, "?code=c&state=st-real"]);
            assert_eq!(outcome, PasteCallbackOutcome::Skipped, "{word}");
        }
    }

    #[test]
    fn blank_redirect_values_count_as_absent() {
        let params = parse_redirect_query("?code=&state=state-value&error=").unwrap();
        assert_eq!(params.code(), None);
        assert_eq!(params.state(), Some("state-value"));
        assert_eq!(params.error(), None);
        assert!(!params.is_actionable());

        let params = parse_redirect_query("code=&code=code-value").unwrap();
        assert_eq!(params.code(), Some("code-value"));

        let params = parse_redirect_query("code=%20").unwrap();
        assert_eq!(params.code(), Some(" "));

        let mut flow = OAuthLoginFlow::new();
        flow.record_authorization_url(
            "https://auth.example.invalid/authorize?response_type=code&state=st-real",
        )
        .unwrap();
        let outcome = flow.handle_callback("?code=&state=st-real");
        assert_eq!(outcome.status(), OAUTH_CALLBACK_REJECTED_STATUS);
        assert!(!outcome.flow_completed());
        assert!(flow.is_pending());

        let outcome = flow.handle_callback("?code=good&state=st-real");
        assert_eq!(outcome.status(), OAUTH_CALLBACK_ACCEPTED_STATUS);
        assert!(flow.is_completed());
    }

    #[test]
    fn failed_call_keeps_its_screenshot_beside_a_bounded_error() {
        let temp = TempDir::new().unwrap();
        let store = ToolImageStore::new(temp.path());
        let png = b"\x89PNG\r\n\x1a\n\0\0\0\0";
        let image = ImageInput::from_bytes("image/png", png, None).unwrap();
        let long_error = "Traceback ".repeat(8_000);
        let result = json!({
            "content": [
                {"type": "text", "text": long_error},
                {"type": "image", "data": image.data_base64.clone(), "mimeType": "image/png"}
            ],
            "structuredContent": null,
            "isError": true
        });

        let payload = render_call_tool_result(&result, "srv", &store);
        assert!(
            payload["error"]
                .as_str()
                .unwrap()
                .starts_with("Traceback Traceback")
        );
        assert!(payload["error"].as_str().unwrap().contains("[truncated]"));
        let images = payload["images"].as_array().unwrap();
        assert_eq!(images.len(), 1);
        let media = images[0].as_str().unwrap();
        assert!(media.starts_with("MEDIA:"));
        let path = media.strip_prefix("MEDIA:").unwrap();
        assert!(fs::read(path).unwrap().starts_with(b"\x89PNG"));
        assert!(!payload.to_string().contains(image.data_base64.as_str()));
    }

    #[test]
    fn failed_call_without_images_has_no_images_key() {
        let temp = TempDir::new().unwrap();
        let store = ToolImageStore::new(temp.path());
        let payload = render_call_tool_result(
            &json!({"content": [{"type": "text", "text": "not clickable"}], "isError": true}),
            "srv",
            &store,
        );
        assert_eq!(payload["error"], "not clickable");
        assert!(payload.get("images").is_none());
    }

    #[test]
    fn keyed_firecrawl_timeout_stays_well_inside_the_tool_deadline() {
        let config =
            FirecrawlClientConfig::keyed("placeholder-key", "https://firecrawl.example.invalid")
                .unwrap();
        assert_eq!(config.timeout(), Duration::from_secs(60));
        assert!(config.timeout() < TOOL_DISPATCH_DEADLINE);
        assert_eq!(
            firecrawl_request_timeout(FirecrawlClientMode::Keyed),
            firecrawl_request_timeout(FirecrawlClientMode::Keyless)
        );
    }

    #[test]
    fn context_limit_400s_compact_but_output_budget_complaints_do_not() {
        let overflow = classify_http_error(
            400,
            "Input exceeds the context limit (1048568 tokens). Please shorten the input.",
        );
        assert_eq!(overflow.recovery, ErrorRecovery::ContextOverflow);
        assert!(overflow.should_compress);

        let maximum = classify_http_error(
            400,
            "Input length 131393 exceeds the maximum allowed input length of 131040 tokens.",
        );
        assert_eq!(maximum.recovery, ErrorRecovery::ContextOverflow);
        assert!(maximum.should_compress);

        let request = classify_http_error(400, "The request exceeds the context limit");
        assert_eq!(request.recovery, ErrorRecovery::ContextOverflow);
        assert!(request.should_compress);

        for message in [
            "max_completion_tokens (200000) exceeds the context limit (131072)",
            "The requested output exceeds the context limit of this model",
        ] {
            let classified = classify_http_error(400, message);
            assert_eq!(classified.recovery, ErrorRecovery::FormatError);
            assert!(!classified.should_compress);
        }
    }
}
