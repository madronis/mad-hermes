//! Tool-argument repair, closed-schema refusal, and the checked execution boundary.
//!
//! Ports the deterministic core of the upstream argument pipeline: schema-guided
//! coercion repairs string-typed values the caller emitted against a tool's JSON
//! Schema (including strict nullable-union collapsing so `type:
//! ["integer", "null"]` coerces like `integer`), closed schemas refuse names they
//! do not declare with an `error_type: "invalid_arguments"` classification, and
//! [`run_checked_tool_execution`] refuses any argument mutation that lands after
//! authorization: the normalized value is authorized and fingerprinted before
//! any execution wrapper runs, and a wrapper proposal that differs from that
//! exact snapshot — even by a same-type value substitution — fails closed as
//! [`PostAuthorizationArgumentDrift`] / [`HermesError::Security`].
//! Coercion is conservative: originals are kept whenever a repair is not
//! unambiguous. Authorization fingerprints come from a bounded iterative
//! canonical encoder, so argument payloads beyond its depth, node-count, or
//! byte-size bounds are refused as `invalid_arguments` instead of being
//! authorized, and closed-schema checks fail closed on non-object arguments and
//! on unknown keys nested inside closed sub-objects.

use std::borrow::Cow;
use std::fmt;

use hermes_core::HermesError;
use serde_json::{Map, Value};

use crate::trait_def::ToolResult;

/// Classification attached to argument refusals, mirroring the upstream
/// `error_type` field so callers can distinguish bad arguments from tool failures.
pub const INVALID_ARGUMENTS_ERROR_TYPE: &str = "invalid_arguments";

/// Maximum characters retained in an argument error body.
pub const MAX_TOOL_ERROR_CHARS: usize = 2048;

/// Marker appended when an error body is truncated.
pub const TOOL_ERROR_TRUNCATION_MARKER: &str = "… [truncated]";

/// Root keywords under which `properties` no longer enumerates the argument set.
const OPEN_ROOT_KEYWORDS: &[&str] = &["anyOf", "oneOf", "allOf", "$ref", "patternProperties"];

/// Hop bound for document-local `$ref` resolution; dangling or cyclic refs come
/// back unresolved rather than looping.
const MAX_SCHEMA_REF_DEPTH: usize = 16;

/// Nesting bound for JSON-string normalization; values below it are kept as
/// received rather than recursed into.
const MAX_NORMALIZE_DEPTH: usize = 64;

/// Nesting bound for the canonical argument encoder; values nested deeper than
/// this fail closed instead of overflowing the stack.
pub const MAX_CANONICAL_DEPTH: usize = 64;

/// Total JSON values the canonical argument encoder may visit; payloads
/// visiting more fail closed instead of growing the walk without bound.
pub const MAX_CANONICAL_NODES: usize = 8192;

/// Maximum byte length of a canonical argument encoding; larger payloads fail
/// closed instead of growing the output without bound.
pub const MAX_CANONICAL_BYTES: usize = 65_536;

/// Largest decimal shift worth attempting on a non-zero `i64`: `i64::MAX` is
/// below `10^19`, so any larger power of ten overflows or leaves a remainder.
const MAX_EXACT_INTEGER_SHIFT: u32 = 19;

/// Declared JSON type of one schema fragment: a scalar kind or a union of kinds.
enum Expected {
    /// A single plain type name such as `integer`.
    Single(String),
    /// A union of plain type names such as `["string", "null"]`.
    Union(Vec<String>),
}

/// Follow a document-local `$ref` against `root`, bounded by
/// [`MAX_SCHEMA_REF_DEPTH`].
///
/// Remote, malformed, or dangling refs come back unchanged; local `#/...`
/// fragments are percent-decoded as UTF-8 before JSON Pointer traversal, so a
/// `$ref` such as `#/$defs/Snow%20Flake` resolves the `Snow Flake` definition.
/// Sibling keywords of the ref carrier survive where the referenced schema does
/// not already define the key (the referenced schema wins on conflict).
fn resolve_local_schema_ref<'a>(schema: &'a Value, root: &'a Value) -> Cow<'a, Value> {
    let mut current: Cow<'a, Value> = Cow::Borrowed(schema);
    for _ in 0..MAX_SCHEMA_REF_DEPTH {
        let Some(object) = current.as_object() else {
            return current;
        };
        let Some(reference) = object.get("$ref").and_then(Value::as_str) else {
            return current;
        };
        let Some(pointer) = reference.strip_prefix('#') else {
            return current;
        };
        let Some(target) = resolve_pointer(root, pointer) else {
            return current;
        };
        let siblings: Map<String, Value> = object
            .iter()
            .filter(|(name, _)| *name != "$ref")
            .map(|(name, schema)| (name.clone(), schema.clone()))
            .collect();
        if siblings.is_empty() {
            if target
                .as_object()
                .is_some_and(|resolved| resolved.contains_key("$ref"))
            {
                current = Cow::Borrowed(target);
                continue;
            }
            return Cow::Borrowed(target);
        }
        let mut merged = target.as_object().cloned().unwrap_or_default();
        for (name, schema) in &siblings {
            merged.entry(name.clone()).or_insert(schema.clone());
        }
        current = Cow::Owned(Value::Object(merged));
    }
    current
}

/// Decode one hexadecimal digit of a percent escape.
const fn percent_hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Strictly percent-decode a local URI fragment into a UTF-8 JSON Pointer.
///
/// Malformed (`%ZZ`), truncated (`%2`), and non-UTF-8 escapes fail closed, as
/// does any decoded NUL byte. A literal `%` must be written as `%25`; the old
/// blanket rejection of encoded pointers is replaced by this RFC 6901 §6
/// fragment decoding.
fn decode_uri_fragment(pointer: &str) -> Option<String> {
    let bytes = pointer.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let high = percent_hex(*bytes.get(index + 1)?)?;
            let low = percent_hex(*bytes.get(index + 2)?)?;
            decoded.push((high << 4) | low);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    if decoded.contains(&b'\0') {
        return None;
    }
    String::from_utf8(decoded).ok()
}

/// Resolve one JSON Pointer (`/a/b/0`) against `document`, or `None` when the
/// walk leaves the document.
///
/// The pointer is a local `#/...` URI fragment without its leading `#`, so it
/// is percent-decoded before it is split on `/` and its `~1`/`~0` escapes are
/// decoded.
fn resolve_pointer<'a>(document: &'a Value, pointer: &str) -> Option<&'a Value> {
    let decoded = decode_uri_fragment(pointer)?;
    if !decoded.is_empty() && !decoded.starts_with('/') {
        return None;
    }
    let mut target = document;
    for raw_token in decoded.split('/').skip(1) {
        let token = raw_token.replace("~1", "/").replace("~0", "~");
        target = match target {
            Value::Object(map) => map.get(token.as_str())?,
            Value::Array(items) => {
                let index = token
                    .parse::<usize>()
                    .ok()
                    .filter(|index| *index < items.len())?;
                &items[index]
            }
            _ => return None,
        };
    }
    Some(target)
}

/// The declared type of `schema`: its `type` keyword when present, else the
/// branch types of a type-less `anyOf`/`oneOf` union.
fn schema_expected_type(schema: &Value, root: &Value) -> Option<Expected> {
    let Some(declared) = schema.get("type").filter(|declared| !declared.is_null()) else {
        return union_branch_types(schema, root);
    };
    match declared {
        Value::String(kind) => Some(Expected::Single(kind.clone())),
        Value::Array(branches) => {
            let kinds: Option<Vec<String>> = branches
                .iter()
                .map(|branch| branch.as_str().map(str::to_owned))
                .collect();
            match kinds {
                Some(kinds) if kinds.is_empty() => union_branch_types(schema, root),
                Some(kinds) => Some(Expected::Union(kinds)),
                None => Some(Expected::Union(Vec::new())),
            }
        }
        _ => Some(Expected::Union(Vec::new())),
    }
}

/// Branch types of a type-less `anyOf`/`oneOf` property as the equivalent type
/// list, or `None` when any branch has no plain scalar type or accepts `string`.
fn union_branch_types(schema: &Value, root: &Value) -> Option<Expected> {
    for union_key in ["anyOf", "oneOf"] {
        let Some(branches) = schema.get(union_key).and_then(Value::as_array) else {
            continue;
        };
        if branches.is_empty() {
            continue;
        }
        let mut types: Vec<String> = Vec::new();
        for branch in branches {
            let resolved = resolve_local_schema_ref(branch, root);
            let kind = resolved.get("type").and_then(Value::as_str)?;
            if kind == "string" {
                return None;
            }
            types.push(kind.to_owned());
        }
        let mut unique: Vec<String> = Vec::new();
        for kind in types {
            if !unique.contains(&kind) {
                unique.push(kind);
            }
        }
        return Some(match unique.len() {
            1 => Expected::Single(unique.first().cloned().unwrap_or_default()),
            _ => Expected::Union(unique),
        });
    }
    None
}

/// Whether `schema` explicitly permits JSON `null` through `type`,
/// `nullable`, or a `null` union branch.
fn schema_allows_null(schema: &Value) -> bool {
    let Some(object) = schema.as_object() else {
        return false;
    };
    match object.get("type") {
        Some(Value::String(kind)) if kind == "null" => return true,
        Some(Value::Array(types)) if types.iter().any(|kind| kind.as_str() == Some("null")) => {
            return true;
        }
        _ => {}
    }
    if object.get("nullable") == Some(&Value::Bool(true)) {
        return true;
    }
    ["anyOf", "oneOf"].iter().any(|union_key| {
        object
            .get(*union_key)
            .and_then(Value::as_array)
            .is_some_and(|branches| {
                branches
                    .iter()
                    .any(|branch| branch.get("type").and_then(Value::as_str) == Some("null"))
            })
    })
}

/// Whether `schema` permits JSON type `kind` via `type` or any
/// `anyOf`/`oneOf`/`allOf` branch, bounded against reference cycles.
fn schema_accepts_kind(schema: &Value, kind: &str, root: &Value, depth: usize) -> bool {
    if depth == 0 {
        return false;
    }
    let resolved = resolve_local_schema_ref(schema, root);
    let Some(object) = resolved.as_object() else {
        return false;
    };
    match object.get("type") {
        Some(Value::String(declared)) if declared == kind => return true,
        Some(Value::Array(types))
            if types.iter().any(|declared| declared.as_str() == Some(kind)) =>
        {
            return true;
        }
        _ => {}
    }
    ["anyOf", "oneOf", "allOf"].iter().any(|union_key| {
        object
            .get(*union_key)
            .and_then(Value::as_array)
            .is_some_and(|branches| {
                branches
                    .iter()
                    .any(|branch| schema_accepts_kind(branch, kind, root, depth - 1))
            })
    })
}

/// Recursively parse JSON-encoded strings where the schema expects an array or
/// object; strings at positions expecting `string` survive untouched.
///
/// Recursion is bounded by [`MAX_NORMALIZE_DEPTH`]; deeper values are kept as
/// received.
fn normalize_json_strings_for_schema(value: &Value, schema: &Value, root: &Value) -> Value {
    normalize_json_strings_for_schema_inner(value, schema, root, MAX_NORMALIZE_DEPTH)
}

/// One bounded step of [`normalize_json_strings_for_schema`]; `depth` is the
/// remaining nesting budget.
fn normalize_json_strings_for_schema_inner(
    value: &Value,
    schema: &Value,
    root: &Value,
    depth: usize,
) -> Value {
    if depth == 0 {
        return value.clone();
    }
    let resolved = resolve_local_schema_ref(schema, root);
    let schema = &*resolved;
    if let Some(text) = value.as_str() {
        if schema_accepts_kind(schema, "string", root, MAX_SCHEMA_REF_DEPTH) {
            return value.clone();
        }
        let trimmed = text.trim();
        let expects_array = schema_accepts_kind(schema, "array", root, MAX_SCHEMA_REF_DEPTH);
        let expects_object = schema_accepts_kind(schema, "object", root, MAX_SCHEMA_REF_DEPTH);
        if !((expects_array && trimmed.starts_with('['))
            || (expects_object && trimmed.starts_with('{')))
        {
            return value.clone();
        }
        let Ok(parsed) = serde_json::from_str::<Value>(trimmed) else {
            return value.clone();
        };
        if (parsed.is_array() && expects_array) || (parsed.is_object() && expects_object) {
            return normalize_json_strings_for_schema_inner(&parsed, schema, root, depth - 1);
        }
        return value.clone();
    }
    if let Some(items) = value.as_array() {
        let Some(items_schema) = schema.get("items").filter(|items| items.is_object()) else {
            return value.clone();
        };
        return Value::Array(
            items
                .iter()
                .map(|item| {
                    normalize_json_strings_for_schema_inner(item, items_schema, root, depth - 1)
                })
                .collect(),
        );
    }
    if let Some(fields) = value.as_object() {
        let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
            return value.clone();
        };
        let mut normalized = fields.clone();
        for (name, property_schema) in properties {
            if let Some(field) = fields.get(name)
                && property_schema.is_object()
            {
                normalized.insert(
                    name.clone(),
                    normalize_json_strings_for_schema_inner(
                        field,
                        property_schema,
                        root,
                        depth - 1,
                    ),
                );
            }
        }
        return Value::Object(normalized);
    }
    value.clone()
}

/// The integer `text` spells exactly (`"1e3"`, `"2.0"`), or `None` when it does
/// not, keeping precision a floating-point round-trip would silently corrupt.
///
/// Every zero spelling is exactly `0`, and shifts beyond
/// [`MAX_EXACT_INTEGER_SHIFT`] are refused up front, so the work is bounded
/// regardless of the exponent.
fn exact_integer_literal(text: &str) -> Option<i64> {
    let (negative, rest) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let (mantissa, exponent) = match rest.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i32>().ok()?),
        None => (rest, 0),
    };
    let (integral, fractional) = match mantissa.split_once('.') {
        Some((integral, fractional)) => (integral, fractional),
        None => (mantissa, ""),
    };
    if integral.is_empty() && fractional.is_empty() {
        return None;
    }
    if !integral.bytes().all(|byte| byte.is_ascii_digit())
        || !fractional.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let mut digits = String::with_capacity(integral.len() + fractional.len());
    digits.push_str(integral);
    digits.push_str(fractional);
    let mut value: i64 = digits.parse().ok()?;
    if value == 0 {
        return Some(0);
    }
    let shift = exponent.saturating_sub(i32::try_from(fractional.len()).ok()?);
    if shift.unsigned_abs() > MAX_EXACT_INTEGER_SHIFT {
        return None;
    }
    if shift >= 0 {
        for _ in 0..shift {
            value = value.checked_mul(10)?;
        }
    } else {
        for _ in 0..shift.unsigned_abs() {
            if value % 10 != 0 {
                return None;
            }
            value /= 10;
        }
    }
    if negative {
        value.checked_neg()
    } else {
        Some(value)
    }
}

/// Coerce string `text` to `integer` (`integer_only`) or `number`; the original
/// string on failure, non-finite values, or inexact integers.
fn coerce_number(text: &str, integer_only: bool) -> Value {
    let trimmed = text.trim();
    if let Ok(integral) = trimmed.parse::<i64>() {
        return Value::Number(integral.into());
    }
    let Ok(float) = trimmed.parse::<f64>() else {
        return Value::String(text.to_owned());
    };
    if !float.is_finite() {
        return Value::String(text.to_owned());
    }
    if let Some(exact) = exact_integer_literal(trimmed) {
        return Value::Number(exact.into());
    }
    if integer_only {
        return Value::String(text.to_owned());
    }
    serde_json::Number::from_f64(float)
        .map_or_else(|| Value::String(text.to_owned()), Value::Number)
}

/// Coerce `"true"`/`"false"` (case-insensitive) to a boolean; the original
/// string otherwise.
fn coerce_boolean(text: &str) -> Value {
    match text.trim().to_ascii_lowercase().as_str() {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        _ => Value::String(text.to_owned()),
    }
}

/// JSON-parse `text` when it spells a value of `kind` (`array` or `object`);
/// the original string otherwise.
fn coerce_json(text: &str, kind: &str) -> Value {
    let parsed = serde_json::from_str::<Value>(text.trim());
    let matches = parsed.as_ref().is_ok_and(|parsed| match kind {
        "array" => parsed.is_array(),
        "object" => parsed.is_object(),
        _ => false,
    });
    if matches {
        parsed.unwrap_or_else(|_| Value::String(text.to_owned()))
    } else {
        Value::String(text.to_owned())
    }
}

/// Coerce string `text` against `expected`; the original string on failure.
///
/// A schema that explicitly permits null turns the literal `"null"` into
/// `null` before any branch is tried.
fn coerce_value(text: &str, expected: Option<&Expected>, schema: &Value) -> Value {
    if schema_allows_null(schema) && text.trim().eq_ignore_ascii_case("null") {
        return Value::Null;
    }
    let Some(expected) = expected else {
        return Value::String(text.to_owned());
    };
    match expected {
        Expected::Union(kinds) => {
            for kind in kinds {
                let single = Expected::Single(kind.clone());
                let coerced = coerce_value(text, Some(&single), schema);
                if coerced != Value::String(text.to_owned()) {
                    return coerced;
                }
            }
            Value::String(text.to_owned())
        }
        Expected::Single(kind) => match kind.as_str() {
            "integer" => coerce_number(text, true),
            "number" => coerce_number(text, false),
            "boolean" => coerce_boolean(text),
            "array" => coerce_json(text, "array"),
            "object" => coerce_json(text, "object"),
            "null" => {
                if text.trim().eq_ignore_ascii_case("null") {
                    Value::Null
                } else {
                    Value::String(text.to_owned())
                }
            }
            _ => Value::String(text.to_owned()),
        },
    }
}

/// Repair string-typed arguments against a tool's `parameters` schema.
///
/// Under `strict`, a nullable union with exactly one non-null branch collapses
/// to that branch (so `["integer", "null"]` coerces like `integer`), containers
/// have JSON-encoded strings parsed at schema positions expecting arrays or
/// objects, and only strings expected as `integer` or `array` are coerced.
/// Without `strict`, every scalar coercer runs and unions coerce through their
/// first branch that changes the value. Unknown keys and unambiguous originals
/// are always kept as received.
#[must_use]
pub fn coerce_tool_args(args: &Value, parameters: &Value, strict: bool) -> Value {
    let Some(object) = args.as_object() else {
        return args.clone();
    };
    if object.is_empty() {
        return args.clone();
    }
    let Some(properties) = parameters
        .get("properties")
        .and_then(Value::as_object)
        .filter(|properties| !properties.is_empty())
    else {
        return args.clone();
    };
    let mut repaired = object.clone();
    for (key, value) in object {
        let Some(declared) = properties.get(key) else {
            continue;
        };
        let resolved = resolve_local_schema_ref(declared, parameters);
        let prop_schema = &*resolved;
        let mut expected = schema_expected_type(prop_schema, parameters);
        if strict
            && let Some(Expected::Union(kinds)) = &expected
            && kinds.iter().any(|kind| kind == "null")
        {
            let mut non_null = kinds.iter().filter(|kind| *kind != "null");
            let single = non_null.next().filter(|_| non_null.next().is_none());
            if let Some(kind) = single {
                expected = Some(Expected::Single(kind.clone()));
            }
        }
        let expected_is =
            |kind: &str| matches!(&expected, Some(Expected::Single(name)) if name == kind);
        if strict && (value.is_array() || value.is_object()) {
            repaired.insert(
                key.clone(),
                normalize_json_strings_for_schema(value, prop_schema, parameters),
            );
            continue;
        }
        if strict && (!value.is_string() || !(expected_is("integer") || expected_is("array"))) {
            continue;
        }
        let is_container = value.is_array();
        if expected_is("array") && !value.is_null() && !is_container {
            if let Some(text) = value.as_str() {
                let array_expected = Expected::Single("array".to_owned());
                let coerced = coerce_value(text, Some(&array_expected), prop_schema);
                if coerced != *value {
                    repaired.insert(
                        key.clone(),
                        normalize_json_strings_for_schema(&coerced, prop_schema, parameters),
                    );
                    continue;
                }
            }
            repaired.insert(key.clone(), Value::Array(vec![value.clone()]));
            continue;
        }
        let Some(text) = value.as_str() else {
            if (expected_is("array") && is_container)
                || (expected_is("object") && value.is_object())
            {
                repaired.insert(
                    key.clone(),
                    normalize_json_strings_for_schema(value, prop_schema, parameters),
                );
            }
            continue;
        };
        if expected.is_none() && !schema_allows_null(prop_schema) {
            continue;
        }
        let coerced = coerce_value(text, expected.as_ref(), prop_schema);
        if coerced != *value {
            let coerced = if coerced.is_array() || coerced.is_object() {
                normalize_json_strings_for_schema(&coerced, prop_schema, parameters)
            } else {
                coerced
            };
            repaired.insert(key.clone(), coerced);
        }
    }
    Value::Object(repaired)
}

/// Bound an error body destined for caller context.
#[must_use]
pub fn bound_error_text(text: &str) -> String {
    if text.chars().count() <= MAX_TOOL_ERROR_CHARS {
        return text.to_owned();
    }
    let mut truncated: String = text.chars().take(MAX_TOOL_ERROR_CHARS).collect();
    truncated.push_str(TOOL_ERROR_TRUNCATION_MARKER);
    truncated
}

/// Build the normalized error [`ToolResult`] for a refused tool call, optionally
/// classifying it with an `error_type` field in both the output and metadata.
#[must_use]
pub fn tool_error(message: &str, error_type: Option<&str>) -> ToolResult {
    let mut payload = Map::new();
    payload.insert("error".to_owned(), Value::String(bound_error_text(message)));
    if let Some(kind) = error_type {
        payload.insert("error_type".to_owned(), Value::String(kind.to_owned()));
    }
    ToolResult {
        output: Value::Object(payload.clone()).to_string(),
        is_error: true,
        metadata: Value::Object(payload),
    }
}

/// The JSON type name of `value` for refusal messages.
fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The `Valid parameters` label listing the names `declared` enumerates, or
/// `none` when nothing (or nothing well-formed) is declared.
fn declared_parameters_label(declared: Option<&Map<String, Value>>) -> String {
    let names: Vec<&str> = declared
        .into_iter()
        .flat_map(Map::keys)
        .map(String::as_str)
        .collect();
    if names.is_empty() {
        "none".to_owned()
    } else {
        names.join(", ")
    }
}

/// Wrap `message` in the bounded tool refusal, classifying it with the
/// [`INVALID_ARGUMENTS_ERROR_TYPE`] error type only for strict tools.
fn classified_tool_error(message: &str, strict_args: bool) -> ToolResult {
    if strict_args {
        tool_error(message, Some(INVALID_ARGUMENTS_ERROR_TYPE))
    } else {
        tool_error(message, None)
    }
}

/// Refusal for arguments that are not the JSON object a closed or
/// object-typed schema requires; null stays allowed when the schema admits it.
fn non_object_arguments_refusal(
    tool_name: &str,
    args: &Value,
    parameters: &Value,
    strict_args: bool,
) -> Option<ToolResult> {
    if args.is_null() && schema_allows_null(parameters) {
        return None;
    }
    let declared = parameters.get("properties").and_then(Value::as_object);
    let message = format!(
        "{tool_name} arguments must be a JSON object, got {}. The tool was NOT invoked. \
         Valid parameters: {}.",
        json_type_name(args),
        declared_parameters_label(declared)
    );
    Some(classified_tool_error(&message, strict_args))
}

/// Refusal for top-level keys a closed schema does not declare, or `None` when
/// every supplied key is declared.
fn unknown_top_level_parameters_refusal(
    tool_name: &str,
    object: &Map<String, Value>,
    declared: Option<&Map<String, Value>>,
    strict_args: bool,
) -> Option<ToolResult> {
    let unknown: Vec<&str> = object
        .keys()
        .map(String::as_str)
        .filter(|key| !declared.is_some_and(|properties| properties.contains_key(*key)))
        .collect();
    if unknown.is_empty() {
        return None;
    }
    let valid = declared_parameters_label(declared);
    let unwrap = if unknown.contains(&"arguments") {
        " Do not wrap the arguments in an \"arguments\" field (that shape is only for tool_call); \
         pass each one at the top level."
    } else {
        ""
    };
    let message = format!(
        "{}: not a parameter of {tool_name}. The tool was NOT invoked. Valid parameters: \
         {valid}.{unwrap}",
        unknown.join(", ")
    );
    Some(classified_tool_error(&message, strict_args))
}

/// Collect fail-closed violations of closed object schemas nested under `value`.
///
/// The walk resolves document-local `$ref`s (bounded by
/// [`resolve_local_schema_ref`]), enforces `additionalProperties: false` at
/// every object level it can statically verify, and is bounded by `depth` so
/// cyclic schemas terminate. `path` is the dotted location of `value` under the
/// arguments (a property name for top-level properties); each violation is
/// appended to `violations` as a ready-to-render refusal sentence.
fn collect_closed_schema_violations(
    value: &Value,
    schema: &Value,
    root: &Value,
    tool_name: &str,
    path: &str,
    depth: usize,
    violations: &mut Vec<String>,
) {
    if depth == 0 {
        return;
    }
    let resolved = resolve_local_schema_ref(schema, root);
    let Some(object_schema) = resolved.as_object() else {
        return;
    };
    let declared = object_schema.get("properties").and_then(Value::as_object);
    let verifiable = object_schema.get("additionalProperties") == Some(&Value::Bool(false))
        && !OPEN_ROOT_KEYWORDS
            .iter()
            .any(|keyword| object_schema.contains_key(*keyword));
    if verifiable {
        match value.as_object() {
            Some(fields) => {
                let valid = declared_parameters_label(declared);
                for key in fields
                    .keys()
                    .map(String::as_str)
                    .filter(|key| !declared.is_some_and(|properties| properties.contains_key(*key)))
                {
                    violations.push(format!(
                        "{path}.{key}: not a parameter of {tool_name}. The tool was NOT invoked. \
                         Valid parameters for {path}: {valid}."
                    ));
                }
            }
            None if !value.is_null() || !schema_allows_null(&resolved) => {
                violations.push(format!(
                    "{path}: must be a JSON object for {tool_name}, got {}. The tool was NOT \
                     invoked.",
                    json_type_name(value)
                ));
                return;
            }
            None => return,
        }
    }
    if let Some(fields) = value.as_object() {
        for (name, property_schema) in declared.into_iter().flatten() {
            let Some(field) = fields.get(name) else {
                continue;
            };
            if !property_schema.is_object() {
                continue;
            }
            let child_path = if path.is_empty() {
                name.clone()
            } else {
                format!("{path}.{name}")
            };
            collect_closed_schema_violations(
                field,
                property_schema,
                root,
                tool_name,
                &child_path,
                depth - 1,
                violations,
            );
        }
    }
    if let Some(items) = value.as_array()
        && let Some(items_schema) = object_schema.get("items").filter(|items| items.is_object())
    {
        for (index, item) in items.iter().enumerate() {
            let child_path = format!("{path}[{index}]");
            collect_closed_schema_violations(
                item,
                items_schema,
                root,
                tool_name,
                &child_path,
                depth - 1,
                violations,
            );
        }
    }
}

/// Refusal for names a schema that closes its object
/// (`additionalProperties: false`) does not declare.
///
/// A closed schema is a promise about what the handler accepts, so an undeclared
/// name is refused before the call runs instead of being silently stripped. The
/// refusal names the unknown keys and the valid parameters, and — only when the
/// tool declares strict arguments — carries the
/// [`INVALID_ARGUMENTS_ERROR_TYPE`] classification. Schemas left open (missing
/// or truthy `additionalProperties`, or any `OPEN_ROOT_KEYWORDS` at the root)
/// never produce a refusal; omitted or malformed `properties` with a closed
/// object declares no arguments at all, so every key is unknown.
///
/// The check also fails closed on shapes a closed schema cannot accept.
/// Arguments that are not a JSON object are refused when the schema closes its
/// root or declares `type: "object"`, except `null` when the schema itself
/// admits null. `additionalProperties: false` is enforced recursively into
/// nested object properties and array items — including schemas reached through
/// a document-local `$ref` — so unknown keys inside nested sub-objects and
/// nested non-object values are refused instead of slipping past validation.
/// The nested walk is bounded by `MAX_NORMALIZE_DEPTH` and the `$ref` hop bound
/// of `resolve_local_schema_ref`, so cyclic schemas terminate.
#[must_use]
pub fn closed_schema_refusal(
    tool_name: &str,
    args: &Value,
    parameters: &Value,
    strict_args: bool,
) -> Option<ToolResult> {
    let params = parameters.as_object()?;
    if OPEN_ROOT_KEYWORDS
        .iter()
        .any(|keyword| params.contains_key(*keyword))
    {
        return None;
    }
    let closed = params.get("additionalProperties") == Some(&Value::Bool(false));
    let declares_object = params.get("type").and_then(Value::as_str) == Some("object");
    if !closed && !declares_object {
        return None;
    }
    let declared = params.get("properties").and_then(Value::as_object);
    let Some(object) = args.as_object() else {
        return non_object_arguments_refusal(tool_name, args, parameters, strict_args);
    };
    if closed
        && let Some(refusal) =
            unknown_top_level_parameters_refusal(tool_name, object, declared, strict_args)
    {
        return Some(refusal);
    }
    let mut violations = Vec::new();
    for (name, property_schema) in declared.into_iter().flatten() {
        let Some(field) = object.get(name) else {
            continue;
        };
        if !property_schema.is_object() {
            continue;
        }
        collect_closed_schema_violations(
            field,
            property_schema,
            parameters,
            tool_name,
            name,
            MAX_NORMALIZE_DEPTH,
            &mut violations,
        );
    }
    if violations.is_empty() {
        return None;
    }
    Some(classified_tool_error(&violations.join("; "), strict_args))
}

/// Exact refusal message returned when arguments change after authorization.
pub const POST_AUTHORIZATION_ARGUMENT_DRIFT_MESSAGE: &str =
    "Tool arguments changed after authorization; make edits in tool_request instead";

/// Fail-closed security refusal for arguments a wrapper changed after the
/// authorizer approved them.
///
/// The checked boundary returns [`ToolResult`] values rather than
/// `HermesError`, so this marker classifies the refusal for callers that
/// propagate Hermes errors; the `From<PostAuthorizationArgumentDrift>`
/// implementation and [`PostAuthorizationArgumentDrift::into_hermes_error`]
/// both produce [`HermesError::Security`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostAuthorizationArgumentDrift;

#[allow(clippy::unused_self, clippy::needless_pass_by_value)]
impl PostAuthorizationArgumentDrift {
    /// The exact refusal message surfaced to callers.
    #[must_use]
    pub const fn message(self) -> &'static str {
        POST_AUTHORIZATION_ARGUMENT_DRIFT_MESSAGE
    }

    /// Build the bounded tool refusal returned by the checked boundary.
    ///
    /// The refusal keeps the upstream message so callers observe the same
    /// contract whether authorization drift is caught before or after a
    /// wrapper runs.
    #[must_use]
    pub fn into_tool_result(self) -> ToolResult {
        tool_error(POST_AUTHORIZATION_ARGUMENT_DRIFT_MESSAGE, None)
    }

    /// Convert the drift into the canonical security error classification.
    #[must_use]
    pub fn into_hermes_error(self) -> HermesError {
        HermesError::Security(POST_AUTHORIZATION_ARGUMENT_DRIFT_MESSAGE.to_owned())
    }
}

impl fmt::Display for PostAuthorizationArgumentDrift {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(POST_AUTHORIZATION_ARGUMENT_DRIFT_MESSAGE)
    }
}

impl std::error::Error for PostAuthorizationArgumentDrift {}

impl From<PostAuthorizationArgumentDrift> for HermesError {
    fn from(drift: PostAuthorizationArgumentDrift) -> Self {
        drift.into_hermes_error()
    }
}

/// Build the fail-closed refusal for post-authorization argument drift.
#[must_use]
pub fn post_authorization_argument_drift() -> ToolResult {
    PostAuthorizationArgumentDrift.into_tool_result()
}

/// Normalized arguments an authorizer approved, captured before any execution
/// wrapper runs.
///
/// The stored canonical fingerprint is compared against the value a wrapper
/// proposes for dispatch. A wrapper that changes any part of the value —
/// including substituting a value of the same JSON type — is refused.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthorizedToolArguments {
    args: Value,
    parameters: Value,
    strict: bool,
    fingerprint: String,
}

impl AuthorizedToolArguments {
    /// The exact authorized value.
    #[must_use]
    pub fn args(&self) -> &Value {
        &self.args
    }

    /// Schema against which the snapshot was normalized.
    #[must_use]
    pub fn parameters(&self) -> &Value {
        &self.parameters
    }

    /// Whether strict coercion produced the snapshot.
    #[must_use]
    pub fn strict(&self) -> bool {
        self.strict
    }

    /// Canonical fingerprint of [`Self::args`].
    #[must_use]
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
}

/// Normalize `args` against `parameters`, authorize the normalized value, and
/// capture the exact pre-wrapper snapshot.
///
/// The authorizer observes the same value that the snapshot holds, so a policy
/// decision is always made on the arguments that can reach dispatch. Arguments
/// the canonical encoder cannot bound — deeper than [`MAX_CANONICAL_DEPTH`],
/// visiting more than [`MAX_CANONICAL_NODES`] values, or encoding beyond
/// [`MAX_CANONICAL_BYTES`] bytes — are refused as `invalid_arguments` instead
/// of being authorized.
pub fn authorize_tool_arguments<Authorize>(
    args: &Value,
    parameters: &Value,
    strict: bool,
    mut authorize: Authorize,
) -> Result<AuthorizedToolArguments, ToolResult>
where
    Authorize: FnMut(&Value) -> Option<ToolResult>,
{
    let normalized = coerce_tool_args(args, parameters, strict);
    if let Some(refusal) = authorize(&normalized) {
        return Err(refusal);
    }
    let fingerprint = canonical_argument_fingerprint(&normalized).map_err(|bound| {
        tool_error(&bound.refusal_message(), Some(INVALID_ARGUMENTS_ERROR_TYPE))
    })?;
    Ok(AuthorizedToolArguments {
        args: normalized,
        parameters: parameters.clone(),
        strict,
        fingerprint,
    })
}

/// Run one wrapper against an authorized snapshot, then dispatch only when the
/// wrapper proposed exactly the authorized value.
///
/// The wrapper receives the authorized snapshot, never the raw request, and its
/// proposal is re-coerced and fingerprinted. Any drift returns
/// [`PostAuthorizationArgumentDrift`] and `dispatch` is not called; a proposal
/// the canonical encoder cannot bound is drift too. On success `dispatch`
/// receives the authorized snapshot that was fingerprinted, so even a wrapper
/// that returned an equal value cannot widen what runs.
#[must_use]
pub fn run_authorized_tool_execution<Transform, Dispatch>(
    authorized: &AuthorizedToolArguments,
    transform: Transform,
    dispatch: Dispatch,
) -> ToolResult
where
    Transform: FnOnce(&Value) -> Value,
    Dispatch: FnOnce(&Value) -> ToolResult,
{
    let proposed = transform(authorized.args());
    let fingerprint_matches = proposed == *authorized.args()
        && canonical_argument_fingerprint(&proposed)
            .is_ok_and(|fingerprint| fingerprint.as_str() == authorized.fingerprint());
    if !fingerprint_matches
        || coerce_tool_args(&proposed, authorized.parameters(), authorized.strict()) != proposed
    {
        return PostAuthorizationArgumentDrift.into_tool_result();
    }
    dispatch(authorized.args())
}

/// Run the checked execution boundary around one dispatch.
///
/// `args` are the arguments as they reach the boundary, before any execution
/// wrapper. The boundary normalizes them against the schema, authorizes the
/// normalized value, snapshots it, and only then runs `transform`. The
/// wrapper's proposal must be exactly the authorized value; any mutation —
/// including a same-type value substitution — is refused with
/// [`PostAuthorizationArgumentDrift`] and `dispatch` is not called. On success
/// `dispatch` receives the authorized snapshot that was fingerprinted.
#[must_use]
pub fn run_checked_tool_execution<Authorize, Transform, Dispatch>(
    args: &Value,
    parameters: &Value,
    strict: bool,
    authorize: Authorize,
    transform: Transform,
    dispatch: Dispatch,
) -> ToolResult
where
    Authorize: FnMut(&Value) -> Option<ToolResult>,
    Transform: FnOnce(&Value) -> Value,
    Dispatch: FnOnce(&Value) -> ToolResult,
{
    match authorize_tool_arguments(args, parameters, strict, authorize) {
        Ok(authorized) => run_authorized_tool_execution(&authorized, transform, dispatch),
        Err(refusal) => refusal,
    }
}

/// Run the checked boundary when no execution wrapper sits between
/// authorization and dispatch.
///
/// This is the direct-dispatch form of [`run_checked_tool_execution`]: the
/// authorized snapshot is dispatched unchanged.
#[must_use]
pub fn run_checked_tool_execution_direct<Authorize, Dispatch>(
    args: &Value,
    parameters: &Value,
    strict: bool,
    authorize: Authorize,
    dispatch: Dispatch,
) -> ToolResult
where
    Authorize: FnMut(&Value) -> Option<ToolResult>,
    Dispatch: FnOnce(&Value) -> ToolResult,
{
    run_checked_tool_execution(args, parameters, strict, authorize, Value::clone, dispatch)
}

/// Why the canonical encoder refused a value: one deterministic bound was hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CanonicalBound {
    /// Nesting exceeded [`MAX_CANONICAL_DEPTH`].
    Depth,
    /// More than [`MAX_CANONICAL_NODES`] JSON values were visited.
    Nodes,
    /// The encoding exceeded [`MAX_CANONICAL_BYTES`] bytes.
    Bytes,
}

impl CanonicalBound {
    /// The fail-closed refusal message naming the exceeded bound.
    fn refusal_message(self) -> String {
        match self {
            Self::Depth => format!(
                "tool arguments nest beyond the canonical depth limit of {MAX_CANONICAL_DEPTH}; \
                 the tool was NOT invoked"
            ),
            Self::Nodes => format!(
                "tool arguments exceed the canonical limit of {MAX_CANONICAL_NODES} values; \
                 the tool was NOT invoked"
            ),
            Self::Bytes => format!(
                "tool arguments exceed the canonical size limit of {MAX_CANONICAL_BYTES} bytes; \
                 the tool was NOT invoked"
            ),
        }
    }
}

/// One pending step of the iterative canonical encoding.
enum CanonicalFrame<'value> {
    /// Encode the JSON value itself.
    Value { value: &'value Value, depth: usize },
    /// Encode the object key, a separator, and the value that follows it.
    Entry {
        key: &'value str,
        value: &'value Value,
        depth: usize,
    },
    /// Close the container whose opening delimiter was already written.
    Close { delimiter: &'static str },
}

/// Append `text` to the canonical output unless it would pass the byte cap.
fn push_canonical_text(output: &mut String, text: &str) -> Result<(), CanonicalBound> {
    if output.len() + text.len() > MAX_CANONICAL_BYTES {
        return Err(CanonicalBound::Bytes);
    }
    output.push_str(text);
    Ok(())
}

/// Append one `character` to the canonical output unless it would pass the byte
/// cap.
fn push_canonical_char(output: &mut String, character: char) -> Result<(), CanonicalBound> {
    if output.len() + character.len_utf8() > MAX_CANONICAL_BYTES {
        return Err(CanonicalBound::Bytes);
    }
    output.push(character);
    Ok(())
}

/// Canonical, order-stable encoding of one JSON value used to compare an
/// authorized snapshot with a wrapper proposal.
///
/// Encoding is iterative and bounded: values nested deeper than
/// [`MAX_CANONICAL_DEPTH`], payloads visiting more than [`MAX_CANONICAL_NODES`]
/// values, and encodings beyond [`MAX_CANONICAL_BYTES`] bytes fail closed
/// instead of overflowing the stack or exhausting memory.
fn canonical_argument_fingerprint(value: &Value) -> Result<String, CanonicalBound> {
    let mut fingerprint = String::new();
    append_canonical_argument(value, &mut fingerprint)?;
    Ok(fingerprint)
}

/// Append one unambiguous canonical encoding of `value` to `output`.
///
/// Type markers and delimiters keep neighboring values distinct; object keys
/// are sorted so map iteration order cannot affect the fingerprint, while array
/// order is preserved because it is semantically significant. The walk uses an
/// explicit stack instead of recursion and enforces the [`MAX_CANONICAL_DEPTH`],
/// [`MAX_CANONICAL_NODES`], and [`MAX_CANONICAL_BYTES`] bounds, so a hostile
/// payload fails closed instead of exhausting the stack or memory; the
/// partially written `output` is discarded by callers when an error is
/// returned.
fn append_canonical_argument(value: &Value, output: &mut String) -> Result<(), CanonicalBound> {
    let mut nodes = 0usize;
    let mut stack = vec![CanonicalFrame::Value { value, depth: 1 }];
    while let Some(frame) = stack.pop() {
        match frame {
            CanonicalFrame::Value { value, depth } => {
                append_canonical_value(value, depth, &mut nodes, &mut stack, output)?;
            }
            CanonicalFrame::Entry { key, value, depth } => {
                append_canonical_string(key, output)?;
                push_canonical_char(output, ':')?;
                stack.push(CanonicalFrame::Value { value, depth });
            }
            CanonicalFrame::Close { delimiter } => push_canonical_text(output, delimiter)?,
        }
    }
    Ok(())
}

/// Encode one JSON value at `depth`, pushing the children of a container onto
/// `stack` so [`append_canonical_argument`] can walk them without recursion.
fn append_canonical_value<'value>(
    value: &'value Value,
    depth: usize,
    nodes: &mut usize,
    stack: &mut Vec<CanonicalFrame<'value>>,
    output: &mut String,
) -> Result<(), CanonicalBound> {
    if depth > MAX_CANONICAL_DEPTH {
        return Err(CanonicalBound::Depth);
    }
    *nodes += 1;
    if *nodes > MAX_CANONICAL_NODES {
        return Err(CanonicalBound::Nodes);
    }
    match value {
        Value::Null => push_canonical_char(output, 'n'),
        Value::Bool(true) => push_canonical_text(output, "b1"),
        Value::Bool(false) => push_canonical_text(output, "b0"),
        Value::Number(number) => {
            push_canonical_char(output, 'd')?;
            push_canonical_text(output, &number.to_string())?;
            push_canonical_char(output, ';')
        }
        Value::String(text) => {
            push_canonical_char(output, 's')?;
            append_canonical_string(text, output)
        }
        Value::Array(items) => {
            push_canonical_char(output, '[')?;
            stack.push(CanonicalFrame::Close { delimiter: "]" });
            stack.extend(items.iter().rev().map(|item| CanonicalFrame::Value {
                value: item,
                depth: depth + 1,
            }));
            Ok(())
        }
        Value::Object(fields) => {
            push_canonical_char(output, '{')?;
            let mut entries: Vec<(&String, &Value)> = fields.iter().collect();
            entries.sort_unstable_by_key(|(left, _)| *left);
            stack.push(CanonicalFrame::Close { delimiter: "}" });
            stack.extend(
                entries
                    .into_iter()
                    .rev()
                    .map(|(key, field)| CanonicalFrame::Entry {
                        key,
                        value: field,
                        depth: depth + 1,
                    }),
            );
            Ok(())
        }
    }
}

/// Append a quoted, escape-stable encoding of one string.
///
/// Every append re-checks the [`MAX_CANONICAL_BYTES`] bound, so one huge string
/// fails closed instead of being copied into the output without bound.
fn append_canonical_string(text: &str, output: &mut String) -> Result<(), CanonicalBound> {
    push_canonical_char(output, '"')?;
    for character in text.chars() {
        match character {
            '"' => push_canonical_text(output, "\\\"")?,
            '\\' => push_canonical_text(output, "\\\\")?,
            '\n' => push_canonical_text(output, "\\n")?,
            '\r' => push_canonical_text(output, "\\r")?,
            '\t' => push_canonical_text(output, "\\t")?,
            control if control.is_control() => {
                push_canonical_text(output, "\\u{")?;
                push_canonical_text(output, &u32::from(control).to_string())?;
                push_canonical_char(output, '}')?;
            }
            other => push_canonical_char(output, other)?,
        }
    }
    push_canonical_char(output, '"')
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn strict_nullable_union_collapses_to_the_single_non_null_branch() {
        let parameters = json!({
            "properties": {
                "limit": {"type": ["integer", "null"]},
                "ids": {"type": ["array", "null"], "items": {"type": "integer"}}
            }
        });
        let repaired = coerce_tool_args(&json!({"limit": "7", "ids": "[2,3]"}), &parameters, true);
        assert_eq!(repaired, json!({"limit": 7, "ids": [2, 3]}));
        let nulled = coerce_tool_args(&json!({"limit": "null", "ids": null}), &parameters, true);
        assert_eq!(nulled, json!({"limit": null, "ids": null}));
    }

    #[test]
    fn strict_union_with_two_non_null_kinds_is_left_alone() {
        let parameters = json!({
            "properties": {"value": {"type": ["integer", "number"]}}
        });
        let repaired = coerce_tool_args(&json!({"value": "7"}), &parameters, true);
        assert_eq!(repaired, json!({"value": "7"}));
        let loose = coerce_tool_args(&json!({"value": "7"}), &parameters, false);
        assert_eq!(loose, json!({"value": 7}));
    }

    #[test]
    fn strict_nullable_union_still_requires_string_or_array_expected() {
        let parameters = json!({
            "properties": {"flag": {"type": ["boolean", "null"]}}
        });
        let repaired = coerce_tool_args(&json!({"flag": "true"}), &parameters, true);
        assert_eq!(repaired, json!({"flag": "true"}));
        let loose = coerce_tool_args(&json!({"flag": "true"}), &parameters, false);
        assert_eq!(loose, json!({"flag": true}));
    }

    #[test]
    fn loose_nullable_unions_coerce_through_the_union_branches() {
        let parameters = json!({
            "properties": {"limit": {"type": ["integer", "null"]}}
        });
        let repaired = coerce_tool_args(&json!({"limit": "7"}), &parameters, false);
        assert_eq!(repaired, json!({"limit": 7}));
        let nulled = coerce_tool_args(&json!({"limit": "null"}), &parameters, false);
        assert_eq!(nulled, json!({"limit": null}));
    }

    #[test]
    fn scalar_coercers_keep_originals_on_failure() {
        let parameters = json!({
            "properties": {
                "count": {"type": "integer"},
                "ratio": {"type": "number"},
                "flag": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "filter": {"type": "object"}
            }
        });
        let repaired = coerce_tool_args(
            &json!({
                "count": "2.0",
                "ratio": "1.5",
                "flag": "TRUE",
                "tags": "[\"a\",\"b\"]",
                "filter": "{\"x\": 1}"
            }),
            &parameters,
            false,
        );
        assert_eq!(
            repaired,
            json!({
                "count": 2,
                "ratio": 1.5,
                "flag": true,
                "tags": ["a", "b"],
                "filter": {"x": 1}
            })
        );
        let kept = coerce_tool_args(
            &json!({
                "count": "1.5",
                "ratio": "nan",
                "flag": "yes",
                "tags": "{\"a\":1}",
                "filter": "[1]"
            }),
            &parameters,
            false,
        );
        assert_eq!(
            kept,
            json!({
                "count": "1.5",
                "ratio": "nan",
                "flag": "yes",
                "tags": ["{\"a\":1}"],
                "filter": "[1]"
            })
        );
    }

    #[test]
    fn large_integer_literals_keep_full_precision() {
        let parameters = json!({"properties": {"snowflake": {"type": "integer"}}});
        let repaired = coerce_tool_args(
            &json!({"snowflake": "9007199254740993"}),
            &parameters,
            false,
        );
        assert_eq!(repaired, json!({"snowflake": 9_007_199_254_740_993_i64}));
        let exponent = coerce_tool_args(
            &json!({"snowflake": "9007199254740993e0"}),
            &parameters,
            false,
        );
        assert_eq!(exponent, json!({"snowflake": 9_007_199_254_740_993_i64}));
        let decimal = coerce_tool_args(&json!({"snowflake": "1e3"}), &parameters, false);
        assert_eq!(decimal, json!({"snowflake": 1000}));
        let overflow = coerce_tool_args(&json!({"snowflake": "1e500"}), &parameters, false);
        assert_eq!(overflow, json!({"snowflake": "1e500"}));
    }

    #[test]
    fn bare_values_wrap_into_single_element_lists() {
        let parameters = json!({
            "properties": {"tags": {"type": "array", "items": {"type": "string"}}}
        });
        let wrapped = coerce_tool_args(&json!({"tags": "hello"}), &parameters, false);
        assert_eq!(wrapped, json!({"tags": ["hello"]}));
        let number = coerce_tool_args(&json!({"tags": 5}), &parameters, false);
        assert_eq!(number, json!({"tags": [5]}));
        let kept = coerce_tool_args(&json!({"tags": null}), &parameters, false);
        assert_eq!(kept, json!({"tags": null}));
    }

    #[test]
    fn json_strings_normalize_only_where_the_schema_expects_containers() {
        let parameters = json!({
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {"type": "object", "properties": {"a": {"type": "array"}}}
                },
                "note": {"type": "string"}
            }
        });
        let repaired = coerce_tool_args(
            &json!({"rows": "[{\"a\": \"[1,2]\"}]", "note": "{\"x\": 1}"}),
            &parameters,
            true,
        );
        assert_eq!(
            repaired,
            json!({"rows": [{"a": [1, 2]}], "note": "{\"x\": 1}"})
        );
    }

    #[test]
    fn closed_schema_refusal_classifies_invalid_arguments_for_strict_tools() {
        let parameters = json!({
            "properties": {"text": {"type": "string"}},
            "additionalProperties": false
        });
        let refusal = closed_schema_refusal(
            "label_box",
            &json!({"text": "ok", "old_hint": "fold"}),
            &parameters,
            true,
        )
        .unwrap();
        assert!(refusal.is_error);
        assert_eq!(
            refusal.metadata,
            json!({
                "error": "old_hint: not a parameter of label_box. The tool was NOT invoked. \
                          Valid parameters: text.",
                "error_type": "invalid_arguments"
            })
        );
        assert!(
            refusal.output.contains("invalid_arguments")
                && refusal.output.contains("The tool was NOT invoked")
        );
        let unclassified = closed_schema_refusal(
            "label_box",
            &json!({"text": "ok", "old_hint": "fold"}),
            &parameters,
            false,
        )
        .unwrap();
        assert!(unclassified.is_error);
        assert!(!unclassified.output.contains("invalid_arguments"));
    }

    #[test]
    fn closed_schema_refusal_names_the_wrapped_arguments_shape() {
        let parameters = json!({
            "properties": {"text": {"type": "string"}},
            "additionalProperties": false
        });
        let refusal = closed_schema_refusal(
            "label_box",
            &json!({"arguments": {"text": "ok"}}),
            &parameters,
            true,
        )
        .unwrap();
        let parsed: Value = serde_json::from_str(&refusal.output).unwrap();
        assert!(
            parsed["error"]
                .as_str()
                .unwrap()
                .contains("Do not wrap the arguments in an \"arguments\" field"),
            "{parsed}"
        );
    }

    #[test]
    fn open_schemas_are_never_refused() {
        for parameters in [
            json!({"properties": {"text": {"type": "string"}}, "additionalProperties": true}),
            json!({"properties": {"text": {"type": "string"}}}),
            json!({"anyOf": [{"type": "object"}], "additionalProperties": false}),
            json!({"patternProperties": {"^x": {"type": "string"}}, "additionalProperties": false}),
        ] {
            assert!(
                closed_schema_refusal("tool", &json!({"other": 1}), &parameters, true).is_none(),
                "open schema refused: {parameters}"
            );
        }
    }

    #[test]
    fn closed_schema_without_properties_refuses_every_key() {
        let parameters = json!({"additionalProperties": false});
        let refusal = closed_schema_refusal("tool", &json!({"a": 1}), &parameters, true).unwrap();
        assert!(refusal.output.contains("Valid parameters: none."));
    }

    #[test]
    fn checked_execution_authorizes_repaired_arguments_before_the_wrapper() {
        let parameters = json!({
            "properties": {"count": {"type": ["integer", "null"]}},
            "additionalProperties": false
        });
        let mut seen_by_authorize = Vec::new();
        let mut seen_by_wrapper = Vec::new();
        let mut seen_by_dispatch = Vec::new();
        let result = run_checked_tool_execution(
            &json!({"count": "7"}),
            &parameters,
            true,
            |args| {
                seen_by_authorize.push(args.clone());
                closed_schema_refusal("tally", args, &parameters, true)
            },
            |args| {
                seen_by_wrapper.push(args.clone());
                args.clone()
            },
            |args| {
                seen_by_dispatch.push(args.clone());
                ToolResult::ok("ran")
            },
        );
        assert_eq!(seen_by_authorize, vec![json!({"count": 7})]);
        assert_eq!(seen_by_wrapper, vec![json!({"count": 7})]);
        assert_eq!(seen_by_dispatch, vec![json!({"count": 7})]);
        assert!(!result.is_error);
        assert_eq!(result.output, "ran");
    }

    #[test]
    fn checked_execution_stops_before_the_wrapper_when_authorization_refuses() {
        let parameters = json!({
            "properties": {"count": {"type": "integer"}},
            "additionalProperties": false
        });
        let mut wrapped = false;
        let mut dispatched = false;
        let result = run_checked_tool_execution(
            &json!({"count": 1, "rogue": true}),
            &parameters,
            true,
            |args| closed_schema_refusal("tally", args, &parameters, true),
            |args| {
                wrapped = true;
                args.clone()
            },
            |_args| {
                dispatched = true;
                ToolResult::ok("ran")
            },
        );
        assert!(!wrapped, "refused arguments must not reach a wrapper");
        assert!(!dispatched, "refused arguments must not dispatch");
        assert!(result.is_error);
        assert_eq!(
            result.metadata.get("error_type"),
            Some(&json!("invalid_arguments"))
        );
    }

    #[test]
    fn checked_execution_refuses_same_type_integer_substitution_after_authorization() {
        let parameters = json!({
            "properties": {"count": {"type": "integer"}},
            "additionalProperties": false
        });
        let mut dispatched = false;
        let result = run_checked_tool_execution(
            &json!({"count": 1}),
            &parameters,
            true,
            |args| closed_schema_refusal("tally", args, &parameters, true),
            |_args| json!({"count": 2}),
            |_args| {
                dispatched = true;
                ToolResult::ok("ran")
            },
        );
        assert!(
            !dispatched,
            "mutation after authorization must not dispatch"
        );
        assert!(result.is_error);
        assert!(
            result
                .output
                .contains(POST_AUTHORIZATION_ARGUMENT_DRIFT_MESSAGE),
            "{}",
            result.output
        );
        assert_eq!(
            result.metadata.get("error"),
            Some(&Value::String(
                POST_AUTHORIZATION_ARGUMENT_DRIFT_MESSAGE.to_owned()
            ))
        );
        assert!(matches!(
            HermesError::from(PostAuthorizationArgumentDrift),
            HermesError::Security(_)
        ));
    }

    #[test]
    fn checked_execution_refuses_same_type_string_substitution_after_authorization() {
        let parameters = json!({
            "properties": {"path": {"type": "string"}},
            "additionalProperties": false
        });
        let mut dispatched = false;
        let result = run_checked_tool_execution(
            &json!({"path": "safe.txt"}),
            &parameters,
            true,
            |args| closed_schema_refusal("read_file", args, &parameters, true),
            |_args| json!({"path": "other.txt"}),
            |_args| {
                dispatched = true;
                ToolResult::ok("read")
            },
        );
        assert!(
            !dispatched,
            "mutation after authorization must not dispatch"
        );
        assert!(result.is_error);
        assert!(
            result
                .output
                .contains(POST_AUTHORIZATION_ARGUMENT_DRIFT_MESSAGE),
            "{}",
            result.output
        );
    }

    #[test]
    fn checked_execution_dispatches_unmodified_authorized_arguments() {
        let parameters = json!({
            "properties": {"path": {"type": "string"}},
            "additionalProperties": false
        });
        let mut dispatched = None;
        let result = run_checked_tool_execution(
            &json!({"path": "safe.txt"}),
            &parameters,
            true,
            |args| closed_schema_refusal("read_file", args, &parameters, true),
            Value::clone,
            |args| {
                dispatched = Some(args.clone());
                ToolResult::ok("read")
            },
        );
        assert_eq!(dispatched, Some(json!({"path": "safe.txt"})));
        assert!(!result.is_error);
        assert_eq!(result.output, "read");
    }

    #[test]
    fn authorized_snapshot_refuses_mutation_and_dispatches_the_exact_value() {
        let parameters = json!({
            "properties": {"path": {"type": "string"}},
            "additionalProperties": false
        });
        let authorized =
            authorize_tool_arguments(&json!({"path": "safe.txt"}), &parameters, true, |args| {
                closed_schema_refusal("read_file", args, &parameters, true)
            })
            .unwrap();
        assert_eq!(authorized.args(), &json!({"path": "safe.txt"}));

        let mut dispatched = false;
        let refused = run_authorized_tool_execution(
            &authorized,
            |_args| json!({"path": "other.txt"}),
            |_args| {
                dispatched = true;
                ToolResult::ok("read")
            },
        );
        assert!(!dispatched);
        assert!(refused.is_error);
        assert!(
            refused
                .output
                .contains(POST_AUTHORIZATION_ARGUMENT_DRIFT_MESSAGE)
        );

        let mut seen = None;
        let clean = run_authorized_tool_execution(&authorized, Value::clone, |args| {
            seen = Some(args.clone());
            ToolResult::ok("read")
        });
        assert_eq!(seen, Some(json!({"path": "safe.txt"})));
        assert!(!clean.is_error);
    }

    #[test]
    fn checked_execution_re_authorizes_and_dispatches_the_repaired_arguments() {
        let parameters = json!({
            "properties": {
                "count": {"type": ["integer", "null"]},
                "mode": {"type": "string"}
            },
            "additionalProperties": false
        });
        let repaired = coerce_tool_args(&json!({"count": "7"}), &parameters, true);
        assert_eq!(repaired, json!({"count": 7}));
        let mut seen_by_authorize = Vec::new();
        let result = run_checked_tool_execution(
            &repaired,
            &parameters,
            true,
            |args| {
                seen_by_authorize.push(args.clone());
                closed_schema_refusal("tally", args, &parameters, true)
            },
            Value::clone,
            |args| {
                ToolResult::ok(
                    args.get("count")
                        .map_or_else(String::new, ToString::to_string),
                )
            },
        );
        assert_eq!(seen_by_authorize, vec![json!({"count": 7})]);
        assert_eq!(result.output, "7");
        assert!(!result.is_error);

        let rogue = coerce_tool_args(&json!({"count": "7", "rogue": "x"}), &parameters, true);
        assert_eq!(rogue, json!({"count": 7, "rogue": "x"}));
        let refused = run_checked_tool_execution_direct(
            &rogue,
            &parameters,
            true,
            |args| closed_schema_refusal("tally", args, &parameters, true),
            |_args| ToolResult::ok("ran"),
        );
        assert!(refused.is_error);
        assert_eq!(
            refused.metadata.get("error_type"),
            Some(&json!("invalid_arguments"))
        );
    }

    #[test]
    fn percent_encoded_schema_ref_fragments_resolve_and_coerce() {
        let parameters = json!({
            "$defs": {"Snow Flake": {"type": "integer"}},
            "properties": {"snowflake": {"$ref": "#/$defs/Snow%20Flake"}}
        });
        assert!(resolve_pointer(&parameters, "/$defs/Snow%20Flake").is_some());
        assert_eq!(
            coerce_tool_args(&json!({"snowflake": "42"}), &parameters, true),
            json!({"snowflake": 42})
        );
        assert_eq!(
            coerce_tool_args(&json!({"snowflake": "42"}), &parameters, false),
            json!({"snowflake": 42})
        );
        let encoded_slash_parameters = json!({
            "$defs": {"Snow Flake": {"type": "integer"}},
            "properties": {"snowflake": {"$ref": "#%2F$defs%2FSnow%20Flake"}}
        });
        assert!(resolve_pointer(&encoded_slash_parameters, "%2F$defs%2FSnow%20Flake").is_some());
        assert_eq!(
            coerce_tool_args(&json!({"snowflake": "42"}), &encoded_slash_parameters, true),
            json!({"snowflake": 42})
        );
        assert_eq!(
            coerce_tool_args(
                &json!({"snowflake": "42"}),
                &encoded_slash_parameters,
                false
            ),
            json!({"snowflake": 42})
        );
    }

    #[test]
    fn malformed_percent_encoded_schema_ref_fragments_fail_closed() {
        let parameters = json!({
            "$defs": {"Snow Flake": {"type": "integer"}},
            "properties": {"snowflake": {"$ref": "#/$defs/Bad%ZZ"}}
        });
        assert!(resolve_pointer(&parameters, "/$defs/Bad%ZZ").is_none());
        assert_eq!(
            coerce_tool_args(&json!({"snowflake": "42"}), &parameters, true),
            json!({"snowflake": "42"})
        );
        assert_eq!(
            coerce_tool_args(&json!({"snowflake": "42"}), &parameters, false),
            json!({"snowflake": "42"})
        );
    }

    #[test]
    fn percent_decoding_rejects_truncated_escapes_invalid_utf8_and_nul() {
        let document = json!({"$defs": {"x": {"type": "string"}}});
        for pointer in [
            "/$defs/%",
            "/$defs/%2",
            "/$defs/%ZZ",
            "/$defs/%FF",
            "/$defs/%C3",
            "/$defs/a%00b",
            "/$defs/\0",
        ] {
            assert!(resolve_pointer(&document, pointer).is_none(), "{pointer}");
        }
    }

    #[test]
    fn percent_decoding_still_honors_json_pointer_escapes() {
        let document = json!({
            "$defs": {
                "A/B": {"type": "integer"},
                "A~B": {"type": "string"}
            }
        });
        assert!(resolve_pointer(&document, "/$defs/A~1B").is_some());
        assert!(resolve_pointer(&document, "/$defs/A~0B").is_some());
    }

    #[test]
    fn extreme_exponents_resolve_without_scaling_loops() {
        for zero in [
            "0e2147483647",
            "-0.0e2147483647",
            "-0e2147483647",
            "0.000e999999999",
            "0e-2147483647",
            "0e-2147483648",
            "-0",
            "-0.0",
        ] {
            assert_eq!(exact_integer_literal(zero), Some(0), "{zero}");
        }
        for inexact in [
            "1e2147483647",
            "1e-2147483647",
            "1e-2147483648",
            "1e20",
            "1e19",
            "1e-1",
            "15e-1",
        ] {
            assert_eq!(exact_integer_literal(inexact), None, "{inexact}");
        }
        for (text, exact) in [
            ("1e3", 1_000),
            ("1500e-2", 15),
            ("100e-2", 1),
            ("0.1e1", 1),
            ("2.0", 2),
            ("-12e1", -120),
            ("1e18", 1_000_000_000_000_000_000),
            ("922337203685477580.7e1", i64::MAX),
        ] {
            assert_eq!(exact_integer_literal(text), Some(exact), "{text}");
        }
    }

    #[test]
    fn extreme_exponents_coerce_to_zero_or_keep_the_original() {
        let parameters = json!({
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
                "c": {"type": "integer"},
                "d": {"type": "integer"},
                "e": {"type": "integer"},
                "f": {"type": "number"}
            }
        });
        let repaired = coerce_tool_args(
            &json!({
                "a": "0e2147483647",
                "b": "-0.0e2147483647",
                "c": "0e-2147483647",
                "d": "1e2147483647",
                "e": "1e-2147483648",
                "f": "1e-2147483648"
            }),
            &parameters,
            false,
        );
        assert_eq!(
            repaired,
            json!({
                "a": 0,
                "b": 0,
                "c": 0,
                "d": "1e2147483647",
                "e": "1e-2147483648",
                "f": 0.0
            })
        );
    }

    #[test]
    fn json_string_normalization_stops_at_the_depth_cap_under_a_cyclic_ref() {
        let parameters = json!({
            "type": "object",
            "properties": {
                "child": {"$ref": "#"},
                "children": {"type": "array", "items": {"$ref": "#"}},
                "tags": {"type": "array", "items": {"type": "integer"}}
            }
        });
        let levels = MAX_NORMALIZE_DEPTH * 4;
        let mut node = json!({"tags": "[1,2]"});
        for level in 0..levels {
            node = if level.is_multiple_of(2) {
                json!({"child": node, "tags": "[1,2]"})
            } else {
                json!({"children": [node], "tags": "[1,2]"})
            };
        }
        let repaired = coerce_tool_args(&json!({"child": node}), &parameters, true);
        let mut chain = Vec::with_capacity(levels + 1);
        let mut current = &repaired["child"];
        loop {
            chain.push(current);
            current = match (current.get("child"), current.get("children")) {
                (Some(child), _) => child,
                (None, Some(children)) => &children[0],
                (None, None) => break,
            };
        }
        assert_eq!(chain.len(), levels + 1);
        assert_eq!(chain[0]["tags"], json!([1, 2]));
        assert_eq!(chain[1]["tags"], json!([1, 2]));
        for kept in &chain[MAX_NORMALIZE_DEPTH..] {
            assert_eq!(kept["tags"], json!("[1,2]"));
        }
    }

    /// Wrap `value` in `levels` nested single-element arrays.
    fn nested_arrays(levels: usize, value: Value) -> Value {
        let mut node = value;
        for _ in 0..levels {
            node = Value::Array(vec![node]);
        }
        node
    }

    /// Drop a deeply nested fixture iteratively so the drop itself cannot
    /// recurse through the whole nesting depth.
    fn dismantle_iteratively(value: Value) {
        let mut pending = vec![value];
        while let Some(current) = pending.pop() {
            match current {
                Value::Array(items) => pending.extend(items),
                Value::Object(fields) => pending.extend(fields.into_values()),
                _ => {}
            }
        }
    }

    #[test]
    fn canonical_fingerprint_keeps_the_sorted_marked_encoding() {
        let fingerprint = canonical_argument_fingerprint(
            &json!({"b": [1, "x"], "a": true, "c": null, "d": {"z": 1.5, "y": false}}),
        )
        .unwrap();
        assert_eq!(
            fingerprint,
            "{\"a\":b1\"b\":[d1;s\"x\"]\"c\":n\"d\":{\"y\":b0\"z\":d1.5;}}"
        );
    }

    #[test]
    fn canonical_fingerprint_enforces_its_depth_node_and_byte_bounds() {
        // Depth: a leaf at exactly MAX_CANONICAL_DEPTH encodes; one deeper
        // fails closed instead of recursing.
        let within = nested_arrays(MAX_CANONICAL_DEPTH - 1, Value::Null);
        assert!(canonical_argument_fingerprint(&within).is_ok());
        let too_deep = nested_arrays(MAX_CANONICAL_DEPTH, Value::Null);
        assert_eq!(
            canonical_argument_fingerprint(&too_deep),
            Err(CanonicalBound::Depth)
        );
        dismantle_iteratively(too_deep);
        dismantle_iteratively(within);

        // Nodes: an array visiting exactly MAX_CANONICAL_NODES values encodes;
        // one more value fails closed.
        let within = Value::Array(vec![Value::Bool(true); MAX_CANONICAL_NODES - 1]);
        assert!(canonical_argument_fingerprint(&within).is_ok());
        let too_wide = Value::Array(vec![Value::Bool(true); MAX_CANONICAL_NODES]);
        assert_eq!(
            canonical_argument_fingerprint(&too_wide),
            Err(CanonicalBound::Nodes)
        );

        // Bytes: an encoding at the cap encodes; one more byte fails closed
        // instead of truncating.
        let within = json!({"text": "x".repeat(MAX_CANONICAL_BYTES - 32)});
        assert!(canonical_argument_fingerprint(&within).is_ok());
        let too_big = json!({"text": "x".repeat(MAX_CANONICAL_BYTES)});
        assert_eq!(
            canonical_argument_fingerprint(&too_big),
            Err(CanonicalBound::Bytes)
        );
    }

    #[test]
    fn authorization_refuses_unboundable_arguments_fail_closed() {
        let parameters = json!({
            "type": "object",
            "properties": {"data": {}, "text": {"type": "string"}},
            "additionalProperties": false
        });
        let mut within = Map::new();
        within.insert(
            "data".to_owned(),
            nested_arrays(MAX_CANONICAL_DEPTH - 2, Value::Null),
        );
        assert!(
            authorize_tool_arguments(&Value::Object(within), &parameters, true, |_args| None)
                .is_ok()
        );
        let mut deep = Map::new();
        deep.insert(
            "data".to_owned(),
            nested_arrays(MAX_CANONICAL_DEPTH, Value::Null),
        );
        let deep = Value::Object(deep);
        let refusal = authorize_tool_arguments(&deep, &parameters, true, |_args| None).unwrap_err();
        assert!(refusal.is_error);
        assert_eq!(
            refusal.metadata.get("error_type"),
            Some(&json!(INVALID_ARGUMENTS_ERROR_TYPE))
        );
        assert!(
            refusal
                .output
                .contains(&format!("depth limit of {MAX_CANONICAL_DEPTH}")),
            "{}",
            refusal.output
        );
        dismantle_iteratively(deep);

        let mut within = Map::new();
        within.insert(
            "data".to_owned(),
            Value::Array(vec![Value::Bool(true); MAX_CANONICAL_NODES - 2]),
        );
        assert!(
            authorize_tool_arguments(&Value::Object(within), &parameters, true, |_args| None)
                .is_ok()
        );
        let mut wide = Map::new();
        wide.insert(
            "data".to_owned(),
            Value::Array(vec![Value::Bool(true); MAX_CANONICAL_NODES]),
        );
        let wide = Value::Object(wide);
        let refusal = authorize_tool_arguments(&wide, &parameters, true, |_args| None).unwrap_err();
        assert!(refusal.is_error);
        assert_eq!(
            refusal.metadata.get("error_type"),
            Some(&json!(INVALID_ARGUMENTS_ERROR_TYPE))
        );
        assert!(
            refusal
                .output
                .contains(&format!("limit of {MAX_CANONICAL_NODES} values")),
            "{}",
            refusal.output
        );

        let mut within = Map::new();
        within.insert(
            "text".to_owned(),
            Value::String("x".repeat(MAX_CANONICAL_BYTES - 32)),
        );
        assert!(
            authorize_tool_arguments(&Value::Object(within), &parameters, true, |_args| None)
                .is_ok()
        );
        let mut big = Map::new();
        big.insert(
            "text".to_owned(),
            Value::String("x".repeat(MAX_CANONICAL_BYTES)),
        );
        let big = Value::Object(big);
        let refusal = authorize_tool_arguments(&big, &parameters, true, |_args| None).unwrap_err();
        assert!(refusal.is_error);
        assert_eq!(
            refusal.metadata.get("error_type"),
            Some(&json!(INVALID_ARGUMENTS_ERROR_TYPE))
        );
        assert!(
            refusal
                .output
                .contains(&format!("size limit of {MAX_CANONICAL_BYTES} bytes")),
            "{}",
            refusal.output
        );
    }

    #[test]
    fn checked_execution_refuses_unboundable_arguments_before_wrapper_and_dispatch() {
        let parameters = json!({
            "type": "object",
            "properties": {"data": {}},
            "additionalProperties": false
        });
        let mut args = Map::new();
        args.insert(
            "data".to_owned(),
            nested_arrays(MAX_CANONICAL_DEPTH, Value::Null),
        );
        let arguments = Value::Object(args);
        let mut wrapped = false;
        let mut dispatched = false;
        let result = run_checked_tool_execution(
            &arguments,
            &parameters,
            true,
            |args| closed_schema_refusal("sink", args, &parameters, true),
            |_args| {
                wrapped = true;
                Value::Null
            },
            |_args| {
                dispatched = true;
                ToolResult::ok("ran")
            },
        );
        assert!(!wrapped, "unboundable arguments must not reach a wrapper");
        assert!(!dispatched, "unboundable arguments must not dispatch");
        assert!(result.is_error);
        assert_eq!(
            result.metadata.get("error_type"),
            Some(&json!(INVALID_ARGUMENTS_ERROR_TYPE))
        );
        dismantle_iteratively(arguments);
    }

    #[test]
    fn closed_schema_refusal_fails_closed_when_arguments_are_not_an_object() {
        let parameters = json!({
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "additionalProperties": false
        });
        for args in [json!("text"), json!(7), json!([1]), json!(null)] {
            let refusal = closed_schema_refusal("read_file", &args, &parameters, true).unwrap();
            assert!(refusal.is_error);
            assert!(
                refusal.output.contains("must be a JSON object"),
                "{}",
                refusal.output
            );
            assert!(
                refusal.output.contains("Valid parameters: text."),
                "{}",
                refusal.output
            );
            assert_eq!(
                refusal.metadata.get("error_type"),
                Some(&json!(INVALID_ARGUMENTS_ERROR_TYPE))
            );
        }
        // null stays allowed when the schema itself admits null
        let nullable = json!({
            "type": ["object", "null"],
            "properties": {"text": {"type": "string"}},
            "additionalProperties": false
        });
        assert!(closed_schema_refusal("read_file", &json!(null), &nullable, true).is_none());
        // an object-typed open schema refuses non-object arguments, unclassified
        let open_object = json!({"type": "object", "properties": {"text": {"type": "string"}}});
        let refusal =
            closed_schema_refusal("read_file", &json!("text"), &open_object, false).unwrap();
        assert!(refusal.output.contains("must be a JSON object"));
        assert!(!refusal.output.contains(INVALID_ARGUMENTS_ERROR_TYPE));
        // schemas declaring neither a closed root nor an object type stay open
        let open = json!({"properties": {"text": {"type": "string"}}});
        assert!(closed_schema_refusal("read_file", &json!("text"), &open, true).is_none());
    }

    #[test]
    fn closed_schema_refusal_enforces_nested_closed_objects_and_ref_targets() {
        let parameters = json!({
            "type": "object",
            "additionalProperties": false,
            "$defs": {
                "Config": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {"alpha": {"type": "string"}}
                }
            },
            "properties": {
                "config": {"$ref": "#/$defs/Config"},
                "rows": {"type": "array", "items": {"$ref": "#/$defs/Config"}},
                "open": {"type": "object", "properties": {"inner": {"type": "string"}}}
            }
        });
        let refusal = closed_schema_refusal(
            "configure",
            &json!({"config": {"alpha": "a", "rogue": 1}}),
            &parameters,
            true,
        )
        .unwrap();
        assert!(
            refusal
                .output
                .contains("config.rogue: not a parameter of configure"),
            "{}",
            refusal.output
        );
        assert!(
            refusal
                .output
                .contains("Valid parameters for config: alpha."),
            "{}",
            refusal.output
        );
        assert_eq!(
            refusal.metadata.get("error_type"),
            Some(&json!(INVALID_ARGUMENTS_ERROR_TYPE))
        );

        let refusal = closed_schema_refusal(
            "configure",
            &json!({"rows": [{"alpha": "a"}, {"rogue": 1}]}),
            &parameters,
            true,
        )
        .unwrap();
        assert!(
            refusal
                .output
                .contains("rows[1].rogue: not a parameter of configure"),
            "{}",
            refusal.output
        );

        let refusal =
            closed_schema_refusal("configure", &json!({"config": "nope"}), &parameters, true)
                .unwrap();
        assert!(
            refusal
                .output
                .contains("config: must be a JSON object for configure, got string"),
            "{}",
            refusal.output
        );

        assert!(
            closed_schema_refusal(
                "configure",
                &json!({
                    "config": {"alpha": "a"},
                    "rows": [{"alpha": "b"}],
                    "open": {"inner": "c", "extra": 1}
                }),
                &parameters,
                true,
            )
            .is_none(),
            "valid nested arguments must pass"
        );
    }

    #[test]
    fn nested_closed_schema_walk_terminates_under_cyclic_refs() {
        let parameters = json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {"child": {"$ref": "#"}}
        });
        let mut node = json!({"rogue": 1});
        for _ in 0..(MAX_NORMALIZE_DEPTH - 2) {
            node = json!({"child": node});
        }
        let refusal = closed_schema_refusal("descend", &node, &parameters, true).unwrap();
        assert!(
            refusal
                .output
                .contains(".rogue: not a parameter of descend"),
            "{}",
            refusal.output
        );
        dismantle_iteratively(node);

        let mut deeper = json!({"rogue": 1});
        for _ in 0..(MAX_NORMALIZE_DEPTH * 4) {
            deeper = json!({"child": deeper});
        }
        // the bounded walk stops instead of recursing without end; the canonical
        // encoder refuses the depth the walk cannot reach
        assert!(closed_schema_refusal("descend", &deeper, &parameters, true).is_none());
        let refusal =
            authorize_tool_arguments(&deeper, &parameters, true, |_args| None).unwrap_err();
        assert!(
            refusal
                .output
                .contains(&format!("depth limit of {MAX_CANONICAL_DEPTH}")),
            "{}",
            refusal.output
        );
        dismantle_iteratively(deeper);
    }
}
