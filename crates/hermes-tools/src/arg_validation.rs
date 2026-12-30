//! Tool-argument repair, closed-schema refusal, and the checked execution boundary.
//!
//! Ports the deterministic core of the upstream argument pipeline: schema-guided
//! coercion repairs string-typed values the caller emitted against a tool's JSON
//! Schema (including strict nullable-union collapsing so `type:
//! ["integer", "null"]` coerces like `integer`), and a blank, `null`, or `{}`
//! at an optional field whose schema cannot hold it is dropped so the tool's own
//! default applies. Closed schemas refuse names they do not declare with an
//! `error_type: "invalid_arguments"` classification, and
//! [`run_checked_tool_execution`] refuses any argument mutation that lands after
//! authorization: the normalized value is authorized and fingerprinted before
//! any execution wrapper runs, and a wrapper proposal that differs from that
//! exact snapshot - even by a same-type value substitution - fails closed as
//! [`PostAuthorizationArgumentDrift`] / [`HermesError::Security`].
//! Coercion is conservative: originals are kept whenever a repair is not
//! unambiguous. Authorization fingerprints come from a bounded iterative
//! canonical encoder, so argument payloads beyond its depth, node-count, or
//! byte-size bounds are refused as `invalid_arguments` instead of being
//! authorized, and closed-schema checks fail closed on non-object arguments and
//! on unknown keys nested inside closed sub-objects.
//!
//! Schema validation ([`check_tool_args`]) refuses mismatched arguments before
//! a tool runs, with an `invalid_arguments` classification that names each
//! field, its constraint, the declared field description, and only the
//! payload-free type of the received value; the host-supplied `ctx` name,
//! non-object documents, and nesting beyond [`MAX_ARGUMENT_DEPTH`] are refused
//! fail-closed. Root `allOf`/`anyOf`/`oneOf` branches are evaluated against the
//! whole document, and every schema walk is capped by the
//! `MAX_SCHEMA_VISITS` visit budget so a hostile shared-`$ref` branch DAG
//! terminates fail-closed in bounded time.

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

/// Hop bound for document-local `$ref` resolution; dangling or cyclic refs come
/// back unresolved rather than looping.
const MAX_SCHEMA_REF_DEPTH: usize = 16;

/// Global bound on schema-node visits in one `schema_accepts_value` /
/// `schema_accepts_kind` walk. Depth alone cannot bound a shared-`$ref` DAG
/// where every level branches (`k` branches per level over `depth` levels is
/// `k^depth` naive paths), so every entry consumes one visit and an exhausted
/// budget fails closed.
const MAX_SCHEMA_VISITS: usize = 512;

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

/// JSON-Schema scalar kinds a blank string can never legitimately fill.
const SCALAR_TYPES: [&str; 3] = ["integer", "number", "boolean"];

/// Whether `kind` is a scalar kind a blank string can never legitimately fill.
fn is_scalar_type(kind: &str) -> bool {
    SCALAR_TYPES.contains(&kind)
}

/// Maximum field-level problems reported in one invalid-arguments refusal.
pub const MAX_ARGUMENT_PROBLEMS: usize = 8;

/// Maximum characters of a received value's rendering kept in a refusal.
pub const MAX_RECEIVED_REPR_CHARS: usize = 40;

/// Nesting bound for an argument document; deeper values are refused
/// fail-closed instead of being walked.
pub const MAX_ARGUMENT_DEPTH: usize = 64;

/// Argument name the host supplies itself; a call that includes it is refused
/// before the tool runs.
pub const HOST_SUPPLIED_ARGUMENT: &str = "ctx";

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
        match target {
            Value::Bool(false) => return Cow::Owned(Value::Bool(false)),
            Value::Bool(true) => {
                current = Cow::Owned(Value::Object(siblings));
            }
            Value::Object(target_object) => {
                let mut merged = target_object.clone();
                for (name, schema) in &siblings {
                    merged.entry(name.clone()).or_insert(schema.clone());
                }
                current = Cow::Owned(Value::Object(merged));
            }
            _ => return Cow::Owned(target.clone()),
        }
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

/// Whether `schema` explicitly permits JSON `null` through `type`, `nullable`,
/// a `null` `const`/`enum`, an `allOf` whose branches all permit it, or a
/// `null` `anyOf`/`oneOf` branch.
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
    if object.get("const") == Some(&Value::Null)
        || object
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|options| options.contains(&Value::Null))
    {
        return true;
    }
    if object
        .get("allOf")
        .and_then(Value::as_array)
        .is_some_and(|branches| {
            !branches.is_empty()
                && branches.iter().all(|branch| {
                    branch.get("type").and_then(Value::as_str) == Some("null")
                        || branch
                            .get("type")
                            .and_then(Value::as_array)
                            .is_some_and(|types| {
                                types.iter().any(|kind| kind.as_str() == Some("null"))
                            })
                        || branch.get("nullable") == Some(&Value::Bool(true))
                })
        })
    {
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
/// `anyOf`/`oneOf`/`allOf` branch, bounded against reference cycles by `depth`
/// and against exponential branch fan-out by `remaining_visits` (exhausted
/// budgets fail closed).
fn schema_accepts_kind(
    schema: &Value,
    kind: &str,
    root: &Value,
    depth: usize,
    remaining_visits: &mut usize,
) -> bool {
    if *remaining_visits == 0 {
        return false;
    }
    *remaining_visits -= 1;
    if depth == 0 {
        return false;
    }
    let resolved = resolve_local_schema_ref(schema, root);
    let object = match resolved.as_ref() {
        Value::Bool(allowed) => return *allowed,
        Value::Object(object) => object,
        _ => return false,
    };
    let mut constrained = false;
    if let Some(declared) = object.get("type").filter(|declared| !declared.is_null()) {
        constrained = true;
        let matches = match declared {
            Value::String(declared) => declared == kind,
            Value::Array(types) => types.iter().any(|declared| declared.as_str() == Some(kind)),
            _ => false,
        };
        if !matches {
            return false;
        }
    }
    if let Some(branches) = object.get("allOf") {
        constrained = true;
        let Some(branches) = branches.as_array() else {
            return false;
        };
        for branch in branches {
            if !schema_accepts_kind(branch, kind, root, depth - 1, remaining_visits) {
                return false;
            }
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(branches) = object.get(union_key) {
            constrained = true;
            let Some(branches) = branches.as_array() else {
                return false;
            };
            let mut matched = false;
            for branch in branches {
                if schema_accepts_kind(branch, kind, root, depth - 1, remaining_visits) {
                    matched = true;
                    break;
                }
            }
            if !matched {
                return false;
            }
        }
    }
    constrained
}

/// Trim only the four whitespace characters RFC 8259 permits around a JSON
/// value, so coercion and `serde_json` agree on spellings such as
/// `"\u{00A0}42"` that are not JSON whitespace.
fn trim_json_whitespace(text: &str) -> &str {
    let bytes = text.as_bytes();
    let mut start = 0;
    while start < bytes.len() && matches!(bytes[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let mut end = bytes.len();
    while end > start && matches!(bytes[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    &text[start..end]
}

/// Recursively parse JSON-encoded strings where the schema expects an array or
/// object; strings at positions expecting `string` survive untouched.
///
/// `keep_strings` (strict tools) also leaves a string alone when a union
/// accepts both `string` and a container, so a legitimate JSON-looking string
/// field is never parsed. Recursion is bounded by [`MAX_NORMALIZE_DEPTH`];
/// deeper values are kept as received.
fn normalize_json_strings_for_schema(
    value: &Value,
    schema: &Value,
    root: &Value,
    keep_strings: bool,
) -> Value {
    normalize_json_strings_for_schema_inner(value, schema, root, keep_strings, MAX_NORMALIZE_DEPTH)
}

/// One bounded step of [`normalize_json_strings_for_schema`]; `depth` is the
/// remaining nesting budget.
fn normalize_json_strings_for_schema_inner(
    value: &Value,
    schema: &Value,
    root: &Value,
    keep_strings: bool,
    depth: usize,
) -> Value {
    if depth == 0 {
        return value.clone();
    }
    let resolved = resolve_local_schema_ref(schema, root);
    let schema = &*resolved;
    if let Some(text) = value.as_str() {
        let mut visits = MAX_SCHEMA_VISITS;
        if keep_strings
            && schema_accepts_kind(schema, "string", root, MAX_SCHEMA_REF_DEPTH, &mut visits)
        {
            return value.clone();
        }
        let trimmed = trim_json_whitespace(text);
        let expects_array =
            schema_accepts_kind(schema, "array", root, MAX_SCHEMA_REF_DEPTH, &mut visits);
        let expects_object =
            schema_accepts_kind(schema, "object", root, MAX_SCHEMA_REF_DEPTH, &mut visits);
        if !((expects_array && trimmed.starts_with('['))
            || (expects_object && trimmed.starts_with('{')))
        {
            // A nested scalar ("2" for an integer sub-field) follows the top-level rule.
            let expected = schema_expected_type(schema, root);
            let scalar = expected.as_ref().is_some_and(|expected| match expected {
                Expected::Single(kind) => is_scalar_type(kind),
                Expected::Union(kinds) => kinds.iter().any(|kind| is_scalar_type(kind)),
            });
            let string = expected.as_ref().is_some_and(|expected| match expected {
                Expected::Single(kind) => kind == "string",
                Expected::Union(kinds) => kinds.iter().any(|kind| kind == "string"),
            });
            if keep_strings || !scalar || string {
                return value.clone();
            }
            return coerce_value(text, expected.as_ref(), schema);
        }
        let Ok(parsed) = serde_json::from_str::<Value>(trimmed) else {
            return value.clone();
        };
        if (parsed.is_array() && expects_array) || (parsed.is_object() && expects_object) {
            return normalize_json_strings_for_schema_inner(
                &parsed,
                schema,
                root,
                keep_strings,
                depth - 1,
            );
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
                    normalize_json_strings_for_schema_inner(
                        item,
                        items_schema,
                        root,
                        keep_strings,
                        depth - 1,
                    )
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
                        keep_strings,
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
    let significant = digits.trim_start_matches('0');
    if significant.is_empty() {
        return Some(0);
    }
    let mut significant = significant.to_owned();
    let mut scale = i64::from(exponent).checked_sub(i64::try_from(fractional.len()).ok()?)?;
    while significant.ends_with('0') {
        significant.pop();
        scale = scale.checked_add(1)?;
    }
    if scale < 0 || scale > i64::from(MAX_EXACT_INTEGER_SHIFT) {
        return None;
    }
    let mut magnitude = significant.parse::<u64>().ok()?;
    for _ in 0..scale {
        magnitude = magnitude.checked_mul(10)?;
    }
    let limit = if negative {
        1u64 << 63
    } else {
        i64::MAX.unsigned_abs()
    };
    if magnitude > limit {
        return None;
    }
    if negative {
        if magnitude == (1u64 << 63) {
            Some(i64::MIN)
        } else {
            i64::try_from(magnitude).ok().map(|value| -value)
        }
    } else {
        i64::try_from(magnitude).ok()
    }
}

/// Coerce string `text` to `integer` (`integer_only`) or `number`; the original
/// string on failure, non-finite values, or inexact integers.
fn coerce_number(text: &str, integer_only: bool) -> Value {
    let trimmed = trim_json_whitespace(text);
    if let Ok(integral) = trimmed.parse::<i64>() {
        return Value::Number(integral.into());
    }
    if let Ok(integral) = trimmed.parse::<u64>() {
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
    match trim_json_whitespace(text).to_ascii_lowercase().as_str() {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        _ => Value::String(text.to_owned()),
    }
}

/// JSON-parse `text` when it spells a value of `kind` (`array` or `object`);
/// the original string otherwise.
fn coerce_json(text: &str, kind: &str) -> Value {
    let parsed = serde_json::from_str::<Value>(trim_json_whitespace(text));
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
    if schema_allows_null(schema) && trim_json_whitespace(text).eq_ignore_ascii_case("null") {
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
                if trim_json_whitespace(text).eq_ignore_ascii_case("null") {
                    Value::Null
                } else {
                    Value::String(text.to_owned())
                }
            }
            _ => Value::String(text.to_owned()),
        },
    }
}

/// The optional fields of `tool_name` whose handler reads a blank as "clear this
/// setting" rather than "unset".
fn blank_clears_for(tool_name: &str) -> &'static [&'static str] {
    static CRONJOB_BLANK_CLEARS: [&str; 2] = ["repeat", "jitter_seconds"];
    static NO_BLANK_CLEARS: [&str; 0] = [];
    match tool_name {
        "cronjob_manage" | "cronjob" => &CRONJOB_BLANK_CLEARS,
        _ => &NO_BLANK_CLEARS,
    }
}

/// Whether `value` is how a model that fills every optional slot spells "unset", and
/// `schema` provably rejects it, so passing it on can only break the handler.
///
/// `""` where only numbers or booleans fit (`expected`, so unions count); `null`, or
/// `{}` for a non-object, at a bare single-type property. Compositions, `nullable`,
/// and an enum naming `null` may accept `null`, and an object field may mean `{}`:
/// those keep the value.
fn is_unset_placeholder(value: &Value, schema: &Value, expected: Option<&Expected>) -> bool {
    if let Some(text) = value.as_str() {
        let types: Vec<&str> = match expected {
            Some(Expected::Single(kind)) => vec![kind.as_str()],
            Some(Expected::Union(kinds)) => kinds.iter().map(String::as_str).collect(),
            None => Vec::new(),
        };
        return text.trim().is_empty()
            && types.iter().any(|kind| is_scalar_type(*kind))
            && !types
                .iter()
                .any(|kind| matches!(*kind, "string" | "object"));
    }
    if !value.is_null() {
        let is_empty_object = value.as_object().is_some_and(Map::is_empty);
        if !is_empty_object {
            return false;
        }
    }
    let Some(Expected::Single(kind)) = expected else {
        return false;
    };
    if kind == "null" || schema.get("nullable") == Some(&Value::Bool(true)) {
        return false;
    }
    if ["anyOf", "oneOf", "allOf", "const"]
        .iter()
        .any(|key| schema.get(*key).is_some())
    {
        return false;
    }
    if schema
        .get("enum")
        .and_then(Value::as_array)
        .is_some_and(|options| options.iter().any(Value::is_null))
    {
        return false;
    }
    value.is_null() || kind != "object"
}

/// Remove the optional arguments, `keep` aside, whose value only says "unset", so the
/// tool's own default applies.
fn drop_unset_placeholders(
    tool_name: &str,
    args: &mut Map<String, Value>,
    parameters: &Value,
    keep: &[&str],
) {
    let required: Vec<&str> = parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|names| names.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let blank_clears = blank_clears_for(tool_name);
    let properties = parameters.get("properties").and_then(Value::as_object);
    for key in args.keys().cloned().collect::<Vec<_>>() {
        if keep.contains(&key.as_str())
            || required.contains(&key.as_str())
            || blank_clears.contains(&key.as_str())
        {
            continue;
        }
        let Some(declared) = properties.and_then(|properties| properties.get(&key)) else {
            continue;
        };
        let resolved = resolve_local_schema_ref(declared, parameters);
        let prop_schema = &*resolved;
        if prop_schema.as_object().is_none_or(Map::is_empty) {
            continue;
        }
        let expected = schema_expected_type(prop_schema, parameters);
        let Some(value) = args.get(&key) else {
            continue;
        };
        if is_unset_placeholder(value, prop_schema, expected.as_ref()) {
            args.remove(&key);
        }
    }
}

/// Coerce `args` against `parameters` for `tool_name`, dropping optional arguments
/// whose value only says "unset" so the tool's own default applies.
///
/// This is the named-tool entry point: a blank, `null`, or `{}` at an optional field
/// whose schema cannot hold it is removed before the schema-guided repair runs,
/// except for the fields whose handler reads a blank as "clear this setting".
#[must_use]
pub fn coerce_tool_args_for_tool(
    tool_name: &str,
    args: &Value,
    parameters: &Value,
    strict: bool,
) -> Value {
    let mut repaired = args.clone();
    if !strict && let Some(object) = repaired.as_object_mut() {
        drop_unset_placeholders(tool_name, object, parameters, &[]);
    }
    coerce_tool_args(&repaired, parameters, strict)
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
    let resolved_root = resolve_local_schema_ref(parameters, parameters);
    if schema_ref_is_unresolved(&resolved_root) {
        return args.clone();
    }
    let Some(properties) = resolved_root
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
                normalize_json_strings_for_schema(value, prop_schema, parameters, strict),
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
                        normalize_json_strings_for_schema(
                            &coerced,
                            prop_schema,
                            parameters,
                            strict,
                        ),
                    );
                    continue;
                }
            }
            if strict {
                continue;
            }
            let wrapped = Value::Array(vec![value.clone()]);
            repaired.insert(
                key.clone(),
                normalize_json_strings_for_schema(&wrapped, prop_schema, parameters, strict),
            );
            continue;
        }
        let Some(text) = value.as_str() else {
            if (expected_is("array") && is_container)
                || (expected_is("object") && value.is_object())
            {
                repaired.insert(
                    key.clone(),
                    normalize_json_strings_for_schema(value, prop_schema, parameters, strict),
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
                normalize_json_strings_for_schema(&coerced, prop_schema, parameters, strict)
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
    let mut unknown: Vec<&str> = Vec::new();
    let mut has_arguments = false;
    for key in object.keys() {
        if declared.is_some_and(|properties| properties.contains_key(key.as_str())) {
            continue;
        }
        has_arguments = has_arguments || key.as_str() == "arguments";
        if unknown.len() < MAX_ARGUMENT_PROBLEMS {
            unknown.push(key.as_str());
        }
    }
    if unknown.is_empty() {
        return None;
    }
    let valid = declared_parameters_label(declared);
    let unwrap = if has_arguments {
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

/// Whether a schema still carries a `$ref` or `$dynamicRef` after bounded
/// local resolution, meaning the reference was remote, dynamic, malformed,
/// dangling, or cyclic.
fn schema_ref_is_unresolved(schema: &Value) -> bool {
    schema
        .as_object()
        .is_some_and(|object| object.contains_key("$ref") || object.contains_key("$dynamicRef"))
}

/// Fail-closed refusal for a root schema whose `$ref` chain cannot be resolved
/// or whose resolved target is not a valid JSON Schema object.
fn unresolved_root_schema_refusal(tool_name: &str, strict_args: bool) -> ToolResult {
    classified_tool_error(
        &format!(
            "{tool_name}: the declared argument schema $ref could not be resolved to a valid \
             JSON Schema. The tool was NOT invoked."
        ),
        strict_args,
    )
}

/// Shared state for one bounded closed-schema walk.
///
/// `remaining_visits` bounds every schema node reached by any branch under the
/// same walk, and `violations` stops growing at [`MAX_ARGUMENT_PROBLEMS`].
struct ClosedSchemaWalk<'a> {
    root: &'a Value,
    tool_name: &'a str,
    remaining_visits: &'a mut usize,
    violations: &'a mut Vec<String>,
}

impl ClosedSchemaWalk<'_> {
    /// Record `violation` while the problem budget remains. Returns `false` as
    /// soon as the budget is exhausted so callers stop their loops.
    fn push_violation(&mut self, violation: String) -> bool {
        if self.violations.len() < MAX_ARGUMENT_PROBLEMS {
            self.violations.push(violation);
        }
        self.violations.len() < MAX_ARGUMENT_PROBLEMS
    }

    /// Whether the violation budget is already exhausted.
    fn at_problem_limit(&self) -> bool {
        self.violations.len() >= MAX_ARGUMENT_PROBLEMS
    }

    /// Collect fail-closed violations of closed object schemas nested under
    /// `value`.
    ///
    /// The walk resolves document-local `$ref`s (bounded by
    /// [`resolve_local_schema_ref`]), enforces `additionalProperties: false` at
    /// every object level it can statically verify, and follows root and nested
    /// `allOf`/`anyOf`/`oneOf` branches. It is bounded by `depth`, by the shared
    /// [`MAX_SCHEMA_VISITS`] budget, and by [`MAX_ARGUMENT_PROBLEMS`]. `path` is
    /// the dotted location of `value` under the arguments. Exhausting a budget
    /// is a violation rather than a silent pass, and a resolved boolean `false`
    /// schema rejects every value.
    fn collect(&mut self, value: &Value, schema: &Value, path: &str, depth: usize) -> bool {
        if self.at_problem_limit() {
            return false;
        }
        let path = if path.is_empty() { "arguments" } else { path };
        if depth == 0 {
            return self.push_violation(format!(
                "{path}: schema depth exceeded {MAX_NORMALIZE_DEPTH} levels for {}. The tool was \
                 NOT invoked.",
                self.tool_name
            ));
        }
        if *self.remaining_visits == 0 {
            return self.push_violation(format!(
                "{path}: schema validation visit budget exhausted for {}. The tool was NOT invoked.",
                self.tool_name
            ));
        }
        *self.remaining_visits -= 1;
        let resolved = resolve_local_schema_ref(schema, self.root);
        if schema_ref_is_unresolved(&resolved) {
            return self.push_violation(format!(
                "{path}: schema $ref could not be resolved for {}. The tool was NOT invoked.",
                self.tool_name
            ));
        }
        let object_schema = match resolved.as_ref() {
            Value::Bool(false) => {
                return self.push_violation(format!(
                    "{path}: schema rejects every value for {}. The tool was NOT invoked.",
                    self.tool_name
                ));
            }
            Value::Bool(true) => return true,
            Value::Object(object) => object,
            _ => {
                return self.push_violation(format!(
                    "{path}: schema is not a valid JSON Schema for {}. The tool was NOT invoked.",
                    self.tool_name
                ));
            }
        };
        let declared = object_schema.get("properties").and_then(Value::as_object);
        let verifiable = object_schema.get("additionalProperties") == Some(&Value::Bool(false))
            && !object_schema.contains_key("patternProperties");
        if verifiable {
            match value.as_object() {
                Some(fields) => {
                    let valid = declared_parameters_label(declared);
                    for key in fields.keys().map(String::as_str).filter(|key| {
                        !declared.is_some_and(|properties| properties.contains_key(*key))
                    }) {
                        if !self.push_violation(format!(
                            "{path}.{key}: not a parameter of {}. The tool was NOT invoked. Valid \
                             parameters for {path}: {valid}.",
                            self.tool_name
                        )) {
                            return false;
                        }
                    }
                }
                None if !value.is_null() || !schema_allows_null(&resolved) => {
                    return self.push_violation(format!(
                        "{path}: must be a JSON object for {}, got {}. The tool was NOT invoked.",
                        self.tool_name,
                        json_type_name(value)
                    ));
                }
                None => return true,
            }
        }
        if let Some(fields) = value.as_object() {
            for (name, property_schema) in declared.into_iter().flatten() {
                let Some(field) = fields.get(name) else {
                    continue;
                };
                let child_path = format!("{path}.{name}");
                if !self.collect(field, property_schema, &child_path, depth.saturating_sub(1)) {
                    return false;
                }
            }
        }
        if let Some(items) = value.as_array()
            && let Some(items_schema) = object_schema.get("items")
        {
            for (index, item) in items.iter().enumerate() {
                let child_path = format!("{path}[{index}]");
                if !self.collect(item, items_schema, &child_path, depth.saturating_sub(1)) {
                    return false;
                }
            }
        }
        self.collect_combinators(value, object_schema, path, depth)
    }

    /// Evaluate one `anyOf`/`oneOf` branch with both its schema acceptance and
    /// its closed-object constraints. The returned violations are diagnostic
    /// only; a branch with any violation cannot accept the value.
    fn branch_accepts(
        &mut self,
        value: &Value,
        branch: &Value,
        path: &str,
        depth: usize,
    ) -> (bool, Vec<String>) {
        let root = self.root;
        let tool_name = self.tool_name;
        let mut violations = Vec::new();
        let complete = {
            let remaining_visits = &mut *self.remaining_visits;
            let mut branch_walk = ClosedSchemaWalk {
                root,
                tool_name,
                remaining_visits,
                violations: &mut violations,
            };
            branch_walk.collect(value, branch, path, depth)
        };
        let closed_clean = complete && violations.is_empty();
        let accepted = closed_clean
            && schema_accepts_value(branch, value, root, depth, &mut *self.remaining_visits);
        (accepted, violations)
    }

    /// Follow `allOf`, `anyOf`, and `oneOf` branches under one schema object.
    fn collect_combinators(
        &mut self,
        value: &Value,
        object_schema: &Map<String, Value>,
        path: &str,
        depth: usize,
    ) -> bool {
        let branch_depth = depth.saturating_sub(1);
        if let Some(branches) = object_schema.get("allOf") {
            let Some(branches) = branches.as_array() else {
                return self.push_violation(format!(
                    "{path}: allOf is not a valid JSON Schema array for {}. The tool was NOT \
                     invoked.",
                    self.tool_name
                ));
            };
            for branch in branches {
                if !self.collect(value, branch, path, branch_depth) {
                    return false;
                }
            }
        }
        if let Some(branches) = object_schema.get("anyOf") {
            let Some(branches) = branches.as_array() else {
                return self.push_violation(format!(
                    "{path}: anyOf is not a valid JSON Schema array for {}. The tool was NOT \
                     invoked.",
                    self.tool_name
                ));
            };
            let mut matched = false;
            let mut first_failure: Option<Vec<String>> = None;
            for branch in branches {
                let (accepted, branch_violations) =
                    self.branch_accepts(value, branch, path, branch_depth);
                if accepted {
                    matched = true;
                    break;
                }
                if first_failure.is_none() {
                    first_failure = Some(branch_violations);
                }
            }
            if !matched {
                let has_diagnostics = first_failure
                    .as_ref()
                    .is_some_and(|violations| !violations.is_empty());
                if let Some(branch_violations) = first_failure {
                    for violation in branch_violations {
                        if !self.push_violation(violation) {
                            return false;
                        }
                    }
                }
                if !has_diagnostics
                    && !self.push_violation(format!(
                        "{path}: no anyOf schema branch matched for {}. The tool was NOT invoked.",
                        self.tool_name
                    ))
                {
                    return false;
                }
            }
        }
        if let Some(branches) = object_schema.get("oneOf") {
            let Some(branches) = branches.as_array() else {
                return self.push_violation(format!(
                    "{path}: oneOf is not a valid JSON Schema array for {}. The tool was NOT \
                     invoked.",
                    self.tool_name
                ));
            };
            let mut matches = 0usize;
            let mut first_failure: Option<Vec<String>> = None;
            for branch in branches {
                let (accepted, branch_violations) =
                    self.branch_accepts(value, branch, path, branch_depth);
                if accepted {
                    matches += 1;
                    if matches > 1 {
                        break;
                    }
                } else if first_failure.is_none() {
                    first_failure = Some(branch_violations);
                }
            }
            match matches {
                1 => {}
                0 => {
                    let has_diagnostics = first_failure
                        .as_ref()
                        .is_some_and(|violations| !violations.is_empty());
                    if let Some(branch_violations) = first_failure {
                        for violation in branch_violations {
                            if !self.push_violation(violation) {
                                return false;
                            }
                        }
                    }
                    if !has_diagnostics
                        && !self.push_violation(format!(
                            "{path}: no oneOf schema branch matched for {}. The tool was NOT \
                             invoked.",
                            self.tool_name
                        ))
                    {
                        return false;
                    }
                }
                _ => {
                    if !self.push_violation(format!(
                        "{path}: more than one oneOf schema branch matched for {}. The tool was \
                         NOT invoked.",
                        self.tool_name
                    )) {
                        return false;
                    }
                }
            }
        }
        !self.at_problem_limit()
    }
}

/// Refusal for names a schema that closes its object
/// (`additionalProperties: false`) does not declare.
///
/// A closed schema is a promise about what the handler accepts, so an undeclared
/// name is refused before the call runs instead of being silently stripped. The
/// refusal names the unknown keys and the valid parameters, and - only when the
/// tool declares strict arguments - carries the
/// [`INVALID_ARGUMENTS_ERROR_TYPE`] classification. Schemas left open (missing
/// or truthy `additionalProperties`, or a `patternProperties` root without
/// combinators) never produce a refusal; omitted or malformed `properties` with
/// a closed object declares no arguments at all, so every key is unknown.
///
/// The check also fails closed on shapes a closed schema cannot accept.
/// Arguments that are not a JSON object are refused when the schema closes its
/// root or declares `type: "object"`, except `null` when the schema itself
/// admits null. `additionalProperties: false` is enforced recursively into
/// nested object properties, array items, and every applicable root or nested
/// `allOf`/`anyOf`/`oneOf` branch - including schemas reached through a
/// document-local `$ref` - so unknown keys inside nested sub-objects and
/// nested non-object values are refused instead of slipping past validation.
/// Root `$ref`s are resolved before openness is classified; unresolvable or
/// cyclic references and resolved boolean `false` schemas fail closed. The
/// walk is bounded by `MAX_NORMALIZE_DEPTH`, the `$ref` hop bound of
/// `resolve_local_schema_ref`, one shared `MAX_SCHEMA_VISITS` budget, and
/// [`MAX_ARGUMENT_PROBLEMS`]; exhausting any budget is itself a violation.
#[must_use]
pub fn closed_schema_refusal(
    tool_name: &str,
    args: &Value,
    parameters: &Value,
    strict_args: bool,
) -> Option<ToolResult> {
    let resolved = resolve_local_schema_ref(parameters, parameters);
    if schema_ref_is_unresolved(&resolved) {
        return Some(unresolved_root_schema_refusal(tool_name, strict_args));
    }
    let params = match resolved.as_ref() {
        Value::Bool(false) => {
            return Some(classified_tool_error(
                &format!(
                    "{tool_name}: the declared argument schema rejects every value. The tool was \
                     NOT invoked."
                ),
                strict_args,
            ));
        }
        Value::Bool(true) => return None,
        Value::Object(params) => params,
        _ => return Some(unresolved_root_schema_refusal(tool_name, strict_args)),
    };
    let has_root_combinator = ["allOf", "anyOf", "oneOf"]
        .iter()
        .any(|keyword| params.contains_key(*keyword));
    if params.contains_key("patternProperties") && !has_root_combinator {
        return None;
    }
    let closed = params.get("additionalProperties") == Some(&Value::Bool(false));
    let declares_object = params.get("type").and_then(Value::as_str) == Some("object");
    if !closed && !declares_object && !has_root_combinator {
        return None;
    }
    let declared = params.get("properties").and_then(Value::as_object);
    let object = args.as_object();
    if (closed || declares_object) && object.is_none() {
        return non_object_arguments_refusal(tool_name, args, resolved.as_ref(), strict_args);
    }
    // Root closed keys are checked directly whenever the root closes its
    // object. `anyOf` branches do not declare sibling root properties, so they
    // never reopen a root `additionalProperties: false`.
    let root_closed_verifiable = closed && !params.contains_key("patternProperties");
    if root_closed_verifiable
        && let Some(object) = object
        && let Some(refusal) =
            unknown_top_level_parameters_refusal(tool_name, object, declared, strict_args)
    {
        return Some(refusal);
    }
    let mut remaining_visits = MAX_SCHEMA_VISITS;
    let mut violations = Vec::new();
    {
        let mut walk = ClosedSchemaWalk {
            root: parameters,
            tool_name,
            remaining_visits: &mut remaining_visits,
            violations: &mut violations,
        };
        if let Some(object) = object {
            for (name, property_schema) in declared.into_iter().flatten() {
                let Some(field) = object.get(name) else {
                    continue;
                };
                walk.collect(field, property_schema, name, MAX_NORMALIZE_DEPTH);
                if walk.at_problem_limit() {
                    break;
                }
            }
        }
        if !walk.at_problem_limit() {
            walk.collect_combinators(args, params, "arguments", MAX_NORMALIZE_DEPTH);
        }
    }
    if violations.is_empty() {
        return None;
    }
    Some(classified_tool_error(&violations.join("; "), strict_args))
}

/// A `fmt::Write` sink that stores only the diagnostic prefix it needs and
/// stops consuming a hostile value after [`MAX_RECEIVED_REPR_CHARS`] characters.
struct BoundedValueWriter {
    rendered: String,
    chars: usize,
    limit: usize,
    truncated: bool,
}

impl BoundedValueWriter {
    fn new(limit: usize) -> Self {
        Self {
            rendered: String::with_capacity(limit),
            chars: 0,
            limit,
            truncated: false,
        }
    }

    fn finish(mut self) -> String {
        if self.truncated {
            let keep = self.limit.saturating_sub(3);
            let mut rendered: String = self.rendered.chars().take(keep).collect();
            rendered.push_str("...");
            self.rendered = rendered;
        }
        self.rendered
    }
}

impl fmt::Write for BoundedValueWriter {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if self.truncated {
            return Ok(());
        }
        for character in text.chars() {
            if self.chars >= self.limit {
                self.truncated = true;
                break;
            }
            self.rendered.push(character);
            self.chars += 1;
        }
        Ok(())
    }
}

/// Render at most [`MAX_RECEIVED_REPR_CHARS`] characters of a numeric `value`
/// without first materializing its full JSON representation.
fn bounded_value_rendering(value: &Value) -> String {
    let mut writer = BoundedValueWriter::new(MAX_RECEIVED_REPR_CHARS);
    if fmt::write(&mut writer, format_args!("{value}")).is_err() {
        return "...".to_owned();
    }
    writer.finish()
}

/// Render `value` the way a refusal names what was received: a JSON type label
/// plus only payload-free scalars. Strings, arrays, and objects are redacted so
/// caller-supplied secret bytes can never appear in a refusal.
#[must_use]
pub fn received_value_description(value: &Value) -> String {
    let type_name = match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) if number.is_i64() || number.is_u64() => "int",
        Value::Number(_) => "float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    };
    match value {
        Value::Null => "NoneType None".to_owned(),
        Value::Bool(true) => "bool True".to_owned(),
        Value::Bool(false) => "bool False".to_owned(),
        Value::Number(_) => format!("{type_name} {}", bounded_value_rendering(value)),
        Value::String(_) | Value::Array(_) | Value::Object(_) => {
            format!("{type_name} [redacted]")
        }
    }
}

/// Format one field-level problem: `path: message`, the declared field
/// description in parentheses when present, and `; got <received>` for every
/// problem that has a received value (missing fields do not).
#[must_use]
pub fn format_argument_problem(
    path: &str,
    message: &str,
    hint: Option<&str>,
    received: Option<&Value>,
) -> String {
    let mut text = format!("{path}: {message}");
    if let Some(hint) = hint.filter(|hint| !hint.is_empty()) {
        text = format!("{text} ({hint})");
    }
    if let Some(received) = received {
        text = format!("{text}; got {}", received_value_description(received));
    }
    text
}

/// The refusal message naming the tool and each problem, period-terminated:
/// `{tool}: invalid arguments. {problem}; {problem}.`
#[must_use]
pub fn argument_error_message(tool_name: &str, problems: &[String]) -> String {
    format!("{tool_name}: invalid arguments. {}.", problems.join("; "))
}

/// The bounded [`ToolResult`] refusal for arguments that do not match the
/// declared inputs: classified [`INVALID_ARGUMENTS_ERROR_TYPE`], and states
/// that the tool was NOT invoked.
#[must_use]
pub fn invalid_arguments_refusal(tool_name: &str, problems: &[String]) -> ToolResult {
    tool_error(
        &format!(
            "{} The tool was NOT invoked.",
            argument_error_message(tool_name, problems)
        ),
        Some(INVALID_ARGUMENTS_ERROR_TYPE),
    )
}

/// Whether an exact whole-number float survives a round trip through `i64` or
/// `u64`. The strict upper bounds exclude `2^63` from the `i64` branch and
/// `2^64` from the `u64` branch, which would otherwise saturate.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]
fn integer_float_is_lossless(float: f64) -> bool {
    const I64_MIN_BOUND: f64 = -9_223_372_036_854_775_808.0;
    const I64_MAX_EXCLUSIVE_BOUND: f64 = 9_223_372_036_854_775_808.0;
    const U64_MAX_EXCLUSIVE_BOUND: f64 = 18_446_744_073_709_551_616.0;

    if !float.is_finite() || float.fract() != 0.0 {
        return false;
    }
    if (I64_MIN_BOUND..I64_MAX_EXCLUSIVE_BOUND).contains(&float) {
        let converted = float as i64;
        converted as f64 == float
    } else if (0.0..U64_MAX_EXCLUSIVE_BOUND).contains(&float) {
        let converted = float as u64;
        converted as f64 == float
    } else {
        false
    }
}

/// Whether `value` satisfies the JSON type `kind` with JSON Schema semantics:
/// `integer` accepts only values representable as `i64` or `u64`, including
/// exact whole-number floats (`2.0`) whose lossless integer conversion
/// succeeds, `number` accepts any finite number and rejects non-finite floats,
/// and `null` accepts only `null`.
fn json_type_matches(kind: &str, value: &Value) -> bool {
    match kind {
        "string" => value.is_string(),
        "integer" => match value.as_number() {
            Some(number) if number.is_i64() || number.is_u64() => true,
            Some(number) => number.as_f64().is_some_and(integer_float_is_lossless),
            None => false,
        },
        "number" => value
            .as_number()
            .and_then(serde_json::Number::as_f64)
            .is_some_and(f64::is_finite),
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        _ => false,
    }
}

/// Whether `schema` accepts `value`, following document-local `$ref`s and
/// checking every applicable keyword, bounded against reference cycles by
/// `depth` and against exponential branch fan-out by `remaining_visits`
/// (exhausted budgets fail closed). `allOf` requires every branch, `anyOf`
/// requires at least one, and `oneOf` requires exactly one. A `null` value is
/// accepted only when the resolved schema explicitly permits it.
fn schema_accepts_value(
    schema: &Value,
    value: &Value,
    root: &Value,
    depth: usize,
    remaining_visits: &mut usize,
) -> bool {
    if *remaining_visits == 0 {
        return false;
    }
    *remaining_visits -= 1;
    if depth == 0 {
        return false;
    }
    let resolved = resolve_local_schema_ref(schema, root);
    let object = match resolved.as_ref() {
        Value::Bool(allowed) => return *allowed,
        Value::Object(object) => object,
        _ => return false,
    };
    if value.is_null() && !schema_allows_null(&resolved) {
        return false;
    }
    let nullable_null = value.is_null() && object.get("nullable") == Some(&Value::Bool(true));
    if let Some(declared) = object.get("type").filter(|declared| !declared.is_null()) {
        let matches = match declared {
            Value::String(kind) => json_type_matches(kind, value),
            Value::Array(kinds) => kinds.iter().any(|kind| {
                kind.as_str()
                    .is_some_and(|kind| json_type_matches(kind, value))
            }),
            _ => false,
        };
        if !matches && !nullable_null {
            return false;
        }
    }
    if let Some(options) = object.get("enum") {
        let Some(options) = options.as_array() else {
            return false;
        };
        if !options.contains(value) {
            return false;
        }
    }
    if let Some(expected) = object.get("const")
        && expected != value
    {
        return false;
    }
    if let Some(required) = object.get("required") {
        let Some(required) = required.as_array() else {
            return false;
        };
        if let Some(fields) = value.as_object() {
            for name in required {
                let Some(name) = name.as_str() else {
                    return false;
                };
                if !fields.contains_key(name) {
                    return false;
                }
            }
        }
    }
    if let Some(properties) = object.get("properties") {
        let Some(properties) = properties.as_object() else {
            return false;
        };
        if let Some(fields) = value.as_object() {
            for (name, property_schema) in properties {
                if let Some(field) = fields.get(name)
                    && !schema_accepts_value(
                        property_schema,
                        field,
                        root,
                        depth - 1,
                        remaining_visits,
                    )
                {
                    return false;
                }
            }
        }
    }
    if object.get("additionalProperties") == Some(&Value::Bool(false))
        && !object.contains_key("patternProperties")
        && let Some(fields) = value.as_object()
    {
        let declared = object.get("properties").and_then(Value::as_object);
        if fields
            .keys()
            .any(|name| declared.is_none_or(|properties| !properties.contains_key(name)))
        {
            return false;
        }
    }
    if let Some(items) = object.get("items")
        && let Some(values) = value.as_array()
    {
        match items {
            Value::Array(tuple) => {
                for (index, item) in values.iter().enumerate() {
                    let Some(item_schema) = tuple.get(index) else {
                        continue;
                    };
                    if !schema_accepts_value(item_schema, item, root, depth - 1, remaining_visits) {
                        return false;
                    }
                }
            }
            Value::Object(_) | Value::Bool(_) => {
                for item in values {
                    if !schema_accepts_value(items, item, root, depth - 1, remaining_visits) {
                        return false;
                    }
                }
            }
            _ => return false,
        }
    }
    schema_combinators_accept_value(object, value, root, depth, remaining_visits)
}

/// Evaluate `allOf`, `anyOf`, and `oneOf` combinators on a resolved schema
/// object against `value`.
fn schema_combinators_accept_value(
    object: &serde_json::Map<String, Value>,
    value: &Value,
    root: &Value,
    depth: usize,
    remaining_visits: &mut usize,
) -> bool {
    if let Some(branches) = object.get("allOf") {
        let Some(branches) = branches.as_array() else {
            return false;
        };
        for branch in branches {
            if !schema_accepts_value(branch, value, root, depth - 1, remaining_visits) {
                return false;
            }
        }
    }
    if let Some(branches) = object.get("anyOf") {
        let Some(branches) = branches.as_array() else {
            return false;
        };
        let mut matched = false;
        for branch in branches {
            if schema_accepts_value(branch, value, root, depth - 1, remaining_visits) {
                matched = true;
                break;
            }
        }
        if !matched {
            return false;
        }
    }
    if let Some(branches) = object.get("oneOf") {
        let Some(branches) = branches.as_array() else {
            return false;
        };
        let mut matches = 0usize;
        for branch in branches {
            if schema_accepts_value(branch, value, root, depth - 1, remaining_visits) {
                matches += 1;
                if matches > 1 {
                    return false;
                }
            }
        }
        if matches != 1 {
            return false;
        }
    }
    true
}

/// Human-readable declared type of `schema` for a refusal message.
fn describe_expected_type(schema: &Value, root: &Value) -> String {
    match schema_expected_type(schema, root) {
        Some(Expected::Single(kind)) => kind,
        Some(Expected::Union(kinds)) if !kinds.is_empty() => kinds.join(" or "),
        _ => "a value matching the declared schema".to_owned(),
    }
}

/// Whether `value` nests deeper than [`MAX_ARGUMENT_DEPTH`], walked with an
/// explicit stack so a hostile document cannot exhaust the call stack.
fn exceeds_argument_depth(value: &Value) -> bool {
    let mut stack: Vec<(&Value, usize)> = vec![(value, 1)];
    while let Some((current, depth)) = stack.pop() {
        if depth > MAX_ARGUMENT_DEPTH {
            return true;
        }
        match current {
            Value::Array(items) => {
                for item in items {
                    stack.push((item, depth + 1));
                }
            }
            Value::Object(fields) => {
                for field in fields.values() {
                    stack.push((field, depth + 1));
                }
            }
            _ => {}
        }
    }
    false
}

/// Join a parent argument path and a property name.
fn join_property_path(path: &str, name: &str) -> String {
    if path.is_empty() {
        name.to_owned()
    } else {
        format!("{path}.{name}")
    }
}

/// Join a parent argument path and an array index.
fn join_item_path(path: &str, index: usize) -> String {
    if path.is_empty() {
        format!("[{index}]")
    } else {
        format!("{path}[{index}]")
    }
}

/// The declared field description used as a refusal hint.
fn schema_description(schema: &Value) -> Option<&str> {
    schema
        .get("description")
        .and_then(Value::as_str)
        .filter(|description| !description.is_empty())
}

/// Whether only the schema's `type` keyword accepts `value`; used to choose an
/// enum/const diagnostic only when the broad JSON type already matches.
fn schema_type_keyword_matches(schema: &Map<String, Value>, value: &Value) -> bool {
    match schema.get("type").filter(|declared| !declared.is_null()) {
        None => true,
        Some(Value::String(kind)) => json_type_matches(kind, value),
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| {
            kind.as_str()
                .is_some_and(|kind| json_type_matches(kind, value))
        }),
        _ => false,
    }
}

/// Append a `Field required` problem for every missing name in `required`.
fn push_missing_required_problems(
    fields: &Map<String, Value>,
    schema: &Map<String, Value>,
    path: &str,
    problems: &mut Vec<String>,
) {
    let Some(required) = schema.get("required").and_then(Value::as_array) else {
        return;
    };
    let declared = schema.get("properties").and_then(Value::as_object);
    for name in required {
        let Some(name) = name.as_str() else {
            continue;
        };
        if fields.contains_key(name) {
            continue;
        }
        let hint = declared
            .and_then(|properties| properties.get(name))
            .and_then(schema_description);
        problems.push(format_argument_problem(
            &join_property_path(path, name),
            "Field required",
            hint,
            None,
        ));
    }
}

/// Append one `not a parameter` problem for every key of `fields` that a
/// closed object schema does not declare.
///
/// JSON Schema applies `additionalProperties: false` to keys outside a sibling
/// `properties` map; `allOf`/`anyOf`/`oneOf` branches never reopen the object.
/// A `patternProperties` sibling keeps the object open because pattern-matched
/// names remain valid, so it disables this direct check.
fn push_unknown_object_property_problems(
    fields: &Map<String, Value>,
    schema: &Map<String, Value>,
    path: &str,
    hint: Option<&str>,
    problems: &mut Vec<String>,
) {
    if schema.get("additionalProperties") != Some(&Value::Bool(false))
        || schema.contains_key("patternProperties")
    {
        return;
    }
    let declared = schema.get("properties").and_then(Value::as_object);
    let valid = declared_parameters_label(declared);
    for key in fields.keys() {
        if problems.len() >= MAX_ARGUMENT_PROBLEMS {
            return;
        }
        if declared.is_some_and(|properties| properties.contains_key(key.as_str())) {
            continue;
        }
        problems.push(format_argument_problem(
            &join_property_path(path, key),
            &format!("not a parameter of the declared schema. Valid parameters: {valid}"),
            hint,
            None,
        ));
    }
}

/// Recursively validate one value against its schema, reporting structured
/// paths for nested object properties, missing required names, and array items.
/// Closed objects also report undeclared keys even when they declare no
/// `properties` and combine branches with `allOf`/`anyOf`/`oneOf`. The walk
/// fails closed when its depth or visit budget is exhausted and when a `$ref`
/// cannot be resolved.
fn collect_value_argument_problems(
    value: &Value,
    schema: &Value,
    root: &Value,
    path: &str,
    depth: usize,
    remaining_visits: &mut usize,
    problems: &mut Vec<String>,
) -> bool {
    if problems.len() >= MAX_ARGUMENT_PROBLEMS {
        return false;
    }
    if depth == 0 {
        problems.push(format_argument_problem(
            path,
            &format!("schema depth exceeded {MAX_NORMALIZE_DEPTH} levels"),
            None,
            None,
        ));
        return false;
    }
    if *remaining_visits == 0 {
        problems.push(format_argument_problem(
            path,
            "schema validation visit budget exhausted",
            None,
            None,
        ));
        return false;
    }
    *remaining_visits -= 1;
    let resolved = resolve_local_schema_ref(schema, root);
    if schema_ref_is_unresolved(&resolved) {
        problems.push(format_argument_problem(
            path,
            "schema $ref could not be resolved",
            None,
            None,
        ));
        return false;
    }
    let object = match resolved.as_ref() {
        Value::Bool(true) => return true,
        Value::Bool(false) => {
            problems.push(format_argument_problem(
                path,
                "schema rejects every value",
                None,
                Some(value),
            ));
            return false;
        }
        Value::Object(object) => object,
        _ => {
            problems.push(format_argument_problem(
                path,
                "schema is not a valid JSON Schema",
                None,
                None,
            ));
            return false;
        }
    };
    let hint = schema_description(&resolved);
    let before = problems.len();
    if let Some(fields) = value.as_object() {
        if let Some(properties) = object.get("properties") {
            let Some(properties) = properties.as_object() else {
                problems.push(format_argument_problem(
                    path,
                    "properties is not a valid JSON Schema object",
                    hint,
                    None,
                ));
                return false;
            };
            for (name, property_schema) in properties {
                let Some(field) = fields.get(name) else {
                    continue;
                };
                collect_value_argument_problems(
                    field,
                    property_schema,
                    root,
                    &join_property_path(path, name),
                    depth - 1,
                    remaining_visits,
                    problems,
                );
                if problems.len() >= MAX_ARGUMENT_PROBLEMS {
                    return false;
                }
            }
        }
        push_unknown_object_property_problems(fields, object, path, hint, problems);
        if problems.len() >= MAX_ARGUMENT_PROBLEMS {
            return false;
        }
        push_missing_required_problems(fields, object, path, problems);
    }
    if problems.len() >= MAX_ARGUMENT_PROBLEMS {
        return false;
    }
    if let Some(items) = object.get("items")
        && let Some(values) = value.as_array()
        && !collect_array_item_problems(
            values,
            items,
            root,
            path,
            hint,
            depth,
            remaining_visits,
            problems,
        )
    {
        return false;
    }
    if let Some(branches) = object.get("allOf").and_then(Value::as_array) {
        for branch in branches {
            collect_value_argument_problems(
                value,
                branch,
                root,
                path,
                depth - 1,
                remaining_visits,
                problems,
            );
            if problems.len() >= MAX_ARGUMENT_PROBLEMS {
                return false;
            }
        }
    }
    if problems.len() > before {
        return false;
    }
    if schema_accepts_value(&resolved, value, root, depth, remaining_visits) {
        return true;
    }
    push_value_mismatch_problem(object, &resolved, value, root, path, hint, problems);
    false
}

/// Record the specific scalar/schema mismatch for a value rejected by
/// [`schema_accepts_value`].
fn push_value_mismatch_problem(
    object: &serde_json::Map<String, Value>,
    resolved: &Value,
    value: &Value,
    root: &Value,
    path: &str,
    hint: Option<&str>,
    problems: &mut Vec<String>,
) {
    if let Some(options) = object.get("enum").and_then(Value::as_array)
        && !options.contains(value)
        && schema_type_keyword_matches(object, value)
    {
        problems.push(format_argument_problem(
            path,
            "expected one of the declared values",
            hint,
            Some(value),
        ));
        return;
    }
    if let Some(expected) = object.get("const")
        && expected != value
        && schema_type_keyword_matches(object, value)
    {
        problems.push(format_argument_problem(
            path,
            "expected the declared constant",
            hint,
            Some(value),
        ));
        return;
    }
    let expected = describe_expected_type(resolved, root);
    problems.push(format_argument_problem(
        path,
        &format!("expected {expected}"),
        hint,
        Some(value),
    ));
}

/// Validate every element of an array value against its `items` schema.
/// Returns `false` when the `items` schema itself is malformed or the problem
/// budget is reached.
#[allow(clippy::too_many_arguments)]
fn collect_array_item_problems(
    values: &[Value],
    items: &Value,
    root: &Value,
    path: &str,
    hint: Option<&str>,
    depth: usize,
    remaining_visits: &mut usize,
    problems: &mut Vec<String>,
) -> bool {
    match items {
        Value::Array(tuple) => {
            for (index, item) in values.iter().enumerate() {
                let Some(item_schema) = tuple.get(index) else {
                    continue;
                };
                collect_value_argument_problems(
                    item,
                    item_schema,
                    root,
                    &join_item_path(path, index),
                    depth - 1,
                    remaining_visits,
                    problems,
                );
                if problems.len() >= MAX_ARGUMENT_PROBLEMS {
                    return false;
                }
            }
            true
        }
        Value::Object(_) | Value::Bool(_) => {
            for (index, item) in values.iter().enumerate() {
                collect_value_argument_problems(
                    item,
                    items,
                    root,
                    &join_item_path(path, index),
                    depth - 1,
                    remaining_visits,
                    problems,
                );
                if problems.len() >= MAX_ARGUMENT_PROBLEMS {
                    return false;
                }
            }
            true
        }
        _ => {
            problems.push(format_argument_problem(
                path,
                "items is not a valid JSON Schema",
                hint,
                None,
            ));
            false
        }
    }
}

/// Whether one root `anyOf`/`oneOf` branch accepts `value` under both ordinary
/// schema keywords and its closed-object constraints.
fn root_combinator_branch_accepts(
    value: &Value,
    schema: &Value,
    root: &Value,
    remaining_visits: &mut usize,
) -> bool {
    let mut violations = Vec::new();
    let closed_clean = {
        let mut walk = ClosedSchemaWalk {
            root,
            tool_name: "tool",
            remaining_visits: &mut *remaining_visits,
            violations: &mut violations,
        };
        walk.collect(value, schema, "arguments", MAX_NORMALIZE_DEPTH)
    };
    closed_clean
        && violations.is_empty()
        && schema_accepts_value(schema, value, root, MAX_NORMALIZE_DEPTH, remaining_visits)
}

/// Validate the root `allOf`, `anyOf`, and `oneOf` keywords that apply to the
/// whole argument document rather than to one declared property.
///
/// Every `allOf` branch must pass. An `anyOf` needs one accepted branch and a
/// `oneOf` needs exactly one; failed sibling branches never reject an otherwise
/// valid union. Branch acceptance includes closed-object constraints so two
/// otherwise matching `oneOf` alternatives cannot both claim a value that one
/// of them would refuse as closed.
fn collect_root_combinator_problems(
    value: &Value,
    params: &Map<String, Value>,
    root: &Value,
    remaining_visits: &mut usize,
    problems: &mut Vec<String>,
) {
    if problems.len() >= MAX_ARGUMENT_PROBLEMS {
        return;
    }
    if let Some(branches) = params.get("allOf") {
        let Some(branches) = branches.as_array() else {
            problems.push(format_argument_problem(
                "arguments",
                "allOf is not a valid JSON Schema array",
                None,
                None,
            ));
            return;
        };
        for branch in branches {
            if !root_combinator_branch_accepts(value, branch, root, remaining_visits) {
                let before = problems.len();
                collect_value_argument_problems(
                    value,
                    branch,
                    root,
                    "",
                    MAX_NORMALIZE_DEPTH,
                    remaining_visits,
                    problems,
                );
                if problems.len() == before {
                    problems.push(format_argument_problem(
                        "arguments",
                        "expected a value matching every allOf branch",
                        None,
                        Some(value),
                    ));
                }
                break;
            }
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        let Some(branches) = params.get(union_key) else {
            continue;
        };
        let Some(branches) = branches.as_array() else {
            problems.push(format_argument_problem(
                "arguments",
                &format!("{union_key} is not a valid JSON Schema array"),
                None,
                None,
            ));
            return;
        };
        let mut matches = 0usize;
        let mut first_failure = None;
        for branch in branches {
            if root_combinator_branch_accepts(value, branch, root, remaining_visits) {
                matches += 1;
                if union_key == "anyOf" || matches > 1 {
                    break;
                }
            } else if first_failure.is_none() {
                let mut branch_problems = Vec::new();
                collect_value_argument_problems(
                    value,
                    branch,
                    root,
                    "",
                    MAX_NORMALIZE_DEPTH,
                    remaining_visits,
                    &mut branch_problems,
                );
                first_failure = Some(branch_problems);
            }
        }
        let failure = if union_key == "anyOf" {
            matches == 0
        } else {
            matches != 1
        };
        if !failure {
            continue;
        }
        let before = problems.len();
        if let Some(branch_problems) = first_failure {
            for problem in branch_problems {
                if problems.len() >= MAX_ARGUMENT_PROBLEMS {
                    break;
                }
                problems.push(problem);
            }
        }
        if problems.len() == before {
            let message = if union_key == "anyOf" {
                "expected a value matching at least one declared anyOf branch"
            } else if matches == 0 {
                "expected a value matching a declared oneOf branch"
            } else {
                "expected exactly one declared oneOf branch to match"
            };
            problems.push(format_argument_problem(
                "arguments",
                message,
                None,
                Some(value),
            ));
        }
    }
}

/// Validate `args` against a tool's `parameters` schema and return every
/// field-level problem, capped at [`MAX_ARGUMENT_PROBLEMS`].
///
/// Nesting deeper than [`MAX_ARGUMENT_DEPTH`] is refused before anything else,
/// so a hostile deep document is never rendered into a refusal message; a
/// non-object argument document and the host-supplied `ctx` name are refused
/// outright. Declared properties are checked recursively for presence
/// (`required`), JSON type (a whole-number float counts as `integer`; non-finite
/// floats never count as `number`), enum/const membership, and array item
/// constraints; nested paths use `property` / `items[0]` notation. Root
/// `allOf`/`anyOf`/`oneOf` keywords are evaluated against the whole document,
/// including closed-object constraints when choosing `anyOf`/`oneOf` branches.
/// A root `additionalProperties: false` rejects undeclared keys even when the
/// root declares no `properties` and combines branches with
/// `allOf`/`anyOf`/`oneOf`; nested closed objects are checked the same way.
/// Each schema walk is bounded by depth and the `MAX_SCHEMA_VISITS` visit budget
/// so hostile shared-`$ref` branchings fail closed.
#[must_use]
pub fn argument_problems(args: &Value, parameters: &Value) -> Vec<String> {
    let mut problems = Vec::new();
    if exceeds_argument_depth(args) {
        problems.push(format_argument_problem(
            "arguments",
            &format!("nesting deeper than {MAX_ARGUMENT_DEPTH} levels"),
            None,
            None,
        ));
        return problems;
    }
    let Some(object) = args.as_object() else {
        problems.push(format_argument_problem(
            "arguments",
            "expected an object",
            None,
            Some(args),
        ));
        return problems;
    };
    if object.contains_key(HOST_SUPPLIED_ARGUMENT) {
        problems.push(format!("{HOST_SUPPLIED_ARGUMENT}: supplied by Hermes"));
    }
    let resolved_root = resolve_local_schema_ref(parameters, parameters);
    if schema_ref_is_unresolved(&resolved_root) {
        problems.push(format_argument_problem(
            "arguments",
            "schema $ref could not be resolved",
            None,
            None,
        ));
        problems.truncate(MAX_ARGUMENT_PROBLEMS);
        return problems;
    }
    let params = match resolved_root.as_ref() {
        Value::Bool(true) => {
            problems.truncate(MAX_ARGUMENT_PROBLEMS);
            return problems;
        }
        Value::Bool(false) => {
            problems.push(format_argument_problem(
                "arguments",
                "schema rejects every value",
                None,
                None,
            ));
            problems.truncate(MAX_ARGUMENT_PROBLEMS);
            return problems;
        }
        Value::Object(params) => params,
        _ => {
            problems.push(format_argument_problem(
                "arguments",
                "schema is not a valid JSON Schema",
                None,
                None,
            ));
            problems.truncate(MAX_ARGUMENT_PROBLEMS);
            return problems;
        }
    };
    let properties = params.get("properties").and_then(Value::as_object);
    let required: Vec<&str> = params
        .get("required")
        .and_then(Value::as_array)
        .map_or_default(|required| required.iter().filter_map(Value::as_str).collect());
    if let Some(properties) = properties {
        for (name, declared) in properties {
            let Some(value) = object.get(name) else {
                continue;
            };
            let mut visits = MAX_SCHEMA_VISITS;
            collect_value_argument_problems(
                value,
                declared,
                parameters,
                name,
                MAX_NORMALIZE_DEPTH,
                &mut visits,
                &mut problems,
            );
            if problems.len() >= MAX_ARGUMENT_PROBLEMS {
                break;
            }
        }
    }
    // A `required` name the properties map never declares is still required:
    // refuse when the argument document lacks it.
    for name in &required {
        if object.contains_key(*name) {
            continue;
        }
        let hint = properties
            .and_then(|properties| properties.get(*name))
            .and_then(schema_description);
        problems.push(format_argument_problem(name, "Field required", hint, None));
        if problems.len() >= MAX_ARGUMENT_PROBLEMS {
            break;
        }
    }
    push_unknown_object_property_problems(object, params, "", None, &mut problems);
    if problems.len() < MAX_ARGUMENT_PROBLEMS {
        let mut visits = MAX_SCHEMA_VISITS;
        collect_root_combinator_problems(args, params, parameters, &mut visits, &mut problems);
    }
    problems.truncate(MAX_ARGUMENT_PROBLEMS);
    problems
}

/// Refuse tool arguments that do not match the declared inputs before the
/// tool runs. Returns the arguments unchanged when every check passes, else
/// the [`INVALID_ARGUMENTS_ERROR_TYPE`]-classified refusal naming each
/// problem.
pub fn check_tool_args(
    tool_name: &str,
    args: &Value,
    parameters: &Value,
) -> Result<Value, ToolResult> {
    let problems = argument_problems(args, parameters);
    if problems.is_empty() {
        Ok(args.clone())
    } else {
        Err(invalid_arguments_refusal(tool_name, &problems))
    }
}

/// Coerce `args` against `parameters`, validate the repaired value, and then
/// enforce any closed object schema: repaired integer and list inputs are
/// checked against the schema, and any problem or closed-schema violation
/// refuses the call fail-closed as `invalid_arguments` before the tool runs.
pub fn parse_tool_args(
    tool_name: &str,
    args: &Value,
    parameters: &Value,
    strict: bool,
) -> Result<Value, ToolResult> {
    let repaired = coerce_tool_args_for_tool(tool_name, args, parameters, strict);
    let validated = check_tool_args(tool_name, &repaired, parameters);
    // Prefer the closed-schema refusal when validation fails too: it names the
    // offending keys and the tool, while severity and the fail-closed outcome
    // are identical.
    if let Some(refusal) = closed_schema_refusal(tool_name, &repaired, parameters, strict) {
        return Err(refusal);
    }
    validated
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
/// proposes for dispatch. A wrapper that changes any part of the value -
/// including substituting a value of the same JSON type - is refused.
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
/// the canonical encoder cannot bound - deeper than [`MAX_CANONICAL_DEPTH`],
/// visiting more than [`MAX_CANONICAL_NODES`] values, or encoding beyond
/// [`MAX_CANONICAL_BYTES`] bytes - and arguments a closed schema rejects are
/// refused as `invalid_arguments` before the authorizer callback runs.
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
    let fingerprint = canonical_argument_fingerprint(&normalized).map_err(|bound| {
        tool_error(&bound.refusal_message(), Some(INVALID_ARGUMENTS_ERROR_TYPE))
    })?;
    if let Some(refusal) = closed_schema_refusal("tool", &normalized, parameters, strict) {
        return Err(refusal);
    }
    if let Some(refusal) = authorize(&normalized) {
        return Err(refusal);
    }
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
/// wrapper's proposal must be exactly the authorized value; any mutation -
/// including a same-type value substitution - is refused with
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
            if items.len() > MAX_CANONICAL_NODES.saturating_sub(*nodes) {
                return Err(CanonicalBound::Nodes);
            }
            stack.push(CanonicalFrame::Close { delimiter: "]" });
            stack.extend(items.iter().rev().map(|item| CanonicalFrame::Value {
                value: item,
                depth: depth + 1,
            }));
            Ok(())
        }
        Value::Object(fields) => {
            push_canonical_char(output, '{')?;
            if fields.len() > MAX_CANONICAL_NODES.saturating_sub(*nodes) {
                return Err(CanonicalBound::Nodes);
            }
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
            json!({"anyOf": [{"type": "object"}]}),
            json!({"patternProperties": {"^x": {"type": "string"}}, "additionalProperties": false}),
        ] {
            assert!(
                closed_schema_refusal("tool", &json!({"other": 1}), &parameters, true).is_none(),
                "open schema refused: {parameters}"
            );
        }
    }

    #[test]
    fn root_closed_schemas_with_combinators_refuse_undeclared_keys() {
        for parameters in [
            json!({"additionalProperties": false, "anyOf": [{}]}),
            json!({"anyOf": [{"type": "object"}], "additionalProperties": false}),
        ] {
            let unauthorized = json!({"unauthorized": 1});
            assert!(
                !argument_problems(&unauthorized, &parameters).is_empty(),
                "argument_problems accepted an undeclared key: {parameters}"
            );
            assert!(
                closed_schema_refusal("tool", &unauthorized, &parameters, true).is_some(),
                "closed_schema_refusal accepted an undeclared key: {parameters}"
            );
            assert!(
                parse_tool_args("tool", &unauthorized, &parameters, true).is_err(),
                "parse_tool_args accepted an undeclared key: {parameters}"
            );

            let empty = json!({});
            assert_eq!(
                argument_problems(&empty, &parameters),
                Vec::<String>::new(),
                "argument_problems refused empty arguments: {parameters}"
            );
            assert!(
                closed_schema_refusal("tool", &empty, &parameters, true).is_none(),
                "closed_schema_refusal refused empty arguments: {parameters}"
            );
            assert!(
                parse_tool_args("tool", &empty, &parameters, true).is_ok(),
                "parse_tool_args refused empty arguments: {parameters}"
            );
        }

        for combinator in ["anyOf", "oneOf"] {
            let nested = json!({
                "type": "object",
                "properties": {
                    "payload": {
                        combinator: [
                            {"type": "object", "additionalProperties": false}
                        ]
                    }
                }
            });
            let bad = json!({"payload": {"unauthorized": 1}});
            assert_ne!(
                argument_problems(&bad, &nested),
                Vec::<String>::new(),
                "nested {combinator} closed branch accepted undeclared key"
            );
            assert!(
                check_tool_args("tool", &bad, &nested).is_err(),
                "check_tool_args accepted undeclared key in nested {combinator}"
            );
            assert!(
                closed_schema_refusal("tool", &bad, &nested, true).is_some(),
                "closed_schema_refusal accepted undeclared key in nested {combinator}"
            );
            let good = json!({"payload": {}});
            assert_eq!(
                argument_problems(&good, &nested),
                Vec::<String>::new(),
                "nested {combinator} refused empty object"
            );
            assert!(check_tool_args("tool", &good, &nested).is_ok());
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
    fn canonical_fingerprint_rejects_containers_wider_than_the_node_budget() {
        let too_wide_array = Value::Array(vec![Value::Bool(true); MAX_CANONICAL_NODES + 1]);
        assert_eq!(
            canonical_argument_fingerprint(&too_wide_array),
            Err(CanonicalBound::Nodes)
        );

        let mut fields = Map::new();
        for index in 0..=MAX_CANONICAL_NODES {
            fields.insert(format!("field_{index}"), Value::Bool(true));
        }
        let too_wide_object = Value::Object(fields);
        assert_eq!(
            canonical_argument_fingerprint(&too_wide_object),
            Err(CanonicalBound::Nodes)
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
    fn remote_schema_refs_stay_unresolved_and_are_never_dereferenced() {
        let root = json!({"$defs": {"city": {"type": "string"}}});
        assert_eq!(
            resolve_local_schema_ref(&json!({"$ref": "#/$defs/city"}), &root).as_ref(),
            &json!({"type": "string"})
        );
        for reference in [
            "https://schema.example.invalid/city.json",
            "http://schema.example.invalid/city.json",
            "https://schema.example.invalid/root.json#/$defs/city",
            "file:///schemas/city.json",
            "city.json",
            "/schemas/city.json",
            "//schema.example.invalid/city.json",
            "urn:example:schema:city",
        ] {
            let carrier = json!({"$ref": reference});
            assert_eq!(
                resolve_local_schema_ref(&carrier, &root).as_ref(),
                &carrier,
                "{reference}"
            );
        }
    }

    #[test]
    fn closed_schema_refusal_fails_closed_on_remote_references() {
        let reference = "https://schema.example.invalid/city.json";
        let root_refusal =
            closed_schema_refusal("lookup", &json!({}), &json!({"$ref": reference}), true).unwrap();
        assert!(
            root_refusal.output.contains(
                "lookup: the declared argument schema $ref could not be resolved to a valid JSON \
                 Schema. The tool was NOT invoked."
            ),
            "{}",
            root_refusal.output
        );

        let parameters = json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {"city": {"$ref": reference}}
        });
        let property_refusal =
            closed_schema_refusal("lookup", &json!({"city": "Oslo"}), &parameters, true).unwrap();
        assert!(
            property_refusal.output.contains(
                "city: schema $ref could not be resolved for lookup. The tool was NOT invoked."
            ),
            "{}",
            property_refusal.output
        );
        assert_eq!(
            property_refusal.metadata.get("error_type"),
            Some(&json!(INVALID_ARGUMENTS_ERROR_TYPE))
        );
        for output in [&root_refusal.output, &property_refusal.output] {
            assert!(!output.contains(reference), "{output}");
        }

        for dynamic_ref in [reference, "#/$defs/city"] {
            let dyn_root = closed_schema_refusal(
                "lookup",
                &json!({}),
                &json!({"$dynamicRef": dynamic_ref}),
                true,
            )
            .unwrap();
            assert!(
                dyn_root
                    .output
                    .contains("schema $ref could not be resolved"),
                "{}",
                dyn_root.output
            );
            assert!(
                !dyn_root.output.contains(dynamic_ref),
                "{}",
                dyn_root.output
            );

            let dyn_params = json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {"city": {"$dynamicRef": dynamic_ref}}
            });
            let dyn_prop =
                closed_schema_refusal("lookup", &json!({"city": "Oslo"}), &dyn_params, true)
                    .unwrap();
            assert!(
                dyn_prop
                    .output
                    .contains("city: schema $ref could not be resolved"),
                "{}",
                dyn_prop.output
            );
            assert!(
                !dyn_prop.output.contains(dynamic_ref),
                "{}",
                dyn_prop.output
            );

            let dyn_check =
                check_tool_args("lookup", &json!({"city": "Oslo"}), &dyn_params).unwrap_err();
            assert!(
                dyn_check
                    .output
                    .contains("schema $ref could not be resolved"),
                "{}",
                dyn_check.output
            );
            assert!(
                !dyn_check.output.contains(dynamic_ref),
                "{}",
                dyn_check.output
            );
        }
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
        // the bounded walk fails closed when it cannot reach the depth, while
        // the canonical encoder independently refuses the whole payload depth
        let refusal = closed_schema_refusal("descend", &deeper, &parameters, true).unwrap();
        assert!(
            refusal.output.contains("schema depth exceeded"),
            "{}",
            refusal.output
        );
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

    #[test]
    fn closed_schema_walk_caps_problem_aggregation_and_schema_visits() {
        let parameters = json!({
            "allOf": [{"type": "object", "additionalProperties": false}]
        });
        let mut args = Map::new();
        for index in 0..(MAX_ARGUMENT_PROBLEMS + 8) {
            args.insert(format!("unauthorized_{index:02}"), json!(index));
        }
        let refusal =
            closed_schema_refusal("bounded", &Value::Object(args), &parameters, true).unwrap();
        let error = refusal.metadata["error"].as_str().unwrap();
        assert_eq!(
            error.matches("not a parameter").count(),
            MAX_ARGUMENT_PROBLEMS,
            "{error}"
        );
        assert_eq!(
            refusal.metadata["error_type"],
            json!(INVALID_ARGUMENTS_ERROR_TYPE)
        );

        let direct_parameters = json!({"type": "object", "additionalProperties": false});
        let mut direct_args = Map::new();
        for index in 0..(MAX_ARGUMENT_PROBLEMS + 8) {
            direct_args.insert(format!("top_unknown_{index:02}"), json!(index));
        }
        let refusal = closed_schema_refusal(
            "bounded",
            &Value::Object(direct_args),
            &direct_parameters,
            true,
        )
        .unwrap();
        let error = refusal.metadata["error"].as_str().unwrap();
        assert_eq!(
            error.matches("top_unknown_").count(),
            MAX_ARGUMENT_PROBLEMS,
            "{error}"
        );

        let branches = vec![json!({}); MAX_SCHEMA_VISITS + 1];
        let branchy = json!({"allOf": branches});
        let refusal = closed_schema_refusal("bounded", &json!({}), &branchy, true).unwrap();
        assert!(
            refusal
                .metadata
                .to_string()
                .contains("schema validation visit budget exhausted"),
            "{}",
            refusal.metadata
        );
    }

    #[test]
    fn invalid_arguments_refusal_names_field_constraint_hint_and_received_value() {
        let parameters = json!({
            "properties": {
                "label": {"type": "string"},
                "limit": {"type": "integer", "description": "Maximum rows to return"}
            },
            "required": ["limit"]
        });
        let refusal = check_tool_args("search", &json!({"label": 7}), &parameters).unwrap_err();
        assert!(refusal.is_error);
        assert_eq!(
            refusal.metadata.get("error_type"),
            Some(&json!(INVALID_ARGUMENTS_ERROR_TYPE))
        );
        assert_eq!(
            refusal.metadata["error"].as_str().unwrap(),
            "search: invalid arguments. label: expected string; got int 7; \
             limit: Field required (Maximum rows to return). The tool was NOT invoked."
        );
        assert!(refusal.output.contains("The tool was NOT invoked"));
        let accepted =
            check_tool_args("search", &json!({"limit": 3, "label": "x"}), &parameters).unwrap();
        assert_eq!(accepted, json!({"limit": 3, "label": "x"}));
    }

    #[test]
    fn host_supplied_ctx_argument_is_refused_before_the_tool_runs() {
        let parameters = json!({"properties": {"text": {"type": "string"}}});
        let refusal =
            check_tool_args("note", &json!({"ctx": {}, "text": "hi"}), &parameters).unwrap_err();
        let message = refusal.metadata["error"].as_str().unwrap();
        assert!(message.starts_with("note: invalid arguments."), "{message}");
        assert!(message.contains("ctx: supplied by Hermes"), "{message}");
        assert!(message.ends_with("The tool was NOT invoked."), "{message}");
        assert_eq!(refusal.metadata["error_type"], json!("invalid_arguments"));
    }

    #[test]
    fn non_object_arguments_and_deep_nesting_are_refused_fail_closed() {
        let parameters = json!({"properties": {"text": {"type": "string"}}});
        let refusal =
            check_tool_args("note", &json!(["not", "an", "object"]), &parameters).unwrap_err();
        let message = refusal.metadata["error"].as_str().unwrap();
        assert!(
            message.contains("arguments: expected an object; got list [redacted]"),
            "{message}"
        );
        let mut deep = json!({"root": "leaf"});
        for _ in 0..MAX_ARGUMENT_DEPTH {
            deep = json!({"root": [deep]});
        }
        let refusal = check_tool_args("note", &deep, &parameters).unwrap_err();
        assert!(
            refusal.metadata["error"]
                .as_str()
                .unwrap()
                .contains("nesting deeper than 64 levels"),
            "{}",
            refusal.metadata["error"]
        );
        let mut shallow = json!({"root": "leaf"});
        for _ in 0..10 {
            shallow = json!({"root": [shallow]});
        }
        assert!(check_tool_args("note", &shallow, &json!({"type": "object"})).is_ok());
    }

    #[test]
    fn refusals_report_at_most_eight_problems() {
        let mut properties = Map::new();
        let mut args = Map::new();
        for index in 0..12 {
            let name = format!("field_{index:02}");
            properties.insert(name.clone(), json!({"type": "integer"}));
            args.insert(name, Value::String("x".to_owned()));
        }
        let mut params = Map::new();
        params.insert("properties".to_owned(), Value::Object(properties));
        let parameters = Value::Object(params);
        let problems = argument_problems(&Value::Object(args), &parameters);
        assert_eq!(problems.len(), MAX_ARGUMENT_PROBLEMS);
        assert!(problems[0].starts_with("field_00: expected integer; got str [redacted]"));
    }

    #[test]
    fn received_values_redact_payloads_and_keep_safe_scalars() {
        let long = Value::String("x".repeat(200));
        assert_eq!(received_value_description(&long), "str [redacted]");
        assert_eq!(
            received_value_description(&json!({"a": 1})),
            "dict [redacted]"
        );
        assert_eq!(received_value_description(&Value::Null), "NoneType None");
        assert_eq!(received_value_description(&json!(true)), "bool True");
        assert_eq!(received_value_description(&json!(false)), "bool False");
        assert_eq!(received_value_description(&json!(2.5)), "float 2.5");
        assert_eq!(received_value_description(&json!(7)), "int 7");
        assert_eq!(received_value_description(&json!([1])), "list [redacted]");
        assert_eq!(received_value_description(&json!("hi")), "str [redacted]");
    }

    #[test]
    fn enum_and_const_refusals_redact_caller_supplied_secret_values() {
        const SECRET: &str = concat!("sk-live-", "synthetic-", "secret-value");
        for parameters in [
            json!({
                "properties": {"api_key": {"type": "string", "enum": ["allowed"]}}
            }),
            json!({
                "properties": {"api_key": {"type": "string", "const": "allowed"}}
            }),
        ] {
            let refusal =
                check_tool_args("auth", &json!({"api_key": SECRET}), &parameters).unwrap_err();
            let metadata = refusal.metadata.to_string();
            assert!(!refusal.output.contains(SECRET), "{}", refusal.output);
            assert!(!metadata.contains(SECRET), "{metadata}");
            assert!(metadata.contains("str [redacted]"), "{metadata}");
        }
    }

    #[test]
    fn whole_number_floats_count_as_integers_but_fractions_do_not() {
        let parameters = json!({
            "properties": {
                "count": {"type": "integer"},
                "ratio": {"type": "number"},
                "mode": {"type": "string", "enum": ["fast", "slow"]}
            }
        });
        let accepted = check_tool_args(
            "t",
            &json!({"count": 2.0, "ratio": 3, "mode": "fast"}),
            &parameters,
        )
        .unwrap();
        assert_eq!(accepted, json!({"count": 2.0, "ratio": 3, "mode": "fast"}));
        let refusal =
            check_tool_args("t", &json!({"count": 2.5, "mode": "other"}), &parameters).unwrap_err();
        let message = refusal.metadata["error"].as_str().unwrap();
        assert!(
            message.contains("count: expected integer; got float 2.5"),
            "{message}"
        );
        assert!(
            message.contains("mode: expected one of the declared values; got str [redacted]"),
            "{message}"
        );
        assert!(!message.contains("ratio"), "{message}");
    }

    #[test]
    fn non_finite_float_spellings_are_never_repaired_into_numbers() {
        let parameters = json!({
            "properties": {
                "i": {"type": "integer"},
                "n": {"type": "number"}
            }
        });
        for spelling in ["NaN", "nan", "Infinity", "-Infinity", "inf", "1e999"] {
            let repaired =
                coerce_tool_args(&json!({"i": spelling, "n": spelling}), &parameters, false);
            assert_eq!(repaired["i"], json!(spelling), "{spelling}");
            assert_eq!(repaired["n"], json!(spelling), "{spelling}");
            let refusal = check_tool_args("t", &repaired, &parameters).unwrap_err();
            assert_eq!(
                refusal.metadata["error_type"],
                json!("invalid_arguments"),
                "{spelling}"
            );
        }
    }

    #[test]
    fn repaired_arguments_are_validated_before_the_call_is_authorized() {
        let parameters = json!({
            "properties": {
                "count": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string"}}
            },
            "additionalProperties": false
        });
        let parsed = parse_tool_args(
            "tally",
            &json!({"count": "7", "tags": "[\"a\"]"}),
            &parameters,
            true,
        )
        .unwrap();
        assert_eq!(parsed, json!({"count": 7, "tags": ["a"]}));
        let refusal =
            parse_tool_args("tally", &json!({"count": "seven"}), &parameters, true).unwrap_err();
        assert_eq!(refusal.metadata["error_type"], json!("invalid_arguments"));
        assert!(
            refusal.metadata["error"]
                .as_str()
                .unwrap()
                .contains("count: expected integer; got str [redacted]"),
            "{}",
            refusal.metadata["error"]
        );
    }

    #[test]
    fn checked_execution_runs_schema_validation_on_the_authorized_arguments() {
        let parameters = json!({
            "properties": {"count": {"type": "integer"}},
            "additionalProperties": false
        });
        let authorize = |args: &Value| {
            check_tool_args("tally", args, &parameters)
                .err()
                .or_else(|| closed_schema_refusal("tally", args, &parameters, true))
        };
        let mut dispatched = false;
        let result = run_checked_tool_execution(
            &json!({"count": "7"}),
            &parameters,
            true,
            authorize,
            Value::clone,
            |args| {
                dispatched = true;
                assert_eq!(args["count"], json!(7));
                ToolResult::ok("ran")
            },
        );
        assert!(dispatched);
        assert!(!result.is_error);

        let mut wrapped = false;
        let refused = run_checked_tool_execution(
            &json!({"count": "many"}),
            &parameters,
            true,
            authorize,
            |args| {
                wrapped = true;
                args.clone()
            },
            |_args| ToolResult::ok("ran"),
        );
        assert!(!wrapped, "refused arguments must not reach a wrapper");
        assert!(refused.is_error);
        assert_eq!(refused.metadata["error_type"], json!("invalid_arguments"));
    }

    #[test]
    fn strings_at_string_positions_survive_even_when_they_look_like_json() {
        let parameters = json!({
            "$defs": {"note": {"type": "string"}},
            "properties": {
                "a": {"type": "string"},
                "b": {"$ref": "#/$defs/note"},
                "c": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
            }
        });
        let value = json!({"a": "[1,2]", "b": "{\"x\":1}", "c": "[3]"});
        assert_eq!(coerce_tool_args(&value, &parameters, true), value);
        assert_eq!(coerce_tool_args(&value, &parameters, false), value);
    }

    #[test]
    fn strict_tools_keep_strings_in_unions_that_also_accept_containers() {
        let parameters = json!({
            "properties": {
                "items": {
                    "type": "array",
                    "items": {"type": ["string", "array"], "items": {"type": "integer"}}
                }
            }
        });
        let strict = coerce_tool_args(&json!({"items": ["[1,2]", "plain"]}), &parameters, true);
        assert_eq!(strict, json!({"items": ["[1,2]", "plain"]}));
        let loose = coerce_tool_args(&json!({"items": ["[1,2]", "plain"]}), &parameters, false);
        assert_eq!(loose, json!({"items": [[1, 2], "plain"]}));
    }

    /// A shared-`$ref` DAG with `branches` `anyOf` options per level over
    /// `levels` `$defs` entries: every naive path reaches a `string` leaf, so
    /// an integer value forces a full `branches^levels` walk unless the visit
    /// budget stops it.
    fn branchy_shared_ref_parameters(levels: usize, branches: usize) -> Value {
        let mut defs = Map::new();
        for level in 0..levels {
            let mut options = Vec::new();
            for _ in 0..branches {
                let branch = if level + 1 < levels {
                    json!({"$ref": format!("#/$defs/level_{}", level + 1)})
                } else {
                    json!({"type": "string"})
                };
                options.push(branch);
            }
            defs.insert(format!("level_{level}"), json!({"anyOf": options}));
        }
        json!({
            "$defs": defs,
            "properties": {"value": {"$ref": "#/$defs/level_0"}}
        })
    }

    #[test]
    fn branchy_shared_ref_dag_fails_closed_within_the_visit_budget() {
        // 16 levels with 4 branches each: 4^16 (about 4 billion) naive paths,
        // all of which reject an integer value.
        let parameters = branchy_shared_ref_parameters(MAX_SCHEMA_REF_DEPTH, 4);
        let started = std::time::Instant::now();
        let problems = argument_problems(&json!({"value": 42}), &parameters);
        let elapsed = started.elapsed();
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].starts_with("value: expected "),
            "{}",
            problems[0]
        );
        assert!(
            elapsed < std::time::Duration::from_millis(500),
            "shared-$ref DAG walk took {elapsed:?}"
        );

        let resolved = resolve_local_schema_ref(&parameters["properties"]["value"], &parameters);
        let mut visits = MAX_SCHEMA_VISITS;
        assert!(!schema_accepts_value(
            &resolved,
            &json!(42),
            &parameters,
            MAX_SCHEMA_REF_DEPTH,
            &mut visits,
        ));
        assert!(visits < MAX_SCHEMA_VISITS, "visit budget not engaged");
    }

    #[test]
    fn deep_non_object_roots_are_refused_by_depth_before_rendering() {
        let mut deep = json!(true);
        for _ in 0..(2 * MAX_ARGUMENT_DEPTH) {
            deep = json!([deep]);
        }
        let parameters = json!({"properties": {"text": {"type": "string"}}});
        let problems = argument_problems(&deep, &parameters);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].contains("nesting deeper than 64 levels"),
            "{}",
            problems[0]
        );
        assert!(
            !problems[0].contains("expected an object"),
            "{}",
            problems[0]
        );
    }

    #[test]
    fn required_names_outside_properties_are_enforced() {
        let parameters = json!({
            "properties": {"a": {"type": "string"}},
            "required": ["a", "x"]
        });
        let refusal = check_tool_args("t", &json!({"a": "s"}), &parameters).unwrap_err();
        let message = refusal.metadata["error"].as_str().unwrap();
        assert!(message.contains("x: Field required"), "{message}");
        assert!(!message.contains("a: Field required"), "{message}");

        // A provided value satisfies a required name even when undeclared.
        assert!(check_tool_args("t", &json!({"a": "s", "x": 1}), &parameters).is_ok());

        // Declared and undeclared missing names are each reported once.
        let refusal = check_tool_args("t", &json!({}), &parameters).unwrap_err();
        let message = refusal.metadata["error"].as_str().unwrap();
        assert_eq!(message.matches("Field required").count(), 2, "{message}");
    }

    #[test]
    fn nested_object_and_array_problems_have_structured_paths() {
        let parameters = json!({
            "properties": {
                "config": {
                    "type": "object",
                    "required": ["mode"],
                    "properties": {
                        "mode": {"type": "string"},
                        "flags": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["name"],
                                "properties": {"name": {"type": "string"}}
                            }
                        }
                    }
                }
            }
        });
        let problems = argument_problems(
            &json!({"config": {"mode": 7, "flags": [{"name": "ok"}, {"name": 3}]}}),
            &parameters,
        );
        assert!(
            problems
                .iter()
                .any(|problem| problem.starts_with("config.mode: expected string")),
            "{problems:?}"
        );
        assert!(
            problems
                .iter()
                .any(|problem| problem.starts_with("config.flags[1].name: expected string")),
            "{problems:?}"
        );

        let problems = argument_problems(&json!({"config": {"flags": [{}]}}), &parameters);
        assert!(
            problems
                .iter()
                .any(|problem| problem.starts_with("config.mode: Field required")),
            "{problems:?}"
        );
        assert!(
            problems
                .iter()
                .any(|problem| problem.starts_with("config.flags[0].name: Field required")),
            "{problems:?}"
        );
    }

    #[test]
    fn combinator_acceptance_uses_exact_branch_counts() {
        let one_of = json!({"oneOf": [{"type": "integer"}, {"type": "number"}]});
        let mut visits = MAX_SCHEMA_VISITS;
        assert!(
            !schema_accepts_value(
                &one_of,
                &json!(7),
                &one_of,
                MAX_SCHEMA_REF_DEPTH,
                &mut visits,
            ),
            "two matching oneOf branches must be rejected"
        );
        let parameters = json!({"properties": {"value": one_of}});
        let problems = argument_problems(&json!({"value": 7}), &parameters);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with("value: expected "), "{problems:?}");

        let all_of = json!({"allOf": [{"type": "integer"}, {"type": "string"}]});
        let mut visits = MAX_SCHEMA_VISITS;
        assert!(
            !schema_accepts_value(
                &all_of,
                &json!(7),
                &all_of,
                MAX_SCHEMA_REF_DEPTH,
                &mut visits,
            ),
            "a partially matching allOf must be rejected"
        );
        let mut visits = MAX_SCHEMA_VISITS;
        assert!(
            !schema_accepts_kind(
                &all_of,
                "integer",
                &all_of,
                MAX_SCHEMA_REF_DEPTH,
                &mut visits,
            ),
            "schema_accepts_kind must require every allOf branch"
        );
        let parameters = json!({"properties": {"value": all_of}});
        let problems = argument_problems(&json!({"value": 7}), &parameters);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with("value: expected "), "{problems:?}");
    }

    #[test]
    fn root_allof_closed_schema_refuses_unauthorized_keys_and_accepts_valid_input() {
        let parameters = json!({
            "allOf": [{
                "type": "object",
                "properties": {"safe": {"type": "integer"}},
                "required": ["safe"],
                "additionalProperties": false
            }]
        });
        let valid = json!({"safe": 1});
        assert_eq!(argument_problems(&valid, &parameters), Vec::<String>::new());
        assert!(closed_schema_refusal("guarded", &valid, &parameters, true).is_none());
        assert!(parse_tool_args("guarded", &valid, &parameters, true).is_ok());

        let invalid = json!({"safe": 1, "unauthorized": 2});
        assert_ne!(
            argument_problems(&invalid, &parameters),
            Vec::<String>::new(),
            "root allOf closed properties must reach argument validation"
        );
        let refusal = closed_schema_refusal("guarded", &invalid, &parameters, true).unwrap();
        assert!(
            refusal
                .output
                .contains("arguments.unauthorized: not a parameter of guarded"),
            "{}",
            refusal.output
        );
        assert!(parse_tool_args("guarded", &invalid, &parameters, true).is_err());
    }

    #[test]
    fn root_anyof_and_oneof_accept_valid_branches_and_reject_invalid_ones() {
        let any_of = json!({
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "a"},
                        "a": {"type": "string"}
                    },
                    "required": ["kind", "a"],
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "b"},
                        "b": {"type": "integer"}
                    },
                    "required": ["kind", "b"],
                    "additionalProperties": false
                }
            ]
        });
        let valid = json!({"kind": "a", "a": "ok"});
        assert_eq!(argument_problems(&valid, &any_of), Vec::<String>::new());
        assert!(closed_schema_refusal("union", &valid, &any_of, true).is_none());
        assert!(parse_tool_args("union", &valid, &any_of, true).is_ok());

        let valid_second_branch = json!({"kind": "b", "b": 3});
        assert_eq!(
            argument_problems(&valid_second_branch, &any_of),
            Vec::<String>::new()
        );
        assert!(closed_schema_refusal("union", &valid_second_branch, &any_of, true).is_none());
        assert!(parse_tool_args("union", &valid_second_branch, &any_of, true).is_ok());

        let invalid = json!({"kind": "a", "a": "ok", "unauthorized": 2});
        assert_ne!(argument_problems(&invalid, &any_of), Vec::<String>::new());
        let refusal = closed_schema_refusal("union", &invalid, &any_of, true).unwrap();
        assert!(
            refusal.output.contains("unauthorized"),
            "{}",
            refusal.output
        );
        assert!(parse_tool_args("union", &invalid, &any_of, true).is_err());

        let one_of = json!({
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "a"},
                        "a": {"type": "string"}
                    },
                    "required": ["kind", "a"],
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "b"},
                        "b": {"type": "integer"}
                    },
                    "required": ["kind", "b"],
                    "additionalProperties": false
                }
            ]
        });
        assert_eq!(argument_problems(&valid, &one_of), Vec::<String>::new());
        assert!(closed_schema_refusal("choice", &valid, &one_of, true).is_none());
        assert!(parse_tool_args("choice", &valid, &one_of, true).is_ok());

        assert_eq!(
            argument_problems(&valid_second_branch, &one_of),
            Vec::<String>::new()
        );
        assert!(closed_schema_refusal("choice", &valid_second_branch, &one_of, true).is_none());
        assert!(parse_tool_args("choice", &valid_second_branch, &one_of, true).is_ok());

        let ambiguous = json!({"kind": "a", "a": "ok", "b": 2});
        assert_ne!(argument_problems(&ambiguous, &one_of), Vec::<String>::new());
        let refusal = closed_schema_refusal("choice", &ambiguous, &one_of, true).unwrap();
        assert!(
            refusal.output.contains("not a parameter"),
            "{}",
            refusal.output
        );
        assert!(parse_tool_args("choice", &ambiguous, &one_of, true).is_err());

        let double_match = json!({"oneOf": [{"type": "object"}, {"type": "object"}]});
        assert_ne!(
            argument_problems(&json!({}), &double_match),
            Vec::<String>::new()
        );
        let refusal = closed_schema_refusal("choice", &json!({}), &double_match, true).unwrap();
        assert!(
            refusal.output.contains("more than one oneOf"),
            "{}",
            refusal.output
        );
    }

    #[test]
    fn root_schema_refs_resolve_and_closed_walks_fail_closed_at_depth() {
        let parameters = json!({
            "$ref": "#/$defs/Closed",
            "$defs": {
                "Closed": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {"ok": {"type": "string"}}
                }
            }
        });
        let refusal =
            closed_schema_refusal("rooted", &json!({"rogue": 1}), &parameters, true).unwrap();
        assert!(
            refusal.output.contains("rogue: not a parameter of rooted"),
            "{}",
            refusal.output
        );

        let cyclic = json!({"$ref": "#"});
        let refusal = closed_schema_refusal("cyclic", &json!({"x": 1}), &cyclic, true).unwrap();
        assert!(
            refusal.output.contains("$ref could not be resolved"),
            "{}",
            refusal.output
        );

        let parameters = json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {"child": {"$ref": "#"}}
        });
        let mut node = json!({"rogue": 1});
        for _ in 0..(MAX_NORMALIZE_DEPTH + 2) {
            node = json!({"child": node});
        }
        let refusal = closed_schema_refusal("deep", &node, &parameters, true).unwrap();
        assert!(
            refusal.output.contains("schema depth exceeded"),
            "{}",
            refusal.output
        );
        dismantle_iteratively(node);
    }

    #[test]
    fn ref_to_false_schema_with_siblings_remains_rejecting() {
        let parameters = json!({
            "$ref": "#/$defs/Deny",
            "$defs": {"Deny": false},
            "properties": {"safe": {"type": "string"}}
        });
        assert_eq!(
            resolve_local_schema_ref(&parameters, &parameters).into_owned(),
            Value::Bool(false)
        );
        let refusal =
            closed_schema_refusal("blocked", &json!({"safe": "x"}), &parameters, true).unwrap();
        assert!(refusal.is_error);
        assert_eq!(
            refusal.metadata.get("error_type"),
            Some(&json!(INVALID_ARGUMENTS_ERROR_TYPE))
        );

        let nullable = json!({
            "$ref": "#/$defs/Nullable",
            "$defs": {"Nullable": {"type": ["object", "null"]}}
        });
        let mut visits = MAX_SCHEMA_VISITS;
        assert!(
            schema_accepts_value(
                &nullable,
                &Value::Null,
                &nullable,
                MAX_SCHEMA_REF_DEPTH,
                &mut visits,
            ),
            "a resolved nullable $ref must accept null"
        );

        let parameters = json!({
            "type": "object",
            "additionalProperties": false,
            "$defs": {"Deny": false},
            "properties": {
                "secret": {
                    "$ref": "#/$defs/Deny",
                    "description": "never accepted"
                }
            }
        });
        let refusal =
            closed_schema_refusal("blocked", &json!({"secret": "x"}), &parameters, true).unwrap();
        assert!(
            refusal
                .output
                .contains("secret: schema rejects every value for blocked"),
            "{}",
            refusal.output
        );
    }

    #[test]
    fn coercion_is_idempotent_for_array_wrapping_and_nested_normalization() {
        let parameters = json!({
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}}
                    }
                }
            }
        });
        let input = json!({"rows": "{\"x\":1}"});
        let once = coerce_tool_args(&input, &parameters, false);
        let twice = coerce_tool_args(&once, &parameters, false);
        assert_eq!(once, json!({"rows": [{"x": 1}]}));
        assert_eq!(once, twice);
        assert!(check_tool_args("rows", &once, &parameters).is_ok());
        let authorized =
            authorize_tool_arguments(&input, &parameters, false, |_args| None).unwrap();
        let result =
            run_authorized_tool_execution(&authorized, Value::clone, |_args| ToolResult::ok("ran"));
        assert!(
            !result.is_error,
            "idempotent coercion must not report post-authorization drift: {}",
            result.output
        );
    }

    #[test]
    fn integer_matching_rejects_unbounded_float_and_keeps_large_u64() {
        let parameters = json!({"properties": {"count": {"type": "integer"}}});
        let refusal = check_tool_args("t", &json!({"count": 1e100}), &parameters).unwrap_err();
        assert!(
            refusal.output.contains("count: expected integer"),
            "{}",
            refusal.output
        );
        assert!(
            check_tool_args(
                "t",
                &json!({"count": 18_446_744_073_709_551_615_u64}),
                &parameters,
            )
            .is_ok()
        );
        let repaired = coerce_tool_args(
            &json!({"count": "18446744073709551615"}),
            &parameters,
            false,
        );
        assert_eq!(repaired["count"], json!(18_446_744_073_709_551_615_u64));
    }

    #[test]
    fn exact_integer_literal_handles_min_and_long_fractional_zeros() {
        assert_eq!(
            exact_integer_literal("-9223372036854775808.0"),
            Some(i64::MIN)
        );
        assert_eq!(exact_integer_literal("42.00000000000000000000"), Some(42));
        let parameters = json!({"properties": {"count": {"type": "integer"}}});
        let repaired = coerce_tool_args(
            &json!({"count": "-9223372036854775808.0"}),
            &parameters,
            false,
        );
        assert_eq!(repaired["count"], Value::Number(i64::MIN.into()));
    }

    #[test]
    fn strict_array_coercion_refuses_invalid_strings_but_loose_wraps() {
        let parameters = json!({
            "properties": {"tags": {"type": "array", "items": {"type": "string"}}}
        });
        let input = json!({"tags": "not-json"});
        assert_eq!(coerce_tool_args(&input, &parameters, true), input);
        assert!(parse_tool_args("t", &input, &parameters, true).is_err());
        assert_eq!(
            coerce_tool_args(&input, &parameters, false),
            json!({"tags": ["not-json"]})
        );
    }

    #[test]
    fn coercion_trims_only_rfc8259_json_whitespace() {
        let parameters = json!({
            "properties": {
                "count": {"type": "integer"},
                "flag": {"type": "boolean"},
                "filter": {"type": "object"},
                "nothing": {"type": ["string", "null"]}
            }
        });
        let non_json = json!({
            "count": "\u{00a0}42",
            "flag": "\u{00a0}true",
            "filter": "\u{00a0}{}",
            "nothing": "\u{00a0}null"
        });
        assert_eq!(coerce_tool_args(&non_json, &parameters, false), non_json);

        let array_parameters = json!({
            "properties": {"tags": {"type": "array", "items": {"type": "string"}}}
        });
        let strict = json!({"tags": "\u{00a0}[1]"});
        assert_eq!(coerce_tool_args(&strict, &array_parameters, true), strict);

        let repaired = coerce_tool_args(&json!({"count": "\n42\t"}), &parameters, false);
        assert_eq!(repaired["count"], json!(42));
    }

    #[test]
    fn post_coercion_closed_schema_checks_apply_before_authorization() {
        let parameters = json!({
            "properties": {"count": {"type": "integer"}},
            "additionalProperties": false
        });
        let input = json!({"count": "7", "rogue": "x"});
        let refusal = parse_tool_args("tally", &input, &parameters, true).unwrap_err();
        assert!(
            refusal.output.contains("rogue: not a parameter of tally"),
            "{}",
            refusal.output
        );

        let mut authorized = false;
        let refusal = authorize_tool_arguments(&input, &parameters, true, |_args| {
            authorized = true;
            None
        })
        .unwrap_err();
        assert!(!authorized);
        assert_eq!(
            refusal.metadata.get("error_type"),
            Some(&json!(INVALID_ARGUMENTS_ERROR_TYPE))
        );
    }

    #[test]
    fn authorization_bounds_run_before_the_authorize_callback() {
        let parameters = json!({
            "properties": {"text": {"type": "string"}},
            "additionalProperties": false
        });
        let arguments = json!({"text": "x".repeat(MAX_CANONICAL_BYTES)});
        let mut authorized = false;
        let refusal = authorize_tool_arguments(&arguments, &parameters, true, |_args| {
            authorized = true;
            None
        })
        .unwrap_err();
        assert!(!authorized, "oversized arguments reached the authorizer");
        assert!(
            refusal
                .output
                .contains(&format!("size limit of {MAX_CANONICAL_BYTES} bytes")),
            "{}",
            refusal.output
        );
    }

    #[test]
    fn received_value_description_redacts_huge_values() {
        let huge = json!({"payload": "x".repeat(MAX_CANONICAL_BYTES * 4)});
        let description = received_value_description(&huge);
        assert_eq!(description, "dict [redacted]");
    }

    #[test]
    fn drops_unset_placeholders_only_where_the_schema_rejects_them() {
        let properties = json!({
            "limit": {"type": "integer"},
            "flag": {"type": "boolean"},
            "ratio": {"type": ["number", "null"]},
            "notify": {"anyOf": [{"type": "boolean"}, {"type": "array"}]},
            "count": {"$ref": "#/$defs/Count"},
            "need": {"type": "integer"},
            "path": {"type": "string"},
            "either": {"type": ["integer", "string"]},
            "mode": {"type": "string", "enum": ["a", null]},
            "cfg": {"type": "object"}
        });
        let parameters = json!({
            "type": "object",
            "properties": properties,
            "required": ["need"],
            "$defs": {"Count": {"type": "integer"}}
        });
        let blank = coerce_tool_args_for_tool(
            "test_tool",
            &json!({
                "limit": "", "flag": "", "ratio": "", "notify": "", "count": "",
                "need": "", "path": "", "either": "", "mode": "", "cfg": ""
            }),
            &parameters,
            false,
        );
        assert_eq!(
            blank,
            json!({"need": "", "path": "", "either": "", "mode": "", "cfg": ""})
        );

        let null = coerce_tool_args_for_tool(
            "test_tool",
            &json!({
                "limit": null, "flag": null, "ratio": null, "notify": null, "count": null,
                "need": null, "path": null, "either": null, "mode": null, "cfg": null
            }),
            &parameters,
            false,
        );
        assert_eq!(
            null,
            json!({
                "ratio": null, "notify": null, "need": null, "either": null, "mode": null
            })
        );

        let empty = coerce_tool_args_for_tool(
            "test_tool",
            &json!({"limit": {}, "cfg": {}}),
            &parameters,
            false,
        );
        assert_eq!(empty, json!({"cfg": {}}));

        // Strict tools keep every placeholder: the strict parser judges them.
        let strict = coerce_tool_args_for_tool(
            "test_tool",
            &json!({"limit": "", "need": ""}),
            &parameters,
            true,
        );
        assert_eq!(strict, json!({"limit": "", "need": ""}));
    }

    #[test]
    fn a_blank_or_null_that_clears_a_setting_still_reaches_the_handler() {
        // A cron job's run limit is removed with a blank, and a nullable union of
        // literals with null.
        let cron_parameters = json!({
            "type": "object",
            "properties": {
                "action": {"type": "string"},
                "job_id": {"type": "string"},
                "repeat": {"type": "integer"},
                "jitter_seconds": {"type": "integer"},
                "limit": {"type": "integer"}
            },
            "required": ["action"]
        });
        let coerced = coerce_tool_args_for_tool(
            "cronjob_manage",
            &json!({
                "action": "update", "job_id": "j", "repeat": "", "jitter_seconds": "", "limit": ""
            }),
            &cron_parameters,
            false,
        );
        assert_eq!(coerced["repeat"], json!(""));
        assert_eq!(coerced["jitter_seconds"], json!(""));
        assert!(
            !coerced
                .as_object()
                .is_some_and(|fields| fields.contains_key("limit"))
        );

        // The sanitized form of a nullable literal union keeps its nullable hint, so
        // null is a value the schema accepts rather than an "unset" placeholder.
        let assignee = json!({
            "type": "string",
            "enum": ["alice", "bob"],
            "nullable": true
        });
        let parameters = json!({
            "type": "object",
            "properties": {"assignee": assignee}
        });
        let kept = coerce_tool_args_for_tool("t", &json!({"assignee": null}), &parameters, false);
        assert_eq!(kept, json!({"assignee": null}));
    }

    #[test]
    fn nested_scalar_strings_are_coerced_to_the_item_schema() {
        let parameters = json!({
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "count": {"type": "integer"},
                            "size": {"type": ["integer", "null"]},
                            "label": {"type": "string"}
                        }
                    }
                },
                "flags": {"type": "array", "items": {"type": "boolean"}}
            }
        });
        let repaired = coerce_tool_args_for_tool(
            "test_tool",
            &json!({
                "items": [{"count": "2", "size": "3", "label": "4"}],
                "flags": ["true", "no"]
            }),
            &parameters,
            false,
        );
        assert_eq!(
            repaired,
            json!({
                "items": [{"count": 2, "size": 3, "label": "4"}],
                "flags": [true, "no"]
            })
        );
    }
}
