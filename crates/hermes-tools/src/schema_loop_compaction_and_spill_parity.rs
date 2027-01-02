//! Session, schema, bundle, update, compaction, removal, discovery,
//! paragraph, and spill parity helpers.
//!
//! The module keeps protocol and filesystem invariants independent of a
//! transport. Text that resembles structural syntax remains data unless its
//! complete written shape matches the structural contract.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashSet};

#[cfg(target_vendor = "apple")]
const NONBLOCK: i32 = 0x0004;
#[cfg(all(unix, not(target_vendor = "apple")))]
const NONBLOCK: i32 = 0o4000;
#[cfg(target_vendor = "apple")]
const NOFOLLOW: i32 = 0x0100;
#[cfg(all(
    unix,
    not(target_vendor = "apple"),
    any(target_arch = "aarch64", target_arch = "arm")
))]
const NOFOLLOW: i32 = 0o100_000;
#[cfg(all(
    unix,
    not(target_vendor = "apple"),
    not(any(target_arch = "aarch64", target_arch = "arm"))
))]
const NOFOLLOW: i32 = 0o400_000;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use serde_json::{Number, Value};
use uuid::Uuid;

/// Whether every generated control token occurred in the source message.
///
/// A token has the form `<|name|>`, with one through forty non-whitespace
/// characters other than angle brackets and vertical bars in its name.
#[must_use]
pub fn session_title_has_leaked_control_token(raw_title: &str, source_message: &str) -> bool {
    template_tokens(raw_title).any(|token| !source_message.contains(token))
}

fn template_tokens(text: &str) -> impl Iterator<Item = &str> {
    text.match_indices("<|").filter_map(|(start, _)| {
        let tail = &text[start + 2..];
        let end = tail.find("|>")?;
        let name = &tail[..end];
        if (1..=40).contains(&name.chars().count())
            && name
                .chars()
                .all(|character| !character.is_whitespace() && !"|< >".contains(character))
        {
            Some(&text[start..start + 2 + end + 2])
        } else {
            None
        }
    })
}

/// Role of one persisted row during protocol replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayRole {
    /// A row sent by the person using the session.
    User,
    /// A row generated in reply.
    Assistant,
}

/// Kind of one projected replay update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayChunkKind {
    /// Visible text from a user row.
    UserText,
    /// Reasoning text from an assistant row.
    AssistantThought,
    /// Visible text from an assistant row.
    AssistantText,
}

/// Persisted text to project into replay updates.
#[derive(Debug, Clone, Copy)]
pub struct ReplayRow<'a> {
    /// Role of the persisted row.
    pub role: ReplayRole,
    /// Optional reasoning associated with an assistant row.
    pub thought: Option<&'a str>,
    /// Optional visible text in the row.
    pub text: Option<&'a str>,
}

/// One replay update with its protocol identifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayChunk {
    /// Projected update kind.
    pub kind: ReplayChunkKind,
    /// Fresh identifier for the persisted row.
    pub message_id: Uuid,
    /// Text carried by this update.
    pub text: String,
}

/// Project persisted rows without merging adjacent rows in a replay client.
///
/// Thought and visible text emitted for one assistant row share an identifier;
/// every row receives a new identifier even when its neighbor has the same role.
#[must_use]
pub fn replay_acp_chunks(rows: &[ReplayRow<'_>]) -> Vec<ReplayChunk> {
    let mut chunks = Vec::new();
    for row in rows {
        let message_id = Uuid::new_v4();
        if row.role == ReplayRole::Assistant
            && let Some(thought) = row.thought.filter(|text| !text.is_empty())
        {
            chunks.push(ReplayChunk {
                kind: ReplayChunkKind::AssistantThought,
                message_id,
                text: thought.to_owned(),
            });
        }
        if let Some(text) = row.text.filter(|text| !text.is_empty()) {
            chunks.push(ReplayChunk {
                kind: if row.role == ReplayRole::User {
                    ReplayChunkKind::UserText
                } else {
                    ReplayChunkKind::AssistantText
                },
                message_id,
                text: text.to_owned(),
            });
        }
    }
    chunks
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SchemaSegment {
    Key(String),
    Index(usize),
}

type SchemaPath = Vec<SchemaSegment>;

fn schema_node_at<'a>(mut current: &'a Value, path: &[SchemaSegment]) -> Option<&'a Value> {
    for segment in path {
        current = match segment {
            SchemaSegment::Key(key) => current.as_object()?.get(key)?,
            SchemaSegment::Index(index) => current.as_array()?.get(*index)?,
        };
    }
    Some(current)
}

fn schema_node_at_mut<'a>(
    mut current: &'a mut Value,
    path: &[SchemaSegment],
) -> Option<&'a mut Value> {
    for segment in path {
        current = match segment {
            SchemaSegment::Key(key) => current.as_object_mut()?.get_mut(key)?,
            SchemaSegment::Index(index) => current.as_array_mut()?.get_mut(*index)?,
        };
    }
    Some(current)
}

fn hexadecimal_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn decoded_fragment(reference: &str) -> Option<String> {
    let fragment = reference.strip_prefix('#')?;
    let input = fragment.as_bytes();
    let mut output = Vec::with_capacity(input.len());
    let mut index = 0;
    while index < input.len() {
        if input[index] == b'%' {
            let high = hexadecimal_digit(*input.get(index + 1)?)?;
            let low = hexadecimal_digit(*input.get(index + 2)?)?;
            output.push(high * 16 + low);
            index += 3;
        } else {
            output.push(input[index]);
            index += 1;
        }
    }
    Some(String::from_utf8_lossy(&output).into_owned())
}

fn pointer_index(token: &str) -> Option<usize> {
    if token == "0" {
        return Some(0);
    }
    let bytes = token.as_bytes();
    if !matches!(bytes.first(), Some(b'1'..=b'9')) || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    token.parse().ok()
}

fn local_reference_path(root: &Value, reference: &str) -> Option<SchemaPath> {
    let decoded = decoded_fragment(reference)?;
    if decoded.is_empty() {
        return Some(Vec::new());
    }
    let pointer = decoded.strip_prefix('/')?;
    let mut path = Vec::new();
    let mut current = root;
    for encoded in pointer.split('/') {
        let bytes = encoded.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            if bytes[index] == b'~' {
                if !matches!(bytes.get(index + 1), Some(b'0' | b'1')) {
                    return None;
                }
                index += 2;
            } else {
                index += 1;
            }
        }
        let token = encoded.replace("~1", "/").replace("~0", "~");
        match current {
            Value::Object(object) => {
                current = object.get(&token)?;
                path.push(SchemaSegment::Key(token));
            }
            Value::Array(array) => {
                let index = pointer_index(&token)?;
                current = array.get(index)?;
                path.push(SchemaSegment::Index(index));
            }
            _ => return None,
        }
    }
    Some(path)
}

fn resolved_reference(root: &Value, reference: &str) -> Option<SchemaPath> {
    let path = local_reference_path(root, reference)?;
    schema_node_at(root, &path)?.as_object()?;
    Some(path)
}

fn schema_is_nullable(node: &Value) -> bool {
    let Some(object) = node.as_object() else {
        return false;
    };
    if object.contains_key("$ref") {
        return false;
    }
    let Some(kind) = object.get("type") else {
        return false;
    };
    object.get("nullable").and_then(Value::as_bool) == Some(true)
        || kind.as_str() == Some("null")
        || kind
            .as_array()
            .is_some_and(|kinds| kinds.iter().any(|entry| entry.as_str() == Some("null")))
}

fn nonempty_items(node: &serde_json::Map<String, Value>) -> bool {
    node.get("minItems")
        .and_then(Value::as_f64)
        .is_some_and(|minimum| minimum.is_finite() && minimum > 0.0)
}

const SINGLE_CHILDREN: [&str; 12] = [
    "additionalItems",
    "additionalProperties",
    "contains",
    "contentSchema",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
];

const SCHEMA_CHILD_KEYS: [&str; 21] = [
    "$defs",
    "additionalItems",
    "additionalProperties",
    "allOf",
    "anyOf",
    "contains",
    "contentSchema",
    "definitions",
    "dependentSchemas",
    "else",
    "if",
    "items",
    "not",
    "oneOf",
    "patternProperties",
    "prefixItems",
    "properties",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
];

fn required_schema_edges(root: &Value, path: &[SchemaSegment]) -> Vec<(SchemaPath, bool)> {
    let mut edges = Vec::new();
    let Some(node) = schema_node_at(root, path).and_then(Value::as_object) else {
        return edges;
    };
    if let Some(reference) = node.get("$ref").and_then(Value::as_str)
        && let Some(destination) = resolved_reference(root, reference)
    {
        edges.push((destination, true));
    }

    let required: BTreeSet<&str> = node
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let nested_path = |keys: &[&str]| {
        let mut child = path.to_vec();
        child.extend(keys.iter().map(|key| SchemaSegment::Key((*key).to_owned())));
        child
    };
    if let Some(properties) = node.get("properties").and_then(Value::as_object) {
        for name in properties.keys() {
            if required.contains(name.as_str()) {
                edges.push((nested_path(&["properties", name]), false));
            }
        }
    }
    for key in ["patternProperties", "dependentSchemas", "dependencies"] {
        if let Some(children) = node.get(key).and_then(Value::as_object) {
            for (name, child) in children {
                if child.is_object() {
                    edges.push((nested_path(&[key, name]), false));
                }
            }
        }
    }

    for key in SINGLE_CHILDREN {
        if key == "items" && !nonempty_items(node) {
            continue;
        }
        let Some(child) = node.get(key) else {
            continue;
        };
        match child {
            Value::Object(_) => edges.push((nested_path(&[key]), false)),
            Value::Array(children) => {
                for (index, entry) in children.iter().enumerate() {
                    if entry.is_object() {
                        let mut destination = path.to_vec();
                        destination.push(SchemaSegment::Key(key.to_owned()));
                        destination.push(SchemaSegment::Index(index));
                        edges.push((destination, false));
                    }
                }
            }
            _ => {}
        }
    }
    for key in ["allOf", "anyOf", "oneOf", "prefixItems"] {
        if let Some(children) = node.get(key).and_then(Value::as_array) {
            for (index, entry) in children.iter().enumerate() {
                if entry.is_object() {
                    let mut destination = path.to_vec();
                    destination.push(SchemaSegment::Key(key.to_owned()));
                    destination.push(SchemaSegment::Index(index));
                    edges.push((destination, false));
                }
            }
        }
    }
    edges
        .into_iter()
        .filter(|(destination, _)| schema_node_at(root, destination).is_some())
        .collect()
}

fn collect_object_paths(root: &Value) -> Vec<SchemaPath> {
    const SCHEMA_MAP_KEYS: [&str; 5] = [
        "$defs",
        "definitions",
        "dependentSchemas",
        "patternProperties",
        "properties",
    ];

    let mut found = Vec::new();
    let mut pending = vec![(Vec::new(), root)];
    while let Some((path, node)) = pending.pop() {
        match node {
            Value::Object(object) => {
                found.push(path.clone());
                let is_schema_map = path.last().is_some_and(|segment| {
                    matches!(segment, SchemaSegment::Key(key) if SCHEMA_MAP_KEYS.contains(&key.as_str()))
                });
                for (key, child) in object {
                    if !is_schema_map && !SCHEMA_CHILD_KEYS.contains(&key.as_str()) {
                        continue;
                    }
                    let mut destination = path.clone();
                    destination.push(SchemaSegment::Key(key.clone()));
                    pending.push((destination, child));
                }
            }
            Value::Array(array) => {
                for (index, child) in array.iter().enumerate() {
                    let mut destination = path.clone();
                    destination.push(SchemaSegment::Index(index));
                    pending.push((destination, child));
                }
            }
            _ => {}
        }
    }
    found
}

#[derive(Debug)]
struct SearchFrame {
    path: SchemaPath,
    entered_by_reference: bool,
    edges: Vec<(SchemaPath, bool)>,
    next_edge: usize,
}

fn required_loop_reference(root: &Value) -> Option<SchemaPath> {
    let mut finished = HashSet::new();
    let all_paths = collect_object_paths(root);
    for start in all_paths {
        if finished.contains(&start) {
            continue;
        }
        if schema_node_at(root, &start).is_some_and(schema_is_nullable) {
            finished.insert(start);
            continue;
        }
        let mut open = HashSet::new();
        open.insert(start.clone());
        let mut stack = vec![SearchFrame {
            edges: required_schema_edges(root, &start),
            path: start,
            entered_by_reference: false,
            next_edge: 0,
        }];
        while let Some(frame) = stack.last_mut() {
            if frame.next_edge == frame.edges.len() {
                finished.insert(frame.path.clone());
                open.remove(&frame.path);
                stack.pop();
                continue;
            }
            let (destination, by_reference) = frame.edges[frame.next_edge].clone();
            frame.next_edge += 1;
            let current = frame.path.clone();
            if open.contains(&destination) {
                if by_reference {
                    return Some(current);
                }
                if let Some(closing) = stack.iter().rev().find(|entry| entry.entered_by_reference) {
                    return Some(closing.path.clone());
                }
                continue;
            }
            if finished.contains(&destination) {
                continue;
            }
            let Some(target) = schema_node_at(root, &destination) else {
                continue;
            };
            if schema_is_nullable(target) {
                finished.insert(destination);
                continue;
            }
            open.insert(destination.clone());
            stack.push(SearchFrame {
                edges: required_schema_edges(root, &destination),
                path: destination,
                entered_by_reference: by_reference,
                next_edge: 0,
            });
        }
    }
    None
}

/// Cut every required local-reference cycle in a JSON schema.
///
/// Only the `$ref` member that closes a cycle is removed. Optional properties,
/// arrays that can be empty, and nullable nodes terminate traversal. Literal
/// values and definition maps are not traversed as required schema edges.
/// The return value counts removed links.
#[must_use]
pub fn cut_required_ref_loops(schema: &mut Value) -> usize {
    if !schema.is_object() {
        return 0;
    }
    let mut cuts = 0;
    while let Some(path) = required_loop_reference(schema) {
        let Some(object) = schema_node_at_mut(schema, &path).and_then(Value::as_object_mut) else {
            break;
        };
        if object.remove("$ref").is_none() {
            break;
        }
        cuts += 1;
    }
    cuts
}

#[derive(Debug)]
struct DecimalParts {
    coefficient: u128,
    scale: i128,
}

fn decimal_parts(text: &str) -> Option<DecimalParts> {
    let (mantissa, exponent) = if let Some((left, right)) = text.split_once(['e', 'E']) {
        (left, right.parse::<i64>().ok()?)
    } else {
        (text, 0)
    };
    let unsigned = mantissa.strip_prefix(['-', '+']).unwrap_or(mantissa);
    if unsigned.is_empty() || unsigned.contains(['e', 'E', '-', '+']) {
        return None;
    }
    let mut pieces = unsigned.split('.');
    let whole = pieces.next()?;
    let fraction = pieces.next();
    if pieces.next().is_some()
        || (whole.is_empty() && fraction.is_none_or(str::is_empty))
        || !whole.bytes().all(|byte| byte.is_ascii_digit())
        || fraction.is_some_and(|part| !part.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return None;
    }
    let fraction_len = match fraction {
        Some(part) => i128::try_from(part.len()).ok()?,
        None => 0,
    };
    let scale = i128::from(exponent).checked_sub(fraction_len)?;
    let digits = format!("{whole}{}", fraction.unwrap_or(""));
    if digits.is_empty() {
        return None;
    }
    Some(DecimalParts {
        coefficient: digits.parse().ok()?,
        scale,
    })
}

fn shared_divisor(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left.max(1)
}

fn factor_count(value: &mut u128, factor: u128) -> i128 {
    let mut count = 0;
    while (*value).is_multiple_of(factor) {
        *value /= factor;
        count += 1;
    }
    count
}

/// Compare two written decimal values using exact scaled-integer arithmetic.
///
/// Invalid decimal syntax and non-finite spellings return `None`. A zero step
/// is not a valid `multipleOf` constraint and returns `Some(false)`.
#[must_use]
pub fn decimal_is_multiple(value: &str, step: &str) -> Option<bool> {
    let mut dividend = decimal_parts(value)?;
    let divisor = decimal_parts(step)?;
    if divisor.coefficient == 0 {
        return Some(false);
    }
    if dividend.coefficient == 0 {
        return Some(true);
    }
    let common = shared_divisor(dividend.coefficient, divisor.coefficient);
    dividend.coefficient /= common;
    let mut reduced_divisor = divisor.coefficient / common;
    let shift = dividend.scale - divisor.scale;
    if shift >= 0 {
        let twos = factor_count(&mut reduced_divisor, 2);
        let fives = factor_count(&mut reduced_divisor, 5);
        Some(reduced_divisor == 1 && twos <= shift && fives <= shift)
    } else {
        let needed = -shift;
        let twos = factor_count(&mut dividend.coefficient, 2);
        let fives = factor_count(&mut dividend.coefficient, 5);
        Some(
            twos >= needed
                && fives >= needed
                && dividend.coefficient.is_multiple_of(reduced_divisor),
        )
    }
}

/// Exact `multipleOf` validation for JSON numbers.
#[must_use]
pub fn json_number_is_multiple(value: &Number, step: &Number) -> Option<bool> {
    decimal_is_multiple(&value.to_string(), &step.to_string())
}

/// Candidate files for one packed distribution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HpkgPackage {
    /// Top-level import directory name.
    pub name: String,
    /// Distribution metadata directory name, including `.dist-info`.
    pub distribution: String,
    /// Logical paths collected for the archive.
    pub members: BTreeSet<String>,
    /// Cache paths generated from collected package sources.
    pub baked_bytecode: BTreeSet<String>,
    /// Original cache files that would be removed with the loose tree.
    pub cache_files: BTreeSet<String>,
}

/// Ownership failure that prevents packing and deleting a loose distribution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HpkgOwnershipError {
    /// The distribution has no ownership record.
    MissingRecord,
    /// Another distribution claims the same top-level root.
    SharedRoot {
        /// Other distribution that claims the root.
        owner: String,
    },
    /// The record claims a top-level root outside this distribution.
    UnexpectedRoot {
        /// Unexpected recorded path.
        path: String,
    },
    /// Installed and recorded source files disagree.
    RecordMismatch {
        /// First path found in only one set.
        path: String,
    },
    /// The distribution record has no package source at all.
    NoPackageFiles,
    /// A cache file was neither generated for a collected source nor recorded.
    UnownedBytecode {
        /// Unowned cache path.
        path: String,
    },
    /// Packed bytecode is malformed or does not cover its source exactly.
    InvalidBytecode {
        /// Invalid archive path.
        path: String,
        /// Structural validation failure.
        reason: &'static str,
    },
}

const OPTIONAL_INSTALLER_FILES: [&str; 5] = [
    "RECORD",
    "INSTALLER",
    "REQUESTED",
    "direct_url.json",
    "uv_cache.json",
];

fn top_level(path: &str) -> &str {
    path.split('/').next().unwrap_or(path)
}

fn has_extension(path: &str, extension: &str) -> bool {
    Path::new(path)
        .extension()
        .is_some_and(|suffix| suffix.eq_ignore_ascii_case(extension))
}

fn owned_package_path(package: &HpkgPackage, path: &str) -> bool {
    path.starts_with(&format!("{}/", package.name))
        && Path::new(path)
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)))
}

fn invalid_bytecode(path: &str, reason: &'static str) -> HpkgOwnershipError {
    HpkgOwnershipError::InvalidBytecode {
        path: path.to_owned(),
        reason,
    }
}

fn bytecode_source_path(path: &str) -> Option<String> {
    if !has_extension(path, "pyc") {
        return None;
    }
    let stem = &path[..path.len() - 4];
    let (parent, filename) = stem.rsplit_once('/')?;
    if let Some(package_directory) = parent.strip_suffix("/__pycache__") {
        let module = filename.split('.').next().filter(|name| !name.is_empty())?;
        Some(format!("{package_directory}/{module}.py"))
    } else {
        Some(format!("{stem}.py"))
    }
}

/// Verify exclusive manifest ownership before deleting a loose package tree.
///
/// Baked adjacent bytecode is accepted only beside its collected source. Every
/// other original cache file must be named by the distribution's own record and
/// rooted below its owned package directory.
pub fn verify_hpkg_ownership(
    package: &HpkgPackage,
    records: &BTreeMap<String, BTreeSet<String>>,
) -> Result<(), HpkgOwnershipError> {
    let declared = records
        .get(&package.distribution)
        .ok_or(HpkgOwnershipError::MissingRecord)?;
    let folded_roots = [
        package.name.to_lowercase(),
        package.distribution.to_lowercase(),
    ];
    for (owner, paths) in records {
        if owner != &package.distribution
            && paths
                .iter()
                .any(|path| folded_roots.contains(&top_level(path).to_lowercase()))
        {
            return Err(HpkgOwnershipError::SharedRoot {
                owner: owner.clone(),
            });
        }
    }
    for path in declared {
        let root = top_level(path);
        if root != package.name && root != package.distribution {
            return Err(HpkgOwnershipError::UnexpectedRoot { path: path.clone() });
        }
    }

    let installed: BTreeSet<&String> = package
        .members
        .iter()
        .filter(|path| {
            let prefix = format!("{}/", package.name);
            !(path.starts_with(&prefix)
                && has_extension(path, "pyc")
                && path
                    .strip_suffix('c')
                    .is_some_and(|source| package.members.contains(source)))
        })
        .collect();
    for path in &installed {
        if top_level(path) != package.name && top_level(path) != package.distribution {
            return Err(HpkgOwnershipError::UnexpectedRoot {
                path: (*path).clone(),
            });
        }
    }
    let optional: BTreeSet<String> = OPTIONAL_INSTALLER_FILES
        .iter()
        .map(|name| format!("{}/{name}", package.distribution))
        .collect();
    let mismatch = installed
        .iter()
        .copied()
        .filter(|path| !path.contains("/__pycache__/") && !declared.contains(*path))
        .chain(
            declared
                .iter()
                .filter(|path| !path.contains("/__pycache__/") && !installed.contains(*path)),
        )
        .find(|path| !optional.contains(*path));
    if let Some(path) = mismatch {
        return Err(HpkgOwnershipError::RecordMismatch { path: path.clone() });
    }
    if !installed
        .iter()
        .any(|path| path.starts_with(&format!("{}/", package.name)))
    {
        return Err(HpkgOwnershipError::NoPackageFiles);
    }
    for path in &package.cache_files {
        if !owned_package_path(package, path)
            || (!package.baked_bytecode.contains(path) && !declared.contains(path))
        {
            return Err(HpkgOwnershipError::UnownedBytecode { path: path.clone() });
        }
    }
    Ok(())
}

/// Verify bytecode in uncompressed entries extracted from an `.hpkg` ZIP archive.
///
/// Every cached module must be owned, have its source in the same archive, and
/// carry a CPython header with PEP 552 unchecked-hash flags. Every package
/// source must likewise have at least one matching cache in the archive.
pub fn verify_hpkg_archive_bytecode(
    package: &HpkgPackage,
    archive_entries: &BTreeMap<String, Vec<u8>>,
) -> Result<(), HpkgOwnershipError> {
    for path in &package.baked_bytecode {
        if !archive_entries.contains_key(path) {
            return Err(invalid_bytecode(
                path,
                "baked bytecode missing from archive",
            ));
        }
    }

    let mut covered_sources = BTreeSet::new();
    for (path, contents) in archive_entries {
        if !has_extension(path, "pyc") {
            continue;
        }
        if !owned_package_path(package, path)
            || (!package.baked_bytecode.contains(path) && !package.members.contains(path))
        {
            return Err(HpkgOwnershipError::UnownedBytecode { path: path.clone() });
        }
        if contents.len() < 16 || contents[..2] == [0, 0] || contents[2..4] != [0x0D, 0x0A] {
            return Err(invalid_bytecode(path, "invalid Python bytecode magic"));
        }
        if contents[4..8] != [1, 0, 0, 0] {
            return Err(invalid_bytecode(
                path,
                "bytecode is not PEP 552 unchecked-hash form",
            ));
        }
        let source = bytecode_source_path(path)
            .ok_or_else(|| invalid_bytecode(path, "invalid cache filename"))?;
        if !archive_entries.contains_key(&source) {
            return Err(invalid_bytecode(
                path,
                "bytecode source missing from archive",
            ));
        }
        covered_sources.insert(source);
    }
    for path in archive_entries.keys() {
        if owned_package_path(package, path)
            && has_extension(path, "py")
            && !covered_sources.contains(path)
        {
            return Err(invalid_bytecode(
                path,
                "source has no corresponding bytecode",
            ));
        }
    }
    Ok(())
}

/// Expand non-executable packed paths from a path configuration file.
///
/// Blank lines, comments, and executable import lines are ignored. This reads
/// only the supplied environment's configuration, so a newer selection cannot
/// hide archives that the running process still needs.
#[must_use]
pub fn packed_sdk_paths(site: &Path, path_configuration: &str) -> Vec<PathBuf> {
    path_configuration
        .lines()
        .map(str::trim)
        .filter(|line| {
            !line.is_empty()
                && !line.starts_with('#')
                && !line.starts_with("import ")
                && !line.starts_with("import\t")
                && Path::new(line)
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("hpkg"))
        })
        .map(|line| {
            let path = PathBuf::from(line);
            if path.is_absolute() {
                path
            } else {
                site.join(path)
            }
        })
        .collect()
}

/// Replace one running environment while removing only its own packed paths.
///
/// Packed archives outside the outgoing environment remain visible.
#[must_use]
pub fn switch_environment_paths(
    current: &[PathBuf],
    outgoing_site: &Path,
    selected_site: &Path,
) -> Vec<PathBuf> {
    current
        .iter()
        .filter_map(|entry| {
            if entry == outgoing_site {
                Some(selected_site.to_path_buf())
            } else if entry
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("hpkg"))
                && entry.parent() == Some(outgoing_site)
            {
                None
            } else {
                Some(entry.clone())
            }
        })
        .collect()
}

/// Decision after one ranged delta response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaResponseDecision {
    /// A partial response can feed the delta planner.
    Accept,
    /// The complete response was returned instead; retry the ranged request.
    Retry,
    /// Do not retry this attempt.
    Reject,
}

/// Maximum number of attempts for one ranged delta download.
pub const MAX_DELTA_ATTEMPTS: usize = 3;

/// Handle HTTP status for a ranged delta without treating its body as partial.
#[must_use]
pub fn evaluate_delta_response(
    status: u16,
    attempt: usize,
    cancelled: bool,
) -> DeltaResponseDecision {
    if cancelled {
        DeltaResponseDecision::Reject
    } else if status == 206 {
        DeltaResponseDecision::Accept
    } else if status == 200 && attempt < MAX_DELTA_ATTEMPTS {
        DeltaResponseDecision::Retry
    } else {
        DeltaResponseDecision::Reject
    }
}

/// Timeout and cancellation lifetime for one streaming delta response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaStreamGuard {
    active: bool,
    request_finished: bool,
    refresh_count: usize,
}

impl Default for DeltaStreamGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl DeltaStreamGuard {
    /// Arm the guard when the request is created.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: true,
            request_finished: false,
            refresh_count: 0,
        }
    }

    /// Whether the response still needs timeout and cancellation handling.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Whether the request closed before response streaming ended.
    #[must_use]
    pub const fn is_request_finished(&self) -> bool {
        self.request_finished
    }

    /// Number of body chunks that refreshed the idle deadline.
    #[must_use]
    pub const fn refresh_count(&self) -> usize {
        self.refresh_count
    }

    /// A request-close event does not end the guard before response streaming.
    pub const fn request_closed(&mut self) {
        self.request_finished = true;
    }

    /// Refresh the idle deadline after each body chunk.
    pub const fn body_chunk(&mut self) {
        self.refresh_count += 1;
    }

    /// Disarm only when the complete response body ends.
    pub const fn response_ended(&mut self) {
        self.active = false;
    }

    /// Disarm when the request or response terminates unsuccessfully.
    pub const fn terminated(&mut self) {
        self.active = false;
    }
}

/// End marker written after a stored compaction summary.
pub const COMPACTION_END_MARKER: &str = concat!(
    "--- END OF CONTEXT SUMMARY ",
    "\u{2014}",
    " respond to the message below, not the summary above ---"
);

/// Delimiter written between prior context and a merged compaction summary.
pub const MERGED_SUMMARY_DELIMITER: &str = concat!(
    "[END OF PRIOR CONTEXT ",
    "\u{2014}",
    " COMPACTION SUMMARY BELOW]"
);

fn marker_at_line_start(text: &str, marker: &str, start: usize) -> bool {
    text.get(start..start + marker.len()) == Some(marker)
        && (start == 0 || text.as_bytes().get(start - 1) == Some(&b'\n'))
}

fn followed_by_blank_line_or_end(suffix: &str) -> bool {
    let mut only_whitespace = true;
    for (index, character) in suffix.char_indices() {
        if suffix[index..].starts_with("\n\n") {
            return true;
        }
        if !character.is_whitespace() {
            only_whitespace = false;
            break;
        }
    }
    only_whitespace
}

fn marker_boundary_shape(text: &str, marker: &str, start: usize) -> bool {
    if !marker_at_line_start(text, marker, start) {
        return false;
    }
    let suffix = &text[start + marker.len()..];
    if marker == MERGED_SUMMARY_DELIMITER {
        suffix.trim_start().starts_with("[CONTEXT ")
    } else {
        followed_by_blank_line_or_end(suffix)
    }
}

fn line_start_occurrences<'a>(text: &'a str, marker: &'a str) -> impl Iterator<Item = usize> + 'a {
    text.match_indices(marker)
        .map(|(start, _)| start)
        .filter(|start| marker_at_line_start(text, marker, *start))
}

/// Positions where a marker has its structural written shape.
///
/// An end marker at the beginning or behind a blank line is preferred. When
/// that layout was normalized away, an end marker at a line start and in front
/// of a blank line or the end of the text is accepted instead. A merged marker
/// must introduce a context handoff. Inline quotations never match.
#[must_use]
pub fn compaction_marker_boundaries(text: &str, marker: &str) -> Vec<usize> {
    if marker != COMPACTION_END_MARKER && marker != MERGED_SUMMARY_DELIMITER {
        return Vec::new();
    }
    if marker == COMPACTION_END_MARKER {
        let primary: Vec<usize> = line_start_occurrences(text, marker)
            .filter(|start| *start == 0 || text[..*start].ends_with("\n\n"))
            .collect();
        if !primary.is_empty() {
            return primary;
        }
    }
    line_start_occurrences(text, marker)
        .filter(|start| marker_boundary_shape(text, marker, *start))
        .collect()
}

/// Text after the first structural marker, if one exists.
#[must_use]
pub fn after_compaction_marker<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    compaction_marker_boundaries(text, marker)
        .first()
        .map(|start| &text[start + marker.len()..])
}

/// Text before the first structural marker, if one exists.
#[must_use]
pub fn before_compaction_marker<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    compaction_marker_boundaries(text, marker)
        .first()
        .map(|start| &text[..*start])
}

/// Start of live text behind the carrier's own summary.
///
/// The first end boundary after the last merged summary delimiter is used, so
/// older summaries in prior context and markers quoted by the live request do
/// not move the split.
#[must_use]
pub fn live_text_start(text: &str) -> Option<usize> {
    let endings = compaction_marker_boundaries(text, COMPACTION_END_MARKER);
    let last_end = *endings.last()?;
    let own_summary = compaction_marker_boundaries(text, MERGED_SUMMARY_DELIMITER)
        .into_iter()
        .filter(|start| *start < last_end)
        .max()
        .unwrap_or(0);
    endings
        .into_iter()
        .find(|start| *start >= own_summary)
        .map(|start| start + COMPACTION_END_MARKER.len())
}

/// Kind and ownership evidence for one runtime removal candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeEntryKind {
    /// Per-checkout state whose recorded owner and folder name must agree.
    InstallState {
        /// Whether the ownership record matches the state folder.
        recorded_owner_matches: bool,
    },
    /// A downloaded runtime entry with an exact registered spelling.
    Tool {
        /// Whether the complete name is registered, including its version shape.
        recognized_spelling: bool,
    },
    /// An environment with a durable selection record.
    Environment {
        /// Whether a valid non-linked selection names this environment.
        selected: bool,
    },
    /// A non-default store that may belong to another data root.
    RelocatedStore,
    /// A regular file recording a choice needed by reinstallation.
    SavedChoice,
    /// The stable store lock inode shared with waiting installers.
    StoreLock,
}

/// One removal candidate with facts established before planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeEntry {
    /// Candidate path.
    pub path: PathBuf,
    /// Ownership classification.
    pub kind: RuntimeEntryKind,
    /// Exact linked record that must not be opened or traversed.
    pub linked_record: Option<PathBuf>,
    /// Whether another live process still owns a lease.
    pub lease_held: bool,
    /// Whether its checkout exists again or an installation record has returned.
    pub reinstalled: bool,
}

/// A path deliberately retained by an ownership-checked plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeptRuntimePath {
    /// Retained path.
    pub path: PathBuf,
    /// Human-readable reason for keeping it.
    pub reason: String,
}

/// Symmetric dry-run and execution decisions for runtime cleanup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UninstallPlan {
    /// Paths proven removable.
    pub remove: Vec<PathBuf>,
    /// Every retained path, including linked environments during a dry run.
    pub keep: Vec<KeptRuntimePath>,
}

fn keep_runtime(plan: &mut UninstallPlan, path: PathBuf, reason: impl Into<String>) {
    plan.keep.push(KeptRuntimePath {
        path,
        reason: reason.into(),
    });
}

fn runtime_entry_is_retained(entry: &RuntimeEntry) -> bool {
    entry.linked_record.is_some()
        || entry.lease_held
        || match entry.kind {
            RuntimeEntryKind::InstallState {
                recorded_owner_matches,
            } => entry.reinstalled || !recorded_owner_matches,
            RuntimeEntryKind::Tool {
                recognized_spelling,
            } => !recognized_spelling,
            RuntimeEntryKind::Environment { selected } => entry.reinstalled || !selected,
            RuntimeEntryKind::RelocatedStore
            | RuntimeEntryKind::SavedChoice
            | RuntimeEntryKind::StoreLock => true,
        }
}

/// Plan removal only from affirmative ownership evidence.
///
/// Linked records, relocated stores, unknown entry names, held leases, and
/// active reinstallations all remain. An install state containing any retained
/// descendant remains as a container rather than becoming a recursive removal.
/// The same plan drives previews and real execution so linked environments are
/// reported as kept in both cases.
#[must_use]
pub fn plan_owned_uninstall(entries: &[RuntimeEntry]) -> UninstallPlan {
    let mut plan = UninstallPlan::default();
    for entry in entries {
        let matched = entry.path.clone();
        if let Some(link) = &entry.linked_record {
            keep_runtime(
                &mut plan,
                matched,
                format!("linked record must stay: {}", link.display()),
            );
            continue;
        }
        if entry.lease_held {
            keep_runtime(&mut plan, matched, "a running process holds its lease");
            continue;
        }
        match entry.kind {
            RuntimeEntryKind::InstallState { .. } if entry.reinstalled => {
                keep_runtime(&mut plan, matched, "an installation is present again");
            }
            RuntimeEntryKind::InstallState {
                recorded_owner_matches: false,
            } => keep_runtime(&mut plan, matched, "recorded ownership does not match"),
            RuntimeEntryKind::InstallState {
                recorded_owner_matches: true,
            }
            | RuntimeEntryKind::Tool {
                recognized_spelling: true,
            } => {
                let has_retained_descendant =
                    matches!(entry.kind, RuntimeEntryKind::InstallState { .. })
                        && entries.iter().any(|nested| {
                            nested.path.as_path() != matched.as_path()
                                && nested.path.starts_with(&matched)
                                && runtime_entry_is_retained(nested)
                        });
                if has_retained_descendant {
                    keep_runtime(
                        &mut plan,
                        matched,
                        "state directory contains saved choices or retained entries",
                    );
                } else {
                    plan.remove.push(matched);
                }
            }
            RuntimeEntryKind::Tool {
                recognized_spelling: false,
            } => keep_runtime(
                &mut plan,
                matched,
                "name has no exact ownership registration",
            ),
            RuntimeEntryKind::Environment { selected: true } if !entry.reinstalled => {
                plan.remove.push(matched);
            }
            RuntimeEntryKind::Environment { selected: true } => {
                keep_runtime(&mut plan, matched, "an installation is present again");
            }
            RuntimeEntryKind::Environment { selected: false } => {
                keep_runtime(&mut plan, matched, "environment has no valid selection");
            }
            RuntimeEntryKind::RelocatedStore => {
                keep_runtime(&mut plan, matched, "store is not the default owned store");
            }
            RuntimeEntryKind::SavedChoice => {
                keep_runtime(
                    &mut plan,
                    matched,
                    "saved choice is needed by reinstallation",
                );
            }
            RuntimeEntryKind::StoreLock => {
                keep_runtime(
                    &mut plan,
                    matched,
                    "store lock coordinates waiting installers",
                );
            }
        }
    }
    plan
}

fn uncertain_record(path: &Path, detail: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("{detail}: {}", path.display()),
    )
}

fn is_link(path: &Path) -> io::Result<bool> {
    let metadata = fs::symlink_metadata(path)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        Ok(metadata.file_type().is_symlink() || metadata.file_attributes() & 0x0400 != 0)
    }
    #[cfg(not(windows))]
    {
        Ok(metadata.file_type().is_symlink())
    }
}

fn is_behind_link(path: &Path, stop_root: &Path) -> io::Result<bool> {
    let mut current = path;
    loop {
        match is_link(current) {
            Ok(true) => return Ok(true),
            Ok(false) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        if current == stop_root {
            break;
        }
        let Some(parent) = current.parent() else {
            break;
        };
        current = parent;
    }
    Ok(false)
}

fn holds_link(path: &Path, stop_root: &Path) -> io::Result<bool> {
    if is_behind_link(path, stop_root)? {
        return Ok(true);
    }
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    if !metadata.is_dir() {
        return Ok(false);
    }
    for entry in fs::read_dir(path)? {
        if holds_link(&entry?.path(), stop_root)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Read an exact ownership record only when its opened descriptor is regular.
///
/// Platform open options prevent following links and opening a FIFO in blocking
/// mode. Windows descriptors also reject every reparse point before reading.
pub fn read_exact_record(path: &Path) -> io::Result<String> {
    let initial = fs::symlink_metadata(path)?;
    if initial.file_type().is_symlink() {
        return Err(uncertain_record(path, "linked records are not opened"));
    }
    if !initial.is_file() {
        return Err(uncertain_record(path, "record is not a regular file"));
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(NOFOLLOW | NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let mut file = options.open(path)?;
    let opened = file.metadata()?;
    #[cfg(windows)]
    let reparse_point = {
        use std::os::windows::fs::MetadataExt;
        opened.file_attributes() & 0x0400 != 0
    };
    #[cfg(not(windows))]
    let reparse_point = false;
    if reparse_point || !opened.file_type().is_file() {
        return Err(uncertain_record(
            path,
            "opened record is not a regular unlinked file",
        ));
    }
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    Ok(text)
}

/// Locate a linked lock, selection, generation lease, or nested environment link.
///
/// Candidates are constructed from known generation names rather than found by
/// a case-dependent name scan. Missing records are ignored; metadata errors
/// remain visible to the caller. Ancestors and nested directories are retained
/// without following any discovered link.
pub fn linked_environment_record(
    environment: &Path,
    generations: &[String],
) -> io::Result<Option<PathBuf>> {
    let mut candidates = vec![
        environment.join(".install.lock"),
        environment.join("active.json"),
    ];
    candidates.extend(
        generations
            .iter()
            .map(|generation| environment.join(format!("{generation}.lease"))),
    );
    for path in candidates {
        if is_behind_link(&path, Path::new(""))? {
            return Ok(Some(path));
        }
    }
    if holds_link(environment, environment)? {
        return Ok(Some(environment.to_path_buf()));
    }
    Ok(None)
}

/// Choice files understood by reinstallation at the same checkout path.
pub const DECLINED_CHOICE_FILES: [&str; 2] = ["declined-extras.json", "declined-packages.json"];

/// Records whose return marks an installation as active again.
pub const INSTALL_RECORD_FILES: [&str; 3] = [
    "facts.json",
    "inputs/.project-root",
    "pm-runtime/selected.json",
];

/// Parse the generation named by `pm-runtime/selected.json`.
///
/// The generation must be exactly `generations/<name>` with two non-empty
/// segments. `.` and `..` names, backslashes, and NUL bytes are rejected before
/// any path normalization can escape the runtime directory.
#[must_use]
pub fn parse_pm_runtime_selection_generation(record: &serde_json::Value) -> Option<String> {
    let generation = record.as_object()?.get("generation")?.as_str()?;
    if generation.contains('\\') || generation.contains('\0') {
        return None;
    }
    let mut segments = generation.split('/');
    let first = segments.next()?;
    let name = segments.next()?;
    if first != "generations"
        || name.is_empty()
        || name == "."
        || name == ".."
        || segments.next().is_some()
    {
        return None;
    }
    Some(name.to_owned())
}

/// Result of reading one `pm-runtime/selected.json` record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PmRuntimeSelectionRead {
    /// No selection record exists because the installation is fresh.
    FreshInstall,
    /// The record is valid, with an optional selected generation.
    Selected(Option<String>),
    /// The record exists but is unreadable or malformed.
    InvalidSelection(String),
    /// The record exists but cannot be read by this process.
    PermissionDenied(String),
}

/// Read and validate `root/selected.json` for a `pm-runtime` directory.
///
/// A leading UTF-8 BOM is ignored. Missing records report
/// [`PmRuntimeSelectionRead::FreshInstall`], permission failures stay distinct,
/// and every corrupt record fails closed as
/// [`PmRuntimeSelectionRead::InvalidSelection`].
#[must_use]
pub fn read_pm_runtime_selection(root: &Path) -> PmRuntimeSelectionRead {
    let path = root.join("selected.json");
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return PmRuntimeSelectionRead::FreshInstall;
        }
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
            return PmRuntimeSelectionRead::PermissionDenied(format!(
                "failed to read {}: {error}",
                path.display()
            ));
        }
        Err(error) => {
            return PmRuntimeSelectionRead::InvalidSelection(format!(
                "failed to read {}: {error}",
                path.display()
            ));
        }
    };
    let text = match std::str::from_utf8(&bytes) {
        Ok(text) => text.strip_prefix('\u{feff}').unwrap_or(text),
        Err(error) => {
            return PmRuntimeSelectionRead::InvalidSelection(format!(
                "{} is not valid UTF-8: {error}",
                path.display()
            ));
        }
    };
    let value = match serde_json::from_str::<serde_json::Value>(text) {
        Ok(value) => value,
        Err(error) => {
            return PmRuntimeSelectionRead::InvalidSelection(format!(
                "{} is not valid JSON: {error}",
                path.display()
            ));
        }
    };
    let Some(object) = value.as_object() else {
        return PmRuntimeSelectionRead::InvalidSelection(format!(
            "{} must contain a JSON object",
            path.display()
        ));
    };
    if object.is_empty() {
        return PmRuntimeSelectionRead::Selected(None);
    }
    parse_pm_runtime_selection_generation(&value).map_or_else(
        || {
            PmRuntimeSelectionRead::InvalidSelection(format!(
                "{} does not name a safe generation",
                path.display()
            ))
        },
        |generation| PmRuntimeSelectionRead::Selected(Some(generation)),
    )
}

/// List generation directories that can be pruned safely.
///
/// An invalid or unreadable selection record stops pruning completely. A fresh
/// installation or an empty selection allows every real, non-symlink directory
/// under `root/generations` to be listed. The selected generation is excluded.
pub fn prunable_pm_runtime_generations(root: &Path) -> io::Result<Vec<PathBuf>> {
    let selected = match read_pm_runtime_selection(root) {
        PmRuntimeSelectionRead::FreshInstall => None,
        PmRuntimeSelectionRead::Selected(selected) => selected,
        PmRuntimeSelectionRead::InvalidSelection(_)
        | PmRuntimeSelectionRead::PermissionDenied(_) => return Ok(Vec::new()),
    };
    let generations_dir = root.join("generations");
    let dir_iter = match fs::read_dir(generations_dir) {
        Ok(dir_iter) => dir_iter,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut paths = Vec::new();
    for item in dir_iter {
        let item = item?;
        let file_type = item.file_type()?;
        if !file_type.is_dir() || file_type.is_symlink() {
            continue;
        }
        if selected.as_ref().is_some_and(|selected_name| {
            item.file_name().as_os_str() == std::ffi::OsStr::new(selected_name.as_str())
        }) {
            continue;
        }
        paths.push(item.path());
    }
    paths.sort();
    Ok(paths)
}

/// Return regular saved-choice files without following lookalike links.
pub fn saved_choice_paths(state: &Path) -> io::Result<Vec<PathBuf>> {
    let mut choices = Vec::new();
    for name in DECLINED_CHOICE_FILES {
        let path = state.join(name);
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {
                choices.push(path);
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(choices)
}

/// A checkpoint and the paths that must survive state cleanup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateCleanupPlan {
    /// Marker identifying the checkout whose choices were retained.
    pub checkpoint: Option<PathBuf>,
    /// Checkout path to write into the checkpoint.
    pub removed_checkout: Option<PathBuf>,
    /// Regular saved choices retained even if open leases prevent state deletion.
    pub choices: Vec<PathBuf>,
    /// Open files or directories to name individually in the cleanup report.
    pub still_open: Vec<PathBuf>,
    /// Ownership records to remove so later orphan sweeps retain the choices.
    pub stale_records: Vec<PathBuf>,
}

/// Plan state cleanup around saved choices and platform-held open files.
pub fn plan_state_cleanup(
    state: &Path,
    removed_checkout: &Path,
    still_open: &[PathBuf],
) -> io::Result<StateCleanupPlan> {
    let choices = saved_choice_paths(state)?;
    let has_choices = !choices.is_empty();
    Ok(StateCleanupPlan {
        checkpoint: has_choices.then(|| state.join(".uninstalled")),
        removed_checkout: has_choices.then(|| removed_checkout.to_path_buf()),
        choices,
        still_open: still_open.to_vec(),
        stale_records: if has_choices {
            INSTALL_RECORD_FILES
                .iter()
                .map(|name| state.join(name))
                .collect()
        } else {
            Vec::new()
        },
    })
}

/// Whether only an uninstalled choice remainder occupies a state folder.
///
/// Existing checkout paths and any returning installation record both count as
/// installed again. Linked ancestors and every nested link also retain state.
/// The marker itself is read through the exact-record guard.
pub fn state_is_uninstalled_choice_remainder(
    state: &Path,
    removed_checkout: &Path,
    expected_state_name: &str,
) -> io::Result<bool> {
    if is_behind_link(state, Path::new(""))?
        || holds_link(state, state)?
        || state.file_name().and_then(|name| name.to_str()) != Some(expected_state_name)
    {
        return Ok(false);
    }
    let marker = match read_exact_record(&state.join(".uninstalled")) {
        Ok(marker) => marker,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) if error.kind() == io::ErrorKind::InvalidInput => return Ok(false),
        Err(error) => return Err(error),
    };
    if Path::new(&marker) != removed_checkout
        || is_behind_link(removed_checkout, Path::new(""))?
        || removed_checkout.exists()
    {
        return Ok(false);
    }
    for name in INSTALL_RECORD_FILES {
        match fs::symlink_metadata(state.join(name)) {
            Ok(_) => return Ok(false),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(true)
}

/// Convert a checkout path for deletion beyond the legacy Windows path limit.
#[cfg(windows)]
pub fn extended_length_checkout_path(path: &Path) -> io::Result<PathBuf> {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    let absolute = std::path::absolute(path)?;
    let units: Vec<u16> = absolute.as_os_str().encode_wide().collect();
    if units.starts_with(&[
        u16::from(b'\\'),
        u16::from(b'\\'),
        u16::from(b'?'),
        u16::from(b'\\'),
    ]) {
        return Ok(absolute);
    }
    let mut converted = Vec::new();
    if units.starts_with(&[u16::from(b'\\'), u16::from(b'\\')]) {
        converted.extend("\\\\?\\UNC\\".encode_utf16());
        converted.extend_from_slice(&units[2..]);
    } else {
        converted.extend("\\\\?\\".encode_utf16());
        converted.extend_from_slice(&units);
    }
    Ok(PathBuf::from(std::ffi::OsString::from_wide(&converted)))
}

/// Return an unchanged path on platforms without the Windows path-length limit.
#[cfg(not(windows))]
#[allow(clippy::unnecessary_wraps)]
pub fn extended_length_checkout_path(path: &Path) -> io::Result<PathBuf> {
    Ok(path.to_path_buf())
}

#[cfg(unix)]
fn validate_regular_metadata(path: &Path, metadata: &Metadata) -> io::Result<()> {
    use std::os::unix::fs::FileTypeExt;

    let kind = metadata.file_type();
    if kind.is_fifo() || kind.is_socket() || kind.is_char_device() || kind.is_block_device() {
        return Err(uncertain_record(path, "special file refused"));
    }
    if !kind.is_file() {
        return Err(uncertain_record(path, "not a regular file"));
    }
    Ok(())
}

#[cfg(not(unix))]
fn validate_regular_metadata(path: &Path, metadata: &Metadata) -> io::Result<()> {
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(uncertain_record(path, "not a regular file"));
    }
    Ok(())
}

fn validate_discovery_path(path: &Path) -> io::Result<()> {
    let local = fs::symlink_metadata(path)?;
    if local.file_type().is_symlink() {
        let target = fs::metadata(path)?;
        validate_regular_metadata(path, &target)
    } else {
        validate_regular_metadata(path, &local)
    }
}

fn open_regular_file(path: &Path) -> io::Result<File> {
    validate_discovery_path(path)?;
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options.open(path)?;
    let opened = file.metadata()?;
    validate_regular_metadata(path, &opened)?;
    Ok(file)
}

/// Read a regular file without blocking on a discovered FIFO or endless device.
///
/// A link to a regular file is accepted where the platform can safely open it;
/// a link to a device is judged from the opened target and refused before read.
pub fn read_regular_bytes(path: &Path) -> io::Result<Vec<u8>> {
    let mut file = open_regular_file(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Decode strict UTF-8, dropping a byte-order mark and normalizing CR.
pub fn read_regular_text(path: &Path) -> io::Result<String> {
    let text = String::from_utf8(read_regular_bytes(path)?)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    let body = text.strip_prefix('\u{feff}').unwrap_or(&text);
    Ok(body.replace("\r\n", "\n").replace('\r', "\n"))
}

/// Discover named regular manifests below a root without following linked directories.
///
/// Special files and unreadable entries are skipped, while directory iteration
/// failures at the root remain errors. Returned paths are sorted.
pub fn discover_regular_manifests(root: &Path, names: &[&str]) -> io::Result<Vec<PathBuf>> {
    let root_metadata = fs::symlink_metadata(root)?;
    if root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
        return Ok(Vec::new());
    }
    let mut manifests = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if directory == root => return Err(error),
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(metadata) = fs::symlink_metadata(&path) else {
                continue;
            };
            if metadata.file_type().is_symlink() {
                if path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| names.contains(&name))
                    && validate_discovery_path(&path).is_ok()
                {
                    manifests.push(path);
                }
            } else if metadata.is_dir() {
                pending.push(path);
            } else if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| names.contains(&name))
                && validate_regular_metadata(&path, &metadata).is_ok()
            {
                manifests.push(path);
            }
        }
    }
    manifests.sort();
    Ok(manifests)
}

/// Join distinct message text items as paragraphs.
#[must_use]
pub fn join_response_paragraphs(parts: &[String]) -> String {
    parts.join("\n\n").trim().to_owned()
}

/// Incremental separator for consecutive streamed message items.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParagraphStream {
    text: String,
    item_started: bool,
}

impl ParagraphStream {
    /// Start an empty stream.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            text: String::new(),
            item_started: false,
        }
    }

    /// Announce a new message item without inserting an early or trailing break.
    pub const fn begin_message(&mut self) {
        self.item_started = false;
    }

    /// Append a delta, separating only the first delta of a new message item.
    pub fn push_text(&mut self, delta: &str) {
        if !self.item_started {
            if !self.text.is_empty() {
                self.text.push_str("\n\n");
            }
            self.item_started = true;
        }
        self.text.push_str(delta);
    }

    /// Finish the stream with outer whitespace normalized once.
    #[must_use]
    pub fn finish(self) -> String {
        self.text.trim().to_owned()
    }
}

/// Why saved or returned output may be incomplete.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SpillCondition {
    /// Nothing after the inline capture window was lost.
    #[default]
    Complete,
    /// The saved-output byte cap was reached.
    CapHit,
    /// Closing or writing the spill may have lost buffered output.
    IoFailure,
    /// A remote runner returned only the beginning of its output.
    RemoteClipped,
}

/// Facts known about captured and spilled output.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SpillFacts {
    /// Saved spill location, when one exists.
    pub path: Option<PathBuf>,
    /// Completeness of the saved or returned output.
    pub condition: SpillCondition,
    /// Whether the inline presentation cut its capture window.
    pub inline_truncated: bool,
    /// Known complete byte total, if its provenance covers the whole stream.
    pub total_bytes: Option<u64>,
    /// Known omitted byte count, if its provenance covers the whole stream.
    pub omitted_bytes: Option<u64>,
}

/// Truthful model-facing state for a saved output prefix or complete spill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillReport {
    /// Notice suitable for the result warning field.
    pub warning: String,
    /// Whether the result must be marked as truncated.
    pub truncated: bool,
    /// Whether an existing spill file must be marked as capped.
    pub spill_capped: bool,
    /// Complete byte total, retained only when genuinely known.
    pub total_bytes: Option<u64>,
    /// Omitted bytes, retained only when genuinely known.
    pub omitted_bytes: Option<u64>,
}

/// Render terminal, execution, session-kernel, and remote spill states honestly.
///
/// Cap hits, close failures, and remote clipping always produce a partial-output
/// notice. Remote clipping also removes counts derived only from returned bytes,
/// and no notice promises that process or kernel state will remain available.
#[must_use]
pub fn honest_spill_report(facts: &SpillFacts) -> SpillReport {
    let capped = facts.condition != SpillCondition::Complete;
    let unknown_remote_totals = facts.condition == SpillCondition::RemoteClipped;
    let warning = if capped {
        match &facts.path {
            Some(path) => format!(
                "Only the start of the output was saved to {}: the file is INCOMPLETE; treat it as partial output.",
                path.display()
            ),
            None => "Only the start of the output is available. Treat the result as partial output; print a narrower slice if more is needed.".to_owned(),
        }
    } else {
        match &facts.path {
            Some(path) => format!("Full output saved to {}.", path.display()),
            None => String::new(),
        }
    };
    SpillReport {
        warning,
        truncated: capped || facts.inline_truncated,
        spill_capped: capped && facts.path.is_some(),
        total_bytes: if unknown_remote_totals {
            None
        } else {
            facts.total_bytes
        },
        omitted_bytes: if unknown_remote_totals {
            None
        } else {
            facts.omitted_bytes
        },
    }
}

/// Save at most the byte cap and report whether a prefix marker is required.
#[must_use]
pub fn cap_spill_bytes(source: &[u8], cap: usize) -> (Vec<u8>, bool) {
    let cut = source.len().min(cap);
    (source[..cut].to_vec(), source.len() > cap)
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;
    use std::fs;
    use std::path::{Path, PathBuf};

    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;

    trait TestValue<T> {
        fn test_value(self) -> T;
    }

    impl<T, E: Debug> TestValue<T> for Result<T, E> {
        fn test_value(self) -> T {
            match self {
                Ok(value) => value,
                Err(error) => panic!("{error:?}"),
            }
        }
    }

    impl<T> TestValue<T> for Option<T> {
        fn test_value(self) -> T {
            match self {
                Some(value) => value,
                None => panic!("missing test value"),
            }
        }
    }

    #[test]
    fn titles_reject_only_unsourced_control_tokens() {
        for leak in [
            concat!("<|", "im_start", "|>assistant"),
            concat!("prefix<|", "eot_id", "|>"),
            concat!("<|", "channel", "|>final"),
            concat!("<|", "assistant", "|>"),
        ] {
            assert!(session_title_has_leaked_control_token(
                leak,
                "explain the failure"
            ));
        }
        let sourced = concat!("Explain <|", "endoftext", "|> token");
        assert!(!session_title_has_leaked_control_token(
            sourced,
            concat!("what does <|", "endoftext", "|> do?")
        ));
        assert!(!session_title_has_leaked_control_token(
            "Ordinary descriptive title",
            "ordinary request"
        ));
        assert!(!session_title_has_leaked_control_token(
            concat!("<|", "bad token", "|>"),
            "request"
        ));
    }

    #[test]
    fn replay_rows_have_distinct_ids_and_paired_assistant_chunks() {
        let rows = [
            ReplayRow {
                role: ReplayRole::User,
                thought: None,
                text: Some("first"),
            },
            ReplayRow {
                role: ReplayRole::User,
                thought: None,
                text: Some("correction"),
            },
            ReplayRow {
                role: ReplayRole::Assistant,
                thought: Some("reasoning"),
                text: Some("answer"),
            },
            ReplayRow {
                role: ReplayRole::Assistant,
                thought: None,
                text: Some("follow up"),
            },
        ];
        let chunks = replay_acp_chunks(&rows);
        assert_eq!(chunks.len(), 5);
        assert_ne!(chunks[0].message_id, chunks[1].message_id);
        assert_eq!(chunks[2].message_id, chunks[3].message_id);
        assert_ne!(chunks[3].message_id, chunks[4].message_id);
        assert_eq!(chunks[0].kind, ReplayChunkKind::UserText);
        assert_eq!(chunks[2].kind, ReplayChunkKind::AssistantThought);
        assert_eq!(chunks[3].kind, ReplayChunkKind::AssistantText);
        let identifiers: HashSet<Uuid> = chunks.iter().map(|chunk| chunk.message_id).collect();
        assert_eq!(identifiers.len(), 4);
        assert!(chunks.iter().all(|chunk| {
            chunk.message_id.get_version() == Some(uuid::Version::Random)
                && !chunk.message_id.is_nil()
        }));
    }

    #[test]
    fn required_root_and_indirect_cycles_lose_only_the_closing_link() {
        let mut root = json!({
            "type": "object",
            "required": ["next"],
            "properties": {
                "next": {"anyOf": [{"type": "string"}, {"$ref": "#"}]}
            }
        });
        assert_eq!(cut_required_ref_loops(&mut root), 1);
        assert_eq!(root["properties"]["next"]["anyOf"][1], json!({}));
        assert!(required_loop_reference(&root).is_none());

        let mut indirect = json!({
            "type": "object",
            "required": ["a"],
            "properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {
                "A": {
                    "type": "object",
                    "required": ["b"],
                    "properties": {"b": {"$ref": "#/$defs/B"}}
                },
                "B": {
                    "type": "object",
                    "description": "preserved",
                    "required": ["a"],
                    "properties": {"a": {"$ref": "#/$defs/A", "title": "also preserved"}}
                }
            }
        });
        assert_eq!(cut_required_ref_loops(&mut indirect), 1);
        assert_eq!(
            indirect["$defs"]["A"]["properties"]["b"]["$ref"],
            "#/$defs/B"
        );
        assert_eq!(indirect["$defs"]["B"]["description"], "preserved");
        assert_eq!(
            indirect["$defs"]["B"]["properties"]["a"],
            json!({"title": "also preserved"})
        );
        assert!(required_loop_reference(&indirect).is_none());
    }

    #[test]
    fn every_cycle_is_cut_and_definitions_beside_links_survive() {
        let mut schema = json!({
            "type": "object",
            "required": ["first", "second"],
            "properties": {
                "first": {"$ref": "#"},
                "second": {"$ref": "#"}
            }
        });
        assert_eq!(cut_required_ref_loops(&mut schema), 2);
        assert_eq!(schema["properties"]["first"], json!({}));
        assert_eq!(schema["properties"]["second"], json!({}));

        let mut siblings = json!({
            "type": "object",
            "required": ["v"],
            "properties": {
                "v": {
                    "$ref": "#",
                    "description": "annotation",
                    "$defs": {"x": {"type": "string"}}
                },
                "w": {"$ref": "#/properties/v/$defs/x"}
            }
        });
        assert_eq!(cut_required_ref_loops(&mut siblings), 1);
        assert_eq!(siblings["properties"]["v"]["description"], "annotation");
        assert_eq!(
            siblings["properties"]["w"]["$ref"],
            "#/properties/v/$defs/x"
        );
        assert_eq!(siblings["properties"]["v"]["$defs"]["x"]["type"], "string");
    }

    #[test]
    fn property_nested_and_escaped_reference_targets_are_found() {
        let cases = [
            json!({
                "type": "object",
                "required": ["payload"],
                "properties": {"payload": {
                    "type": "object",
                    "required": ["child"],
                    "properties": {"child": {"$ref": "#/properties/payload"}}
                }}
            }),
            json!({
                "type": "object",
                "required": ["v"],
                "properties": {"v": {
                    "$ref": "#/properties/v/$defs/n",
                    "$defs": {"n": {
                        "type": "object",
                        "required": ["c"],
                        "properties": {"c": {"$ref": "#/properties/v/$defs/n"}}
                    }}
                }}
            }),
            json!({
                "type": "object",
                "required": ["v"],
                "properties": {"v": {"$ref": "#/$defs/a~1b"}},
                "$defs": {"a/b": {
                    "type": "object",
                    "required": ["c"],
                    "properties": {"c": {"$ref": "#/$defs/a~1b"}}
                }}
            }),
            json!({
                "type": "object",
                "required": ["v"],
                "properties": {
                    "v": {"$ref": "#/properties/storage/anyOf/0"},
                    "storage": {"anyOf": [{
                        "type": "object",
                        "required": ["c"],
                        "properties": {"c": {"$ref": "#/properties/storage/anyOf/0"}}
                    }]}
                }
            }),
        ];
        for mut schema in cases {
            assert_eq!(cut_required_ref_loops(&mut schema), 1, "{schema}");
            assert!(required_loop_reference(&schema).is_none(), "{schema}");
        }
    }

    #[test]
    fn legal_cycles_literal_data_and_keyword_property_names_stay_unchanged() {
        let legal = [
            json!({
                "type": "object",
                "required": ["v"],
                "properties": {"v": {"$ref": "#/$defs/n"}},
                "$defs": {"n": {
                    "type": "object",
                    "properties": {"c": {"$ref": "#/$defs/n"}}
                }}
            }),
            json!({
                "type": "object",
                "required": ["v"],
                "properties": {"v": {"$ref": "#/$defs/n"}},
                "$defs": {"n": {
                    "type": "object",
                    "required": ["kids"],
                    "properties": {"kids": {"type": "array", "items": {"$ref": "#/$defs/n"}}}
                }}
            }),
            json!({
                "type": "object",
                "required": ["v"],
                "properties": {"v": {"$ref": "#/$defs/n"}},
                "$defs": {"n": {
                    "type": ["object", "null"],
                    "required": ["c"],
                    "properties": {"c": {"$ref": "#/$defs/n"}}
                }}
            }),
        ];
        for mut schema in legal {
            let original = schema.clone();
            assert_eq!(cut_required_ref_loops(&mut schema), 0);
            assert_eq!(schema, original);
        }

        let mut named = json!({
            "type": "object",
            "required": ["type", "format", "$ref", "tree"],
            "properties": {
                "type": {"type": "string"},
                "format": {"type": "string", "enum": ["one", "two"]},
                "$ref": {"type": "string"},
                "tree": {"$ref": "#/$defs/n"},
                "opts": {"default": {"$ref": "#", "format": "literal"}}
            },
            "$defs": {"n": {
                "type": "object",
                "required": ["c"],
                "properties": {"c": {"$ref": "#/$defs/n"}}
            }}
        });
        assert_eq!(cut_required_ref_loops(&mut named), 1);
        assert_eq!(named["$defs"]["n"]["properties"]["c"], json!({}));
        assert_eq!(named["properties"]["opts"]["default"]["$ref"], "#");
        assert_eq!(named["properties"]["format"]["enum"], json!(["one", "two"]));
        assert_eq!(named["properties"]["$ref"]["type"], "string");
    }

    #[test]
    fn required_combinators_and_additional_properties_are_cycles() {
        let mut schema = json!({
            "type": "object",
            "required": ["v"],
            "properties": {"v": {"$ref": "#/$defs/j"}},
            "$defs": {"j": {
                "anyOf": [
                    {"type": "string"},
                    {"type": "object", "additionalProperties": {"$ref": "#/$defs/j"}}
                ]
            }}
        });
        assert_eq!(cut_required_ref_loops(&mut schema), 1);
        assert_eq!(
            schema["$defs"]["j"]["anyOf"][1]["additionalProperties"],
            json!({})
        );

        let mut null_branch = json!({
            "type": "object",
            "required": ["c"],
            "properties": {"c": {"anyOf": [{"type": "null"}, {"$ref": "#"}]}}
        });
        assert_eq!(cut_required_ref_loops(&mut null_branch), 1);
    }

    #[test]
    fn additional_items_cycles_are_cut() {
        let mut schema = json!({
            "type": "array",
            "prefixItems": [{"type": "string"}],
            "additionalItems": {"$ref": "#"}
        });
        assert_eq!(cut_required_ref_loops(&mut schema), 1);
        assert_eq!(schema["additionalItems"], json!({}));
        assert!(required_loop_reference(&schema).is_none());
    }

    #[test]
    fn literal_self_references_are_not_schema_edges() {
        let mut schema = json!({
            "default": {"$ref": "#", "properties": {"nested": {"$ref": "#"}}},
            "const": {"allOf": [{"$ref": "#"}]},
            "enum": [{"$ref": "#"}],
            "examples": [{"not": {"$ref": "#"}}]
        });
        let original = schema.clone();
        assert_eq!(cut_required_ref_loops(&mut schema), 0);
        assert_eq!(schema, original);
    }

    #[test]
    fn decimal_steps_use_written_values_not_float_remainders() {
        for (value, step) in [
            ("19.99", "0.01"),
            ("0.3", "0.1"),
            ("-0.7", "0.1"),
            ("1e22", "0.01"),
            ("4.5", "1.5"),
            ("6", "3"),
            ("7", "0.5"),
            ("1e300", "1e-300"),
            ("0", "0.01"),
        ] {
            assert_eq!(
                decimal_is_multiple(value, step),
                Some(true),
                "{value} / {step}"
            );
        }
        for (value, step) in [
            ("19.995", "0.01"),
            ("0.35", "0.1"),
            ("7", "3"),
            ("0.1", "1"),
            ("1e300", "3e-300"),
        ] {
            assert_eq!(
                decimal_is_multiple(value, step),
                Some(false),
                "{value} / {step}"
            );
        }
        assert_eq!(decimal_is_multiple("1", "0"), Some(false));
        assert_eq!(decimal_is_multiple("not-a-number", "1"), None);
        let numeric: Value = json!(19.99);
        let step: Value = json!(0.01);
        assert_eq!(
            json_number_is_multiple(
                numeric.as_number().test_value(),
                step.as_number().test_value()
            ),
            Some(true)
        );
    }

    fn package_fixture() -> HpkgPackage {
        let distribution = "sample_sdk-1.0.dist-info".to_owned();
        HpkgPackage {
            name: "sample_sdk".to_owned(),
            members: BTreeSet::from([
                "sample_sdk/__init__.py".to_owned(),
                "sample_sdk/__init__.pyc".to_owned(),
                format!("{distribution}/METADATA"),
            ]),
            baked_bytecode: BTreeSet::from(
                ["sample_sdk/__pycache__/__init__.build.pyc".to_owned()],
            ),
            cache_files: BTreeSet::from(["sample_sdk/__pycache__/__init__.build.pyc".to_owned()]),
            distribution,
        }
    }

    fn record_fixture() -> BTreeMap<String, BTreeSet<String>> {
        BTreeMap::from([
            (
                "sample_sdk-1.0.dist-info".to_owned(),
                BTreeSet::from([
                    "sample_sdk/__init__.py".to_owned(),
                    "sample_sdk-1.0.dist-info/METADATA".to_owned(),
                ]),
            ),
            (
                "other-1.0.dist-info".to_owned(),
                BTreeSet::from(["other/__init__.py".to_owned()]),
            ),
        ])
    }

    fn archive_fixture() -> BTreeMap<String, Vec<u8>> {
        let mut bytecode = vec![0x42, 0x0D, 0x0D, 0x0A, 1, 0, 0, 0];
        bytecode.extend_from_slice(&[0; 16]);
        BTreeMap::from([
            ("sample_sdk/__init__.py".to_owned(), Vec::new()),
            (
                "sample_sdk/__pycache__/__init__.build.pyc".to_owned(),
                bytecode,
            ),
        ])
    }

    #[test]
    fn bundle_manifest_ownership_accepts_only_owned_cache_files() {
        let package = package_fixture();
        let records = record_fixture();
        assert_eq!(verify_hpkg_ownership(&package, &records), Ok(()));

        for unowned in [
            "sample_sdk/__pycache__/__init__.foreign.pyc",
            "sample_sdk-1.0.dist-info/unclaimed.pyc",
        ] {
            let mut changed = package.clone();
            changed.cache_files.insert(unowned.to_owned());
            assert_eq!(
                verify_hpkg_ownership(&changed, &records),
                Err(HpkgOwnershipError::UnownedBytecode {
                    path: unowned.to_owned()
                })
            );
        }

        let mut shared = records.clone();
        shared.insert(
            "other-1.0.dist-info".to_owned(),
            BTreeSet::from(["sample_sdk/other.py".to_owned()]),
        );
        assert!(matches!(
            verify_hpkg_ownership(&package, &shared),
            Err(HpkgOwnershipError::SharedRoot { .. })
        ));

        let mut unrecorded = package.clone();
        unrecorded.members.insert("sample_sdk/extra.md".to_owned());
        assert!(matches!(
            verify_hpkg_ownership(&unrecorded, &records),
            Err(HpkgOwnershipError::RecordMismatch { .. })
        ));
        assert_eq!(
            verify_hpkg_ownership(&package, &BTreeMap::new()),
            Err(HpkgOwnershipError::MissingRecord)
        );
    }

    #[test]
    fn archive_bytecode_requires_owned_pep552_files_with_source_coverage() {
        let package = package_fixture();
        let archive = archive_fixture();
        assert_eq!(verify_hpkg_archive_bytecode(&package, &archive), Ok(()));

        let cache = "sample_sdk/__pycache__/__init__.build.pyc";
        let mut bad_magic = archive.clone();
        bad_magic.get_mut(cache).test_value()[..4].copy_from_slice(b"bad!");
        assert!(matches!(
            verify_hpkg_archive_bytecode(&package, &bad_magic),
            Err(HpkgOwnershipError::InvalidBytecode {
                reason: "invalid Python bytecode magic",
                ..
            })
        ));

        let mut wrong_flags = archive.clone();
        wrong_flags.get_mut(cache).test_value()[4..8].copy_from_slice(&[0, 0, 0, 0]);
        assert!(matches!(
            verify_hpkg_archive_bytecode(&package, &wrong_flags),
            Err(HpkgOwnershipError::InvalidBytecode {
                reason: "bytecode is not PEP 552 unchecked-hash form",
                ..
            })
        ));

        let outside = "other/__pycache__/foreign.pyc".to_owned();
        let mut unowned_archive = archive.clone();
        unowned_archive.insert(outside.clone(), vec![0; 16]);
        assert_eq!(
            verify_hpkg_archive_bytecode(&package, &unowned_archive),
            Err(HpkgOwnershipError::UnownedBytecode {
                path: outside.clone()
            })
        );

        let mut unowned_cache = package.clone();
        unowned_cache.cache_files.insert(outside.clone());
        unowned_cache.baked_bytecode.insert(outside.clone());
        assert_eq!(
            verify_hpkg_ownership(&unowned_cache, &record_fixture()),
            Err(HpkgOwnershipError::UnownedBytecode { path: outside })
        );

        let mut missing_source = archive;
        missing_source.remove("sample_sdk/__init__.py");
        assert!(matches!(
            verify_hpkg_archive_bytecode(&package, &missing_source),
            Err(HpkgOwnershipError::InvalidBytecode {
                reason: "bytecode source missing from archive",
                ..
            })
        ));
    }

    #[test]
    fn packed_paths_survive_selection_and_only_outgoing_archives_leave() {
        let running = Path::new("/runtime/site-packages");
        let selected = Path::new("/selected/site-packages");
        let paths = packed_sdk_paths(
            running,
            "# comment\nimport site; site.main()\nfirst.hpkg\n\nsecond.hpkg\n",
        );
        assert_eq!(
            paths,
            vec![running.join("first.hpkg"), running.join("second.hpkg")]
        );

        let unrelated = PathBuf::from("/elsewhere/user.hpkg");
        let current = vec![
            running.to_path_buf(),
            paths[0].clone(),
            unrelated.clone(),
            PathBuf::from("/workspace"),
        ];
        assert_eq!(
            switch_environment_paths(&current, running, selected),
            vec![
                selected.to_path_buf(),
                unrelated,
                PathBuf::from("/workspace")
            ]
        );
    }

    #[test]
    fn range_responses_retry_only_when_partial_delivery_is_possible() {
        assert_eq!(
            evaluate_delta_response(206, 1, false),
            DeltaResponseDecision::Accept
        );
        assert_eq!(
            evaluate_delta_response(206, 1, true),
            DeltaResponseDecision::Reject
        );
        assert_eq!(
            evaluate_delta_response(200, 1, false),
            DeltaResponseDecision::Retry
        );
        assert_eq!(
            evaluate_delta_response(200, 2, false),
            DeltaResponseDecision::Retry
        );
        assert_eq!(
            evaluate_delta_response(200, MAX_DELTA_ATTEMPTS, false),
            DeltaResponseDecision::Reject
        );
        assert_eq!(
            evaluate_delta_response(200, 1, true),
            DeltaResponseDecision::Reject
        );
        assert_eq!(
            evaluate_delta_response(404, 1, false),
            DeltaResponseDecision::Reject
        );
    }

    #[test]
    fn range_timeout_survives_request_close_until_body_termination() {
        let mut guard = DeltaStreamGuard::new();
        assert!(!guard.is_request_finished());
        guard.request_closed();
        assert!(guard.is_request_finished());
        assert!(guard.is_active());
        guard.body_chunk();
        guard.body_chunk();
        assert_eq!(guard.refresh_count(), 2);
        assert!(guard.is_active());
        guard.response_ended();
        assert!(!guard.is_active());

        let mut failed = DeltaStreamGuard::new();
        failed.request_closed();
        failed.terminated();
        assert!(!failed.is_active());
    }

    #[test]
    fn compaction_boundaries_ignore_inline_and_fenced_quotations() {
        let text = format!(
            "summary quotes {COMPACTION_END_MARKER} inline\n```\n{COMPACTION_END_MARKER}\nmore quoted words\n```\nlast summary words\n\n{COMPACTION_END_MARKER}\n\nlive words {COMPACTION_END_MARKER} stay whole"
        );
        let boundaries = compaction_marker_boundaries(&text, COMPACTION_END_MARKER);
        assert_eq!(boundaries.len(), 1);
        let body = before_compaction_marker(&text, COMPACTION_END_MARKER).test_value();
        assert!(body.contains("more quoted words"));
        assert!(body.ends_with("last summary words\n\n"));
        let live_at = live_text_start(&text).test_value();
        assert_eq!(
            &text[live_at..],
            format!("\n\nlive words {COMPACTION_END_MARKER} stay whole")
        );

        let normalized = format!("summary\n{COMPACTION_END_MARKER}\n\nrequest");
        assert_eq!(
            before_compaction_marker(&normalized, COMPACTION_END_MARKER),
            Some("summary\n")
        );
        assert_eq!(
            after_compaction_marker(&normalized, COMPACTION_END_MARKER),
            Some("\n\nrequest")
        );
        let inline = format!("a quotation: {COMPACTION_END_MARKER}\nordinary text");
        assert_eq!(
            compaction_marker_boundaries(&inline, COMPACTION_END_MARKER),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn merged_compaction_splits_at_its_own_summary_only() {
        let older = format!("older\n\n{COMPACTION_END_MARKER}\n\nolder request");
        let text = format!(
            "prior {older}\n{MERGED_SUMMARY_DELIMITER}\n[CONTEXT SUMMARY]\nnew summary\n\n{COMPACTION_END_MARKER}\n\nnew request {COMPACTION_END_MARKER} inline"
        );
        let live_at = live_text_start(&text).test_value();
        assert_eq!(
            &text[live_at..],
            format!("\n\nnew request {COMPACTION_END_MARKER} inline")
        );
        let after = after_compaction_marker(&text, MERGED_SUMMARY_DELIMITER).test_value();
        assert!(after.starts_with("\n[CONTEXT SUMMARY]"));
        assert!(!after.starts_with("\n[CONTEXT SUMMARY]\nnew summary\n\nold"));
    }

    fn runtime_entry(path: &str, kind: RuntimeEntryKind) -> RuntimeEntry {
        RuntimeEntry {
            path: PathBuf::from(path),
            kind,
            linked_record: None,
            lease_held: false,
            reinstalled: false,
        }
    }

    #[test]
    fn removal_plans_keep_unowned_linked_relocated_and_special_paths() {
        let entries = vec![
            runtime_entry(
                "/data/tool",
                RuntimeEntryKind::Tool {
                    recognized_spelling: true,
                },
            ),
            runtime_entry(
                "/data/environment",
                RuntimeEntryKind::Environment { selected: true },
            ),
            runtime_entry(
                "/data/state",
                RuntimeEntryKind::InstallState {
                    recorded_owner_matches: true,
                },
            ),
            runtime_entry(
                "/data/user-file",
                RuntimeEntryKind::Tool {
                    recognized_spelling: false,
                },
            ),
            runtime_entry("/data/moved-store", RuntimeEntryKind::RelocatedStore),
            RuntimeEntry {
                linked_record: Some(PathBuf::from("/data/linked-env/active.json")),
                ..runtime_entry(
                    "/data/linked-env",
                    RuntimeEntryKind::Environment { selected: true },
                )
            },
            runtime_entry("/data/choice", RuntimeEntryKind::SavedChoice),
            runtime_entry("/data/tools/.install.lock", RuntimeEntryKind::StoreLock),
            RuntimeEntry {
                reinstalled: true,
                ..runtime_entry(
                    "/data/reinstalled",
                    RuntimeEntryKind::InstallState {
                        recorded_owner_matches: true,
                    },
                )
            },
        ];
        let dry_run = plan_owned_uninstall(&entries);
        let execution = plan_owned_uninstall(&entries);
        assert_eq!(dry_run, execution);
        assert_eq!(
            dry_run.remove,
            vec![
                PathBuf::from("/data/tool"),
                PathBuf::from("/data/environment"),
                PathBuf::from("/data/state")
            ]
        );
        assert_eq!(dry_run.keep.len(), 6);
        assert!(dry_run.keep.iter().any(|kept| {
            kept.path == Path::new("/data/linked-env") && kept.reason.contains("active.json")
        }));
        assert!(
            dry_run
                .keep
                .iter()
                .any(|kept| { kept.path == Path::new("/data/tools/.install.lock") })
        );
    }

    #[test]
    fn removal_plans_retain_state_containers_for_nested_choices() {
        let choice = PathBuf::from("/data/state/declined-packages.json");
        let entries = vec![
            runtime_entry(choice.to_str().test_value(), RuntimeEntryKind::SavedChoice),
            runtime_entry(
                "/data/state",
                RuntimeEntryKind::InstallState {
                    recorded_owner_matches: true,
                },
            ),
        ];
        let plan = plan_owned_uninstall(&entries);
        assert!(plan.remove.iter().all(|target| !choice.starts_with(target)));
        assert!(
            plan.keep
                .iter()
                .any(|kept| kept.path == Path::new("/data/state"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn exact_linked_records_are_detected_without_opening_their_targets() {
        use std::os::unix::fs::symlink;

        let directory = TempDir::new().test_value();
        let root = fs::canonicalize(directory.path()).test_value();
        let environment = root.join("environment");
        fs::create_dir(&environment).test_value();
        let generation = format!("gen-{}", "0a".repeat(16));
        let lease = environment.join(format!("{generation}.lease"));
        let outside = root.join("outside");
        fs::write(&outside, "owned elsewhere").test_value();
        symlink(&outside, &lease).test_value();
        assert_eq!(
            linked_environment_record(&environment, &[generation]).test_value(),
            Some(lease.clone())
        );
        assert!(read_exact_record(&outside).is_ok());
        assert!(read_exact_record(&environment.join("active.json")).is_err());
        assert_eq!(fs::read_to_string(&outside).test_value(), "owned elsewhere");

        let active = environment.join("active.json");
        fs::remove_file(&lease).test_value();
        symlink(&outside, &active).test_value();
        assert!(read_exact_record(&active).is_err());
        assert_eq!(
            linked_environment_record(&environment, &[]).test_value(),
            Some(active)
        );
    }

    #[cfg(unix)]
    #[test]
    fn ancestor_and_nested_links_always_retain_environments_and_state() {
        use std::os::unix::fs::symlink;

        let directory = TempDir::new().test_value();
        let root = fs::canonicalize(directory.path()).test_value();
        let state = root.join("0123456789abcdef");
        fs::create_dir(&state).test_value();
        let checkout = root.join("removed-checkout");
        fs::write(
            state.join(".uninstalled"),
            checkout.to_string_lossy().as_bytes(),
        )
        .test_value();
        let outside = root.join("outside");
        fs::write(&outside, "outside").test_value();

        for name in ["locks", "leases", "inputs"] {
            let nested = state.join(name).join("generation");
            fs::create_dir_all(&nested).test_value();
            let link = nested.join("held-record");
            symlink(&outside, &link).test_value();
            assert!(
                !state_is_uninstalled_choice_remainder(&state, &checkout, "0123456789abcdef")
                    .test_value()
            );
            fs::remove_file(link).test_value();
        }
        assert!(
            state_is_uninstalled_choice_remainder(&state, &checkout, "0123456789abcdef")
                .test_value()
        );

        let real_root = root.join("real-root");
        fs::create_dir_all(real_root.join("environment")).test_value();
        fs::create_dir(real_root.join("fedcba9876543210")).test_value();
        fs::write(
            real_root.join("fedcba9876543210/.uninstalled"),
            checkout.to_string_lossy().as_bytes(),
        )
        .test_value();
        let alias_root = root.join("alias-root");
        symlink(&real_root, &alias_root).test_value();
        assert!(
            linked_environment_record(&alias_root.join("environment"), &[])
                .test_value()
                .is_some()
        );
        assert!(
            !state_is_uninstalled_choice_remainder(
                &alias_root.join("fedcba9876543210"),
                &checkout,
                "fedcba9876543210"
            )
            .test_value()
        );
    }

    #[test]
    fn saved_choices_stay_when_open_files_remain_and_reinstalls_reactivate_state() {
        let directory = TempDir::new().test_value();
        let root = fs::canonicalize(directory.path()).test_value();
        let state = root.join("0123456789abcdef");
        fs::create_dir(&state).test_value();
        for name in DECLINED_CHOICE_FILES {
            fs::write(state.join(name), "[]").test_value();
        }
        let checkout = root.join("checkout");
        let open_lease = state.join("leases/environment/reader");
        let cleanup =
            plan_state_cleanup(&state, &checkout, std::slice::from_ref(&open_lease)).test_value();
        assert_eq!(cleanup.choices.len(), 2);
        assert_eq!(cleanup.still_open, vec![open_lease]);
        assert_eq!(cleanup.stale_records.len(), INSTALL_RECORD_FILES.len());
        assert_eq!(cleanup.checkpoint, Some(state.join(".uninstalled")));

        fs::write(
            state.join(".uninstalled"),
            checkout.to_string_lossy().as_bytes(),
        )
        .test_value();
        assert!(
            state_is_uninstalled_choice_remainder(&state, &checkout, "0123456789abcdef")
                .test_value()
        );
        fs::create_dir(&checkout).test_value();
        assert!(
            !state_is_uninstalled_choice_remainder(&state, &checkout, "0123456789abcdef")
                .test_value()
        );
        fs::remove_dir(&checkout).test_value();
        fs::create_dir_all(state.join("pm-runtime")).test_value();
        fs::write(state.join("pm-runtime/selected.json"), "{}").test_value();
        assert!(
            !state_is_uninstalled_choice_remainder(&state, &checkout, "0123456789abcdef")
                .test_value()
        );
        fs::remove_file(state.join("pm-runtime/selected.json")).test_value();
        assert!(
            state_is_uninstalled_choice_remainder(&state, &checkout, "0123456789abcdef")
                .test_value()
        );
    }

    #[test]
    fn pm_runtime_generation_rejects_dot_segments_and_unsafe_names() {
        assert_eq!(
            parse_pm_runtime_selection_generation(&json!({
                "generation": "generations/gen-2"
            })),
            Some("gen-2".to_owned())
        );
        for generation in [
            "generations/..",
            "generations/.",
            "generations/a/b",
            "generations\\v1",
            "../outside",
            "generations/",
            "/gen-1",
            "",
            "generations/a\0b",
        ] {
            assert_eq!(
                parse_pm_runtime_selection_generation(&json!({ "generation": generation })),
                None,
                "{generation:?}"
            );
        }
        for record in [
            json!({}),
            json!({"generation": 4}),
            json!({"other": "generations/gen-1"}),
            json!(["generations/gen-1"]),
        ] {
            assert_eq!(parse_pm_runtime_selection_generation(&record), None);
        }
    }

    #[test]
    fn pm_runtime_gc_fails_closed_and_protects_the_selected_generation() {
        let directory = TempDir::new().test_value();
        let runtime = directory.path().join("pm-runtime");
        let generations = runtime.join("generations");
        let stale_dir = generations.join("gen-1");
        let live_dir = generations.join("gen-2");
        fs::create_dir_all(&stale_dir).test_value();
        fs::create_dir_all(&live_dir).test_value();
        fs::write(generations.join("not-a-directory"), "file").test_value();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&stale_dir, generations.join("linked-gen")).test_value();
        }

        assert_eq!(
            read_pm_runtime_selection(&runtime),
            PmRuntimeSelectionRead::FreshInstall
        );
        assert_eq!(
            prunable_pm_runtime_generations(&runtime).test_value(),
            vec![stale_dir.clone(), live_dir.clone()]
        );

        fs::write(runtime.join("selected.json"), "{\"generation\":").test_value();
        assert!(matches!(
            read_pm_runtime_selection(&runtime),
            PmRuntimeSelectionRead::InvalidSelection(_)
        ));
        assert_eq!(
            prunable_pm_runtime_generations(&runtime).test_value(),
            Vec::<std::path::PathBuf>::new()
        );

        fs::write(runtime.join("selected.json"), "{}").test_value();
        assert_eq!(
            read_pm_runtime_selection(&runtime),
            PmRuntimeSelectionRead::Selected(None)
        );
        assert_eq!(
            prunable_pm_runtime_generations(&runtime).test_value(),
            vec![stale_dir.clone(), live_dir]
        );

        fs::remove_file(runtime.join("selected.json")).test_value();
        fs::write(
            runtime.join("selected.json"),
            format!("\u{feff}{}", json!({"generation": "generations/gen-2"})),
        )
        .test_value();
        assert_eq!(
            read_pm_runtime_selection(&runtime),
            PmRuntimeSelectionRead::Selected(Some("gen-2".to_owned()))
        );
        assert_eq!(
            prunable_pm_runtime_generations(&runtime).test_value(),
            vec![stale_dir]
        );
    }

    #[cfg(unix)]
    #[test]
    fn special_manifests_are_skipped_without_opening_endless_inputs() {
        use std::os::unix::fs::symlink;
        use std::process::Command;

        let directory = TempDir::new().test_value();
        let root = directory.path();
        fs::create_dir_all(root.join("good")).test_value();
        fs::create_dir_all(root.join("bad")).test_value();
        fs::create_dir_all(root.join("device")).test_value();
        let good = root.join("good/SKILL.md");
        fs::write(&good, "usable").test_value();
        let other_good = root.join("good/plugin.yaml");
        fs::write(&other_good, "name: usable").test_value();
        let fifo = root.join("bad/SKILL.md");
        #[cfg(target_vendor = "apple")]
        let maker = "/usr/bin/mkfifo";
        #[cfg(not(target_vendor = "apple"))]
        let maker = "mkfifo";
        assert!(
            Command::new(maker)
                .arg(&fifo)
                .status()
                .test_value()
                .success()
        );
        let device = root.join("device/plugin.yaml");
        symlink("/dev/zero", &device).test_value();

        assert_eq!(
            discover_regular_manifests(root, &["SKILL.md", "plugin.yaml"]).test_value(),
            vec![good.clone(), other_good.clone()]
        );
        assert!(read_exact_record(&fifo).is_err());
        assert!(read_regular_bytes(&fifo).is_err());
        assert!(read_regular_bytes(&device).is_err());
        assert_eq!(fs::read_to_string(good).test_value(), "usable");
    }

    #[test]
    fn regular_text_decoding_and_nonwindows_long_paths_are_stable() {
        let directory = TempDir::new().test_value();
        let path = directory.path().join("SKILL.md");
        fs::write(&path, b"\xef\xbb\xbf---\r\nname: sample\r---\r\nbody\r\n").test_value();
        assert_eq!(
            read_regular_text(&path).test_value(),
            "---\nname: sample\n---\nbody\n"
        );
        fs::write(&path, b"invalid: \xff").test_value();
        assert_eq!(
            read_regular_text(&path).err().test_value().kind(),
            io::ErrorKind::InvalidData
        );
        #[cfg(not(windows))]
        assert_eq!(extended_length_checkout_path(&path).test_value(), path);
        #[cfg(windows)]
        assert!(
            extended_length_checkout_path(&path)
                .test_value()
                .as_os_str()
                .to_string_lossy()
                .starts_with("\\\\?\\")
        );
    }

    #[test]
    fn distinct_message_items_separate_stream_and_final_paragraphs() {
        let parts = vec![
            "Checking quantities.".to_owned(),
            "Recipe for six.".to_owned(),
        ];
        assert_eq!(
            join_response_paragraphs(&parts),
            "Checking quantities.\n\nRecipe for six."
        );
        let mut stream = ParagraphStream::new();
        stream.begin_message();
        stream.push_text("Check");
        stream.push_text("ing quantities.");
        stream.begin_message();
        stream.push_text("Recipe ");
        stream.push_text("for six.");
        assert_eq!(stream.finish(), "Checking quantities.\n\nRecipe for six.");
    }

    #[test]
    fn every_partial_spill_is_honest_and_unknown_totals_disappear() {
        for condition in [
            SpillCondition::CapHit,
            SpillCondition::IoFailure,
            SpillCondition::RemoteClipped,
        ] {
            let facts = SpillFacts {
                path: Some(PathBuf::from("/tmp/output.log")),
                condition,
                inline_truncated: true,
                total_bytes: Some(1_000),
                omitted_bytes: Some(500),
            };
            let report = honest_spill_report(&facts);
            assert!(report.truncated);
            assert!(report.spill_capped);
            assert!(report.warning.contains("partial output"));
            assert!(!report.warning.to_lowercase().contains("full output"));
            if condition == SpillCondition::RemoteClipped {
                assert_eq!(report.total_bytes, None);
                assert_eq!(report.omitted_bytes, None);
            } else {
                assert_eq!(report.total_bytes, Some(1_000));
                assert_eq!(report.omitted_bytes, Some(500));
            }
        }

        let no_file = honest_spill_report(&SpillFacts {
            condition: SpillCondition::RemoteClipped,
            ..SpillFacts::default()
        });
        assert!(no_file.truncated);
        assert!(!no_file.spill_capped);
        assert!(!no_file.warning.to_lowercase().contains("full output"));

        let full = honest_spill_report(&SpillFacts {
            path: Some(PathBuf::from("/tmp/full.log")),
            inline_truncated: true,
            total_bytes: Some(100),
            omitted_bytes: Some(50),
            ..SpillFacts::default()
        });
        assert!(full.warning.contains("Full output"));
        assert!(!full.spill_capped);
        assert_eq!(full.total_bytes, Some(100));
    }

    #[test]
    fn byte_capping_reports_a_prefix_without_splitting_the_cap() {
        assert_eq!(cap_spill_bytes(b"abcdef", 3), (b"abc".to_vec(), true));
        assert_eq!(cap_spill_bytes(b"abc", 3), (b"abc".to_vec(), false));
        assert_eq!(cap_spill_bytes(b"abc", 0), (Vec::new(), true));
    }
}
