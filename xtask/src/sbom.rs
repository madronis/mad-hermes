//! Deterministic CycloneDX 1.5 SBOM generation for the `hermes` release
//! binary.
//!
//! The generator reads per-target `cargo metadata` output, the
//! workspace lockfile, the workspace manifest, and the pinned
//! toolchain file. The graph walk starts at the package that builds
//! the `hermes` binary and follows only normal (`null`) and `build`
//! dependency kinds, so dev-only and target-irrelevant packages never
//! reach the SBOM; the root binary package becomes
//! `metadata.component` instead of a regular component. Any dependency
//! whose kind cannot be classified fails closed.
//!
//! Output is byte-deterministic for identical inputs: no wall-clock
//! time, no environment capture, stable key order, and a UUIDv5 serial
//! number derived from the lockfile digest.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};
use uuid::Uuid;

/// Tool identity recorded in `metadata.tools.components`.
const GENERATOR_NAME: &str = "hermes-xtask";
/// Version of the tool identity above.
const GENERATOR_VERSION: &str = "0.1.0";
/// CycloneDX specification version emitted by this generator.
const SPEC_VERSION: &str = "1.5";
/// JSON schema URL recorded in the document header.
const SCHEMA_URL: &str = "http://cyclonedx.org/schema/bom-1.5.schema.json";
/// Name of the release binary described by the SBOM.
const BINARY_NAME: &str = "hermes";
/// Package name used to locate the root when no package builds the
/// binary itself.
const ROOT_PACKAGE_FALLBACK_NAME: &str = "hermes-cli";

/// Fully parsed `hermes-xtask sbom` invocation.
pub(crate) struct SbomCommand {
    /// Rust target triple the metadata was filtered for.
    pub(crate) target: String,
    /// Path of the `cargo metadata` output for the target.
    pub(crate) metadata: PathBuf,
    /// Path of the workspace lockfile.
    pub(crate) lockfile: PathBuf,
    /// Path of the workspace manifest.
    pub(crate) manifest: PathBuf,
    /// Path of the pinned toolchain file.
    pub(crate) toolchain: PathBuf,
    /// Output path, or `-` for standard output.
    pub(crate) output: String,
}

/// Raw text of the four pinned input files.
struct InputText<'a> {
    /// `cargo metadata` output for the target.
    metadata: &'a str,
    /// Workspace lockfile contents.
    lockfile: &'a str,
    /// Workspace manifest contents.
    manifest: &'a str,
    /// Pinned toolchain file contents.
    toolchain: &'a str,
}

/// Generated document plus the facts needed for the completion
/// summary.
struct Generated {
    /// Rendered CycloneDX document, trailing newline included.
    document: String,
    /// Number of dependency components in the document.
    components: usize,
    /// Workspace release version of the root application.
    version: String,
    /// Pinned toolchain channel.
    channel: String,
}

/// Executes the `sbom` subcommand: validates the invocation, reads
/// the pinned inputs, generates the document, and writes it to the
/// configured output.
pub(crate) fn run(command: &SbomCommand) -> Result<(), String> {
    if !is_valid_target_triple(&command.target) {
        return Err(format!("invalid target triple: '{}'", command.target));
    }
    for path in [
        &command.metadata,
        &command.lockfile,
        &command.manifest,
        &command.toolchain,
    ] {
        if !path.is_file() {
            return Err(format!("missing pinned input: {}", path.display()));
        }
    }
    let metadata = read_text(&command.metadata)?;
    let lockfile = read_text(&command.lockfile)?;
    let manifest = read_text(&command.manifest)?;
    let toolchain = read_text(&command.toolchain)?;
    let generated = generate(
        command,
        &InputText {
            metadata: &metadata,
            lockfile: &lockfile,
            manifest: &manifest,
            toolchain: &toolchain,
        },
    )?;
    // Re-parse the rendered document before writing it so a broken
    // generator fails closed instead of shipping invalid JSON.
    serde_json::from_str::<Value>(&generated.document)
        .map_err(|error| format!("generated SBOM is not valid JSON: {error}"))?;
    if command.output == "-" {
        let stdout = std::io::stdout();
        let mut handle = stdout.lock();
        handle
            .write_all(generated.document.as_bytes())
            .map_err(|error| format!("cannot write standard output: {error}"))?;
        handle
            .flush()
            .map_err(|error| format!("cannot write standard output: {error}"))?;
    } else {
        fs::write(command.output.as_str(), generated.document.as_bytes())
            .map_err(|error| format!("cannot write {}: {error}", command.output))?;
        println!(
            "wrote {}: {} components, hermes {}, target {}, toolchain {}",
            command.output,
            generated.components,
            generated.version,
            command.target,
            generated.channel
        );
    }
    Ok(())
}

/// Generates the rendered document from raw input text.
///
/// Parsing and validation proceed from workspace version, toolchain
/// channel, and lockfile digest through metadata packages, root
/// resolution, graph walk, and lockfile entries.
fn generate(command: &SbomCommand, files: &InputText<'_>) -> Result<Generated, String> {
    let version = workspace_package_version(files.manifest, &command.manifest)?;
    let channel = read_channel(files.toolchain, &command.toolchain)?;
    let lock_sha256 = sha256_hex(files.lockfile.as_bytes());

    let metadata_document = parse_metadata(files.metadata, &command.metadata)?;
    let index = metadata_packages(&metadata_document, &command.metadata)?;
    let root_position = find_root_binary_package(&index, &command.metadata)?;
    let root_id = index.entries[root_position].id.clone();
    let included = resolved_runtime_ids(&metadata_document, &root_id, &command.metadata)?;
    let lock_by_key = lock_index(files.lockfile, &command.lockfile)?;

    let mut rows: Vec<(String, String, String)> = Vec::new();
    for package_id in &included {
        let Some(entry) = index.entry(package_id) else {
            return Err(format!(
                "resolved node '{package_id}' has no package entry in {}",
                command.metadata.display()
            ));
        };
        rows.push((
            entry.name.clone(),
            entry.version.clone(),
            package_id.clone(),
        ));
    }
    rows.sort_unstable();

    let mut components: Vec<Node> = Vec::new();
    let mut seen_refs: HashMap<String, usize> = HashMap::new();
    for (name, version, _package_id) in &rows {
        let Some(entry) = lock_by_key.get(&(name.clone(), version.clone())) else {
            return Err(format!(
                "resolved package {name}@{version} is missing from {}",
                command.lockfile.display()
            ));
        };
        let purl = format!("pkg:cargo/{name}@{version}");
        let occurrences = {
            let count = seen_refs.entry(purl.clone()).or_default();
            *count += 1;
            *count
        };
        let bom_ref = if occurrences > 1 {
            format!("{purl}#{occurrences}")
        } else {
            purl.clone()
        };
        let mut component = vec![
            ("bom-ref", Node::Str(bom_ref)),
            ("type", Node::Str("library".to_owned())),
            ("name", Node::Str(name.clone())),
            ("version", Node::Str(version.clone())),
            ("purl", Node::Str(purl)),
        ];
        if let Some(checksum) = entry.as_deref().filter(|value| !value.is_empty()) {
            component.push(("hashes", hashes_node(checksum)));
        }
        components.push(Node::Object(component));
    }
    if components.is_empty() {
        return Err(
            "no dependency components found after excluding the root binary package".to_owned(),
        );
    }

    let application_purl = format!("pkg:cargo/{BINARY_NAME}@{version}");
    let document = Node::Object(vec![
        ("$schema", Node::Str(SCHEMA_URL.to_owned())),
        ("bomFormat", Node::Str("CycloneDX".to_owned())),
        ("specVersion", Node::Str(SPEC_VERSION.to_owned())),
        (
            "serialNumber",
            Node::Str(serial_number(&version, &command.target, &lock_sha256)),
        ),
        ("version", Node::Int(1)),
        (
            "metadata",
            Node::Object(vec![
                (
                    "tools",
                    Node::Object(vec![(
                        "components",
                        Node::Array(vec![Node::Object(vec![
                            ("type", Node::Str("application".to_owned())),
                            ("name", Node::Str(GENERATOR_NAME.to_owned())),
                            ("version", Node::Str(GENERATOR_VERSION.to_owned())),
                        ])]),
                    )]),
                ),
                (
                    "component",
                    Node::Object(vec![
                        ("bom-ref", Node::Str(application_purl.clone())),
                        ("type", Node::Str("application".to_owned())),
                        ("name", Node::Str(BINARY_NAME.to_owned())),
                        ("version", Node::Str(version.clone())),
                        ("purl", Node::Str(application_purl)),
                        (
                            "properties",
                            Node::Array(vec![
                                property_node("hermes:target", &command.target),
                                property_node("hermes:rust-toolchain", &channel),
                                property_node("hermes:cargo-lock-sha256", &lock_sha256),
                            ]),
                        ),
                    ]),
                ),
            ]),
        ),
        ("components", Node::Array(components)),
    ]);
    let mut rendered = String::new();
    document.render(0, &mut rendered);
    rendered.push('\n');
    Ok(Generated {
        document: rendered,
        components: rows.len(),
        version,
        channel,
    })
}

/// Reads a file as UTF-8 text.
fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|error| format!("cannot read {}: {error}", path.display()))
}

/// Renders a fail-closed error naming the offending input file.
fn fail(source: &Path, message: &str) -> String {
    format!("{} {message}", source.display())
}

/// Checks a target triple: three or more non-empty groups of
/// `[A-Za-z0-9_-]` joined by at least two hyphen separators (hyphens
/// are also legal inside groups).
pub(crate) fn is_valid_target_triple(target: &str) -> bool {
    let bytes = target.as_bytes();
    if !bytes
        .iter()
        .copied()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
    {
        return false;
    }
    let hyphens: Vec<usize> = bytes
        .iter()
        .enumerate()
        .filter(|&(_, &byte)| byte == b'-')
        .map(|(position, _)| position)
        .collect();
    let length = bytes.len();
    hyphens.iter().any(|&first| {
        hyphens
            .iter()
            .any(|&second| first >= 1 && second >= first + 2 && second + 1 < length)
    })
}

/// Extracts a non-empty string field of the `[workspace.package]`
/// table from the workspace manifest.
pub(crate) fn workspace_package_field(
    manifest: &str,
    key: &str,
    source: &Path,
) -> Result<String, String> {
    let mut in_section = false;
    for line in manifest.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_section = trimmed == "[workspace.package]";
            continue;
        }
        if in_section && let Some(value) = quoted_value(trimmed, key) {
            if value.is_empty() {
                break;
            }
            return Ok(value);
        }
    }
    Err(fail(source, &format!("has no workspace.package.{key}")))
}

/// Extracts the `[workspace.package]` version from the workspace
/// manifest.
fn workspace_package_version(manifest: &str, source: &Path) -> Result<String, String> {
    workspace_package_field(manifest, "version", source)
}

/// Extracts the first `channel = "..."` pin from the toolchain file.
fn read_channel(toolchain: &str, source: &Path) -> Result<String, String> {
    for line in toolchain.lines() {
        if let Some(channel) = quoted_value(line.trim_start(), "channel")
            && !channel.is_empty()
        {
            return Ok(channel);
        }
    }
    Err(fail(source, "has no channel pin"))
}

/// Computes the lowercase SHA-256 hex digest of the input bytes.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(digest.as_slice())
}

/// Derives the deterministic serial number: UUIDv5 over the URL
/// namespace with `hermes|version|target|lockfile-digest` as the name.
fn serial_number(version: &str, target: &str, lock_sha256: &str) -> String {
    let name = format!("{BINARY_NAME}|{version}|{target}|{lock_sha256}");
    format!(
        "urn:uuid:{}",
        Uuid::new_v5(&Uuid::NAMESPACE_URL, name.as_bytes())
    )
}

/// Parses the `cargo metadata` document, rejecting non-objects.
fn parse_metadata(text: &str, source: &Path) -> Result<Value, String> {
    let document: Value = serde_json::from_str(text)
        .map_err(|error| format!("cannot parse {} as JSON: {error}", source.display()))?;
    if !document.is_object() {
        return Err(fail(source, "is not a JSON object"));
    }
    Ok(document)
}

/// Package facts extracted from `cargo metadata` output.
struct MetadataIndex {
    /// Package entries in document order.
    entries: Vec<PackageEntry>,
    /// Maps a package id to its index in `entries`.
    by_id: HashMap<String, usize>,
}

impl MetadataIndex {
    /// Looks up a package by id.
    fn entry(&self, id: &str) -> Option<&PackageEntry> {
        self.by_id.get(id).map(|position| &self.entries[*position])
    }
}

/// One package entry extracted from `cargo metadata` output.
struct PackageEntry {
    /// Unique package id used by the resolve graph.
    id: String,
    /// Package name.
    name: String,
    /// Package version.
    version: String,
    /// Whether one of the package targets is a `bin` named after the
    /// release binary.
    builds_binary: bool,
}

/// Validates and indexes the metadata `packages` array.
fn metadata_packages(document: &Value, source: &Path) -> Result<MetadataIndex, String> {
    let Some(packages) = document
        .get("packages")
        .and_then(Value::as_array)
        .filter(|list| !list.is_empty())
    else {
        return Err(fail(
            source,
            "has no packages array (pass cargo metadata output, not --no-deps)",
        ));
    };
    let mut entries = Vec::new();
    let mut by_id: HashMap<String, usize> = HashMap::new();
    for package in packages {
        let Some(package_object) = package.as_object() else {
            return Err(fail(source, "has a non-object package entry"));
        };
        let Some(package_id) = package_object
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        else {
            return Err(fail(source, "has a package without an id"));
        };
        let name = package_object.get("name").and_then(Value::as_str);
        let version = package_object.get("version").and_then(Value::as_str);
        let (Some(name), Some(version)) = (name, version) else {
            return Err(fail(
                source,
                &format!("has a package without name or version ({package_id})"),
            ));
        };
        if by_id.contains_key(package_id) {
            return Err(fail(
                source,
                &format!("has duplicate package id '{package_id}'"),
            ));
        }
        by_id.insert(package_id.to_owned(), entries.len());
        entries.push(PackageEntry {
            id: package_id.to_owned(),
            name: name.to_owned(),
            version: version.to_owned(),
            builds_binary: provides_binary(package),
        });
    }
    Ok(MetadataIndex { entries, by_id })
}

/// Whether a package target is a `bin` named after the release binary.
fn provides_binary(package: &Value) -> bool {
    let Some(targets) = package.get("targets").and_then(Value::as_array) else {
        return false;
    };
    targets.iter().any(|target| {
        let Some(target) = target.as_object() else {
            return false;
        };
        let name_matches = target.get("name").and_then(Value::as_str) == Some(BINARY_NAME);
        let kind_matches = target
            .get("kind")
            .and_then(Value::as_array)
            .is_some_and(|kinds| kinds.iter().any(|kind| kind.as_str() == Some("bin")));
        name_matches && kind_matches
    })
}

/// Resolves the SBOM root: the package building the release binary,
/// or by fallback name when no package builds it.
fn find_root_binary_package(index: &MetadataIndex, source: &Path) -> Result<usize, String> {
    let by_binary: Vec<usize> = index
        .entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.builds_binary)
        .map(|(position, _)| position)
        .collect();
    if by_binary.len() == 1 {
        return Ok(by_binary[0]);
    }
    if by_binary.len() > 1 {
        return Err(format!(
            "multiple packages build the {} binary in {}; cannot resolve the SBOM root",
            BINARY_NAME,
            source.display()
        ));
    }
    let by_name: Vec<usize> = index
        .entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.name == ROOT_PACKAGE_FALLBACK_NAME)
        .map(|(position, _)| position)
        .collect();
    if by_name.len() == 1 {
        return Ok(by_name[0]);
    }
    Err(format!(
        "cannot resolve the root binary package in {}: no package provides the {} binary and none is named {}",
        source.display(),
        BINARY_NAME,
        ROOT_PACKAGE_FALLBACK_NAME
    ))
}

/// Walks the resolve graph from the root package, following only
/// normal (`null`) and `build` dependency kinds.
///
/// Node ids are validated up front; each node's dependency edges are
/// validated lazily as the walk reaches them. Any unclassifiable
/// dependency kind fails closed.
fn resolved_runtime_ids(
    document: &Value,
    root_id: &str,
    source: &Path,
) -> Result<HashSet<String>, String> {
    let Some(resolve) = document.get("resolve").filter(|value| value.is_object()) else {
        return Err(fail(
            source,
            "has no resolve graph (pass cargo metadata output, not --no-deps)",
        ));
    };
    let Some(nodes) = resolve
        .get("nodes")
        .and_then(Value::as_array)
        .filter(|list| !list.is_empty())
    else {
        return Err(fail(source, "has an empty resolve.nodes array"));
    };
    let mut nodes_by_id: HashMap<String, &Value> = HashMap::new();
    for node in nodes {
        if node.as_object().is_none() {
            return Err(fail(source, "has a non-object resolve.nodes entry"));
        }
        let Some(node_id) = node
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        else {
            return Err(fail(source, "has a resolve.nodes entry without an id"));
        };
        nodes_by_id.insert(node_id.to_owned(), node);
    }
    if !nodes_by_id.contains_key(root_id) {
        return Err(format!(
            "root binary package '{root_id}' has no node in {} resolve.nodes",
            source.display()
        ));
    }

    let mut included: HashSet<String> = HashSet::new();
    let mut pending: Vec<String> = vec![root_id.to_owned()];
    while let Some(node_id) = pending.pop() {
        let Some(node) = nodes_by_id.get(node_id.as_str()) else {
            return Err(format!(
                "dependency '{node_id}' has no node in {} resolve.nodes",
                source.display()
            ));
        };
        let Some(deps) = node.get("deps").and_then(Value::as_array) else {
            return Err(fail(
                source,
                &format!("resolve node '{node_id}' has no deps list"),
            ));
        };
        for dep in deps {
            let Some(dep_object) = dep.as_object() else {
                return Err(fail(source, "has a non-object dependency entry"));
            };
            let Some(dep_id) = dep_object
                .get("pkg")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
            else {
                return Err(fail(source, "has a dependency without a pkg id"));
            };
            let Some(dep_kinds) = dep_object
                .get("dep_kinds")
                .and_then(Value::as_array)
                .filter(|kinds| !kinds.is_empty())
            else {
                return Err(format!(
                    "dependency '{dep_id}' has no dep_kinds in {}; cannot classify (fail closed)",
                    source.display()
                ));
            };
            let mut follow = false;
            for entry in dep_kinds {
                let Some(kind_entry) = entry.as_object() else {
                    return Err(fail(source, "has a non-object dep_kinds entry"));
                };
                match kind_entry.get("kind") {
                    None | Some(Value::Null) => follow = true,
                    Some(Value::String(kind)) if kind == "build" => follow = true,
                    Some(Value::String(kind)) if kind == "dev" => {}
                    Some(other) => {
                        let rendered = match other {
                            Value::String(kind) => format!("'{kind}'"),
                            _ => other.to_string(),
                        };
                        return Err(format!(
                            "dependency '{dep_id}' has unsupported dep kind {rendered} in {}",
                            source.display()
                        ));
                    }
                }
            }
            if !follow {
                continue;
            }
            if !nodes_by_id.contains_key(dep_id) {
                return Err(format!(
                    "dependency '{dep_id}' has no node in {} resolve.nodes",
                    source.display()
                ));
            }
            if included.insert(dep_id.to_owned()) {
                pending.push(dep_id.to_owned());
            }
        }
    }
    included.remove(root_id);
    Ok(included)
}

/// A `[[package]]` entry extracted from the workspace lockfile.
struct LockEntry {
    /// Package name.
    name: String,
    /// Package version.
    version: String,
    /// Registry checksum, when the entry carries one.
    checksum: Option<String>,
}

/// Fields of a lockfile `[[package]]` entry collected so far.
#[derive(Default)]
struct PartialLockEntry {
    /// Value of the `name` key, when seen.
    name: Option<String>,
    /// Value of the `version` key, when seen.
    version: Option<String>,
    /// Value of the `checksum` key, when seen.
    checksum: Option<String>,
}

/// Indexes lockfile entries by `(name, version)`, rejecting
/// duplicates.
fn lock_index(
    lockfile: &str,
    source: &Path,
) -> Result<HashMap<(String, String), Option<String>>, String> {
    let entries = parse_lock_entries(lockfile, source)?;
    let mut by_key: HashMap<(String, String), Option<String>> = HashMap::new();
    for entry in entries {
        let LockEntry {
            name,
            version,
            checksum,
        } = entry;
        if by_key.contains_key(&(name.clone(), version.clone())) {
            return Err(fail(
                source,
                &format!("has duplicate entries for {name}@{version}"),
            ));
        }
        by_key.insert((name, version), checksum);
    }
    Ok(by_key)
}

/// Parses `[[package]]` entries out of the lockfile text.
///
/// The lockfile is machine-generated, so a line-oriented scan for the
/// `name`, `version`, and `checksum` string keys of each
/// `[[package]]` table is sufficient; any other table header ends the
/// entry under construction. Partial entries fail closed.
fn parse_lock_entries(lockfile: &str, source: &Path) -> Result<Vec<LockEntry>, String> {
    let mut entries = Vec::new();
    let mut current: Option<PartialLockEntry> = None;
    for line in lockfile.lines() {
        let trimmed = line.trim_start();
        if let Some(entry) = current.as_mut() {
            if let Some(name) = quoted_value(trimmed, "name") {
                entry.name = Some(name);
                continue;
            }
            if let Some(version) = quoted_value(trimmed, "version") {
                entry.version = Some(version);
                continue;
            }
            if let Some(checksum) = quoted_value(trimmed, "checksum") {
                entry.checksum = Some(checksum);
                continue;
            }
        }
        if trimmed == "[[package]]" {
            finish_lock_entry(current.take(), &mut entries, source)?;
            current = Some(PartialLockEntry::default());
        } else if trimmed.starts_with('[') {
            finish_lock_entry(current.take(), &mut entries, source)?;
            current = None;
        }
    }
    finish_lock_entry(current.take(), &mut entries, source)?;
    if entries.is_empty() {
        return Err(fail(source, "contains no packages"));
    }
    Ok(entries)
}

/// Flushes the entry under construction, rejecting partial entries.
fn finish_lock_entry(
    entry: Option<PartialLockEntry>,
    entries: &mut Vec<LockEntry>,
    source: &Path,
) -> Result<(), String> {
    let Some(entry) = entry else {
        return Ok(());
    };
    let (Some(name), Some(version)) = (entry.name, entry.version) else {
        return Err(fail(source, "has a package without name or version"));
    };
    entries.push(LockEntry {
        name,
        version,
        checksum: entry.checksum,
    });
    Ok(())
}

/// Extracts the quoted value of `key = "value"` from a line, when the
/// line assigns a basic string to that exact key and nothing but
/// whitespace or a comment follows the closing quote.
pub(crate) fn quoted_value(line: &str, key: &str) -> Option<String> {
    let rest = line.strip_prefix(key)?.trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut escaped = false;
    let mut closing = None;
    for (offset, character) in rest.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match character {
            '\\' => escaped = true,
            '"' => {
                closing = Some(offset);
                break;
            }
            _ => {}
        }
    }
    let closing = closing?;
    let trailing = rest[closing + 1..].trim_start();
    if !trailing.is_empty() && !trailing.starts_with('#') {
        return None;
    }
    Some(rest[..closing].to_owned())
}

/// Minimal JSON tree used to render the document with deterministic
/// formatting: two-space indentation, insertion order for object keys,
/// and ASCII-only string escaping.
pub(crate) enum Node {
    /// String value.
    Str(String),
    /// Non-negative integer value.
    Int(u64),
    /// Array value; rendered inline when empty.
    Array(Vec<Node>),
    /// Object value with insertion-ordered keys; rendered inline when
    /// empty.
    Object(Vec<(&'static str, Node)>),
}

impl Node {
    /// Appends this value, indented for `depth` levels.
    pub(crate) fn render(&self, depth: usize, out: &mut String) {
        match self {
            Node::Str(text) => push_escaped(text, out),
            Node::Int(value) => {
                let _ = write!(out, "{value}");
            }
            Node::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (position, item) in items.iter().enumerate() {
                    if position > 0 {
                        out.push_str(",\n");
                    }
                    push_indent(depth + 1, out);
                    item.render(depth + 1, out);
                }
                out.push('\n');
                push_indent(depth, out);
                out.push(']');
            }
            Node::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (position, (key, value)) in entries.iter().enumerate() {
                    if position > 0 {
                        out.push_str(",\n");
                    }
                    push_indent(depth + 1, out);
                    push_escaped(key, out);
                    out.push_str(": ");
                    value.render(depth + 1, out);
                }
                out.push('\n');
                push_indent(depth, out);
                out.push('}');
            }
        }
    }
}

/// Appends a `hashes` entry carrying the lockfile checksum.
fn hashes_node(checksum: &str) -> Node {
    Node::Array(vec![Node::Object(vec![
        ("alg", Node::Str("SHA-256".to_owned())),
        ("content", Node::Str(checksum.to_owned())),
    ])])
}

/// Appends a CycloneDX property entry.
fn property_node(name: &str, value: &str) -> Node {
    Node::Object(vec![
        ("name", Node::Str(name.to_owned())),
        ("value", Node::Str(value.to_owned())),
    ])
}

/// Appends two spaces per indentation level.
fn push_indent(depth: usize, out: &mut String) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

/// Appends `text` as a JSON string literal with ASCII-only escaping:
/// short escapes for the two mandatory characters plus `\b`, `\f`,
/// `\n`, `\r`, `\t`, `\u00xx` for the remaining control characters,
/// and `\uxxxx` (lowercase, surrogate pairs beyond the BMP) for
/// everything outside the printable ASCII range.
fn push_escaped(text: &str, out: &mut String) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other if (other as u32) < 0x20 => push_code_unit(other as u32, out),
            other if (other as u32) < 0x7f => out.push(other),
            other => {
                let code = other as u32;
                if code <= 0xffff {
                    push_code_unit(code, out);
                } else {
                    let offset = code - 0x10000;
                    push_code_unit(0xd800 + (offset >> 10), out);
                    push_code_unit(0xdc00 + (offset & 0x3ff), out);
                }
            }
        }
    }
    out.push('"');
}

/// Appends `\uXXXX` (lowercase hexadecimal) for one code unit.
fn push_code_unit(code: u32, out: &mut String) {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    out.push_str("\\u");
    for shift in [12, 8, 4, 0] {
        let digit = ((code >> shift) & 0xf) as usize;
        out.push(HEX_DIGITS[digit] as char);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = r#"[workspace]
resolver = "2"
members = ["crates/hermes-core"]

[workspace.package]
version = "0.1.0"
edition = "2024"
rust-version = "1.100"
license = "MIT"

[workspace.dependencies]
serde = "1.0"
"#;

    const TOOLCHAIN: &str = r#"[toolchain]
channel = "1.100.1"
components = ["rustfmt", "clippy"]
"#;

    const METADATA_FULL: &str = r#"{
  "packages": [
    {
      "id": "path+file:///repo",
      "name": "hermes",
      "version": "0.1.0",
      "targets": [
        {"kind": ["bin"], "name": "hermes"},
        {"kind": ["lib"], "name": "hermes"}
      ]
    },
    {
      "id": "path+file:///repo/crates/hermes-core",
      "name": "hermes-core",
      "version": "0.1.0",
      "targets": [{"kind": ["lib"], "name": "hermes_core"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230",
      "name": "serde",
      "version": "1.0.230",
      "targets": [{"kind": ["lib"], "name": "serde"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#proc-macro2@1.0.107",
      "name": "proc-macro2",
      "version": "1.0.107",
      "targets": [{"kind": ["lib", "proc-macro"], "name": "proc_macro2"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#tempfile@3.27.0",
      "name": "tempfile",
      "version": "3.27.0",
      "targets": [{"kind": ["lib"], "name": "tempfile"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#unicode-ident@1.0.27",
      "name": "unicode-ident",
      "version": "1.0.27",
      "targets": [{"kind": ["lib"], "name": "unicode_ident"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#displaydoc@0.2.7",
      "name": "displaydoc",
      "version": "0.2.7",
      "targets": [{"kind": ["lib"], "name": "displaydoc"}]
    },
    {
      "id": "git+https://example.invalid/displaydoc.git#displaydoc@0.2.7",
      "name": "displaydoc",
      "version": "0.2.7",
      "targets": [{"kind": ["lib"], "name": "displaydoc"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#zzz-lib@0.2.0",
      "name": "zzz-lib",
      "version": "0.2.0",
      "targets": [{"kind": ["lib"], "name": "zzz_lib"}]
    }
  ],
  "resolve": {
    "nodes": [
      {
        "id": "path+file:///repo",
        "deps": [
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230", "dep_kinds": [{"kind": null}]},
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#proc-macro2@1.0.107", "dep_kinds": [{"kind": "build"}]},
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#tempfile@3.27.0", "dep_kinds": [{"kind": "dev"}]},
          {"pkg": "path+file:///repo/crates/hermes-core", "dep_kinds": [{"kind": null, "target": "x86_64-unknown-linux-gnu"}]}
        ]
      },
      {
        "id": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230",
        "deps": [
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#displaydoc@0.2.7", "dep_kinds": [{"kind": null}]}
        ]
      },
      {
        "id": "path+file:///repo/crates/hermes-core",
        "deps": [
          {"pkg": "git+https://example.invalid/displaydoc.git#displaydoc@0.2.7", "dep_kinds": [{"kind": null}]},
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#zzz-lib@0.2.0", "dep_kinds": [{"kind": null, "target": "x86_64-unknown-linux-gnu"}]}
        ]
      },
      {
        "id": "registry+https://github.com/rust-lang/crates.io-index#proc-macro2@1.0.107",
        "deps": [
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#unicode-ident@1.0.27", "dep_kinds": [{"kind": null}]}
        ]
      },
      {"id": "registry+https://github.com/rust-lang/crates.io-index#tempfile@3.27.0", "deps": []},
      {"id": "registry+https://github.com/rust-lang/crates.io-index#unicode-ident@1.0.27", "deps": []},
      {"id": "registry+https://github.com/rust-lang/crates.io-index#displaydoc@0.2.7", "deps": []},
      {"id": "git+https://example.invalid/displaydoc.git#displaydoc@0.2.7", "deps": []},
      {"id": "registry+https://github.com/rust-lang/crates.io-index#zzz-lib@0.2.0", "deps": []}
    ]
  }
}
"#;

    const LOCK_FULL: &str = r#"# This file is automatically @generated by Cargo.
# It is not intended for manual editing.
version = 4

[[package]]
name = "displaydoc"
version = "0.2.7"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "5555555555555555555555555555555555555555555555555555555555555555"

[[package]]
name = "hermes"
version = "0.1.0"
dependencies = [
 "hermes-core",
 "proc-macro2",
 "serde",
 "tempfile",
]

[[package]]
name = "hermes-core"
version = "0.1.0"
dependencies = [
 "displaydoc",
 "zzz-lib",
]

[[package]]
name = "proc-macro2"
version = "1.0.107"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "2222222222222222222222222222222222222222222222222222222222222222"
dependencies = [
 "unicode-ident",
]

[[package]]
name = "serde"
version = "1.0.230"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "1111111111111111111111111111111111111111111111111111111111111111"
dependencies = [
 "displaydoc",
]

[[package]]
name = "tempfile"
version = "3.27.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "3333333333333333333333333333333333333333333333333333333333333333"

[[package]]
name = "unicode-ident"
version = "1.0.27"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "4444444444444444444444444444444444444444444444444444444444444444444"

[[package]]
name = "zzz-lib"
version = "0.2.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "6666666666666666666666666666666666666666666666666666666666666666666"
"#;

    const GOLDEN_FULL: &str = r#"{
  "$schema": "http://cyclonedx.org/schema/bom-1.5.schema.json",
  "bomFormat": "CycloneDX",
  "specVersion": "1.5",
  "serialNumber": "urn:uuid:54e64ba7-c393-5bef-a9f4-0d2754b45865",
  "version": 1,
  "metadata": {
    "tools": {
      "components": [
        {
          "type": "application",
          "name": "hermes-xtask",
          "version": "0.1.0"
        }
      ]
    },
    "component": {
      "bom-ref": "pkg:cargo/hermes@0.1.0",
      "type": "application",
      "name": "hermes",
      "version": "0.1.0",
      "purl": "pkg:cargo/hermes@0.1.0",
      "properties": [
        {
          "name": "hermes:target",
          "value": "x86_64-unknown-linux-gnu"
        },
        {
          "name": "hermes:rust-toolchain",
          "value": "1.100.1"
        },
        {
          "name": "hermes:cargo-lock-sha256",
          "value": "85d2271f42f0e27be053893edf7ad4b3fb12aca0632bd81bafd4c0e397764042"
        }
      ]
    }
  },
  "components": [
    {
      "bom-ref": "pkg:cargo/displaydoc@0.2.7",
      "type": "library",
      "name": "displaydoc",
      "version": "0.2.7",
      "purl": "pkg:cargo/displaydoc@0.2.7",
      "hashes": [
        {
          "alg": "SHA-256",
          "content": "5555555555555555555555555555555555555555555555555555555555555555"
        }
      ]
    },
    {
      "bom-ref": "pkg:cargo/displaydoc@0.2.7#2",
      "type": "library",
      "name": "displaydoc",
      "version": "0.2.7",
      "purl": "pkg:cargo/displaydoc@0.2.7",
      "hashes": [
        {
          "alg": "SHA-256",
          "content": "5555555555555555555555555555555555555555555555555555555555555555"
        }
      ]
    },
    {
      "bom-ref": "pkg:cargo/hermes-core@0.1.0",
      "type": "library",
      "name": "hermes-core",
      "version": "0.1.0",
      "purl": "pkg:cargo/hermes-core@0.1.0"
    },
    {
      "bom-ref": "pkg:cargo/proc-macro2@1.0.107",
      "type": "library",
      "name": "proc-macro2",
      "version": "1.0.107",
      "purl": "pkg:cargo/proc-macro2@1.0.107",
      "hashes": [
        {
          "alg": "SHA-256",
          "content": "2222222222222222222222222222222222222222222222222222222222222222"
        }
      ]
    },
    {
      "bom-ref": "pkg:cargo/serde@1.0.230",
      "type": "library",
      "name": "serde",
      "version": "1.0.230",
      "purl": "pkg:cargo/serde@1.0.230",
      "hashes": [
        {
          "alg": "SHA-256",
          "content": "1111111111111111111111111111111111111111111111111111111111111111"
        }
      ]
    },
    {
      "bom-ref": "pkg:cargo/unicode-ident@1.0.27",
      "type": "library",
      "name": "unicode-ident",
      "version": "1.0.27",
      "purl": "pkg:cargo/unicode-ident@1.0.27",
      "hashes": [
        {
          "alg": "SHA-256",
          "content": "4444444444444444444444444444444444444444444444444444444444444444444"
        }
      ]
    },
    {
      "bom-ref": "pkg:cargo/zzz-lib@0.2.0",
      "type": "library",
      "name": "zzz-lib",
      "version": "0.2.0",
      "purl": "pkg:cargo/zzz-lib@0.2.0",
      "hashes": [
        {
          "alg": "SHA-256",
          "content": "6666666666666666666666666666666666666666666666666666666666666666666"
        }
      ]
    }
  ]
}
"#;

    const METADATA_FALLBACK: &str = r#"{
  "packages": [
    {
      "id": "path+file:///repo",
      "name": "hermes-cli",
      "version": "0.2.0",
      "targets": [{"kind": ["lib"], "name": "hermes_cli"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230",
      "name": "serde",
      "version": "1.0.230",
      "targets": [{"kind": ["lib"], "name": "serde"}]
    }
  ],
  "resolve": {
    "nodes": [
      {
        "id": "path+file:///repo",
        "deps": [
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230", "dep_kinds": [{"kind": null}]}
        ]
      },
      {"id": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230", "deps": []}
    ]
  }
}
"#;

    const LOCK_FALLBACK: &str = r#"version = 4

[[package]]
name = "hermes-cli"
version = "0.2.0"

[[package]]
name = "serde"
version = "1.0.230"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "1111111111111111111111111111111111111111111111111111111111111111"
"#;

    const GOLDEN_FALLBACK: &str = r#"{
  "$schema": "http://cyclonedx.org/schema/bom-1.5.schema.json",
  "bomFormat": "CycloneDX",
  "specVersion": "1.5",
  "serialNumber": "urn:uuid:f40fb74e-2070-5af7-b01e-58c7b76066a7",
  "version": 1,
  "metadata": {
    "tools": {
      "components": [
        {
          "type": "application",
          "name": "hermes-xtask",
          "version": "0.1.0"
        }
      ]
    },
    "component": {
      "bom-ref": "pkg:cargo/hermes@0.1.0",
      "type": "application",
      "name": "hermes",
      "version": "0.1.0",
      "purl": "pkg:cargo/hermes@0.1.0",
      "properties": [
        {
          "name": "hermes:target",
          "value": "x86_64-unknown-linux-gnu"
        },
        {
          "name": "hermes:rust-toolchain",
          "value": "1.100.1"
        },
        {
          "name": "hermes:cargo-lock-sha256",
          "value": "511941fa9ddfca387304dcfa67d1dd14968dcf33bead888d87e878ffe8750ff1"
        }
      ]
    }
  },
  "components": [
    {
      "bom-ref": "pkg:cargo/serde@1.0.230",
      "type": "library",
      "name": "serde",
      "version": "1.0.230",
      "purl": "pkg:cargo/serde@1.0.230",
      "hashes": [
        {
          "alg": "SHA-256",
          "content": "1111111111111111111111111111111111111111111111111111111111111111"
        }
      ]
    }
  ]
}
"#;

    const METADATA_BASE: &str = r#"{
  "packages": [
    {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]},
    {"id": "dep", "name": "serde", "version": "1.0.230", "targets": []}
  ],
  "resolve": {
    "nodes": [
      {"id": "root", "deps": [{"pkg": "dep", "dep_kinds": [{"kind": null}]}]},
      {"id": "dep", "deps": []}
    ]
  }
}
"#;

    const LOCK_BASE: &str = r#"version = 4

[[package]]
name = "hermes"
version = "0.1.0"

[[package]]
name = "serde"
version = "1.0.230"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "1111111111111111111111111111111111111111111111111111111111111111"
"#;

    fn command() -> SbomCommand {
        SbomCommand {
            target: "x86_64-unknown-linux-gnu".to_owned(),
            metadata: PathBuf::from("metadata.json"),
            lockfile: PathBuf::from("Cargo.lock"),
            manifest: PathBuf::from("Cargo.toml"),
            toolchain: PathBuf::from("rust-toolchain.toml"),
            output: "-".to_owned(),
        }
    }

    fn generate_with(
        metadata: &str,
        lockfile: &str,
        manifest: &str,
        toolchain: &str,
    ) -> Result<Generated, String> {
        generate(
            &command(),
            &InputText {
                metadata,
                lockfile,
                manifest,
                toolchain,
            },
        )
    }

    fn expect_error(metadata: &str, lockfile: &str, manifest: &str, toolchain: &str) -> String {
        match generate_with(metadata, lockfile, manifest, toolchain) {
            Ok(_) => panic!("expected a failure, got a document"),
            Err(message) => message,
        }
    }

    #[test]
    fn matches_golden_output() -> Result<(), String> {
        let generated = generate_with(METADATA_FULL, LOCK_FULL, MANIFEST, TOOLCHAIN)?;
        assert_eq!(generated.document, GOLDEN_FULL);
        Ok(())
    }

    #[test]
    fn output_is_deterministic() -> Result<(), String> {
        let first = generate_with(METADATA_FULL, LOCK_FULL, MANIFEST, TOOLCHAIN)?;
        let second = generate_with(METADATA_FULL, LOCK_FULL, MANIFEST, TOOLCHAIN)?;
        assert_eq!(first.document, second.document);
        Ok(())
    }

    #[test]
    fn excludes_dev_dependencies_and_includes_normal_and_build() -> Result<(), String> {
        let generated = generate_with(METADATA_FULL, LOCK_FULL, MANIFEST, TOOLCHAIN)?;
        assert_eq!(generated.components, 7);
        assert!(!generated.document.contains("tempfile"));
        assert!(generated.document.contains("pkg:cargo/serde@1.0.230"));
        assert!(generated.document.contains("pkg:cargo/proc-macro2@1.0.107"));
        assert!(
            generated
                .document
                .contains("pkg:cargo/unicode-ident@1.0.27")
        );
        assert!(generated.document.contains("pkg:cargo/displaydoc@0.2.7#2"));
        Ok(())
    }

    #[test]
    fn resolves_root_by_fallback_package_name() -> Result<(), String> {
        let generated = generate_with(METADATA_FALLBACK, LOCK_FALLBACK, MANIFEST, TOOLCHAIN)?;
        assert_eq!(generated.components, 1);
        assert_eq!(generated.document, GOLDEN_FALLBACK);
        Ok(())
    }

    #[test]
    fn serial_number_is_stable_uuid_v5() {
        assert_eq!(
            serial_number(
                "9.9.9",
                "aarch64-apple-darwin",
                "ababababababababababababababababababababababababababababababababab"
            ),
            "urn:uuid:0ffbc7c2-366d-59bc-bbc2-11eb15dbb5fd"
        );
    }

    #[test]
    fn drops_root_when_the_walk_cycles_back() -> Result<(), String> {
        let metadata = r#"{
  "packages": [
    {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]},
    {"id": "dep", "name": "serde", "version": "1.0.230", "targets": []}
  ],
  "resolve": {
    "nodes": [
      {"id": "root", "deps": [{"pkg": "dep", "dep_kinds": [{"kind": null}]}]},
      {"id": "dep", "deps": [{"pkg": "root", "dep_kinds": [{"kind": null}]}]}
    ]
  }
}"#;
        let generated = generate_with(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN)?;
        assert_eq!(generated.components, 1);
        assert!(generated.document.contains("pkg:cargo/serde@1.0.230"));
        Ok(())
    }

    #[test]
    fn validates_target_triples() {
        assert!(is_valid_target_triple("x86_64-unknown-linux-gnu"));
        assert!(is_valid_target_triple("a-b-c"));
        assert!(is_valid_target_triple("a---b"));
        assert!(!is_valid_target_triple("a-b"));
        assert!(!is_valid_target_triple("a--b"));
        assert!(!is_valid_target_triple("-a-b"));
        assert!(!is_valid_target_triple("hermes"));
        assert!(!is_valid_target_triple("not a triple!"));
        assert!(!is_valid_target_triple(""));
    }

    #[test]
    fn extracts_exact_key_assignments() {
        assert_eq!(
            quoted_value("version = \"1.0\"", "version").as_deref(),
            Some("1.0")
        );
        assert_eq!(quoted_value("rust-version = \"1.100\"", "version"), None);
        assert_eq!(quoted_value("version.workspace = true", "version"), None);
        assert_eq!(quoted_value("namex = \"1\"", "name"), None);
        assert_eq!(
            quoted_value("channel=\"x\"", "channel").as_deref(),
            Some("x")
        );
        assert_eq!(quoted_value("checksum = \"", "checksum"), None);
        assert_eq!(
            quoted_value("version = \"1.2.3\" trailing-garbage", "version"),
            None
        );
        assert_eq!(
            quoted_value("version = \"1.2.3\"trailing-garbage", "version"),
            None
        );
        assert_eq!(
            quoted_value("version = \"1.2.3\" # pinned", "version").as_deref(),
            Some("1.2.3")
        );
    }

    #[test]
    fn escapes_json_strings_with_ascii_only_output() {
        let mut out = String::new();
        push_escaped("a\"b\\c\nd\u{7}\u{7f}\u{e9}\u{1f600}", &mut out);
        assert_eq!(
            out,
            "\"a\\\"b\\\\c\\nd\\u0007\\u007f\\u00e9\\ud83d\\ude00\""
        );
    }

    #[test]
    fn rejects_unparsable_metadata() {
        let error = expect_error("{ not json", LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert!(error.starts_with("cannot parse metadata.json as JSON: "));
    }

    #[test]
    fn rejects_non_object_metadata() {
        let error = expect_error("[]", LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(error, "metadata.json is not a JSON object");
    }

    #[test]
    fn rejects_metadata_without_packages() {
        let error = expect_error(
            r#"{"resolve": {"nodes": []}}"#,
            LOCK_BASE,
            MANIFEST,
            TOOLCHAIN,
        );
        assert_eq!(
            error,
            "metadata.json has no packages array (pass cargo metadata output, not --no-deps)"
        );
    }

    #[test]
    fn rejects_package_without_id() {
        let metadata = r#"{"packages": [{"name": "hermes", "version": "0.1.0", "targets": []}]}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(error, "metadata.json has a package without an id");
    }

    #[test]
    fn rejects_package_without_name_or_version() {
        let metadata = r#"{"packages": [{"id": "root", "name": "hermes", "targets": []}]}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "metadata.json has a package without name or version (root)"
        );
    }

    #[test]
    fn rejects_duplicate_package_ids() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": []},
  {"id": "root", "name": "serde", "version": "1.0.230", "targets": []}
]}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(error, "metadata.json has duplicate package id 'root'");
    }

    #[test]
    fn rejects_multiple_binary_providers() {
        let metadata = r#"{"packages": [
  {"id": "a", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]},
  {"id": "b", "name": "other", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
]}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "multiple packages build the hermes binary in metadata.json; cannot resolve the SBOM root"
        );
    }

    #[test]
    fn rejects_unresolvable_root() {
        let metadata = r#"{"packages": [
  {"id": "a", "name": "other", "version": "0.1.0", "targets": [{"kind": ["lib"], "name": "other"}]}
]}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "cannot resolve the root binary package in metadata.json: no package provides the hermes binary and none is named hermes-cli"
        );
    }

    #[test]
    fn rejects_missing_resolve_graph() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]},
  {"id": "dep", "name": "serde", "version": "1.0.230", "targets": []}
]}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "metadata.json has no resolve graph (pass cargo metadata output, not --no-deps)"
        );
    }

    #[test]
    fn rejects_empty_resolve_nodes() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
],
"resolve": {"nodes": []}}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(error, "metadata.json has an empty resolve.nodes array");
    }

    #[test]
    fn rejects_root_without_resolve_node() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]},
  {"id": "dep", "name": "serde", "version": "1.0.230", "targets": []}
],
"resolve": {"nodes": [{"id": "dep", "deps": []}]}}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "root binary package 'root' has no node in metadata.json resolve.nodes"
        );
    }

    #[test]
    fn rejects_node_without_deps_list() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
],
"resolve": {"nodes": [{"id": "root"}, {"id": "dep", "deps": []}]}}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(error, "metadata.json resolve node 'root' has no deps list");
    }

    #[test]
    fn rejects_dependency_without_pkg_id() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
],
"resolve": {"nodes": [{"id": "root", "deps": [{"dep_kinds": [{"kind": null}]}]}]}}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(error, "metadata.json has a dependency without a pkg id");
    }

    #[test]
    fn rejects_dependency_without_dep_kinds() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
],
"resolve": {"nodes": [{"id": "root", "deps": [{"pkg": "dep"}]}]}}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "dependency 'dep' has no dep_kinds in metadata.json; cannot classify (fail closed)"
        );
    }

    #[test]
    fn rejects_unsupported_dep_kind() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
],
"resolve": {"nodes": [{"id": "root", "deps": [{"pkg": "dep", "dep_kinds": [{"kind": "weird"}]}]}]}}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "dependency 'dep' has unsupported dep kind 'weird' in metadata.json"
        );
    }

    #[test]
    fn rejects_dependency_without_resolve_node() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
],
"resolve": {"nodes": [{"id": "root", "deps": [{"pkg": "ghost", "dep_kinds": [{"kind": null}]}]}]}}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "dependency 'ghost' has no node in metadata.json resolve.nodes"
        );
    }

    #[test]
    fn rejects_resolved_node_without_package_entry() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
],
"resolve": {"nodes": [
  {"id": "root", "deps": [{"pkg": "ghost", "dep_kinds": [{"kind": null}]}]},
  {"id": "ghost", "deps": []}
]}}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "resolved node 'ghost' has no package entry in metadata.json"
        );
    }

    #[test]
    fn rejects_lockfile_without_packages() {
        let error = expect_error(METADATA_BASE, "version = 4\n", MANIFEST, TOOLCHAIN);
        assert_eq!(error, "Cargo.lock contains no packages");
    }

    #[test]
    fn rejects_partial_lockfile_package() {
        let lockfile = "[[package]]\nname = \"serde\"\n";
        let error = expect_error(METADATA_BASE, lockfile, MANIFEST, TOOLCHAIN);
        assert_eq!(error, "Cargo.lock has a package without name or version");
    }

    #[test]
    fn rejects_duplicate_lockfile_entries() {
        let lockfile = "[[package]]\nname = \"serde\"\nversion = \"1.0.230\"\n\n[[package]]\nname = \"serde\"\nversion = \"1.0.230\"\n";
        let error = expect_error(METADATA_BASE, lockfile, MANIFEST, TOOLCHAIN);
        assert_eq!(error, "Cargo.lock has duplicate entries for serde@1.0.230");
    }

    #[test]
    fn rejects_resolved_package_missing_from_lockfile() {
        let lockfile = "[[package]]\nname = \"hermes\"\nversion = \"0.1.0\"\n";
        let error = expect_error(METADATA_BASE, lockfile, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "resolved package serde@1.0.230 is missing from Cargo.lock"
        );
    }

    #[test]
    fn rejects_empty_component_set() {
        let metadata = r#"{"packages": [
  {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
],
"resolve": {"nodes": [
  {"id": "root", "deps": [{"pkg": "dep", "dep_kinds": [{"kind": "dev"}]}]},
  {"id": "dep", "deps": []}
]}}"#;
        let error = expect_error(metadata, LOCK_BASE, MANIFEST, TOOLCHAIN);
        assert_eq!(
            error,
            "no dependency components found after excluding the root binary package"
        );
    }

    #[test]
    fn rejects_manifest_without_workspace_version() {
        let manifest = "[workspace]\nresolver = \"2\"\n";
        let error = expect_error(METADATA_BASE, LOCK_BASE, manifest, TOOLCHAIN);
        assert_eq!(error, "Cargo.toml has no workspace.package.version");
    }

    #[test]
    fn rejects_toolchain_without_channel_pin() {
        let toolchain = "[toolchain]\ncomponents = [\"rustfmt\"]\n";
        let error = expect_error(METADATA_BASE, LOCK_BASE, MANIFEST, toolchain);
        assert_eq!(error, "rust-toolchain.toml has no channel pin");
    }

    #[test]
    fn run_rejects_invalid_target_triple() {
        let mut invocation = command();
        invocation.target = "not a triple".to_owned();
        match run(&invocation) {
            Ok(()) => panic!("expected an invalid-target failure"),
            Err(message) => assert_eq!(message, "invalid target triple: 'not a triple'"),
        }
    }

    #[test]
    fn run_rejects_missing_pinned_input() {
        let mut invocation = command();
        invocation.metadata = PathBuf::from("missing-metadata.json");
        match run(&invocation) {
            Ok(()) => panic!("expected a missing-input failure"),
            Err(message) => assert_eq!(message, "missing pinned input: missing-metadata.json"),
        }
    }

    #[test]
    fn run_writes_the_document_to_the_output_file() -> Result<(), String> {
        let directory =
            std::env::temp_dir().join(format!("hermes-xtask-test-{}", std::process::id()));
        fs::create_dir_all(&directory)
            .map_err(|error| format!("cannot create {}: {error}", directory.display()))?;
        let write = |name: &str, contents: &str| -> Result<(), String> {
            fs::write(directory.join(name), contents)
                .map_err(|error| format!("cannot write {name}: {error}"))
        };
        write("metadata.json", METADATA_FULL)?;
        write("Cargo.lock", LOCK_FULL)?;
        write("Cargo.toml", MANIFEST)?;
        write("rust-toolchain.toml", TOOLCHAIN)?;
        let mut invocation = command();
        invocation.metadata = directory.join("metadata.json");
        invocation.lockfile = directory.join("Cargo.lock");
        invocation.manifest = directory.join("Cargo.toml");
        invocation.toolchain = directory.join("rust-toolchain.toml");
        invocation.output = directory
            .join("sbom.cdx.json")
            .to_string_lossy()
            .into_owned();
        run(&invocation)?;
        let written = fs::read_to_string(directory.join("sbom.cdx.json"))
            .map_err(|error| format!("cannot read output: {error}"))?;
        assert_eq!(written, GOLDEN_FULL);
        let _ = fs::remove_dir_all(&directory);
        Ok(())
    }
}
