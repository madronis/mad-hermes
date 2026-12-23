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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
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
pub(crate) fn read_text(path: &Path) -> Result<String, String> {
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
pub(crate) fn parse_metadata(text: &str, source: &Path) -> Result<Value, String> {
    let document: Value = serde_json::from_str(text)
        .map_err(|error| format!("cannot parse {} as JSON: {error}", source.display()))?;
    if !document.is_object() {
        return Err(fail(source, "is not a JSON object"));
    }
    Ok(document)
}

/// Package facts extracted from `cargo metadata` output.
pub(crate) struct MetadataIndex {
    /// Package entries in document order.
    pub(crate) entries: Vec<PackageEntry>,
    /// Maps a package id to its index in `entries`.
    by_id: HashMap<String, usize>,
}

impl MetadataIndex {
    /// Looks up a package by id.
    pub(crate) fn entry(&self, id: &str) -> Option<&PackageEntry> {
        self.by_id.get(id).map(|position| &self.entries[*position])
    }
}

/// One package entry extracted from `cargo metadata` output. The SBOM
/// itself consumes only the identity and binary fields; the
/// third-party license inventory reads the license, repository, source,
/// and authors fields of the same shared index.
pub(crate) struct PackageEntry {
    /// Unique package id used by the resolve graph.
    pub(crate) id: String,
    /// Package name.
    pub(crate) name: String,
    /// Package version.
    pub(crate) version: String,
    /// Whether one of the package targets is a `bin` named after the
    /// release binary.
    pub(crate) builds_binary: bool,
    /// SPDX license expression the package manifest declares, when the
    /// manifest carries one as a string.
    pub(crate) license: Option<String>,
    /// Repository URL the package manifest declares, when the manifest
    /// carries one as a string.
    pub(crate) repository: Option<String>,
    /// Source URL the package was resolved from; `None` marks a
    /// workspace path package.
    pub(crate) source: Option<String>,
    /// Manifest authors in document order.
    pub(crate) authors: Vec<String>,
}

/// Validates and indexes the metadata `packages` array.
pub(crate) fn metadata_packages(document: &Value, source: &Path) -> Result<MetadataIndex, String> {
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
        reject_control_characters(name, "name", package_id, source)?;
        reject_control_characters(version, "version", package_id, source)?;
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
            license: package_string_field(package, "license", package_id, source)?,
            repository: package_string_field(package, "repository", package_id, source)?,
            source: package_string_field(package, "source", package_id, source)?,
            authors: package_authors(package, package_id, source)?,
        });
    }
    Ok(MetadataIndex { entries, by_id })
}

/// Reads a package string field, failing closed on malformed values:
/// the field may be absent or JSON null (nothing declared), any present
/// non-null value must be a control-character-free JSON string, and a
/// number, boolean, array, or object is an error instead of silently
/// reading as "nothing declared".
fn package_string_field(
    package: &Value,
    key: &str,
    package_id: &str,
    source: &Path,
) -> Result<Option<String>, String> {
    match package.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => {
            reject_control_characters(value, key, package_id, source)?;
            if value.is_empty() {
                Ok(None)
            } else {
                Ok(Some(value.clone()))
            }
        }
        Some(_) => Err(fail(
            source,
            &format!("has a non-string {key} field for package {package_id}"),
        )),
    }
}

/// Fails closed when a package metadata string carries any control
/// character (C0 or C1, including `\r`, `\n`, `\t`, and `\0`): the
/// name, version, license, repository, authors, and source fields are
/// rendered into the plain-text third-party license inventory, so
/// adversarial metadata must never forge line endings, field lines,
/// or package headers.
fn reject_control_characters(
    value: &str,
    field: &str,
    package_id: &str,
    source: &Path,
) -> Result<(), String> {
    if value.chars().any(char::is_control) {
        return Err(fail(
            source,
            &format!("has a control character in the {field} field for package {package_id}"),
        ));
    }
    Ok(())
}

/// Reads a package's manifest authors, failing closed on a malformed
/// list or on any control character in an author. An absent or null
/// list is an empty author set.
fn package_authors(
    package: &Value,
    package_id: &str,
    source: &Path,
) -> Result<Vec<String>, String> {
    match package.get("authors") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(authors)) => {
            let mut parsed = Vec::new();
            for author in authors {
                let Some(author) = author.as_str() else {
                    return Err(fail(
                        source,
                        &format!("has a non-string author for package {package_id}"),
                    ));
                };
                reject_control_characters(author, "authors", package_id, source)?;
                parsed.push(author.to_owned());
            }
            Ok(parsed)
        }
        Some(_) => Err(fail(
            source,
            &format!("has a non-array authors list for package {package_id}"),
        )),
    }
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
pub(crate) fn find_root_binary_package(
    index: &MetadataIndex,
    source: &Path,
) -> Result<usize, String> {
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
pub(crate) fn resolved_runtime_ids(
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

/// Maximum nesting depth accepted while walking `components[]`.
const MAX_COMPONENT_NESTING: usize = 128;

/// CycloneDX specification versions the verifier understands.
const SUPPORTED_SPEC_VERSIONS: &[&str] = &["1.5", "1.6"];

/// Exact package names (lowercase) of banned telemetry SDKs and analytics
/// clients - the policy denylist. Matching is exact on package/runtime names
/// and purl path components, never on substrings, so unrelated names (for
/// example `unicode-segmentation`) cannot trigger false positives.
const TELEMETRY_PACKAGES: &[&str] = &[
    "sentry",
    "sentry-sdk",
    "sentry-cli",
    "sentry-android",
    "sentry-cocoa",
    "sentry-browser",
    "raven",
    "raven-js",
    "datadog",
    "dd-trace",
    "ddtrace",
    "datadog-lambda",
    "datadog-js",
    "opentelemetry",
    "opentelemetry-api",
    "opentelemetry-sdk",
    "opentelemetry-js",
    "opentelemetry-python",
    "opentelemetry-android",
    "otel",
    "otel-api",
    "otel-sdk",
    "posthog",
    "posthog-js",
    "posthog-node",
    "posthog-python",
    "mixpanel",
    "mixpanel-js",
    "mixpanel-python",
    "amplitude",
    "amplitude-js",
    "amplitude-python",
    "amplitude-node",
    "segment",
    "segment-io",
    "segment-analytics",
    "analytics",
    "analytics-core",
    "analytics-node",
    "analytics-python",
    "analytics-java",
    "bugsnag",
    "bugsnag-js",
    "bugsnag-python",
    "bugsnag-node",
    "rollbar",
    "rollbar-js",
    "rollbar-python",
    "newrelic",
    "statsig",
    "statsig-js",
    "statsig-node",
    "launchdarkly",
    "ldclient",
    "heap",
    "heapio",
    "heap-nodejs",
    "fullstory",
    "hotjar",
    "gtag",
    "ga-gtag",
    "google-analytics",
    "ga4",
    "firebase-analytics",
    "firebase-crashlytics",
    "crashlytics",
    "glean",
    "telemetry",
    "telemetry-sdk",
    "apptelemetry",
    "countly",
    "matomo",
    "moesif",
    "moengage",
    "clevertap",
    "braze",
    "kissmetrics",
    "honeycomb",
    "honeycomb-beeline",
    "libhoney",
    "beeline",
    "beeline-node",
    "lightstep",
    "instana",
    "appdynamics",
    "dynatrace",
    "scoutapm",
    "elastic-apm",
    "airbrake",
    "airbrake-js",
    "errbit",
    "bugsee",
    "aptabase",
    "openreplay",
    "embrace",
    "smartlook",
    "uxray",
    "logrocket",
];

/// Runtime name prefixes checked with an anchored `[0-9.]*` suffix.
const PYTHON_RUNTIME_PREFIXES: &[&str] = &["python", "cpython", "pypy"];
/// Node.js runtime name prefixes checked with an anchored `[0-9.]*` suffix.
const NODE_RUNTIME_PREFIXES: &[&str] = &["node", "nodejs"];

/// Fully parsed `verify-sbom` invocation.
pub(crate) enum VerifySbomCommand {
    /// Verify the CycloneDX document at this path.
    Check(PathBuf),
    /// Run the built-in fixture suite covering the policy checks.
    SelfTest,
}

/// Result of a successful verification.
struct VerificationSummary {
    /// Number of components inspected, at every nesting depth.
    components: usize,
    /// Component counts keyed by purl ecosystem.
    purl_types: BTreeMap<String, usize>,
}

impl VerificationSummary {
    /// Render the one-line pass summary.
    fn line(&self) -> String {
        let types_summary = self
            .purl_types
            .iter()
            .map(|(kind, count)| format!("{kind}:{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "PASS: {} components ({types_summary}); zero banned telemetry SDKs \
             (denylist-checked); zero Python and zero Node.js runtime dependencies \
             in the shipped Rust release binary",
            self.components
        )
    }
}

/// Executes the `verify-sbom` subcommand.
pub(crate) fn run_verify(command: &VerifySbomCommand) -> Result<(), String> {
    match command {
        VerifySbomCommand::Check(path) => {
            let summary = verify_sbom_path(path)?;
            println!("hermes-xtask verify-sbom: {}", summary.line());
            Ok(())
        }
        VerifySbomCommand::SelfTest => self_test(),
    }
}

/// Verifies one CycloneDX SBOM file, failing closed on read or policy errors.
fn verify_sbom_path(path: &Path) -> Result<VerificationSummary, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    verify_sbom_text(&text).map_err(|reason| format!("{}: FAIL: {reason}", path.display()))
}

/// Verifies CycloneDX SBOM text against the release dependency policy.
fn verify_sbom_text(text: &str) -> Result<VerificationSummary, String> {
    let document: Value = serde_json::from_str(text)
        .map_err(|error| format!("cannot parse SBOM as JSON: {error}"))?;
    if !document.is_object() {
        return Err("document is not a JSON object".to_owned());
    }
    if document.get("bomFormat").and_then(Value::as_str) != Some("CycloneDX") {
        return Err("bomFormat is not CycloneDX".to_owned());
    }
    let Some(spec_version) = document.get("specVersion").and_then(Value::as_str) else {
        return Err("specVersion is missing or empty".to_owned());
    };
    if spec_version.is_empty() {
        return Err("specVersion is missing or empty".to_owned());
    }
    if !SUPPORTED_SPEC_VERSIONS.contains(&spec_version) {
        return Err(format!(
            "unsupported specVersion '{spec_version}' (expected one of {})",
            SUPPORTED_SPEC_VERSIONS.join(", ")
        ));
    }
    let Some(metadata) = document.get("metadata").and_then(Value::as_object) else {
        return Err("metadata is missing".to_owned());
    };
    let Some(application) = metadata.get("component").and_then(Value::as_object) else {
        return Err("metadata.component is missing".to_owned());
    };
    for field in ["name", "version"] {
        let valid = application
            .get(field)
            .and_then(Value::as_str)
            .is_some_and(|value| !value.is_empty());
        if !valid {
            return Err(format!("metadata.component.{field} is missing or empty"));
        }
    }
    let Some(components) = document
        .get("components")
        .and_then(Value::as_array)
        .filter(|components| !components.is_empty())
    else {
        return Err("components list is missing or empty".to_owned());
    };

    let mut checker = ComponentChecker::default();
    for (index, component) in components.iter().enumerate() {
        checker.check_component(component, &format!("components[{index}]"), 0)?;
    }
    Ok(checker.summary())
}

/// Accumulates component facts while recursively walking `components[]`.
#[derive(Default)]
struct ComponentChecker {
    /// Number of components checked so far.
    total: usize,
    /// Component counts keyed by purl ecosystem.
    purl_types: BTreeMap<String, usize>,
}

impl ComponentChecker {
    /// Checks one component and every nested component below it.
    fn check_component(
        &mut self,
        component: &Value,
        location: &str,
        depth: usize,
    ) -> Result<(), String> {
        if depth > MAX_COMPONENT_NESTING {
            return Err("component nesting is too deep to inspect".to_owned());
        }
        let Some(object) = component.as_object() else {
            return Err(format!("{location} is not an object"));
        };
        let Some(name) = object
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
        else {
            return Err(format!("{location} has no name"));
        };
        let Some(purl) = object
            .get("purl")
            .and_then(Value::as_str)
            .filter(|purl| purl.starts_with("pkg:"))
        else {
            return Err(format!(
                "{location} ({name:?}) has no purl - ecosystem cannot be verified"
            ));
        };
        let rest = purl.strip_prefix("pkg:").unwrap_or_default();
        let (purl_type, path_and_more) = rest.split_once('/').unwrap_or((rest, ""));
        *self.purl_types.entry(purl_type.to_owned()).or_insert(0) += 1;
        if purl_type == "pypi" {
            return Err(format!("Python runtime dependency present: {purl}"));
        }
        if purl_type == "npm" {
            return Err(format!("Node.js runtime dependency present: {purl}"));
        }
        if purl_type != "cargo" {
            return Err(format!(
                "unexpected package ecosystem '{purl_type}': {purl}"
            ));
        }

        let path_part = path_and_more
            .split('?')
            .next()
            .unwrap_or_default()
            .split('#')
            .next()
            .unwrap_or_default();
        let segments: Vec<String> = path_part.split('/').map(percent_decode).collect();
        let name_without_version = purl_package_name(&segments);
        let mut candidates = BTreeSet::new();
        for candidate in segments
            .iter()
            .map(String::as_str)
            .chain([name_without_version.as_str(), name.trim()])
        {
            let trimmed = candidate.trim();
            if !trimmed.is_empty() {
                candidates.insert(trimmed.to_lowercase());
            }
        }
        if candidates
            .iter()
            .any(|candidate| TELEMETRY_PACKAGES.contains(&candidate.as_str()))
        {
            return Err(format!(
                "banned telemetry SDK component present: {name} ({purl})"
            ));
        }
        for candidate in &candidates {
            if matches_runtime(candidate, PYTHON_RUNTIME_PREFIXES) {
                return Err(format!("Python runtime component present: {candidate}"));
            }
            if matches_runtime(candidate, NODE_RUNTIME_PREFIXES) {
                return Err(format!("Node.js runtime component present: {candidate}"));
            }
        }
        if name_without_version.trim().to_lowercase() != name.trim().to_lowercase() {
            return Err(format!(
                "component name {name:?} does not match its purl package name \
                 {name_without_version:?}: {purl}"
            ));
        }

        self.total += 1;
        if let Some(nested) = object.get("components") {
            let Some(children) = nested.as_array() else {
                return Err(format!(
                    "{location} ({name:?}) has a non-list components field"
                ));
            };
            for (index, child) in children.iter().enumerate() {
                self.check_component(child, &format!("{location}.components[{index}]"), depth + 1)?;
            }
        }
        Ok(())
    }

    /// Produces the pass summary for the checked document.
    fn summary(&self) -> VerificationSummary {
        VerificationSummary {
            components: self.total,
            purl_types: self.purl_types.clone(),
        }
    }
}

/// Derives the package name a purl declares: the final path segment with any
/// version stripped, prefixed with an npm-style `@scope` segment when present.
fn purl_package_name(segments: &[String]) -> String {
    let Some(last) = segments.last() else {
        return String::new();
    };
    let mut name = last.split('@').next().unwrap_or_default().to_owned();
    if segments.len() >= 2 && segments[0].starts_with('@') {
        name = format!("{}/{name}", segments[0]);
    }
    name
}

/// Anchored runtime-name check: a prefix followed only by ASCII digits or dots.
fn matches_runtime(candidate: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|prefix| {
        candidate.strip_prefix(prefix).is_some_and(|suffix| {
            suffix
                .bytes()
                .all(|byte| byte.is_ascii_digit() || byte == b'.')
        })
    })
}

/// Decodes percent escapes exactly like a URL path component decoder: valid
/// `%XX` triples become bytes, invalid escapes stay literal, and the resulting
/// byte stream is decoded as UTF-8 with replacement characters for malformed
/// sequences.
fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    if !bytes.contains(&b'%') {
        return input.to_owned();
    }
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && let (Some(high), Some(low)) = (
                percent_hex_digit(bytes.get(index + 1).copied()),
                percent_hex_digit(bytes.get(index + 2).copied()),
            )
        {
            decoded.push((high << 4) | low);
            index += 3;
            continue;
        }
        decoded.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// Returns the value of one hexadecimal digit byte, when valid.
fn percent_hex_digit(byte: Option<u8>) -> Option<u8> {
    let byte = byte?;
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Temporary directory removed when the self-test finishes.
struct TempDirectory {
    /// Directory path owned by this guard.
    path: PathBuf,
}

impl Drop for TempDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Runs the built-in fixture suite over the same file-based verification path
/// used by the command line.
fn self_test() -> Result<(), String> {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let directory = std::env::temp_dir().join(format!(
        "hermes-xtask-sbom-selftest-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir_all(&directory)
        .map_err(|error| format!("cannot create {}: {error}", directory.display()))?;
    let _cleanup = TempDirectory {
        path: directory.clone(),
    };
    write_self_test_fixtures(&directory)?;

    let cases = [
        ("clean SBOM passes", "clean.json", true),
        ("telemetry SDK rejected", "telemetry.json", false),
        ("npm dependency rejected", "npm.json", false),
        ("scoped npm dependency rejected", "npm-scoped.json", false),
        ("pypi dependency rejected", "pypi.json", false),
        ("python runtime rejected", "runtime.json", false),
        ("node runtime rejected", "node-runtime.json", false),
        ("purl-less component rejected", "no-purl.json", false),
        ("empty components rejected", "empty.json", false),
        ("invalid JSON rejected", "invalid.json", false),
        ("missing file rejected", "does-not-exist.json", false),
        (
            "telemetry purl behind clean name",
            "name-purl-mismatch.json",
            false,
        ),
        ("renamed purl rejected", "renamed.json", false),
        ("nested telemetry rejected", "nested-telemetry.json", false),
        ("nested malformed rejected", "nested-malformed.json", false),
        ("unsupported specVersion 9.9", "spec-9.9.json", false),
        ("unsupported specVersion 1.4", "spec-1.4.json", false),
        ("specVersion 1.6 accepted", "spec-1.6.json", true),
    ];
    let mut failures = 0_usize;
    for (label, file, expect_success) in cases {
        let outcome = verify_sbom_path(&directory.join(file));
        if outcome.is_ok() == expect_success {
            println!("self-test PASS ({label}): {file}");
        } else {
            eprintln!("self-test FAIL ({label}): {file}: expected success={expect_success}");
            failures += 1;
        }
    }
    if failures > 0 {
        return Err(format!("self-test: {failures} unexpected result(s)"));
    }
    println!("self-test: all {} cases behaved as expected", cases.len());
    Ok(())
}

/// Writes the self-test fixture set into `directory`.
fn write_self_test_fixtures(directory: &Path) -> Result<(), String> {
    let clean = fixture_clean_components();
    write_json_fixture(directory, "clean.json", &fixture_document(&clean, "1.5"))?;
    write_self_test_ecosystem_fixtures(directory, &clean)?;
    write_self_test_structural_fixtures(directory, &clean)
}

/// Writes the self-test fixtures that exercise ecosystem and runtime policy.
fn write_self_test_ecosystem_fixtures(directory: &Path, clean: &[Value]) -> Result<(), String> {
    let mut telemetry = clean.to_vec();
    telemetry.push(fixture_component(
        "opentelemetry",
        "0.27.0",
        "pkg:cargo/opentelemetry@0.27.0",
        None,
    ));
    write_json_fixture(
        directory,
        "telemetry.json",
        &fixture_document(&telemetry, "1.5"),
    )?;

    let mut npm = clean.to_vec();
    npm.push(fixture_component(
        "left-pad",
        "1.3.0",
        "pkg:npm/left-pad@1.3.0",
        None,
    ));
    write_json_fixture(directory, "npm.json", &fixture_document(&npm, "1.5"))?;

    let mut scoped_npm = clean.to_vec();
    scoped_npm.push(fixture_component(
        "@posthog/node",
        "4.2.0",
        "pkg:npm/%40posthog/node@4.2.0",
        None,
    ));
    write_json_fixture(
        directory,
        "npm-scoped.json",
        &fixture_document(&scoped_npm, "1.5"),
    )?;

    let mut pypi = clean.to_vec();
    pypi.push(fixture_component(
        "requests",
        "2.32.3",
        "pkg:pypi/requests@2.32.3",
        None,
    ));
    write_json_fixture(directory, "pypi.json", &fixture_document(&pypi, "1.5"))?;

    let mut python_runtime = clean.to_vec();
    python_runtime.push(fixture_component(
        "python3.12",
        "3.12.4",
        "pkg:generic/python3.12@3.12.4",
        None,
    ));
    write_json_fixture(
        directory,
        "runtime.json",
        &fixture_document(&python_runtime, "1.5"),
    )?;

    let mut node_runtime = clean.to_vec();
    node_runtime.push(fixture_component(
        "node20",
        "20.11.0",
        "pkg:generic/node20@20.11.0",
        None,
    ));
    write_json_fixture(
        directory,
        "node-runtime.json",
        &fixture_document(&node_runtime, "1.5"),
    )
}

/// Writes the self-test fixtures that exercise structural and naming policy.
fn write_self_test_structural_fixtures(directory: &Path, clean: &[Value]) -> Result<(), String> {
    write_json_fixture(
        directory,
        "no-purl.json",
        &fixture_document(
            &[json!({"type": "library", "name": "mystery", "version": "1.0.0"})],
            "1.5",
        ),
    )?;
    write_json_fixture(directory, "empty.json", &fixture_document(&[], "1.5"))?;

    let mut name_purl_mismatch = clean.to_vec();
    name_purl_mismatch.push(fixture_component(
        "metrics-helper",
        "1.0.0",
        "pkg:cargo/opentelemetry@0.27.0",
        None,
    ));
    write_json_fixture(
        directory,
        "name-purl-mismatch.json",
        &fixture_document(&name_purl_mismatch, "1.5"),
    )?;

    let mut renamed = clean.to_vec();
    renamed.push(fixture_component(
        "renamed-crate",
        "1.0.0",
        "pkg:cargo/serde@1.0.210",
        None,
    ));
    write_json_fixture(
        directory,
        "renamed.json",
        &fixture_document(&renamed, "1.5"),
    )?;

    let mut nested_telemetry = clean.to_vec();
    nested_telemetry.push(fixture_component(
        "shim",
        "0.1.0",
        "pkg:cargo/shim@0.1.0",
        Some(vec![fixture_component(
            "opentelemetry",
            "0.27.0",
            "pkg:cargo/opentelemetry@0.27.0",
            None,
        )]),
    ));
    write_json_fixture(
        directory,
        "nested-telemetry.json",
        &fixture_document(&nested_telemetry, "1.5"),
    )?;

    let mut nested_malformed = clean.to_vec();
    nested_malformed.push(fixture_component(
        "shim",
        "0.1.0",
        "pkg:cargo/shim@0.1.0",
        Some(vec![
            json!({"type": "library", "name": "mystery", "version": "1.0.0"}),
        ]),
    ));
    write_json_fixture(
        directory,
        "nested-malformed.json",
        &fixture_document(&nested_malformed, "1.5"),
    )?;

    write_json_fixture(directory, "spec-9.9.json", &fixture_document(clean, "9.9"))?;
    write_json_fixture(directory, "spec-1.4.json", &fixture_document(clean, "1.4"))?;
    write_json_fixture(directory, "spec-1.6.json", &fixture_document(clean, "1.6"))?;
    fs::write(directory.join("invalid.json"), "{ this is not json ")
        .map_err(|error| format!("cannot write invalid.json: {error}"))?;
    Ok(())
}

/// Writes one pretty-printed JSON fixture.
fn write_json_fixture(directory: &Path, name: &str, value: &Value) -> Result<(), String> {
    let rendered = serde_json::to_vec_pretty(value)
        .map_err(|error| format!("cannot serialize {name}: {error}"))?;
    fs::write(directory.join(name), rendered)
        .map_err(|error| format!("cannot write {name}: {error}"))
}

/// Builds the default application component for self-test documents.
fn fixture_application() -> Value {
    json!({
        "bom-ref": "pkg:cargo/hermes@0.1.0",
        "type": "application",
        "name": "hermes",
        "version": "0.1.0",
        "purl": "pkg:cargo/hermes@0.1.0"
    })
}

/// Builds a complete self-test CycloneDX document.
fn fixture_document(components: &[Value], spec_version: &str) -> Value {
    let application = fixture_application();
    json!({
        "bomFormat": "CycloneDX",
        "specVersion": spec_version,
        "version": 1,
        "metadata": {"component": application},
        "components": components
    })
}

/// Builds one self-test component entry, optionally with nested components.
fn fixture_component(name: &str, version: &str, purl: &str, nested: Option<Vec<Value>>) -> Value {
    let mut component = json!({
        "type": "library",
        "name": name,
        "version": version,
        "purl": purl
    });
    if let Some(children) = nested {
        component["components"] = Value::Array(children);
    }
    component
}

/// Builds the three-component clean self-test baseline.
fn fixture_clean_components() -> Vec<Value> {
    vec![
        json!({
            "type": "library",
            "name": "async-trait",
            "version": "0.1.89",
            "purl": "pkg:cargo/async-trait@0.1.89"
        }),
        json!({
            "type": "library",
            "name": "unicode-segmentation",
            "version": "1.12.0",
            "purl": "pkg:cargo/unicode-segmentation@1.12.0"
        }),
        json!({
            "type": "library",
            "name": "tracing",
            "version": "0.1.41",
            "purl": "pkg:cargo/tracing@0.1.41"
        }),
    ]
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
    fn rejects_non_string_and_control_character_package_fields() {
        let non_string_license = r#"{
  "packages": [
    {"id": "root", "name": "hermes", "version": "0.1.0", "license": 42, "targets": [{"kind": ["bin"], "name": "hermes"}]}
  ],
  "resolve": {"nodes": [{"id": "root", "deps": []}]}
}"#;
        assert_eq!(
            expect_error(non_string_license, LOCK_BASE, MANIFEST, TOOLCHAIN),
            "metadata.json has a non-string license field for package root"
        );
        let non_string_source = r#"{
  "packages": [
    {"id": "root", "name": "hermes", "version": "0.1.0", "source": [], "targets": [{"kind": ["bin"], "name": "hermes"}]}
  ],
  "resolve": {"nodes": [{"id": "root", "deps": []}]}
}"#;
        assert_eq!(
            expect_error(non_string_source, LOCK_BASE, MANIFEST, TOOLCHAIN),
            "metadata.json has a non-string source field for package root"
        );
        let control_character_name = r#"{
  "packages": [
    {"id": "root", "name": "her\rmes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
  ],
  "resolve": {"nodes": [{"id": "root", "deps": []}]}
}"#;
        assert_eq!(
            expect_error(control_character_name, LOCK_BASE, MANIFEST, TOOLCHAIN),
            "metadata.json has a control character in the name field for package root"
        );
        let control_character_authors = r#"{
  "packages": [
    {"id": "root", "name": "hermes", "version": "0.1.0", "authors": ["Evil\r\nAuthor"], "targets": [{"kind": ["bin"], "name": "hermes"}]}
  ],
  "resolve": {"nodes": [{"id": "root", "deps": []}]}
}"#;
        assert_eq!(
            expect_error(control_character_authors, LOCK_BASE, MANIFEST, TOOLCHAIN),
            "metadata.json has a control character in the authors field for package root"
        );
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

    fn verified(document: &Value) -> Result<VerificationSummary, String> {
        verify_sbom_text(&document.to_string())
    }

    fn assert_rejected(document: &Value) {
        assert!(
            verified(document).is_err(),
            "expected the SBOM to be rejected"
        );
    }

    #[test]
    fn verify_sbom_accepts_a_clean_document() {
        let document = fixture_document(&fixture_clean_components(), "1.5");
        match verified(&document) {
            Ok(summary) => {
                assert_eq!(summary.components, 3);
                assert_eq!(summary.purl_types.get("cargo"), Some(&3));
            }
            Err(error) => panic!("expected a clean SBOM to pass: {error}"),
        }
    }

    #[test]
    fn verify_sbom_rejects_denylisted_telemetry_packages() {
        let mut components = fixture_clean_components();
        components.push(fixture_component(
            "opentelemetry",
            "0.27.0",
            "pkg:cargo/opentelemetry@0.27.0",
            None,
        ));
        assert_rejected(&fixture_document(&components, "1.5"));
    }

    #[test]
    fn verify_sbom_rejects_npm_and_scoped_npm_packages() {
        let mut npm = fixture_clean_components();
        npm.push(fixture_component(
            "left-pad",
            "1.3.0",
            "pkg:npm/left-pad@1.3.0",
            None,
        ));
        assert_rejected(&fixture_document(&npm, "1.5"));

        let mut scoped = fixture_clean_components();
        scoped.push(fixture_component(
            "@posthog/node",
            "4.2.0",
            "pkg:npm/%40posthog/node@4.2.0",
            None,
        ));
        assert_rejected(&fixture_document(&scoped, "1.5"));
    }

    #[test]
    fn verify_sbom_rejects_pypi_packages() {
        let mut components = fixture_clean_components();
        components.push(fixture_component(
            "requests",
            "2.32.3",
            "pkg:pypi/requests@2.32.3",
            None,
        ));
        assert_rejected(&fixture_document(&components, "1.5"));
    }

    #[test]
    fn verify_sbom_rejects_python_and_node_runtime_components() {
        let mut python = fixture_clean_components();
        python.push(fixture_component(
            "python3.12",
            "3.12.4",
            "pkg:cargo/python3.12@3.12.4",
            None,
        ));
        assert_rejected(&fixture_document(&python, "1.5"));

        let mut node = fixture_clean_components();
        node.push(fixture_component(
            "node20",
            "20.11.0",
            "pkg:cargo/node20@20.11.0",
            None,
        ));
        assert_rejected(&fixture_document(&node, "1.5"));
    }

    #[test]
    fn verify_sbom_rejects_purl_less_and_empty_component_sets() {
        assert_rejected(&fixture_document(
            &[json!({"type": "library", "name": "mystery", "version": "1.0.0"})],
            "1.5",
        ));
        assert_rejected(&fixture_document(&[], "1.5"));
    }

    #[test]
    fn verify_sbom_rejects_invalid_json_and_missing_files() {
        assert!(
            verify_sbom_text("{ this is not json ").is_err(),
            "expected invalid JSON to be rejected"
        );
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let missing = std::env::temp_dir().join(format!(
            "hermes-xtask-sbom-missing-{}-{unique}.json",
            std::process::id()
        ));
        assert!(
            verify_sbom_path(&missing).is_err(),
            "expected a missing file to be rejected"
        );
    }

    #[test]
    fn verify_sbom_rejects_renamed_purls_and_name_mismatches() {
        let mut telemetry = fixture_clean_components();
        telemetry.push(fixture_component(
            "metrics-helper",
            "1.0.0",
            "pkg:cargo/opentelemetry@0.27.0",
            None,
        ));
        assert_rejected(&fixture_document(&telemetry, "1.5"));

        let mut renamed = fixture_clean_components();
        renamed.push(fixture_component(
            "renamed-crate",
            "1.0.0",
            "pkg:cargo/serde@1.0.210",
            None,
        ));
        assert_rejected(&fixture_document(&renamed, "1.5"));
    }

    #[test]
    fn verify_sbom_rejects_nested_telemetry_and_nested_malformed_entries() {
        let mut telemetry = fixture_clean_components();
        telemetry.push(fixture_component(
            "shim",
            "0.1.0",
            "pkg:cargo/shim@0.1.0",
            Some(vec![fixture_component(
                "opentelemetry",
                "0.27.0",
                "pkg:cargo/opentelemetry@0.27.0",
                None,
            )]),
        ));
        assert_rejected(&fixture_document(&telemetry, "1.5"));

        let mut malformed = fixture_clean_components();
        malformed.push(fixture_component(
            "shim",
            "0.1.0",
            "pkg:cargo/shim@0.1.0",
            Some(vec![
                json!({"type": "library", "name": "mystery", "version": "1.0.0"}),
            ]),
        ));
        assert_rejected(&fixture_document(&malformed, "1.5"));
    }

    #[test]
    fn verify_sbom_rejects_unsupported_spec_versions_and_accepts_1_6() {
        for version in ["9.9", "1.4"] {
            match verified(&fixture_document(&fixture_clean_components(), version)) {
                Ok(_) => panic!("expected specVersion {version} to be rejected"),
                Err(error) => assert!(error.contains("unsupported specVersion")),
            }
        }
        match verified(&fixture_document(&fixture_clean_components(), "1.6")) {
            Ok(summary) => assert_eq!(summary.components, 3),
            Err(error) => panic!("expected specVersion 1.6 to pass: {error}"),
        }
    }

    #[test]
    fn verify_sbom_decodes_percent_escaped_purl_segments() {
        let mut components = fixture_clean_components();
        components.push(fixture_component(
            "%6Fpentelemetry",
            "0.27.0",
            "pkg:cargo/%6Fpentelemetry@0.27.0",
            None,
        ));
        match verified(&fixture_document(&components, "1.5")) {
            Ok(_) => panic!("expected the decoded telemetry package to be rejected"),
            Err(error) => assert!(error.contains("banned telemetry SDK component present")),
        }
        assert_eq!(percent_decode("%E4%B8%AD"), "中");
        assert_eq!(percent_decode("a%ZZb"), "a%ZZb");
        assert_eq!(percent_decode("x%2fy"), "x/y");
    }
}
