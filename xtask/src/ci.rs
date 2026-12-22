//! CI helper subcommands for the repository's GitHub workflows.
//!
//! The workflows run no Python: every former inline workflow script —
//! workspace manifest reads, release manifest hashing, draft release
//! verification, sync-state parsing, and docs-site validation — lives
//! here as a fail-closed subcommand. Inputs are validated strictly
//! and every problem aborts the step; the draft-asset verification
//! additionally reports a retryable status (process exit code 10)
//! while GitHub finishes processing an upload, mirroring the polling
//! contract of the release workflow.
//!
//! Deterministic behavior only: sorted listings, fixed key order in
//! rendered JSON, no wall-clock reads, and no environment capture
//! beyond explicit command-line arguments.

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::sbom::{Node, quoted_value, sha256_hex, workspace_package_field};

/// The failure modes of the CI helper subcommands.
pub(crate) enum CiError {
    /// Help was requested at a position where an option token is valid.
    Help,
    /// Command-line misuse: prints the failure and usage guidance.
    Usage(String),
    /// Fail-closed error: the workflow step must abort.
    Fatal(String),
    /// Retryable state: uploaded draft release assets are not yet
    /// consistent; the caller re-reads the release (exit status 10).
    Retryable(String),
}

/// Executes a CI helper subcommand with its raw option tokens.
pub(crate) fn run(subcommand: &str, tokens: &[String]) -> Result<(), CiError> {
    match subcommand {
        "workspace-version" => run_workspace_version(&parse_workspace_version_args(tokens)?),
        "release-manifest" => run_release_manifest(&parse_release_manifest_args(tokens)?),
        "release-id" => run_release_id(&parse_release_id_args(tokens)?),
        "verify-draft-assets" => run_verify_draft_assets(&parse_verify_draft_assets_args(tokens)?),
        "parse-sync-state" => run_parse_sync_state(&parse_sync_state_args(tokens)?),
        "docs-check" => run_docs_check(&parse_docs_check_args(tokens)?),
        other => Err(CiError::Usage(format!("unknown subcommand `{other}`"))),
    }
}

/// Consumes a flag value: either the `--flag=value` inline form or the
/// next token, which must not itself look like an option.
fn take_value(
    flag: &str,
    inline_value: Option<&str>,
    tokens: &[String],
    index: &mut usize,
) -> Result<String, CiError> {
    if let Some(value) = inline_value {
        return Ok(value.to_owned());
    }
    let Some(value) = tokens.get(*index) else {
        return Err(CiError::Usage(format!("option `{flag}` requires a value")));
    };
    if value.starts_with('-') && value.as_str() != "-" {
        return Err(CiError::Usage(format!("option `{flag}` requires a value")));
    }
    *index += 1;
    Ok(value.clone())
}

/// Consumes one value for a flag that may be supplied only once.
fn take_unique_value(
    seen: &mut HashSet<String>,
    flag: &str,
    inline_value: Option<&str>,
    tokens: &[String],
    index: &mut usize,
) -> Result<String, CiError> {
    if !seen.insert(flag.to_owned()) {
        return Err(CiError::Usage(format!(
            "option `{flag}` may only be specified once"
        )));
    }
    take_value(flag, inline_value, tokens, index)
}

/// Parses a valueless flag, rejecting `--flag=value` forms.
fn take_unique_flag(
    seen: &mut HashSet<String>,
    flag: &str,
    inline_value: Option<&str>,
) -> Result<bool, CiError> {
    if !seen.insert(flag.to_owned()) {
        return Err(CiError::Usage(format!(
            "option `{flag}` may only be specified once"
        )));
    }
    if inline_value.is_some() {
        return Err(CiError::Usage(format!(
            "option `{flag}` does not take a value"
        )));
    }
    Ok(true)
}

/// Reads a path argument, or standard input when the argument is `-`.
fn read_input(argument: &str) -> Result<String, CiError> {
    if argument == "-" {
        let mut buffer = String::new();
        std::io::stdin()
            .read_to_string(&mut buffer)
            .map_err(|error| CiError::Fatal(format!("cannot read standard input: {error}")))?;
        return Ok(buffer);
    }
    fs::read_to_string(argument)
        .map_err(|error| CiError::Fatal(format!("cannot read {argument}: {error}")))
}

/// Reads a file as UTF-8 text, failing closed with the path named.
fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|error| format!("cannot read {}: {error}", path.display()))
}

/// Size in bytes, following symlinks; unreadable paths fail closed.
fn file_size(path: &Path) -> Result<u64, String> {
    fs::metadata(path)
        .map(|metadata| metadata.len())
        .map_err(|error| format!("cannot stat {}: {error}", path.display()))
}

// ----- workspace-version -------------------------------------------------

/// Fully parsed `workspace-version` invocation.
struct WorkspaceVersionCommand {
    /// Path of the workspace manifest.
    manifest: PathBuf,
    /// `[workspace.package]` key to read.
    field: String,
}

/// Parses the `workspace-version` subcommand options.
fn parse_workspace_version_args(tokens: &[String]) -> Result<WorkspaceVersionCommand, CiError> {
    let mut manifest = PathBuf::from("Cargo.toml");
    let mut field = String::from("version");
    let mut seen = HashSet::new();
    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        if matches!(flag, "--help" | "-h") && inline_value.is_none() {
            return Err(CiError::Help);
        }
        match flag {
            "--manifest" => {
                manifest = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--field" => {
                field = take_unique_value(&mut seen, flag, inline_value, tokens, &mut index)?;
            }
            _ => return Err(CiError::Usage(format!("unrecognized argument `{token}`"))),
        }
    }
    Ok(WorkspaceVersionCommand { manifest, field })
}

/// Reads one `[workspace.package]` field of the workspace manifest and
/// prints it on standard output.
fn run_workspace_version(command: &WorkspaceVersionCommand) -> Result<(), CiError> {
    let manifest = read_text(&command.manifest).map_err(CiError::Fatal)?;
    let value = workspace_package_field(&manifest, &command.field, &command.manifest)
        .map_err(CiError::Fatal)?;
    println!("{value}");
    Ok(())
}

// ----- release-manifest --------------------------------------------------

/// Asset count of a verified dry-run tree: twelve primary artifacts
/// (four targets times archive, SBOM, and checksums) plus the aggregate
/// checksum file. `workflow_dispatch` dry-runs produce no signature
/// bundles.
const DRY_RUN_ASSET_COUNT: usize = 13;
/// Asset count of a verified tag-push tree: thirteen primary artifacts plus
/// thirteen Sigstore signature bundles (13 + 13 = 26). The manifest excludes
/// itself from `assets` and is uploaded separately as the 27th release file.
const RELEASE_ASSET_COUNT: usize = 26;
/// File name of the release manifest inside the dist directory.
const MANIFEST_NAME: &str = "RELEASE-MANIFEST.json";

/// Fully parsed `release-manifest` invocation.
struct ReleaseManifestCommand {
    /// Directory holding the release assets.
    dist: PathBuf,
    /// Release tag recorded in the manifest.
    tag: String,
    /// Release commit recorded in the manifest.
    commit: String,
    /// Path the manifest is written to.
    output: PathBuf,
    /// Reproducible build timestamp recorded in the manifest.
    source_date_epoch: u64,
    /// Whether to expect the unsigned dry-run asset set.
    dry_run: bool,
}

/// Parses the `release-manifest` subcommand options.
fn parse_release_manifest_args(tokens: &[String]) -> Result<ReleaseManifestCommand, CiError> {
    let mut dist: Option<PathBuf> = None;
    let mut tag: Option<String> = None;
    let mut commit: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut source_date_epoch: Option<u64> = None;
    let mut dry_run = false;
    let mut seen = HashSet::new();
    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        if matches!(flag, "--help" | "-h") && inline_value.is_none() {
            return Err(CiError::Help);
        }
        match flag {
            "--dist" => {
                dist = Some(PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--tag" => {
                tag = Some(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--commit" => {
                commit = Some(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--output" => {
                output = Some(PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--source-date-epoch" => {
                let raw = take_unique_value(&mut seen, flag, inline_value, tokens, &mut index)?;
                source_date_epoch = Some(raw.parse().map_err(|_| {
                    CiError::Usage(format!(
                        "option `--source-date-epoch` requires a Unix timestamp, got '{raw}'"
                    ))
                })?);
            }
            "--dry-run" => dry_run = take_unique_flag(&mut seen, flag, inline_value)?,
            _ => return Err(CiError::Usage(format!("unrecognized argument `{token}`"))),
        }
    }
    let Some(dist) = dist else {
        return Err(CiError::Usage(
            "missing required option `--dist`".to_owned(),
        ));
    };
    let Some(tag) = tag else {
        return Err(CiError::Usage("missing required option `--tag`".to_owned()));
    };
    let Some(commit) = commit else {
        return Err(CiError::Usage(
            "missing required option `--commit`".to_owned(),
        ));
    };
    let Some(output) = output else {
        return Err(CiError::Usage(
            "missing required option `--output`".to_owned(),
        ));
    };
    let Some(source_date_epoch) = source_date_epoch else {
        return Err(CiError::Usage(
            "missing required option `--source-date-epoch`".to_owned(),
        ));
    };
    Ok(ReleaseManifestCommand {
        dist,
        tag,
        commit,
        output,
        source_date_epoch,
        dry_run,
    })
}

/// One hashed release asset.
struct AssetRecord {
    /// File name inside the dist directory.
    name: String,
    /// Lowercase SHA-256 of the file bytes.
    sha256: String,
    /// File size in bytes.
    bytes: u64,
}

/// Hashes the dist release assets and writes the deterministic release
/// manifest.
fn run_release_manifest(command: &ReleaseManifestCommand) -> Result<(), CiError> {
    if command.tag.is_empty() || command.commit.is_empty() {
        return Err(CiError::Fatal(
            "release tag and commit must not be empty".to_owned(),
        ));
    }
    let (rendered, assets) = build_release_manifest(command)?;
    fs::write(&command.output, rendered.as_bytes()).map_err(|error| {
        CiError::Fatal(format!(
            "cannot write {}: {error}",
            command.output.display()
        ))
    })?;
    println!(
        "wrote {}: {} release assets",
        command.output.display(),
        assets
    );
    Ok(())
}

/// Builds the rendered manifest and its asset count, enforcing the
/// exact asset set of the release event.
fn build_release_manifest(command: &ReleaseManifestCommand) -> Result<(String, usize), CiError> {
    let expected = if command.dry_run {
        DRY_RUN_ASSET_COUNT
    } else {
        RELEASE_ASSET_COUNT
    };
    let files = dist_files(&command.dist, &command.output)?;
    if files.len() != expected {
        return Err(CiError::Fatal(format!(
            "expected {expected} release assets, found {}",
            files.len()
        )));
    }
    let mut assets: Vec<AssetRecord> = Vec::new();
    for (name, path) in files {
        let bytes = fs::read(&path)
            .map_err(|error| CiError::Fatal(format!("cannot read {}: {error}", path.display())))?;
        let size = u64::try_from(bytes.len())
            .map_err(|_| CiError::Fatal(format!("{} is too large to record", path.display())))?;
        assets.push(AssetRecord {
            name,
            sha256: sha256_hex(&bytes),
            bytes: size,
        });
    }
    let rendered = render_release_manifest(
        &command.tag,
        &command.commit,
        command.source_date_epoch,
        &assets,
    );
    Ok((rendered, assets.len()))
}

/// Renders the manifest document: the same two-space-indented,
/// insertion-ordered JSON the release pipeline has always published.
fn render_release_manifest(
    tag: &str,
    commit: &str,
    source_date_epoch: u64,
    assets: &[AssetRecord],
) -> String {
    let nodes: Vec<Node> = assets
        .iter()
        .map(|asset| {
            Node::Object(vec![
                ("name", Node::Str(asset.name.clone())),
                ("sha256", Node::Str(asset.sha256.clone())),
                ("bytes", Node::Int(asset.bytes)),
            ])
        })
        .collect();
    let document = Node::Object(vec![
        ("tag", Node::Str(tag.to_owned())),
        ("commit_sha", Node::Str(commit.to_owned())),
        ("source_date_epoch", Node::Int(source_date_epoch)),
        ("assets", Node::Array(nodes)),
    ]);
    let mut rendered = String::new();
    document.render(0, &mut rendered);
    rendered.push('\n');
    rendered
}

/// Lists the plain files of `dist` in sorted name order, skipping the
/// output manifest itself so re-running the subcommand is idempotent.
fn dist_files(dist: &Path, output: &Path) -> Result<Vec<(String, PathBuf)>, CiError> {
    let entries = fs::read_dir(dist)
        .map_err(|error| CiError::Fatal(format!("cannot list {}: {error}", dist.display())))?;
    let output_resolved = fs::canonicalize(output).ok();
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = entry
            .map_err(|error| CiError::Fatal(format!("cannot list {}: {error}", dist.display())))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if output_resolved
            .as_ref()
            .is_some_and(|wanted| fs::canonicalize(&path).is_ok_and(|found| found == *wanted))
        {
            continue;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            return Err(CiError::Fatal(format!(
                "dist contains a non-UTF-8 file name: {}",
                path.display()
            )));
        };
        files.push((name.to_owned(), path));
    }
    files.sort();
    Ok(files)
}

// ----- release-id --------------------------------------------------------

/// Fully parsed `release-id` invocation.
struct ReleaseIdCommand {
    /// Releases listing path, or `-` for standard input.
    input: String,
    /// Release tag to resolve.
    tag: String,
}

/// Parses the `release-id` subcommand options.
fn parse_release_id_args(tokens: &[String]) -> Result<ReleaseIdCommand, CiError> {
    let mut input: Option<String> = None;
    let mut tag: Option<String> = None;
    let mut seen = HashSet::new();
    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        if matches!(flag, "--help" | "-h") && inline_value.is_none() {
            return Err(CiError::Help);
        }
        match flag {
            "--input" => {
                input = Some(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--tag" => {
                tag = Some(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            _ => return Err(CiError::Usage(format!("unrecognized argument `{token}`"))),
        }
    }
    let Some(input) = input else {
        return Err(CiError::Usage(
            "missing required option `--input`".to_owned(),
        ));
    };
    let Some(tag) = tag else {
        return Err(CiError::Usage("missing required option `--tag`".to_owned()));
    };
    Ok(ReleaseIdCommand { input, tag })
}

/// Resolves the numeric id of the single draft release for the tag and
/// prints it on standard output.
fn run_release_id(command: &ReleaseIdCommand) -> Result<(), CiError> {
    let text = read_input(&command.input)?;
    let id = draft_release_id(&text, &command.tag).map_err(CiError::Fatal)?;
    println!("{id}");
    Ok(())
}

/// Extracts the id of the exactly one draft release for `tag` from a
/// releases listing (an array, or a single release object).
fn draft_release_id(text: &str, tag: &str) -> Result<u64, String> {
    let document: Value = serde_json::from_str(text)
        .map_err(|error| format!("cannot parse the releases document: {error}"))?;
    let releases: Vec<&Value> = match &document {
        Value::Array(items) => items.iter().collect(),
        single @ Value::Object(_) => vec![single],
        _ => {
            return Err(
                "the releases document is neither an array nor a release object".to_owned(),
            );
        }
    };
    let mut matches: Vec<&Value> = Vec::new();
    for (position, release) in releases.iter().enumerate() {
        let Some(object) = release.as_object() else {
            return Err(format!("release entry {position} is not a JSON object"));
        };
        if object.get("tag_name").and_then(Value::as_str) == Some(tag)
            && object.get("draft") == Some(&Value::Bool(true))
        {
            matches.push(release);
        }
    }
    if matches.len() != 1 {
        return Err(format!(
            "expected exactly one draft release for {tag}, found {}",
            matches.len()
        ));
    }
    let release = matches[0];
    release
        .get("id")
        .and_then(Value::as_u64)
        .filter(|id| *id > 0)
        .ok_or_else(|| "draft release has no valid numeric ID".to_owned())
}

// ----- verify-draft-assets ----------------------------------------------

/// Fully parsed `verify-draft-assets` invocation.
struct VerifyDraftAssetsCommand {
    /// Release read-back path, or `-` for standard input.
    assets_json: String,
    /// Directory holding the release manifest.
    dist: PathBuf,
    /// Release tag the manifest must record.
    tag: String,
    /// Release commit the manifest must record.
    commit: String,
    /// Numeric id of the resolved draft release.
    release_id: u64,
}

/// Parses the `verify-draft-assets` subcommand options.
fn parse_verify_draft_assets_args(tokens: &[String]) -> Result<VerifyDraftAssetsCommand, CiError> {
    let mut assets_json: Option<String> = None;
    let mut dist: Option<PathBuf> = None;
    let mut tag: Option<String> = None;
    let mut commit: Option<String> = None;
    let mut release_id: Option<u64> = None;
    let mut seen = HashSet::new();
    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        if matches!(flag, "--help" | "-h") && inline_value.is_none() {
            return Err(CiError::Help);
        }
        match flag {
            "--assets-json" => {
                assets_json = Some(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--dist" => {
                dist = Some(PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--tag" => {
                tag = Some(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--commit" => {
                commit = Some(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--release-id" => {
                let raw = take_unique_value(&mut seen, flag, inline_value, tokens, &mut index)?;
                release_id = Some(raw.parse().map_err(|_| {
                    CiError::Usage(format!(
                        "option `--release-id` requires a numeric release id, got '{raw}'"
                    ))
                })?);
            }
            _ => return Err(CiError::Usage(format!("unrecognized argument `{token}`"))),
        }
    }
    let Some(assets_json) = assets_json else {
        return Err(CiError::Usage(
            "missing required option `--assets-json`".to_owned(),
        ));
    };
    let Some(dist) = dist else {
        return Err(CiError::Usage(
            "missing required option `--dist`".to_owned(),
        ));
    };
    let Some(tag) = tag else {
        return Err(CiError::Usage("missing required option `--tag`".to_owned()));
    };
    let Some(commit) = commit else {
        return Err(CiError::Usage(
            "missing required option `--commit`".to_owned(),
        ));
    };
    let Some(release_id) = release_id else {
        return Err(CiError::Usage(
            "missing required option `--release-id`".to_owned(),
        ));
    };
    Ok(VerifyDraftAssetsCommand {
        assets_json,
        dist,
        tag,
        commit,
        release_id,
    })
}

/// Run coordinates the manifest and the draft read-back must agree on.
struct DraftCoordinates {
    /// Release tag.
    tag: String,
    /// Release commit.
    commit: String,
    /// Numeric id of the resolved draft release.
    release_id: u64,
}

/// One expected asset: local name, SHA-256, and size in bytes.
struct ExpectedAsset {
    /// File name of the asset.
    name: String,
    /// Lowercase SHA-256 of the local bytes.
    sha256: String,
    /// Local size in bytes.
    bytes: u64,
}

/// Verifies the uploaded assets of a draft GitHub release against the
/// local release manifest, printing the verified count.
fn run_verify_draft_assets(command: &VerifyDraftAssetsCommand) -> Result<(), CiError> {
    let manifest_path = command.dist.join(MANIFEST_NAME);
    let manifest_text = read_text(&manifest_path).map_err(CiError::Fatal)?;
    let release_text = read_input(&command.assets_json)?;
    let coordinates = DraftCoordinates {
        tag: command.tag.clone(),
        commit: command.commit.clone(),
        release_id: command.release_id,
    };
    let verified = verify_draft_assets(&manifest_text, &release_text, &coordinates)?;
    println!("Verified {verified} draft assets against the manifest.");
    Ok(())
}

/// Checks that the release read-back matches the manifest: the
/// manifest records this run's coordinates, the read-back names the
/// resolved draft, and every expected asset is uploaded with the
/// exact size and digest. Missing or pending assets are retryable;
/// anything else fails closed.
fn verify_draft_assets(
    manifest_text: &str,
    release_text: &str,
    coordinates: &DraftCoordinates,
) -> Result<usize, CiError> {
    let manifest: Value = serde_json::from_str(manifest_text)
        .map_err(|error| CiError::Fatal(format!("cannot parse the release manifest: {error}")))?;
    let Some(manifest_object) = manifest.as_object() else {
        return Err(CiError::Fatal(
            "the release manifest is not a JSON object".to_owned(),
        ));
    };
    let tag = manifest_object.get("tag").and_then(Value::as_str);
    let commit = manifest_object.get("commit_sha").and_then(Value::as_str);
    if tag != Some(coordinates.tag.as_str()) || commit != Some(coordinates.commit.as_str()) {
        return Err(CiError::Fatal(
            "manifest release coordinates do not match this run".to_owned(),
        ));
    }
    let mut expected = parse_expected_assets(&manifest)?;
    upsert_expected(
        &mut expected,
        ExpectedAsset {
            name: MANIFEST_NAME.to_owned(),
            sha256: sha256_hex(manifest_text.as_bytes()),
            bytes: u64::try_from(manifest_text.len()).map_err(|_| {
                CiError::Fatal("the release manifest is too large to hash".to_owned())
            })?,
        },
    );

    let release: Value = serde_json::from_str(release_text)
        .map_err(|error| CiError::Fatal(format!("cannot parse the release read-back: {error}")))?;
    let Some(release_object) = release.as_object() else {
        return Err(CiError::Fatal(
            "the release read-back is not a JSON object".to_owned(),
        ));
    };
    let release_id = release_object.get("id").and_then(Value::as_u64);
    let release_tag = release_object.get("tag_name").and_then(Value::as_str);
    let is_draft = release_object.get("draft") == Some(&Value::Bool(true));
    if release_id != Some(coordinates.release_id)
        || release_tag != Some(coordinates.tag.as_str())
        || !is_draft
    {
        return Err(CiError::Fatal(
            "release read-back does not match the resolved draft; draft remains unpublished"
                .to_owned(),
        ));
    }
    let Some(assets) = release_object.get("assets").and_then(Value::as_array) else {
        return Err(CiError::Fatal(
            "release read-back has no asset list; draft remains unpublished".to_owned(),
        ));
    };
    let actual = collect_actual_assets(assets)?;

    if assets.len() != expected.len() || !names_cover(&actual, &expected) {
        return Err(CiError::Retryable(
            "release asset names or count do not yet match the manifest".to_owned(),
        ));
    }
    let missing_digests: Vec<&str> = expected
        .iter()
        .filter(|asset| {
            actual.iter().any(|(name, value)| {
                *name == asset.name
                    && value
                        .get("digest")
                        .and_then(Value::as_str)
                        .is_none_or(str::is_empty)
            })
        })
        .map(|asset| asset.name.as_str())
        .collect();
    if !missing_digests.is_empty() {
        return Err(CiError::Retryable(format!(
            "release asset digests are not yet available: {}",
            missing_digests.join(", ")
        )));
    }
    check_asset_parity(&actual, &expected)?;
    Ok(expected.len())
}

/// Parses the manifest's `assets` array into expected assets.
fn parse_expected_assets(manifest: &Value) -> Result<Vec<ExpectedAsset>, CiError> {
    let Some(assets) = manifest.get("assets").and_then(Value::as_array) else {
        return Err(CiError::Fatal(
            "the release manifest has no asset list".to_owned(),
        ));
    };
    let mut expected: Vec<ExpectedAsset> = Vec::new();
    for asset in assets {
        let Some(object) = asset.as_object() else {
            return Err(CiError::Fatal(
                "the release manifest has a non-object asset entry".to_owned(),
            ));
        };
        let name = object.get("name").and_then(Value::as_str);
        let sha256 = object.get("sha256").and_then(Value::as_str);
        let bytes = object.get("bytes").and_then(Value::as_u64);
        match (name, sha256, bytes) {
            (Some(name), Some(sha256), Some(bytes)) if !name.is_empty() => {
                upsert_expected(
                    &mut expected,
                    ExpectedAsset {
                        name: name.to_owned(),
                        sha256: sha256.to_owned(),
                        bytes,
                    },
                );
            }
            _ => {
                return Err(CiError::Fatal(
                    "the release manifest has an incomplete asset entry".to_owned(),
                ));
            }
        }
    }
    Ok(expected)
}

/// Inserts an expected asset under dict semantics: an existing name is
/// overwritten in place, a new name is appended.
fn upsert_expected(expected: &mut Vec<ExpectedAsset>, asset: ExpectedAsset) {
    if let Some(existing) = expected
        .iter_mut()
        .find(|candidate| candidate.name == asset.name)
    {
        *existing = asset;
    } else {
        expected.push(asset);
    }
}

/// Collects the uploaded assets by name, keeping the position of the
/// first occurrence and the value of the last one.
fn collect_actual_assets(assets: &[Value]) -> Result<Vec<(String, &Value)>, CiError> {
    let mut actual: Vec<(String, &Value)> = Vec::new();
    for asset in assets {
        let Some(name) = asset.get("name").and_then(Value::as_str) else {
            return Err(CiError::Fatal(
                "release read-back has an asset without a name".to_owned(),
            ));
        };
        if let Some(existing) = actual.iter_mut().find(|(known, _)| known == name) {
            existing.1 = asset;
        } else {
            actual.push((name.to_owned(), asset));
        }
    }
    Ok(actual)
}

/// Whether every expected asset name was uploaded.
fn names_cover(actual: &[(String, &Value)], expected: &[ExpectedAsset]) -> bool {
    expected
        .iter()
        .all(|asset| actual.iter().any(|(name, _)| *name == asset.name))
}

/// Checks exact size and digest parity for every expected asset.
fn check_asset_parity(
    actual: &[(String, &Value)],
    expected: &[ExpectedAsset],
) -> Result<(), CiError> {
    for wanted in expected {
        let Some((_, uploaded)) = actual.iter().find(|(name, _)| *name == wanted.name) else {
            // Unreachable after the name coverage check; kept fail-closed.
            return Err(CiError::Retryable(
                "release asset names or count do not yet match the manifest".to_owned(),
            ));
        };
        if uploaded.get("size").and_then(Value::as_u64) != Some(wanted.bytes) {
            return Err(CiError::Fatal(format!(
                "size mismatch for {}; draft remains unpublished",
                wanted.name
            )));
        }
        let digest = format!("sha256:{}", wanted.sha256);
        if uploaded.get("digest").and_then(Value::as_str) != Some(digest.as_str()) {
            return Err(CiError::Fatal(format!(
                "digest mismatch for {}; draft remains unpublished",
                wanted.name
            )));
        }
    }
    Ok(())
}

// ----- parse-sync-state --------------------------------------------------

/// Fully parsed `parse-sync-state` invocation.
struct ParseSyncStateCommand {
    /// Path of `SYNC_STATE.toml` or the legacy `SYNC_STATE` marker.
    file: PathBuf,
}

/// Parses the `parse-sync-state` subcommand options.
fn parse_sync_state_args(tokens: &[String]) -> Result<ParseSyncStateCommand, CiError> {
    let mut file: Option<PathBuf> = None;
    let mut seen = HashSet::new();
    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        if matches!(flag, "--help" | "-h") && inline_value.is_none() {
            return Err(CiError::Help);
        }
        match flag {
            "--file" => {
                file = Some(PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            _ => return Err(CiError::Usage(format!("unrecognized argument `{token}`"))),
        }
    }
    let Some(file) = file else {
        return Err(CiError::Usage(
            "missing required option `--file`".to_owned(),
        ));
    };
    Ok(ParseSyncStateCommand { file })
}

/// Validated upstream sync state.
#[derive(Debug, PartialEq)]
struct SyncState {
    /// Upstream repository as `owner/repo`.
    upstream_repo: String,
    /// Pinned 40-hex merge-base commit.
    commit_sha: String,
    /// Upstream base branch the pin tracks.
    base_branch: String,
}

/// Reads and validates a sync state file, printing its fields as
/// `KEY=VALUE` lines on standard output.
fn run_parse_sync_state(command: &ParseSyncStateCommand) -> Result<(), CiError> {
    let state = read_sync_state(&command.file).map_err(CiError::Fatal)?;
    println!("upstream_repo={}", state.upstream_repo);
    println!("commit_sha={}", state.commit_sha);
    println!("base_branch={}", state.base_branch);
    Ok(())
}

/// Reads and validates a sync state file: the TOML form when the file
/// name ends in `.toml`, the legacy one-line marker form otherwise.
fn read_sync_state(path: &Path) -> Result<SyncState, String> {
    let text = read_text(path)?;
    if path
        .extension()
        .is_some_and(|extension| extension == "toml")
    {
        parse_sync_state_toml(&text, path)
    } else {
        parse_sync_state_legacy(&text, path)
    }
}

/// Parses the TOML sync state form at the document root: quoted
/// `upstream_repo`, `commit_sha`, and `base_branch` values, with
/// comments, blank lines, and other root keys ignored and duplicate
/// synchronization keys rejected. Table headers and malformed lines
/// fail closed so nested values can never satisfy the root fields.
fn parse_sync_state_toml(text: &str, source: &Path) -> Result<SyncState, String> {
    let mut values: HashMap<String, String> = HashMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') {
            return Err(format!(
                "{} must keep sync keys at the TOML root; table header `{trimmed}` is not supported",
                source.display()
            ));
        }
        let Some((raw_key, _)) = trimmed.split_once('=') else {
            return Err(format!(
                "{} has an unsupported line `{trimmed}`",
                source.display()
            ));
        };
        let key = raw_key.trim();
        if key.is_empty()
            || !key
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
        {
            return Err(format!(
                "{} has an unsupported key `{key}`",
                source.display()
            ));
        }
        if !matches!(key, "upstream_repo" | "commit_sha" | "base_branch") {
            continue;
        }
        let Some(value) = quoted_value(trimmed, key) else {
            return Err(format!(
                "{} records a malformed `{key}` value",
                source.display()
            ));
        };
        if values.insert(key.to_owned(), value).is_some() {
            return Err(format!(
                "{} records the key `{key}` twice",
                source.display()
            ));
        }
    }
    let repo = required_state_field(&values, "upstream_repo", source)?;
    let commit = required_state_field(&values, "commit_sha", source)?;
    let branch = required_state_field(&values, "base_branch", source)?;
    validate_sync_state(repo, commit, branch, source)
}

/// Extracts a required sync state field.
fn required_state_field(
    values: &HashMap<String, String>,
    key: &str,
    source: &Path,
) -> Result<String, String> {
    values
        .get(key)
        .cloned()
        .ok_or_else(|| format!("{} has no {key}", source.display()))
}

/// Parses the legacy one-line marker: `name owner/repo <40-hex sha>
/// base=owner/repo:branch`, ignoring comment lines and trailing
/// per-token comments.
fn parse_sync_state_legacy(text: &str, source: &Path) -> Result<SyncState, String> {
    for line in text.lines() {
        let tokens = effective_tokens(line);
        if tokens.is_empty() {
            continue;
        }
        return validate_legacy_tokens(&tokens, source);
    }
    Err(format!("{} records no sync state", source.display()))
}

/// Splits a line into whitespace-separated tokens, dropping a trailing
/// `#` comment (any token starting with `#` ends the line).
fn effective_tokens(line: &str) -> Vec<String> {
    line.split_whitespace()
        .take_while(|token| !token.starts_with('#'))
        .map(str::to_owned)
        .collect()
}

/// Validates the legacy marker fields, cross-checking the `base=`
/// repository against the recorded upstream repository.
fn validate_legacy_tokens(tokens: &[String], source: &Path) -> Result<SyncState, String> {
    if tokens.len() != 4 {
        return Err(format!(
            "{} must have 4 fields: name, repo, sha, base=repo:branch (found {})",
            source.display(),
            tokens.len()
        ));
    }
    let repo = tokens[1].as_str();
    let Some(base) = tokens[3].strip_prefix("base=") else {
        return Err(format!(
            "{} field 4 must start with base= (got '{}')",
            source.display(),
            tokens[3]
        ));
    };
    let Some((base_repo, branch)) = base.split_once(':') else {
        return Err(format!(
            "{} base= value must be repo:branch (got '{base}')",
            source.display()
        ));
    };
    if base_repo != repo {
        return Err(format!(
            "{} base= repository '{base_repo}' disagrees with upstream_repo '{repo}'",
            source.display()
        ));
    }
    validate_sync_state(
        repo.to_owned(),
        tokens[2].clone(),
        branch.to_owned(),
        source,
    )
}

/// Validates the sync state fields: an `owner/repo` slug, a 40-hex
/// lowercase commit, and a shell- and ref-safe base branch.
fn validate_sync_state(
    repo: String,
    commit: String,
    branch: String,
    source: &Path,
) -> Result<SyncState, String> {
    if !is_valid_repo_slug(&repo) {
        return Err(format!("invalid upstream_repo in {}", source.display()));
    }
    if !is_valid_commit_sha(&commit) {
        return Err(format!("invalid commit_sha in {}", source.display()));
    }
    if !is_valid_ref_slug(&branch) {
        return Err(format!("invalid base_branch in {}", source.display()));
    }
    Ok(SyncState {
        upstream_repo: repo,
        commit_sha: commit,
        base_branch: branch,
    })
}

/// Checks an `owner/repo` slug: two non-empty `[A-Za-z0-9._-]` groups
/// joined by exactly one slash.
fn is_valid_repo_slug(slug: &str) -> bool {
    let Some((owner, repo)) = slug.split_once('/') else {
        return false;
    };
    is_slug_segment(owner) && is_slug_segment(repo)
}

/// Checks one non-empty `[A-Za-z0-9._-]` slug group.
fn is_slug_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'.' || byte == b'-'
        })
}

/// Checks a 40-character lowercase hexadecimal commit id.
fn is_valid_commit_sha(sha: &str) -> bool {
    sha.len() == 40
        && sha
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Checks a base branch that is safe to interpolate into git clone and
/// rev-parse arguments: non-empty, restricted to ref-name characters,
/// starting with an alphanumeric or underscore, without empty, parent,
/// or dot-prefixed path segments, and without a trailing dot, slash, or
/// `.lock` suffix.
fn is_valid_ref_slug(branch: &str) -> bool {
    let Some(first) = branch.chars().next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() && first != '_' {
        return false;
    }
    if !branch.chars().all(|character| {
        character.is_ascii_alphanumeric() || matches!(character, '_' | '.' | '-' | '/')
    }) {
        return false;
    }
    !(branch.contains("..")
        || branch.contains("//")
        || branch.split('/').any(|segment| segment.starts_with('.'))
        || branch.ends_with('/')
        || branch.ends_with('.')
        || Path::new(branch)
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("lock")))
}

// ----- docs-check --------------------------------------------------------

/// Fully parsed `docs-check` invocation.
struct DocsCheckCommand {
    /// Root of the documentation site.
    site: PathBuf,
}

/// Parses the `docs-check` subcommand options.
fn parse_docs_check_args(tokens: &[String]) -> Result<DocsCheckCommand, CiError> {
    let mut site = PathBuf::from("docs/site");
    let mut seen = HashSet::new();
    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        if matches!(flag, "--help" | "-h") && inline_value.is_none() {
            return Err(CiError::Help);
        }
        match flag {
            "--site" => {
                site = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            _ => return Err(CiError::Usage(format!("unrecognized argument `{token}`"))),
        }
    }
    Ok(DocsCheckCommand { site })
}

/// Result of a docs site validation run.
struct DocsOutcome {
    /// Collected non-fatal validation errors.
    errors: Vec<String>,
    /// Chapter links listed in SUMMARY.md.
    chapters_listed: usize,
    /// Markdown files checked.
    markdown_files: usize,
}

/// Validates the documentation site with the xtask helper and prints
/// the collected annotations on failure.
fn run_docs_check(command: &DocsCheckCommand) -> Result<(), CiError> {
    let outcome = docs_check(&command.site).map_err(CiError::Fatal)?;
    if outcome.errors.is_empty() {
        println!(
            "docs site OK: {} chapters listed in SUMMARY.md, {} markdown files checked",
            outcome.chapters_listed, outcome.markdown_files
        );
        return Ok(());
    }
    for error in &outcome.errors {
        println!("::error::{}", escape_workflow_message(error));
    }
    Err(CiError::Fatal(format!(
        "docs site validation failed with {} error(s)",
        outcome.errors.len()
    )))
}

/// Escapes a message for a GitHub `::error::` workflow annotation.
fn escape_workflow_message(message: &str) -> String {
    message
        .replace('%', "%25")
        .replace('\r', "%0D")
        .replace('\n', "%0A")
}

/// Validates the documentation site: `book.toml` structure, SUMMARY.md
/// chapter coverage, and the relative links of every chapter.
/// Structural problems fail immediately; link problems are collected
/// for the caller to report.
fn docs_check(site: &Path) -> Result<DocsOutcome, String> {
    let site_root = resolve_path(site);
    let book_path = site.join("book.toml");
    if !book_path.is_file() {
        return Err(format!(
            "docs site error: {} is missing",
            book_path.display()
        ));
    }
    let book_text = read_text(&book_path)?;
    let book = BookToml::parse(&book_text)
        .map_err(|detail| format!("docs site error: book.toml is not valid TOML: {detail}"))?;
    let (src, _) = validate_book_tables(&book, &site_root)?;

    let src_dir = resolve_path(&site_root.join(&src));
    if !src_dir.is_dir() {
        return Err(format!(
            "docs site error: source directory '{src}' does not exist under docs/site"
        ));
    }
    if !src_dir.starts_with(&site_root) {
        return Err("docs site error: [book] src must stay inside docs/site".to_owned());
    }

    let summary_path = src_dir.join("SUMMARY.md");
    if !summary_path.is_file() {
        return Err(format!(
            "docs site error: {} is missing",
            summary_path.display()
        ));
    }
    let summary_text = read_text(&summary_path)?;
    if summary_text.is_empty() {
        return Err(format!(
            "docs site error: {} is empty",
            summary_path.display()
        ));
    }
    let summary_links = extract_link_targets(&summary_text);
    if summary_links.is_empty() {
        return Err("docs site error: SUMMARY.md lists no chapters".to_owned());
    }

    let mut report = DocsErrors::new(site_root.clone());
    report.check_links(&summary_path, &src_dir, &summary_links);
    let listed: Vec<PathBuf> = summary_links
        .iter()
        .map(|raw| resolve_path(&src_dir.join(target_path(raw))))
        .collect();
    let chapters = collect_chapters(&src_dir)?;
    for chapter in &chapters {
        if file_size(chapter)? == 0 {
            report.fail(format!("{} is empty", chapter.display()));
        }
        if *chapter == summary_path {
            // SUMMARY.md links were already checked above.
            continue;
        }
        let chapter_text = read_text(chapter)?;
        let links = extract_link_targets(&chapter_text);
        let base_dir = chapter.parent().unwrap_or(src_dir.as_path());
        report.check_links(chapter, base_dir, &links);
        if !listed.contains(chapter) {
            report.fail(format!(
                "{} is not reachable from SUMMARY.md",
                chapter.display()
            ));
        }
    }
    Ok(DocsOutcome {
        errors: report.into_messages(),
        chapters_listed: summary_links.len(),
        markdown_files: chapters.len(),
    })
}

/// Collects non-fatal docs-site validation errors.
struct DocsErrors {
    /// Resolved site root every relative link must stay inside.
    site_root: PathBuf,
    /// Collected error messages.
    messages: Vec<String>,
}

impl DocsErrors {
    /// Creates an empty collector bound to a site root.
    fn new(site_root: PathBuf) -> DocsErrors {
        DocsErrors {
            site_root,
            messages: Vec::new(),
        }
    }

    /// Records one validation error.
    fn fail(&mut self, message: String) {
        self.messages.push(message);
    }

    /// Hands over the collected messages.
    fn into_messages(self) -> Vec<String> {
        self.messages
    }

    /// Checks the extracted links of one markdown file: external
    /// schemes and pure anchors are out of scope; relative targets must
    /// resolve to a non-empty file inside the site root.
    fn check_links(&mut self, markdown_path: &Path, base_dir: &Path, links: &[String]) {
        for raw in links {
            if is_external(raw) {
                continue;
            }
            let target = target_path(raw);
            if target.is_empty() {
                continue;
            }
            self.check_target(markdown_path, base_dir, raw, target);
        }
    }

    /// Checks one link target.
    fn check_target(&mut self, markdown_path: &Path, base_dir: &Path, raw: &str, target: &str) {
        if target.starts_with('/') {
            self.fail(format!(
                "{}: link target '{raw}' must be a relative path",
                markdown_path.display()
            ));
            return;
        }
        let resolved = resolve_path(&base_dir.join(target));
        if !resolved.starts_with(&self.site_root) {
            self.fail(format!(
                "{}: link target '{raw}' escapes the docs site root",
                markdown_path.display()
            ));
            return;
        }
        match fs::metadata(&resolved) {
            Ok(metadata) if metadata.is_file() => {
                if metadata.len() == 0 {
                    self.fail(format!(
                        "{}: link target '{raw}' is empty",
                        markdown_path.display()
                    ));
                }
            }
            Ok(_) => self.fail(format!(
                "{}: link target '{raw}' is not a regular file",
                markdown_path.display()
            )),
            Err(_) => self.fail(format!(
                "{}: broken relative link '{raw}'",
                markdown_path.display()
            )),
        }
    }
}

/// Structural `book.toml` validation, returning the `src` directory
/// name and the `build-dir` value.
fn validate_book_tables(book: &BookToml, site_root: &Path) -> Result<(String, String), String> {
    let Some(book_table) = book.table("book") else {
        return Err("docs site error: book.toml has no [book] table".to_owned());
    };
    let mut src = String::new();
    for key in ["title", "language", "src"] {
        match book_table.get(key) {
            Some(Some(value)) if !value.is_empty() => {
                if key == "src" {
                    src.clone_from(value);
                }
            }
            _ => {
                return Err(format!(
                    "docs site error: book.toml needs a non-empty string '{key}' under [book]"
                ));
            }
        }
    }
    if book_table.contains_key("build-dir") {
        return Err("docs site error: 'build-dir' belongs under [build], not [book]".to_owned());
    }
    let Some(build_table) = book.table("build") else {
        return Err("docs site error: book.toml has no [build] table".to_owned());
    };
    let build_dir = match build_table.get("build-dir") {
        Some(Some(value)) if !value.is_empty() => value,
        _ => {
            return Err(
                "docs site error: book.toml needs a non-empty string 'build-dir' under [build]"
                    .to_owned(),
            );
        }
    };
    if build_dir.starts_with('/') {
        return Err("docs site error: [build] build-dir must be relative to docs/site".to_owned());
    }
    if !resolve_path(&site_root.join(build_dir)).starts_with(site_root) {
        return Err("docs site error: [build] build-dir must stay inside docs/site".to_owned());
    }
    if src == *build_dir {
        return Err("docs site error: [book] src and [build] build-dir must differ".to_owned());
    }
    if book.table("output.html").is_none() {
        return Err("docs site error: book.toml has no [output.html] table".to_owned());
    }
    Ok((src, build_dir.clone()))
}

/// Minimal TOML reader for `book.toml`: table headers (whose dotted
/// paths also create the parent tables), `key = "string"` assignments,
/// other single- or multi-line values, comments, and blank lines.
/// Multi-line strings and quoted table segments fail closed.
#[derive(Debug, Default, PartialEq)]
struct BookToml {
    /// Tables by dotted header path, each mapping keys to their string
    /// value (`None` when the value is not a quoted string).
    tables: HashMap<String, HashMap<String, Option<String>>>,
    /// Dotted path of the table currently being filled; empty for the
    /// root table.
    current: String,
}

impl BookToml {
    /// Parses `book.toml` text, failing closed on any construct the
    /// reader cannot represent exactly.
    fn parse(text: &str) -> Result<BookToml, String> {
        let mut book = BookToml::default();
        let mut explicit: HashSet<String> = HashSet::new();
        let lines: Vec<&str> = text.lines().collect();
        let mut index = 0;
        while index < lines.len() {
            let line = lines[index];
            index += 1;
            let trimmed = strip_toml_comment(line).trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(header) = trimmed.strip_prefix('[') {
                index = book.define_table(header, index, &lines, &mut explicit)?;
                continue;
            }
            index = book.assign_value(trimmed, index, &lines)?;
        }
        Ok(book)
    }

    /// Defines the table a `[header]` line opens, consuming any
    /// continuation lines first (headers never span lines, so this
    /// only validates the terminator).
    fn define_table(
        &mut self,
        header: &str,
        index: usize,
        _lines: &[&str],
        explicit: &mut HashSet<String>,
    ) -> Result<usize, String> {
        let Some(header) = header.strip_suffix(']') else {
            return Err("unterminated table header".to_owned());
        };
        let header = header.trim();
        let valid = !header.is_empty()
            && header.split('.').all(|segment| {
                !segment.is_empty()
                    && segment
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
            });
        if !valid {
            return Err(format!("unsupported table header `[{header}]`"));
        }
        let mut path = String::new();
        for segment in header.split('.') {
            if !path.is_empty() {
                path.push('.');
            }
            path.push_str(segment);
            self.tables.entry(path.clone()).or_default();
        }
        if !explicit.insert(header.to_owned()) {
            return Err(format!("table `[{header}]` is defined twice"));
        }
        header.clone_into(&mut self.current);
        Ok(index)
    }

    /// Assigns one `key = value` line, consuming continuation lines
    /// while an array or inline table stays open.
    fn assign_value(
        &mut self,
        trimmed: &str,
        index: usize,
        lines: &[&str],
    ) -> Result<usize, String> {
        let Some((raw_key, raw_value)) = trimmed.split_once('=') else {
            return Err(format!("unparseable line `{trimmed}`"));
        };
        let key = raw_key.trim();
        let valid_key = !key.is_empty()
            && key
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-');
        if !valid_key {
            return Err(format!("unsupported key `{key}`"));
        }
        let mut value = raw_value.trim().to_owned();
        let mut index = index;
        if value.is_empty() {
            return Err(format!("key `{key}` has no value"));
        }
        if value.starts_with('[') || value.starts_with('{') {
            while !brackets_balanced(&value) && index < lines.len() {
                value.push('\n');
                value.push_str(lines[index].trim());
                index += 1;
            }
            if !brackets_balanced(&value) {
                return Err(format!("unterminated value for key `{key}`"));
            }
        }
        let entry = self.tables.entry(self.current.clone()).or_default();
        if entry.contains_key(key) {
            return Err(format!("key `{key}` is defined twice"));
        }
        entry.insert(
            key.to_owned(),
            parse_toml_value(&value).map_err(|detail| format!("key `{key}`: {detail}"))?,
        );
        Ok(index)
    }

    /// The key/value entries of one table, when it is present.
    fn table(&self, name: &str) -> Option<&HashMap<String, Option<String>>> {
        self.tables.get(name)
    }
}

/// Strips a trailing TOML comment (`#` outside a quoted string).
fn strip_toml_comment(line: &str) -> &str {
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    for (position, character) in line.char_indices() {
        if in_basic {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_basic = false;
            }
            continue;
        }
        if in_literal {
            if character == '\'' {
                in_literal = false;
            }
            continue;
        }
        match character {
            '"' => in_basic = true,
            '\'' => in_literal = true,
            '#' => return &line[..position],
            _ => {}
        }
    }
    line
}

/// Whether every `[`/`{` of a raw value is closed outside strings and
/// every closer matches the innermost opener.
fn brackets_balanced(value: &str) -> bool {
    let mut stack: Vec<char> = Vec::new();
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    for character in value.chars() {
        if in_basic {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_basic = false;
            }
            continue;
        }
        if in_literal {
            if character == '\'' {
                in_literal = false;
            }
            continue;
        }
        match character {
            '"' => in_basic = true,
            '\'' => in_literal = true,
            '[' | '{' => stack.push(character),
            ']' | '}' => {
                let expected = if character == ']' { '[' } else { '{' };
                if stack.pop() != Some(expected) {
                    return false;
                }
            }
            _ => {}
        }
    }
    stack.is_empty()
}

/// Parses one raw value: basic and literal strings are unescaped and
/// returned; any other value is recorded as a non-string. Unterminated
/// strings and unsupported escapes fail closed.
fn parse_toml_value(value: &str) -> Result<Option<String>, String> {
    if let Some(rest) = value.strip_prefix('"') {
        let mut content = String::new();
        let mut escaped = false;
        for (offset, character) in rest.char_indices() {
            if escaped {
                escaped = false;
                match character {
                    'n' => content.push('\n'),
                    't' => content.push('\t'),
                    'r' => content.push('\r'),
                    '"' => content.push('"'),
                    '\\' => content.push('\\'),
                    other => {
                        return Err(format!("unsupported escape `\\{other}` in a string value"));
                    }
                }
                continue;
            }
            match character {
                '\\' => escaped = true,
                '"' => {
                    if !rest[offset + 1..].trim().is_empty() {
                        return Err("trailing characters after a string value".to_owned());
                    }
                    return Ok(Some(content));
                }
                other => content.push(other),
            }
        }
        return Err("unterminated string value".to_owned());
    }
    if let Some(rest) = value.strip_prefix('\'') {
        for (offset, character) in rest.char_indices() {
            if character == '\'' {
                if !rest[offset + 1..].trim().is_empty() {
                    return Err("trailing characters after a string value".to_owned());
                }
                return Ok(Some(rest[..offset].to_owned()));
            }
        }
        return Err("unterminated string value".to_owned());
    }
    Ok(None)
}

/// Extracts the target of every inline markdown link `[label](target)`
/// in `text`: labels contain no `]`, targets stop at `)`, whitespace,
/// or `>`, and the whole link must close with `)`, optionally through
/// `<...>` angle brackets. Images and nested brackets follow the same
/// rules as the reference pattern.
fn extract_link_targets(text: &str) -> Vec<String> {
    let characters: Vec<char> = text.chars().collect();
    let mut targets = Vec::new();
    let mut position = 0;
    while position < characters.len() {
        let Some(open) = (position..characters.len()).find(|&offset| characters[offset] == '[')
        else {
            break;
        };
        match match_link(&characters, open) {
            Some((target, end)) => {
                targets.push(target);
                position = end;
            }
            None => position = open + 1,
        }
    }
    targets
}

/// Tries to match one link starting at the `[` at `open`, returning the
/// target and the offset just past the closing `)`.
fn match_link(characters: &[char], open: usize) -> Option<(String, usize)> {
    let mut pos = open + 1;
    while pos < characters.len() && characters[pos] != ']' {
        pos += 1;
    }
    if pos == characters.len() {
        return None;
    }
    pos += 1;
    if characters.get(pos) != Some(&'(') {
        return None;
    }
    pos += 1;
    while characters
        .get(pos)
        .is_some_and(|character| character.is_whitespace())
    {
        pos += 1;
    }
    if characters.get(pos) == Some(&'<') {
        pos += 1;
    }
    let target_start = pos;
    while let Some(&character) = characters.get(pos) {
        if character == ')' || character == '>' || character.is_whitespace() {
            break;
        }
        pos += 1;
    }
    if pos == target_start {
        return None;
    }
    let target: String = characters[target_start..pos].iter().collect();
    if characters.get(pos) == Some(&'>') {
        pos += 1;
    }
    while characters
        .get(pos)
        .is_some_and(|character| character.is_whitespace())
    {
        pos += 1;
    }
    if characters.get(pos) != Some(&')') {
        return None;
    }
    Some((target, pos + 1))
}

/// Whether a link target uses an out-of-scope scheme.
fn is_external(raw: &str) -> bool {
    raw.starts_with("http://")
        || raw.starts_with("https://")
        || raw.starts_with("mailto:")
        || raw.starts_with("irc://")
        || raw.starts_with("ftp://")
}

/// Strips the in-page fragment of a link target.
fn target_path(raw: &str) -> &str {
    match raw.split_once('#') {
        Some((path, _)) => path,
        None => raw,
    }
}

/// Resolves `path` like a non-strict `resolve`: symlinks on the deepest
/// existing ancestor are expanded and the remaining components are
/// appended unchanged.
fn resolve_path(path: &Path) -> PathBuf {
    let original = path.to_path_buf();
    let mut tail: Vec<OsString> = Vec::new();
    let mut probe = original.clone();
    loop {
        if let Ok(resolved) = fs::canonicalize(&probe) {
            let mut joined = resolved;
            for part in tail.iter().rev() {
                joined.push(part);
            }
            return joined;
        }
        let Some(name) = probe.file_name().map(std::ffi::OsStr::to_os_string) else {
            // No component left to strip (root or a `..` tail): keep
            // the path as written instead of guessing a normalization.
            return original;
        };
        let Some(parent) = probe.parent() else {
            return original;
        };
        tail.push(name);
        probe = parent.to_path_buf();
    }
}

/// Lists every `*.md` file under `src` and the directories inside it
/// (directory symlinks are not followed), sorted by path.
fn collect_chapters(src: &Path) -> Result<Vec<PathBuf>, String> {
    let mut chapters = Vec::new();
    let mut pending = vec![src.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let entries = fs::read_dir(&directory)
            .map_err(|error| format!("cannot list {}: {error}", directory.display()))?;
        for entry in entries {
            let entry =
                entry.map_err(|error| format!("cannot list {}: {error}", directory.display()))?;
            let path = entry.path();
            let file_type = entry
                .file_type()
                .map_err(|error| format!("cannot stat {}: {error}", path.display()))?;
            if file_type.is_dir() {
                pending.push(path);
            } else if entry.file_name().as_encoded_bytes().ends_with(b".md") {
                chapters.push(path);
            }
        }
    }
    chapters.sort();
    Ok(chapters)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Builds owned argument token lists.
    fn tokens(list: &[&str]) -> Vec<String> {
        list.iter().map(|token| (*token).to_owned()).collect()
    }

    /// The failure message of a rejected command.
    fn usage_of(result: Result<(), CiError>) -> String {
        match result {
            Err(CiError::Usage(message)) => message,
            Ok(()) | Err(CiError::Help | CiError::Fatal(_) | CiError::Retryable(_)) => {
                panic!("expected a usage error")
            }
        }
    }

    /// The failure message of a fatal command error.
    fn fatal_of(result: Result<(), CiError>) -> String {
        match result {
            Err(CiError::Fatal(message)) => message,
            Ok(()) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                panic!("expected a fatal error")
            }
        }
    }

    /// A unique temporary directory removed when the scratch value
    /// drops.
    struct Scratch(PathBuf);

    impl Scratch {
        /// Creates a fresh scratch directory under the system temp
        /// directory.
        fn new(label: &str) -> Result<Scratch, String> {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let serial = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "hermes-xtask-ci-{}-{serial}-{label}",
                std::process::id()
            ));
            fs::create_dir_all(&dir)
                .map_err(|error| format!("cannot create {}: {error}", dir.display()))?;
            Ok(Scratch(dir))
        }

        /// Path of a file directly inside the scratch directory.
        fn path(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }

        /// Writes a fixture file directly inside the scratch directory.
        fn write(&self, name: &str, contents: &str) -> Result<(), String> {
            fs::write(self.path(name), contents)
                .map_err(|error| format!("cannot write {name}: {error}"))
        }

        /// Creates a subdirectory of the scratch directory.
        fn mkdir(&self, name: &str) -> Result<PathBuf, String> {
            let dir = self.path(name);
            fs::create_dir_all(&dir).map_err(|error| format!("cannot create {name}: {error}"))?;
            Ok(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A representative workspace manifest fixture.
    const MANIFEST: &str = r#"[workspace]
resolver = "2"

[workspace.package]
version = "0.1.0"
repository = "https://github.com/NousResearch/hermes-agent"
license = "MIT"

[workspace.dependencies]
serde = "1.0"
"#;

    // ----- workspace-version -------------------------------------------

    #[test]
    fn parses_workspace_version_flags_and_defaults() {
        let Ok(command) = parse_workspace_version_args(&tokens(&[])) else {
            panic!("parse failed");
        };
        assert_eq!(command.manifest, PathBuf::from("Cargo.toml"));
        assert_eq!(command.field, "version");
        let Ok(command) = parse_workspace_version_args(&tokens(&[
            "--manifest",
            "other.toml",
            "--field=repository",
        ])) else {
            panic!("parse failed");
        };
        assert_eq!(command.manifest, PathBuf::from("other.toml"));
        assert_eq!(command.field, "repository");
    }

    #[test]
    fn rejects_workspace_version_argument_misuse() {
        assert_eq!(
            usage_of(run("workspace-version", &tokens(&["--verbose"]))),
            "unrecognized argument `--verbose`"
        );
        assert_eq!(
            usage_of(run("workspace-version", &tokens(&["--manifest"]))),
            "option `--manifest` requires a value"
        );
    }

    #[test]
    fn run_workspace_version_reads_the_version_field() -> Result<(), String> {
        let scratch = Scratch::new("ws-version")?;
        scratch.write("Cargo.toml", MANIFEST)?;
        let manifest = scratch.path("Cargo.toml");
        let result = run(
            "workspace-version",
            &tokens(&["--manifest", manifest.to_str().ok_or("non-UTF-8 path")?]),
        );
        assert!(result.is_ok(), "expected the version read to succeed");
        Ok(())
    }

    #[test]
    fn run_workspace_version_reads_any_field() -> Result<(), String> {
        let scratch = Scratch::new("ws-repository")?;
        scratch.write("Cargo.toml", MANIFEST)?;
        let manifest = scratch.path("Cargo.toml");
        let result = run(
            "workspace-version",
            &tokens(&[
                "--manifest",
                manifest.to_str().ok_or("non-UTF-8 path")?,
                "--field",
                "repository",
            ]),
        );
        assert!(result.is_ok());
        Ok(())
    }

    #[test]
    fn run_workspace_version_fails_closed() -> Result<(), String> {
        let scratch = Scratch::new("ws-missing")?;
        scratch.write("Cargo.toml", MANIFEST)?;
        let manifest = scratch.path("Cargo.toml");
        let absent = scratch.path("absent.toml");
        assert!(
            fatal_of(run(
                "workspace-version",
                &tokens(&["--manifest", absent.to_str().ok_or("non-UTF-8 path")?]),
            ))
            .starts_with("cannot read")
        );
        assert_eq!(
            fatal_of(run(
                "workspace-version",
                &tokens(&[
                    "--manifest",
                    manifest.to_str().ok_or("non-UTF-8 path")?,
                    "--field",
                    "absent",
                ]),
            )),
            format!("{} has no workspace.package.absent", manifest.display())
        );
        scratch.write(
            "empty-version.toml",
            "[workspace.package]\nversion = \"\"\n",
        )?;
        assert_eq!(
            fatal_of(run(
                "workspace-version",
                &tokens(&[
                    "--manifest",
                    scratch
                        .path("empty-version.toml")
                        .to_str()
                        .ok_or("non-UTF-8 path")?
                ]),
            )),
            format!(
                "{} has no workspace.package.version",
                scratch.path("empty-version.toml").display()
            )
        );
        Ok(())
    }

    #[test]
    fn workspace_version_rejects_trailing_garbage() -> Result<(), String> {
        let scratch = Scratch::new("ws-trailing")?;
        scratch.write(
            "Cargo.toml",
            "[workspace.package]\nversion = \"1.2.3\" trailing-garbage\n",
        )?;
        let manifest = scratch.path("Cargo.toml");
        assert_eq!(
            fatal_of(run(
                "workspace-version",
                &tokens(&["--manifest", manifest.to_str().ok_or("non-UTF-8 path")?]),
            )),
            format!("{} has no workspace.package.version", manifest.display())
        );
        Ok(())
    }

    // ----- release-manifest --------------------------------------------

    /// Writes `count` deterministic asset files into a scratch dist
    /// directory and returns the directory path.
    fn write_dist(scratch: &Scratch, count: usize) -> Result<PathBuf, String> {
        let dist = scratch.mkdir("dist")?;
        for number in 1..=count {
            let name = format!("asset-{number:02}.bin");
            let contents = format!("payload-{number:02}");
            fs::write(dist.join(&name), contents.as_bytes())
                .map_err(|error| format!("cannot write {name}: {error}"))?;
        }
        Ok(dist)
    }

    /// A manifest command over a scratch dist directory.
    fn manifest_command(dist: &Path, scratch: &Scratch, dry_run: bool) -> ReleaseManifestCommand {
        ReleaseManifestCommand {
            dist: dist.to_path_buf(),
            tag: "v1.2.3".to_owned(),
            commit: "1".repeat(40),
            output: scratch.path("dist/RELEASE-MANIFEST.json"),
            source_date_epoch: 1_700_000_000,
            dry_run,
        }
    }

    #[test]
    fn release_manifest_matches_the_expected_json_shape() -> Result<(), String> {
        let scratch = Scratch::new("manifest-golden")?;
        let dist = write_dist(&scratch, DRY_RUN_ASSET_COUNT)?;
        let (rendered, assets) =
            build_release_manifest(&manifest_command(&dist, &scratch, true))
                .map_err(|_| "expected the dry-run asset set to verify".to_owned())?;
        assert_eq!(assets, DRY_RUN_ASSET_COUNT);
        let mut asset_json: Vec<String> = Vec::new();
        for number in 1..=DRY_RUN_ASSET_COUNT {
            let name = format!("asset-{number:02}.bin");
            let contents = format!("payload-{number:02}");
            asset_json.push(format!(
                "    {{\n      \"name\": \"{name}\",\n      \"sha256\": \"{}\",\n      \"bytes\": {}\n    }}",
                sha256_hex(contents.as_bytes()),
                contents.len()
            ));
        }
        let expected = format!(
            "{{\n  \"tag\": \"v1.2.3\",\n  \"commit_sha\": \"{}\",\n  \"source_date_epoch\": 1700000000,\n  \"assets\": [\n{}\n  ]\n}}\n",
            "1".repeat(40),
            asset_json.join(",\n")
        );
        assert_eq!(rendered, expected);
        Ok(())
    }

    #[test]
    fn release_manifest_run_is_idempotent() -> Result<(), String> {
        let scratch = Scratch::new("manifest-idempotent")?;
        let dist = write_dist(&scratch, DRY_RUN_ASSET_COUNT)?;
        let first = build_release_manifest(&manifest_command(&dist, &scratch, true));
        let Ok((rendered, _)) = first else {
            panic!("expected the first build to succeed");
        };
        run_release_manifest(&manifest_command(&dist, &scratch, true))
            .map_err(|_| "expected the first run to succeed".to_owned())?;
        let written = read_text(&scratch.path("dist/RELEASE-MANIFEST.json"))?;
        assert_eq!(written, rendered);
        // The second run must still see exactly DRY_RUN_ASSET_COUNT
        // assets: the manifest it just wrote is excluded.
        let second = build_release_manifest(&manifest_command(&dist, &scratch, true));
        let Ok((again, count)) = second else {
            panic!("expected the second build to succeed");
        };
        assert_eq!(count, DRY_RUN_ASSET_COUNT);
        assert_eq!(again, rendered);
        Ok(())
    }

    #[test]
    fn release_manifest_enforces_the_exact_asset_count() -> Result<(), String> {
        let scratch = Scratch::new("manifest-count")?;
        let short = write_dist(&scratch, DRY_RUN_ASSET_COUNT - 1)?;
        match build_release_manifest(&manifest_command(&short, &scratch, true)) {
            Err(CiError::Fatal(message)) => assert_eq!(
                message,
                format!(
                    "expected {DRY_RUN_ASSET_COUNT} release assets, found {}",
                    DRY_RUN_ASSET_COUNT - 1
                )
            ),
            Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                panic!("expected a count failure")
            }
        }
        let tagged = write_dist(&scratch, DRY_RUN_ASSET_COUNT)?;
        match build_release_manifest(&manifest_command(&tagged, &scratch, false)) {
            Err(CiError::Fatal(message)) => assert_eq!(
                message,
                format!(
                    "expected {RELEASE_ASSET_COUNT} release assets, found {DRY_RUN_ASSET_COUNT}"
                )
            ),
            Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                panic!("expected a count failure")
            }
        }

        let release_scratch = Scratch::new("manifest-release-layout")?;
        let full = release_scratch.mkdir("dist")?;
        let targets = [
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu",
            "aarch64-apple-darwin",
            "x86_64-pc-windows-msvc",
        ];
        let mut primary = Vec::with_capacity(DRY_RUN_ASSET_COUNT);
        for target in targets {
            let extension = if target == "x86_64-pc-windows-msvc" {
                "zip"
            } else {
                "tar.gz"
            };
            primary.push(format!("hermes-1.2.3-{target}.{extension}"));
            primary.push(format!("sbom-{target}.cdx.json"));
            primary.push(format!("SHA256SUMS-{target}"));
        }
        primary.push("SHA256SUMS".to_owned());
        assert_eq!(primary.len(), DRY_RUN_ASSET_COUNT);
        for name in primary {
            let contents = format!("payload-{name}");
            fs::write(full.join(&name), contents.as_bytes())
                .map_err(|error| format!("cannot write {name}: {error}"))?;
            let bundle_name = format!("{name}.bundle");
            let bundle = format!("signature-{name}");
            fs::write(full.join(&bundle_name), bundle.as_bytes())
                .map_err(|error| format!("cannot write {bundle_name}: {error}"))?;
        }

        let Ok((rendered, count)) =
            build_release_manifest(&manifest_command(&full, &release_scratch, false))
        else {
            panic!("expected the release asset set to verify");
        };
        assert_eq!(count, 26);
        assert!(rendered.contains("\"tag\": \"v1.2.3\""));
        assert!(rendered.contains("\"name\": \"SHA256SUMS.bundle\""));

        fs::remove_file(full.join("SHA256SUMS.bundle"))
            .map_err(|error| format!("cannot remove SHA256SUMS.bundle: {error}"))?;
        match build_release_manifest(&manifest_command(&full, &release_scratch, false)) {
            Err(CiError::Fatal(message)) => assert_eq!(
                message,
                format!(
                    "expected {RELEASE_ASSET_COUNT} release assets, found {}",
                    RELEASE_ASSET_COUNT - 1
                )
            ),
            Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                panic!("expected a missing signature bundle to fail the asset count")
            }
        }
        Ok(())
    }

    #[test]
    fn release_manifest_ignores_directories_and_rejects_a_missing_dist() -> Result<(), String> {
        let scratch = Scratch::new("manifest-dirs")?;
        let dist = write_dist(&scratch, DRY_RUN_ASSET_COUNT)?;
        fs::create_dir(dist.join("nested"))
            .map_err(|error| format!("cannot create nested: {error}"))?;
        let Ok((_, count)) = build_release_manifest(&manifest_command(&dist, &scratch, true))
        else {
            panic!("expected the nested directory to be ignored");
        };
        assert_eq!(count, DRY_RUN_ASSET_COUNT);
        let absent = ReleaseManifestCommand {
            dist: scratch.path("absent-dist"),
            ..manifest_command(&dist, &scratch, true)
        };
        match build_release_manifest(&absent) {
            Err(CiError::Fatal(message)) => {
                assert!(message.starts_with("cannot list "), "{message}");
            }
            Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                panic!("expected a missing-dist failure")
            }
        }
        Ok(())
    }

    #[test]
    fn release_manifest_rejects_empty_coordinates() -> Result<(), String> {
        let scratch = Scratch::new("manifest-empty-tag")?;
        let dist = write_dist(&scratch, DRY_RUN_ASSET_COUNT)?;
        let mut command = manifest_command(&dist, &scratch, true);
        command.tag = String::new();
        assert_eq!(
            fatal_of(run_release_manifest(&command)),
            "release tag and commit must not be empty"
        );
        Ok(())
    }

    // ----- release-id ---------------------------------------------------

    #[test]
    fn release_id_resolves_the_single_draft_release() {
        let listing = r#"[
            {"id": 11, "tag_name": "v0.1.0", "draft": false},
            {"id": 42, "tag_name": "v1.2.3", "draft": true},
            {"id": 43, "tag_name": "v2.0.0", "draft": true}
        ]"#;
        assert_eq!(draft_release_id(listing, "v1.2.3"), Ok(42));
        let single = r#"{"id": 7, "tag_name": "v1.2.3", "draft": true}"#;
        assert_eq!(draft_release_id(single, "v1.2.3"), Ok(7));
    }

    #[test]
    fn release_id_fails_closed_on_ambiguity() {
        let listing = r#"[
            {"id": 41, "tag_name": "v1.2.3", "draft": true},
            {"id": 42, "tag_name": "v1.2.3", "draft": true}
        ]"#;
        assert_eq!(
            draft_release_id(listing, "v1.2.3"),
            Err("expected exactly one draft release for v1.2.3, found 2".to_owned())
        );
        assert_eq!(
            draft_release_id("[]", "v1.2.3"),
            Err("expected exactly one draft release for v1.2.3, found 0".to_owned())
        );
        let not_draft = r#"[{"id": 42, "tag_name": "v1.2.3", "draft": false}]"#;
        assert_eq!(
            draft_release_id(not_draft, "v1.2.3"),
            Err("expected exactly one draft release for v1.2.3, found 0".to_owned())
        );
    }

    #[test]
    fn release_id_rejects_invalid_documents_and_ids() {
        let parse_error = draft_release_id("{ not json", "v1.2.3").err();
        assert!(
            parse_error.is_some_and(|message| {
                message.starts_with("cannot parse the releases document: ")
            }),
            "expected a JSON parse failure"
        );
        assert_eq!(
            draft_release_id("7", "v1.2.3"),
            Err("the releases document is neither an array nor a release object".to_owned())
        );
        assert_eq!(
            draft_release_id("[7]", "v1.2.3"),
            Err("release entry 0 is not a JSON object".to_owned())
        );
        for id in [r#""42""#, "0", "-1", "1.5", "true", "null"] {
            let listing = format!(r#"[{{"id": {id}, "tag_name": "v1.2.3", "draft": true}}]"#);
            assert_eq!(
                draft_release_id(&listing, "v1.2.3"),
                Err("draft release has no valid numeric ID".to_owned()),
                "id `{id}` must be rejected"
            );
        }
        let absent = r#"[{"tag_name": "v1.2.3", "draft": true}]"#;
        assert_eq!(
            draft_release_id(absent, "v1.2.3"),
            Err("draft release has no valid numeric ID".to_owned())
        );
    }

    #[test]
    fn release_id_parse_rejects_misuse() {
        assert_eq!(
            usage_of(run("release-id", &tokens(&[]))),
            "missing required option `--input`"
        );
        assert_eq!(
            usage_of(run("release-id", &tokens(&["--input", "releases.json"]))),
            "missing required option `--tag`"
        );
    }

    // ----- verify-draft-assets -----------------------------------------

    /// Run coordinates used by the draft verification fixtures.
    fn coordinates() -> DraftCoordinates {
        DraftCoordinates {
            tag: "v1.2.3".to_owned(),
            commit: "1".repeat(40),
            release_id: 42,
        }
    }

    /// A two-asset manifest whose self entry must also verify.
    fn fixture_manifest() -> String {
        format!(
            r#"{{"tag": "v1.2.3", "commit_sha": "{}", "source_date_epoch": 7, "assets": [
                {{"name": "archive.tar.gz", "sha256": "{}", "bytes": 10}},
                {{"name": "SHA256SUMS-x86_64", "sha256": "{}", "bytes": 4}}
            ]}}"#,
            "1".repeat(40),
            "a".repeat(64),
            "b".repeat(64)
        )
    }

    /// Builds a GitHub release read-back covering the manifest assets.
    fn fixture_release(corrupt_size: bool) -> String {
        let archive_size = if corrupt_size { 11 } else { 10 };
        format!(
            r#"{{"id": 42, "tag_name": "v1.2.3", "draft": true, "assets": [
                {{"name": "archive.tar.gz", "size": {archive_size}, "digest": "sha256:{}"}},
                {{"name": "SHA256SUMS-x86_64", "size": 4, "digest": "sha256:{}"}},
                {{"name": "RELEASE-MANIFEST.json", "size": {}, "digest": "sha256:{}"}}
            ]}}"#,
            "a".repeat(64),
            "b".repeat(64),
            fixture_manifest().len(),
            sha256_hex(fixture_manifest().as_bytes())
        )
    }

    #[test]
    fn verify_draft_assets_accepts_a_complete_read_back() {
        let manifest = fixture_manifest();
        let release = fixture_release(false);
        let Ok(verified) = verify_draft_assets(&manifest, &release, &coordinates()) else {
            panic!("expected the complete asset set to verify");
        };
        assert_eq!(verified, 3);
    }

    #[test]
    fn verify_draft_assets_is_retryable_while_assets_settle() {
        let manifest = fixture_manifest();
        for release in [
            // Name set does not match: one manifest asset is absent.
            r#"{"id": 42, "tag_name": "v1.2.3", "draft": true, "assets": [
                {"name": "archive.tar.gz", "size": 10, "digest": "sha256:x"}
            ]}"#,
            // Count does not match: one extra uploaded asset.
            r#"{"id": 42, "tag_name": "v1.2.3", "draft": true, "assets": [
                {"name": "archive.tar.gz", "size": 10, "digest": "sha256:x"},
                {"name": "SHA256SUMS-x86_64", "size": 4, "digest": "sha256:y"},
                {"name": "RELEASE-MANIFEST.json", "size": 10, "digest": "sha256:z"},
                {"name": "extra.bin", "size": 1, "digest": "sha256:e"}
            ]}"#,
        ] {
            match verify_draft_assets(&manifest, release, &coordinates()) {
                Err(CiError::Retryable(message)) => assert_eq!(
                    message,
                    "release asset names or count do not yet match the manifest"
                ),
                Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Fatal(_)) => {
                    panic!("expected a retryable asset-set failure")
                }
            }
        }
    }

    #[test]
    fn verify_draft_assets_lists_missing_digests() {
        let manifest = fixture_manifest();
        let digest = format!("sha256:{}", "b".repeat(64));
        let release = format!(
            r#"{{"id": 42, "tag_name": "v1.2.3", "draft": true, "assets": [
                {{"name": "archive.tar.gz", "size": 10, "digest": null}},
                {{"name": "SHA256SUMS-x86_64", "size": 4, "digest": "{digest}"}},
                {{"name": "RELEASE-MANIFEST.json", "size": {}, "digest": "sha256:x"}}
            ]}}"#,
            fixture_manifest().len()
        );
        match verify_draft_assets(&manifest, &release, &coordinates()) {
            Err(CiError::Retryable(message)) => assert_eq!(
                message,
                "release asset digests are not yet available: archive.tar.gz"
            ),
            Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Fatal(_)) => {
                panic!("expected a retryable digest failure")
            }
        }
    }

    #[test]
    fn verify_draft_assets_fails_closed_on_parity_and_coordinates() {
        let manifest = fixture_manifest();
        for (release, expected) in [
            (
                fixture_release(true),
                "size mismatch for archive.tar.gz; draft remains unpublished",
            ),
            (
                r#"{"id": 42, "tag_name": "v1.2.3", "draft": true, "assets": [
                    {"name": "archive.tar.gz", "size": 10, "digest": "sha256:0"},
                    {"name": "SHA256SUMS-x86_64", "size": 4, "digest": "sha256:b"},
                    {"name": "RELEASE-MANIFEST.json", "size": 10, "digest": "sha256:c"}
                ]}"#
                .to_owned(),
                "digest mismatch for archive.tar.gz; draft remains unpublished",
            ),
            (
                r#"{"id": 41, "tag_name": "v1.2.3", "draft": true, "assets": []}"#.to_owned(),
                "release read-back does not match the resolved draft; draft remains unpublished",
            ),
            (
                r#"{"id": 42, "tag_name": "v9.9.9", "draft": true, "assets": []}"#.to_owned(),
                "release read-back does not match the resolved draft; draft remains unpublished",
            ),
            (
                r#"{"id": 42, "tag_name": "v1.2.3", "draft": false, "assets": []}"#.to_owned(),
                "release read-back does not match the resolved draft; draft remains unpublished",
            ),
            (
                r#"{"id": 42, "tag_name": "v1.2.3", "draft": true}"#.to_owned(),
                "release read-back has no asset list; draft remains unpublished",
            ),
        ] {
            match verify_draft_assets(&manifest, &release, &coordinates()) {
                Err(CiError::Fatal(message)) => assert_eq!(message, expected),
                Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                    panic!("expected the failure `{expected}`")
                }
            }
        }
        let shifted_tag = DraftCoordinates {
            tag: "v9.9.9".to_owned(),
            ..coordinates()
        };
        match verify_draft_assets(&manifest, &fixture_release(false), &shifted_tag) {
            Err(CiError::Fatal(message)) => assert_eq!(
                message,
                "manifest release coordinates do not match this run"
            ),
            Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                panic!("expected a coordinate failure")
            }
        }
    }

    #[test]
    fn verify_draft_assets_rejects_malformed_manifests() {
        let release = fixture_release(false);
        for manifest in [
            "{ not json",
            "[]",
            r#"{"tag": "v1.2.3"}"#,
            r#"{"tag": "v1.2.3", "commit_sha": "x", "assets": {}}"#,
            r#"{"tag": "v1.2.3", "commit_sha": "x", "assets": [7]}"#,
            r#"{"tag": "v1.2.3", "commit_sha": "x", "assets": [{"name": "a"}]}"#,
            r#"{"tag": "v1.2.3", "commit_sha": "x", "assets": [{"sha256": "a", "bytes": 1}]}"#,
        ] {
            match verify_draft_assets(manifest, &release, &coordinates()) {
                Err(CiError::Fatal(_)) => {}
                Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                    panic!("expected `{manifest}` to fail closed")
                }
            }
        }
    }

    #[test]
    fn verify_draft_assets_rejects_nameless_uploads() {
        let manifest = fixture_manifest();
        let release = r#"{"id": 42, "tag_name": "v1.2.3", "draft": true, "assets": [{"size": 1}]}"#;
        match verify_draft_assets(&manifest, release, &coordinates()) {
            Err(CiError::Fatal(message)) => {
                assert_eq!(message, "release read-back has an asset without a name");
            }
            Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                panic!("expected a nameless-asset failure")
            }
        }
    }

    #[test]
    fn verify_draft_assets_verifies_a_generated_manifest() -> Result<(), String> {
        let scratch = Scratch::new("verify-integration")?;
        let dist = write_dist(&scratch, DRY_RUN_ASSET_COUNT)?;
        let command = manifest_command(&dist, &scratch, true);
        run_release_manifest(&command)
            .map_err(|_| "expected the manifest run to succeed".to_owned())?;
        let manifest = read_text(&scratch.path("dist/RELEASE-MANIFEST.json"))?;
        let parsed: Value = serde_json::from_str(&manifest)
            .map_err(|error| format!("cannot parse the manifest: {error}"))?;
        let mut entries = Vec::new();
        let assets = parsed
            .get("assets")
            .and_then(Value::as_array)
            .ok_or("the manifest has no asset list")?;
        for asset in assets {
            let name = asset
                .get("name")
                .and_then(Value::as_str)
                .ok_or("an asset has no name")?;
            let sha256 = asset
                .get("sha256")
                .and_then(Value::as_str)
                .ok_or("an asset has no digest")?;
            let bytes = asset
                .get("bytes")
                .and_then(Value::as_u64)
                .ok_or("an asset has no size")?;
            entries.push(serde_json::json!({
                "name": name,
                "size": bytes,
                "digest": format!("sha256:{sha256}"),
            }));
        }
        entries.push(serde_json::json!({
            "name": "RELEASE-MANIFEST.json",
            "size": manifest.len(),
            "digest": format!("sha256:{}", sha256_hex(manifest.as_bytes())),
        }));
        let release = serde_json::json!({
            "id": 42,
            "tag_name": "v1.2.3",
            "draft": true,
            "assets": entries,
        });
        let Ok(verified) = verify_draft_assets(&manifest, &release.to_string(), &coordinates())
        else {
            panic!("expected the generated manifest to verify");
        };
        assert_eq!(verified, DRY_RUN_ASSET_COUNT + 1);
        let corrupted = release.to_string().replace("\"size\":10", "\"size\":11");
        match verify_draft_assets(&manifest, &corrupted, &coordinates()) {
            Err(CiError::Fatal(message)) => {
                assert!(message.starts_with("size mismatch for "), "{message}");
            }
            Ok(_) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                panic!("expected a corrupted size to fail")
            }
        }
        Ok(())
    }

    #[test]
    fn verify_draft_assets_parse_rejects_misuse() {
        assert_eq!(
            usage_of(run("verify-draft-assets", &tokens(&[]))),
            "missing required option `--assets-json`"
        );
        assert_eq!(
            usage_of(run(
                "verify-draft-assets",
                &tokens(&["--assets-json", "release.json"])
            )),
            "missing required option `--dist`"
        );
        assert_eq!(
            usage_of(run(
                "verify-draft-assets",
                &tokens(&[
                    "--assets-json",
                    "release.json",
                    "--dist",
                    "dist",
                    "--tag",
                    "v1.2.3",
                    "--commit",
                    "abc",
                ])
            )),
            "missing required option `--release-id`"
        );
        assert_eq!(
            usage_of(run(
                "verify-draft-assets",
                &tokens(&[
                    "--assets-json=release.json",
                    "--dist",
                    "dist",
                    "--tag",
                    "v1.2.3",
                    "--commit",
                    "abc",
                    "--release-id",
                    "seven",
                ])
            )),
            "option `--release-id` requires a numeric release id, got 'seven'"
        );
    }

    #[test]
    fn verify_draft_assets_reads_the_manifest_from_the_dist_directory() -> Result<(), String> {
        let scratch = Scratch::new("verify-run")?;
        let dist = write_dist(&scratch, DRY_RUN_ASSET_COUNT)?;
        run_release_manifest(&manifest_command(&dist, &scratch, true))
            .map_err(|_| "expected the manifest run to succeed".to_owned())?;
        scratch.write(
            "release.json",
            r#"{"id": 42, "tag_name": "v1.2.3", "draft": true, "assets": []}"#,
        )?;
        let assets_path = scratch.path("release.json");
        let command = VerifyDraftAssetsCommand {
            assets_json: assets_path.to_string_lossy().into_owned(),
            dist: dist.clone(),
            tag: "v1.2.3".to_owned(),
            commit: "1".repeat(40),
            release_id: 42,
        };
        match run_verify_draft_assets(&command) {
            Err(CiError::Retryable(_)) => {}
            Ok(()) | Err(CiError::Help | CiError::Usage(_) | CiError::Fatal(_)) => {
                panic!("expected the empty asset list to be retryable")
            }
        }
        let missing = VerifyDraftAssetsCommand {
            dist: scratch.path("absent"),
            ..command
        };
        match run_verify_draft_assets(&missing) {
            Err(CiError::Fatal(message)) => {
                assert!(message.starts_with("cannot read"), "{message}");
            }
            Ok(()) | Err(CiError::Help | CiError::Usage(_) | CiError::Retryable(_)) => {
                panic!("expected a missing-manifest failure")
            }
        }
        Ok(())
    }

    // ----- parse-sync-state ---------------------------------------------

    /// The TOML sync state fixture.
    const SYNC_TOML: &str = "# Upstream sync state\nupstream_repo = \"NousResearch/hermes-agent\" # recorded upstream\ncommit_sha = \"b938355219d76359b5a86d3a5622ca0b523dcf6b\"\n# commit_sha = \"0000000000000000000000000000000000000000\"\nbase_branch = \"main\"\nutc_date = \"2026-12-21T19:45:00Z\"\n";

    /// The legacy marker fixture.
    const SYNC_LEGACY: &str = "# hermes snapshot\nhermes NousResearch/hermes-agent b938355219d76359b5a86d3a5622ca0b523dcf6b base=NousResearch/hermes-agent:main # pinned\n";

    #[test]
    fn reads_both_sync_state_forms() -> Result<(), String> {
        let scratch = Scratch::new("sync-forms")?;
        scratch.write("SYNC_STATE.toml", SYNC_TOML)?;
        scratch.write("SYNC_STATE", SYNC_LEGACY)?;
        let toml_state = read_sync_state(&scratch.path("SYNC_STATE.toml"))?;
        assert_eq!(toml_state.upstream_repo, "NousResearch/hermes-agent");
        assert_eq!(
            toml_state.commit_sha,
            "b938355219d76359b5a86d3a5622ca0b523dcf6b"
        );
        assert_eq!(toml_state.base_branch, "main");
        let legacy_state = read_sync_state(&scratch.path("SYNC_STATE"))?;
        assert_eq!(legacy_state.upstream_repo, toml_state.upstream_repo);
        assert_eq!(legacy_state.commit_sha, toml_state.commit_sha);
        assert_eq!(legacy_state.base_branch, toml_state.base_branch);
        let result = run(
            "parse-sync-state",
            &tokens(&[
                "--file",
                scratch.path("SYNC_STATE.toml").to_str().ok_or("path")?,
            ]),
        );
        assert!(result.is_ok(), "expected the TOML form to print");
        Ok(())
    }

    #[test]
    fn sync_state_toml_fails_closed() {
        let source = Path::new("SYNC_STATE.toml");
        for (text, expected) in [
            (
                "upstream_repo = \"NousResearch/hermes-agent\"\n",
                "SYNC_STATE.toml has no commit_sha",
            ),
            (
                "upstream_repo = \"NousResearch/hermes-agent\"\ncommit_sha = \"b938355219d76359b5a86d3a5622ca0b523dcf6b\"\n",
                "SYNC_STATE.toml has no base_branch",
            ),
            (
                "upstream_repo = \"hermes-agent\"\ncommit_sha = \"b938355219d76359b5a86d3a5622ca0b523dcf6b\"\nbase_branch = \"main\"\n",
                "invalid upstream_repo in SYNC_STATE.toml",
            ),
            (
                "upstream_repo = \"NousResearch/hermes-agent\"\ncommit_sha = \"B938355219D76359B5A86D3A5622CA0B523DCF6B\"\nbase_branch = \"main\"\n",
                "invalid commit_sha in SYNC_STATE.toml",
            ),
            (
                "upstream_repo = \"NousResearch/hermes-agent\"\ncommit_sha = \"b938355219d76359b5a86d3a5622ca0b523dcf6b\"\nbase_branch = \"feat branch\"\n",
                "invalid base_branch in SYNC_STATE.toml",
            ),
            (
                "upstream_repo = \"NousResearch/hermes-agent\"\ncommit_sha = \"b938355219d76359b5a86d3a5622ca0b523dcf6b\"\nbase_branch = \"main\"\ncommit_sha = \"b938355219d76359b5a86d3a5622ca0b523dcf6b\"\n",
                "SYNC_STATE.toml records the key `commit_sha` twice",
            ),
            (
                "[nested]\nupstream_repo = \"NousResearch/hermes-agent\"\ncommit_sha = \"b938355219d76359b5a86d3a5622ca0b523dcf6b\"\nbase_branch = \"main\"\n",
                "SYNC_STATE.toml must keep sync keys at the TOML root; table header `[nested]` is not supported",
            ),
            (
                "upstream_repo = \"NousResearch/hermes-agent\" trailing-garbage\ncommit_sha = \"b938355219d76359b5a86d3a5622ca0b523dcf6b\"\nbase_branch = \"main\"\n",
                "SYNC_STATE.toml records a malformed `upstream_repo` value",
            ),
            (
                "upstream_repo = \"NousResearch/hermes-agent\"\ncommit_sha = \"b938355219d76359b5a86d3a5622ca0b523dcf6b\" trailing-garbage\nbase_branch = \"main\"\n",
                "SYNC_STATE.toml records a malformed `commit_sha` value",
            ),
        ] {
            assert_eq!(
                parse_sync_state_toml(text, source),
                Err(expected.to_owned()),
                "expected `{text}` to fail"
            );
        }
    }

    #[test]
    fn sync_state_legacy_fails_closed() {
        let source = Path::new("SYNC_STATE");
        for (text, expected) in [
            ("# only comments\n", "SYNC_STATE records no sync state"),
            (
                "hermes NousResearch/hermes-agent b938355219d76359b5a86d3a5622ca0b523dcf6b\n",
                "SYNC_STATE must have 4 fields: name, repo, sha, base=repo:branch (found 3)",
            ),
            (
                "hermes NousResearch/hermes-agent b938355219d76359b5a86d3a5622ca0b523dcf6b pinned=main\n",
                "SYNC_STATE field 4 must start with base= (got 'pinned=main')",
            ),
            (
                "hermes NousResearch/hermes-agent b938355219d76359b5a86d3a5622ca0b523dcf6b base=main\n",
                "SYNC_STATE base= value must be repo:branch (got 'main')",
            ),
            (
                "hermes NousResearch/hermes-agent b938355219d76359b5a86d3a5622ca0b523dcf6b base=other/repo:main\n",
                "SYNC_STATE base= repository 'other/repo' disagrees with upstream_repo 'NousResearch/hermes-agent'",
            ),
            (
                "hermes NousResearch/hermes-agent b938355219d76359b5a86d3a5622ca0b523dcf7 base=NousResearch/hermes-agent:main\n",
                "invalid commit_sha in SYNC_STATE",
            ),
        ] {
            assert_eq!(
                parse_sync_state_legacy(text, source),
                Err(expected.to_owned()),
                "expected the legacy marker to fail"
            );
        }
    }

    #[test]
    fn sync_state_validates_branch_slugs() {
        assert!(is_valid_ref_slug("main"));
        assert!(is_valid_ref_slug("release/1.2"));
        assert!(is_valid_ref_slug("v1.2-rc.1"));
        assert!(is_valid_ref_slug("_draft"));
        for invalid in [
            "",
            "-main",
            ".main",
            ".hidden",
            "release/.candidate",
            "/main",
            "main/",
            "main.",
            "a..b",
            "a//b",
            "a b",
            "main.lock",
            "feat~ure",
        ] {
            assert!(!is_valid_ref_slug(invalid), "`{invalid}` must be rejected");
        }
    }

    #[test]
    fn sync_state_validates_slugs_and_commits() {
        assert!(is_valid_repo_slug("NousResearch/hermes-agent"));
        assert!(is_valid_repo_slug("a.b-c_d/e"));
        assert!(!is_valid_repo_slug("hermes-agent"));
        assert!(!is_valid_repo_slug("owner/"));
        assert!(!is_valid_repo_slug("/repo"));
        assert!(!is_valid_repo_slug("owner/repo/extra"));
        assert!(is_valid_commit_sha(&"b".repeat(40)));
        assert!(!is_valid_commit_sha(&"B".repeat(40)));
        assert!(!is_valid_commit_sha(&"b".repeat(39)));
        assert!(!is_valid_commit_sha(&"g".repeat(40)));
        assert!(!is_valid_commit_sha(""));
    }

    #[test]
    fn sync_state_tokens_strip_comments() {
        assert_eq!(effective_tokens("a b # c d"), tokens(&["a", "b"]));
        assert_eq!(effective_tokens("# comment"), Vec::<String>::new());
        assert_eq!(effective_tokens("   "), Vec::<String>::new());
        assert_eq!(effective_tokens("a#b c"), tokens(&["a#b", "c"]));
    }

    #[test]
    fn sync_state_parse_rejects_misuse() {
        assert_eq!(
            usage_of(run("parse-sync-state", &tokens(&[]))),
            "missing required option `--file`"
        );
        assert_eq!(
            usage_of(run("parse-sync-state", &tokens(&["--file"]))),
            "option `--file` requires a value"
        );
    }

    // ----- docs-check ---------------------------------------------------

    /// A representative `book.toml`.
    const BOOK_TOML: &str = "[book]\ntitle = \"Hermes Rust Port\"\nlanguage = \"en\"\nsrc = \"src\"\n\n[build]\nbuild-dir = \"book\"\n\n[output.html]\nno-section-label = true\ndefault-theme = \"navy\"\n";

    /// Writes a valid three-chapter site (one chapter nested in a
    /// subdirectory) and returns the site root.
    fn write_site(scratch: &Scratch) -> Result<PathBuf, String> {
        let site = scratch.mkdir("site")?;
        let src = site.join("src");
        fs::create_dir_all(src.join("sub"))
            .map_err(|error| format!("cannot create src/sub: {error}"))?;
        fs::write(site.join("book.toml"), BOOK_TOML)
            .map_err(|error| format!("cannot write book.toml: {error}"))?;
        fs::write(
            src.join("SUMMARY.md"),
            "# Summary\n\n[Introduction](introduction.md)\n\n[Security](security.md)\n\n[Deep dive](sub/deep.md)\n",
        )
        .map_err(|error| format!("cannot write SUMMARY.md: {error}"))?;
        scratch.write(
            "site/src/introduction.md",
            "# Intro\n\nSee [security](security.md#section), [the web](https://example.invalid/x), and [the top](#top).\n",
        )?;
        scratch.write("site/src/security.md", "# Security\n\nBytes.\n")?;
        scratch.write("site/src/sub/deep.md", "Deep [up](../introduction.md)\n")?;
        Ok(site)
    }

    #[test]
    fn docs_check_accepts_a_valid_site() -> Result<(), String> {
        let scratch = Scratch::new("docs-happy")?;
        let site = write_site(&scratch)?;
        let outcome = docs_check(&site)?;
        assert_eq!(outcome.errors.len(), 0, "{:?}", outcome.errors);
        assert_eq!(outcome.chapters_listed, 3);
        assert_eq!(outcome.markdown_files, 4);
        let result = run(
            "docs-check",
            &tokens(&["--site", site.to_str().ok_or("path")?]),
        );
        assert!(result.is_ok(), "expected the site to validate");
        Ok(())
    }

    #[test]
    fn docs_check_reports_link_errors() -> Result<(), String> {
        let scratch = Scratch::new("docs-links")?;
        let site = write_site(&scratch)?;
        scratch.write("site/src/empty.md", "")?;
        scratch.write(
            "site/src/SUMMARY.md",
            "# Summary\n\n[Introduction](introduction.md)\n\n[Broken](missing.md)\n\n[Empty](empty.md)\n\n[Absolute](/etc/passwd)\n\n[Escape](../../outside.md)\n",
        )?;
        scratch.write("site/src/orphan.md", "# Orphan\n\nNobody links here.\n")?;
        let outcome = docs_check(&site)?;
        let joined = outcome.errors.join("\n");
        assert!(
            joined.contains("broken relative link 'missing.md'"),
            "{joined}"
        );
        assert!(
            joined.contains("link target 'empty.md' is empty"),
            "{joined}"
        );
        assert!(
            joined.contains("link target '/etc/passwd' must be a relative path"),
            "{joined}"
        );
        assert!(
            joined.contains("link target '../../outside.md' escapes the docs site root"),
            "{joined}"
        );
        assert!(
            joined.contains("is not reachable from SUMMARY.md"),
            "{joined}"
        );
        // The empty chapter itself is flagged.
        assert!(joined.contains("empty.md is empty"), "{joined}");
        Ok(())
    }

    #[test]
    fn docs_check_rejects_directory_link_targets() -> Result<(), String> {
        let scratch = Scratch::new("docs-directory-link")?;
        let site = write_site(&scratch)?;
        scratch.write(
            "site/src/SUMMARY.md",
            "# Summary\n\n[Introduction](introduction.md)\n\n[Security](security.md)\n\n[Deep dive](sub/deep.md)\n\n[Subdirectory](sub)\n",
        )?;
        let outcome = docs_check(&site)?;
        let joined = outcome.errors.join("\n");
        assert!(
            joined.contains("link target 'sub' is not a regular file"),
            "{joined}"
        );
        Ok(())
    }

    #[test]
    fn docs_check_fails_closed_on_structure() -> Result<(), String> {
        let scratch = Scratch::new("docs-structure")?;
        let site = write_site(&scratch)?;
        scratch.write(
            "site/book.toml",
            "[book]\ntitle = \"x\"\nlanguage = \"en\"\nsrc = \"src\"\n",
        )?;
        match docs_check(&site) {
            Err(message) => assert_eq!(message, "docs site error: book.toml has no [build] table"),
            Ok(_) => panic!("expected a missing [build] table to fail"),
        }

        let site = write_site(&scratch)?;
        scratch.write(
            "site/book.toml",
            "[book]\ntitle = \"x\"\nlanguage = \"en\"\nsrc = \"src\"\nbuild-dir = \"book\"\n",
        )?;
        match docs_check(&site) {
            Err(message) => assert_eq!(
                message,
                "docs site error: 'build-dir' belongs under [build], not [book]"
            ),
            Ok(_) => panic!("expected a misplaced build-dir to fail"),
        }

        let site = write_site(&scratch)?;
        scratch.write(
            "site/book.toml",
            "[book]\ntitle = \"x\"\nlanguage = \"en\"\nsrc = \"src\"\n\n[build]\nbuild-dir = \"/abs\"\n",
        )?;
        match docs_check(&site) {
            Err(message) => assert_eq!(
                message,
                "docs site error: [build] build-dir must be relative to docs/site"
            ),
            Ok(_) => panic!("expected an absolute build-dir to fail"),
        }

        let site = write_site(&scratch)?;
        scratch.write(
            "site/book.toml",
            "[book]\ntitle = \"x\"\nlanguage = \"en\"\nsrc = \"../..\"\n\n[build]\nbuild-dir = \"book\"\n\n[output.html]\n",
        )?;
        match docs_check(&site) {
            Err(message) => {
                assert_eq!(
                    message,
                    "docs site error: [book] src must stay inside docs/site"
                );
            }
            Ok(_) => panic!("expected an escaping src to fail"),
        }

        let site = write_site(&scratch)?;
        scratch.write(
            "site/book.toml",
            "[book]\ntitle = \"x\"\nlanguage = \"en\"\nsrc = \"src\"\n\n[build]\nbuild-dir = \"src\"\n\n[output.html]\n",
        )?;
        match docs_check(&site) {
            Err(message) => {
                assert_eq!(
                    message,
                    "docs site error: [book] src and [build] build-dir must differ"
                );
            }
            Ok(_) => panic!("expected src == build-dir to fail"),
        }

        let site = write_site(&scratch)?;
        scratch.write(
            "site/book.toml",
            "[book]\ntitle = \"\"\nlanguage = \"en\"\nsrc = \"src\"\n\n[build]\nbuild-dir = \"book\"\n",
        )?;
        match docs_check(&site) {
            Err(message) => assert_eq!(
                message,
                "docs site error: book.toml needs a non-empty string 'title' under [book]"
            ),
            Ok(_) => panic!("expected an empty title to fail"),
        }

        let site = write_site(&scratch)?;
        scratch.write(
            "site/book.toml",
            "[book]\ntitle = \"x\"\nlanguage = \"en\"\nsrc = \"src\"\n\n[build]\nbuild-dir = \"book\"\n\n[output.search]\n",
        )?;
        match docs_check(&site) {
            Err(message) => {
                assert_eq!(
                    message,
                    "docs site error: book.toml has no [output.html] table"
                );
            }
            Ok(_) => panic!("expected a missing [output.html] to fail"),
        }

        let site = write_site(&scratch)?;
        scratch.write(
            "site/book.toml",
            "[book]\ntitle = \"x\"\nlanguage = \"en\"\nsrc = \"src\"\n\n[build]\nbuild-dir = 5\n",
        )?;
        match docs_check(&site) {
            Err(message) => assert_eq!(
                message,
                "docs site error: book.toml needs a non-empty string 'build-dir' under [build]"
            ),
            Ok(_) => panic!("expected a non-string build-dir to fail"),
        }
        Ok(())
    }

    #[test]
    fn docs_check_fails_closed_on_missing_pieces() -> Result<(), String> {
        let scratch = Scratch::new("docs-missing")?;
        let site = write_site(&scratch)?;
        fs::remove_file(site.join("book.toml"))
            .map_err(|error| format!("cannot remove book.toml: {error}"))?;
        match docs_check(&site) {
            Err(message) => assert_eq!(
                message,
                format!(
                    "docs site error: {} is missing",
                    site.join("book.toml").display()
                )
            ),
            Ok(_) => panic!("expected a missing book.toml to fail"),
        }

        let site = write_site(&scratch)?;
        scratch.write("site/book.toml", "[book\ntitle = \"x\"\n")?;
        match docs_check(&site) {
            Err(message) => assert_eq!(
                message,
                "docs site error: book.toml is not valid TOML: unterminated table header"
            ),
            Ok(_) => panic!("expected invalid TOML to fail"),
        }

        let site = write_site(&scratch)?;
        scratch.write(
            "site/book.toml",
            "[book]\ntitle = \"x\"\nlanguage = \"en\"\nsrc = \"absent\"\n\n[build]\nbuild-dir = \"book\"\n\n[output.html]\n",
        )?;
        match docs_check(&site) {
            Err(message) => assert_eq!(
                message,
                "docs site error: source directory 'absent' does not exist under docs/site"
            ),
            Ok(_) => panic!("expected a missing source directory to fail"),
        }

        let site = write_site(&scratch)?;
        fs::remove_file(site.join("src").join("SUMMARY.md"))
            .map_err(|error| format!("cannot remove SUMMARY.md: {error}"))?;
        match docs_check(&site) {
            Err(message) => assert_eq!(
                message,
                format!(
                    "docs site error: {} is missing",
                    site.join("src").join("SUMMARY.md").display()
                )
            ),
            Ok(_) => panic!("expected a missing SUMMARY.md to fail"),
        }

        let site = write_site(&scratch)?;
        scratch.write("site/src/SUMMARY.md", "# Summary\n\nNo links at all.\n")?;
        match docs_check(&site) {
            Err(message) => {
                assert_eq!(message, "docs site error: SUMMARY.md lists no chapters");
            }
            Ok(_) => panic!("expected a linkless SUMMARY.md to fail"),
        }
        Ok(())
    }

    #[test]
    fn docs_check_parse_rejects_misuse() {
        assert_eq!(
            usage_of(run("docs-check", &tokens(&["--site"]))),
            "option `--site` requires a value"
        );
        let Ok(command) = parse_docs_check_args(&tokens(&[])) else {
            panic!("parse failed");
        };
        assert_eq!(command.site, PathBuf::from("docs/site"));
    }

    #[test]
    fn book_toml_parse_covers_headers_values_and_continuations() -> Result<(), String> {
        let Ok(book) = BookToml::parse(
            "[book]\ntitle = \"T\" # the title\nlanguage = 'en'\nsrc = \"src\"\n\n[output.html]\nadditional-css = [\n  \"a.css\",\n  \"b.css\",\n]\nplayground = true\n\n[output.html.search]\nenable = true\n\n[root-key]\nvalue = \"x\"\n",
        ) else {
            panic!("expected the book to parse");
        };
        let book_table = book
            .table("book")
            .ok_or("the book table is missing")?
            .clone();
        assert_eq!(book_table.get("title"), Some(&Some("T".to_owned())));
        assert_eq!(book_table.get("language"), Some(&Some("en".to_owned())));
        assert_eq!(book_table.get("src"), Some(&Some("src".to_owned())));
        // The multi-line array and the boolean are non-string values.
        let html = book
            .table("output.html")
            .ok_or("the output.html table is missing")?;
        assert_eq!(html.get("additional-css"), Some(&None));
        assert_eq!(html.get("playground"), Some(&None));
        // Dotted headers create their parent tables.
        assert!(book.table("output.html.search").is_some());
        assert!(book.table("root-key").is_some());
        Ok(())
    }

    #[test]
    fn book_toml_parse_rejects_invalid_documents() {
        for (text, expected) in [
            (
                "key without value\n",
                "unparseable line `key without value`",
            ),
            (
                "[book]\nsrc = \"a\"\nsrc = \"b\"\n",
                "key `src` is defined twice",
            ),
            ("[book]\n[book]\n", "table `[book]` is defined twice"),
            ("[book].[x]\n", "unsupported table header `[book].[x]`"),
            (
                "[book]\nsrc = \"unterminated\n",
                "key `src`: unterminated string value",
            ),
            (
                "[book]\nsrc = \"a\\qb\"\n",
                "key `src`: unsupported escape `\\q` in a string value",
            ),
            ("[book]\nsrc = [\n", "unterminated value for key `src`"),
            (
                "[book]\ninvalid_array = [}\n",
                "unterminated value for key `invalid_array`",
            ),
        ] {
            assert_eq!(
                BookToml::parse(text),
                Err(expected.to_owned()),
                "expected `{text}` to fail"
            );
        }
    }

    #[test]
    fn book_toml_allows_defining_a_super_table_after_a_sub_table() {
        let Ok(book) = BookToml::parse("[output.html.search]\n[output]\n") else {
            panic!("expected the super table to parse");
        };
        assert!(book.table("output").is_some());
        assert!(book.table("output.html").is_some());
    }

    #[test]
    fn strip_toml_comment_ignores_hashes_inside_strings() {
        assert_eq!(
            strip_toml_comment("title = \"a # b\" # tail"),
            "title = \"a # b\" "
        );
        assert_eq!(strip_toml_comment("# whole line"), "");
        assert_eq!(strip_toml_comment("playground = true"), "playground = true");
        assert_eq!(strip_toml_comment("lit = 'a # b'"), "lit = 'a # b'");
    }

    #[test]
    fn parses_toml_values_by_kind() -> Result<(), String> {
        assert_eq!(parse_toml_value("\"plain\"")?, Some("plain".to_owned()));
        assert_eq!(parse_toml_value("'literal'")?, Some("literal".to_owned()));
        assert_eq!(
            parse_toml_value("\"tab\\there\"")?,
            Some("tab\there".to_owned())
        );
        assert_eq!(parse_toml_value("true")?, None);
        assert_eq!(parse_toml_value("[\"a\"]")?, None);
        Ok(())
    }

    #[test]
    fn bracket_scanner_requires_matching_delimiters() {
        assert!(brackets_balanced(r#"["a", {"b": [1, 2]}]"#));
        assert!(!brackets_balanced("[}"));
        assert!(!brackets_balanced("{]"));
        assert!(!brackets_balanced("[[]"));
    }

    #[test]
    fn extracts_inline_markdown_link_targets() {
        assert_eq!(extract_link_targets("[a](b)"), tokens(&["b"]));
        assert_eq!(extract_link_targets("[a](<b>)"), tokens(&["b"]));
        assert_eq!(extract_link_targets("[a](b#c)"), tokens(&["b#c"]));
        assert_eq!(extract_link_targets("![img](p.png)"), tokens(&["p.png"]));
        assert_eq!(extract_link_targets("[a](b>)"), tokens(&["b"]));
        assert_eq!(
            extract_link_targets("[x](a) and [y](b)"),
            tokens(&["a", "b"])
        );
        assert_eq!(
            extract_link_targets("[a](https://example.invalid/x)"),
            tokens(&["https://example.invalid/x"])
        );
        assert_eq!(extract_link_targets("[a [b]](x)"), Vec::<String>::new());
        assert_eq!(extract_link_targets("[a](b c)"), Vec::<String>::new());
        assert_eq!(extract_link_targets("[a](<b c>)"), Vec::<String>::new());
        assert_eq!(extract_link_targets("[a](b"), Vec::<String>::new());
        assert_eq!(extract_link_targets("no links"), Vec::<String>::new());
    }

    #[test]
    fn classifies_link_targets() {
        assert!(is_external("https://x.invalid/a"));
        assert!(is_external("http://x.invalid"));
        assert!(is_external("mailto:docs-invalid"));
        assert!(is_external("irc://x.invalid"));
        assert!(is_external("ftp://x.invalid"));
        assert!(!is_external("introduction.md"));
        assert_eq!(target_path("a.md#frag"), "a.md");
        assert_eq!(target_path("#frag"), "");
        assert_eq!(target_path("a.md"), "a.md");
    }

    #[test]
    fn escapes_workflow_annotations() {
        assert_eq!(escape_workflow_message("plain"), "plain");
        assert_eq!(escape_workflow_message("100%"), "100%25");
        assert_eq!(escape_workflow_message("a\r\nb"), "a%0D%0Ab");
    }

    #[test]
    fn resolves_existing_and_missing_paths() -> Result<(), String> {
        let scratch = Scratch::new("resolve")?;
        let file = scratch.path("a.txt");
        scratch.write("a.txt", "x")?;
        let resolved = resolve_path(&file);
        let canonical =
            fs::canonicalize(&file).map_err(|error| format!("cannot canonicalize: {error}"))?;
        assert_eq!(resolved, canonical);
        let missing = scratch.path("missing.md");
        let expected = canonical.parent().ok_or("no parent")?.join("missing.md");
        assert_eq!(resolve_path(&missing), expected);
        Ok(())
    }
}
