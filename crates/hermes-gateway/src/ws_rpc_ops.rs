//! Hardened Batch 2 WebSocket JSON-RPC operations.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_agent::{CheckpointInfo, FileHistory, FileVersionPreview, undo_hint};
use hermes_core::config::config_file_lock;
use hermes_core::{
    DEFAULT_PROFILE, HermesConfig, HermesError, HermesHome, McpServerConfig, SecretScope,
    SessionId, SessionMetadata, is_known_env_secret_key,
};
use hermes_security::{
    Redactor, SsrfPolicy, check_raw_path, is_dangerous_env_key, is_sensitive_home_credential_path,
};
use serde_json::{Map, Value, json};

use crate::server::{RuntimeState, ensure_ws_session_access};
use crate::ws_rpc::{
    INVALID_PARAMS, NOT_FOUND, RpcResult, bounded_string, internal_error, invalid, redacted_text,
    required_session, stored_session, stored_session_snapshot,
};

const MAX_COMPLETION_ITEMS: usize = 64;
const MAX_COMPLETION_SCAN: usize = 4_096;
const MAX_TRANSCRIPT_TAIL_BYTES: usize = 16 * 1024;
const MAX_STEERING_BYTES: usize = 8 * 1024;
const MAX_SECRET_BYTES: usize = 4 * 1024;
const MAX_MCP_ARGUMENT_BYTES: usize = 1_024;
const MAX_MCP_ARGUMENTS: usize = 64;
const MAX_MCP_ENV_BYTES: usize = 128;
const MAX_MCP_URL_BYTES: usize = 4_096;
const MAX_DIFF_STAT_BYTES: usize = 16 * 1024;
const MAX_DIFF_PATCH_BYTES: usize = 48 * 1024;
const FORBIDDEN: i64 = -32001;
const STDIO_FORBIDDEN: &str =
    "stdio MCP servers require CLI configuration; WS RPC permits HTTPS servers only";
const BEARER_ENV_FORBIDDEN: &str = "bearer_token_env cannot be chosen over WS RPC";

static PROFILE_MUTATION_LOCK: Mutex<()> = Mutex::new(());

fn checked_session(
    state: &RuntimeState,
    conn_id: u64,
    object: &Map<String, Value>,
) -> Result<SessionId, (i64, String)> {
    let session_id = required_session(object)?;
    ensure_ws_session_access(state, conn_id, session_id.as_str())?;
    stored_session(state, &session_id)?;
    Ok(session_id)
}

/// Active profile identity and home used to scope process mutations.
fn active_process_owner(state: &RuntimeState) -> (String, Option<PathBuf>) {
    if let Some(home) = state.agent.hermes_home() {
        return (home.profile().to_owned(), Some(home.root().to_path_buf()));
    }
    (DEFAULT_PROFILE.to_owned(), state.hermes_home.clone())
}

/// Whether a requested process owner names the active profile.
///
/// Callers may send either the profile name or its home path. A path and a
/// name are equivalent when they share a leaf name, while a different home
/// under the same bare session key never matches.
fn process_owner_home_matches(
    requested: &str,
    active_home: Option<&Path>,
    active_profile: &str,
) -> bool {
    let requested = requested.trim();
    if requested.is_empty() {
        return false;
    }
    let requested_path = Path::new(requested);
    if active_home.is_some_and(|home| home == requested_path) {
        return true;
    }
    let requested_is_path = requested_path.is_absolute() || requested_path.components().count() > 1;
    let active_is_path =
        active_home.is_some_and(|home| home.is_absolute() || home.components().count() > 1);
    if requested_is_path && active_is_path {
        return false;
    }
    let requested_leaf = requested_path.file_name().and_then(|name| name.to_str());
    let active_leaf = active_home
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .unwrap_or(active_profile);
    if requested_is_path {
        requested_leaf.is_some_and(|leaf| leaf == active_profile || leaf == active_leaf)
    } else {
        requested == active_profile || requested == active_leaf
    }
}

/// Reject a process mutation whose optional profile or owner-home scope names
/// a different live profile.
fn process_owner_scope_matches(
    object: &Map<String, Value>,
    active_profile: &str,
    active_home: Option<&Path>,
) -> Result<(), (i64, String)> {
    if let Some(profile) = bounded_string(object, "profile", 128)?
        && profile != active_profile
    {
        return Err((FORBIDDEN, "process belongs to another profile".to_owned()));
    }
    if let Some(owner_home) = bounded_string(object, "owner_home", 4_096)?
        && !process_owner_home_matches(owner_home, active_home, active_profile)
    {
        return Err((FORBIDDEN, "process belongs to another profile".to_owned()));
    }
    Ok(())
}

fn validate_process_owner_scope(
    state: &RuntimeState,
    object: &Map<String, Value>,
) -> Result<(), (i64, String)> {
    let (active_profile, active_home) = active_process_owner(state);
    process_owner_scope_matches(object, &active_profile, active_home.as_deref())
}

/// Validate a session for a read RPC whose reply a client is waiting for.
fn checked_session_snapshot(
    state: &RuntimeState,
    conn_id: u64,
    object: &Map<String, Value>,
) -> Result<SessionId, (i64, String)> {
    let session_id = required_session(object)?;
    ensure_ws_session_access(state, conn_id, session_id.as_str())?;
    stored_session_snapshot(state, &session_id)?;
    Ok(session_id)
}

fn optional_raw_string<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    maximum: usize,
) -> Result<Option<&'a str>, (i64, String)> {
    let Some(value) = object.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(text) = value.as_str() else {
        return Err(invalid(format!("{key} must be a string")));
    };
    if text.len() > maximum || text.chars().any(char::is_control) {
        return Err(invalid(format!(
            "{key} must be at most {maximum} bytes without control characters"
        )));
    }
    Ok(Some(text))
}

fn has_parent_component(path: &Path) -> bool {
    path.components()
        .any(|component| matches!(component, Component::ParentDir))
}

fn canonical_workspace(root: &Path) -> Result<PathBuf, (i64, String)> {
    let canonical = fs::canonicalize(root).map_err(|_| invalid("workspace is unavailable"))?;
    if !canonical.is_dir() {
        return Err(invalid("workspace is not a directory"));
    }
    Ok(canonical)
}

fn workspace_confined_error() -> (i64, String) {
    (FORBIDDEN, "directory escapes the workspace".to_owned())
}

fn confined_existing_path(root: &Path, joined: &Path) -> Result<PathBuf, (i64, String)> {
    let canonical = fs::canonicalize(joined).map_err(|_| workspace_confined_error())?;
    if !canonical.starts_with(root) || !canonical.is_dir() {
        return Err(workspace_confined_error());
    }
    Ok(canonical)
}

fn confined_directory(root: &Path, candidate: &Path) -> Result<PathBuf, (i64, String)> {
    if candidate.is_absolute() || has_parent_component(candidate) {
        return Err(workspace_confined_error());
    }
    confined_existing_path(root, &root.join(candidate))
}

fn split_completion_word(word: &str) -> (PathBuf, String, String) {
    let stripped = word.strip_prefix('@').unwrap_or(word);
    let path = Path::new(stripped);
    let needle = path
        .file_name()
        .map_or(String::new(), |name| name.to_string_lossy().into_owned());
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    let prefix = parent.map_or(String::new(), |parent| {
        let mut value = parent.to_string_lossy().into_owned();
        value.push('/');
        value
    });
    (
        parent.map_or_else(PathBuf::new, Path::to_path_buf),
        needle,
        prefix,
    )
}

fn hidden_completion_name(name: &str) -> bool {
    const EXACT_NAMES: &[&str] = &[
        ".git",
        ".auth.json",
        ".credentials",
        ".git-credentials",
        ".htpasswd",
        ".netrc",
        ".npmrc",
        ".op.env",
        ".pgpass",
        ".pypirc",
        ".bash_profile",
        ".bashrc",
        ".profile",
        ".zprofile",
        ".zshrc",
        "_netrc",
        "auth.json",
        "credentials",
        "credentials.json",
        "kubeconfig",
        "secrets",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
    ];
    const PREFIXES: &[&str] = &[".env", "id_dsa", "id_ecdsa", "id_ed25519", "id_rsa"];
    const SUFFIXES: &[&str] = &[
        ".jks",
        ".kdbx",
        ".key",
        ".kubeconfig",
        ".p12",
        ".pem",
        ".pfx",
        "_history",
    ];

    let folded = name.to_lowercase();
    EXACT_NAMES.contains(&folded.as_str())
        || PREFIXES.iter().any(|prefix| folded.starts_with(prefix))
        || SUFFIXES.iter().any(|suffix| folded.ends_with(suffix))
}

fn hidden_completion_path(root: &Path, path: &Path, home: Option<&HermesHome>) -> bool {
    let relative = path.strip_prefix(root).unwrap_or(path);
    if check_raw_path(relative).is_err() {
        return true;
    }
    let sensitive_name = relative.components().any(|component| {
        let Component::Normal(name) = component else {
            return true;
        };
        name.to_str().is_none_or(hidden_completion_name)
    });
    sensitive_name || is_sensitive_home_credential_path(relative, home.map(HermesHome::root))
}

fn completion_items(
    root: &Path,
    directory: &Path,
    needle: &str,
    prefix: &str,
    home: Option<&HermesHome>,
) -> Result<(Vec<Value>, bool), (i64, String)> {
    let entries = fs::read_dir(directory).map_err(|_| invalid("directory cannot be read"))?;
    let mut matched = Vec::new();
    let mut scan_truncated = false;
    for (index, entry) in entries.enumerate() {
        if index >= MAX_COMPLETION_SCAN {
            scan_truncated = true;
            break;
        }
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with(needle) || hidden_completion_path(root, &path, home) {
            continue;
        }
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.file_type().is_symlink() || !(metadata.is_dir() || metadata.is_file()) {
            continue;
        }
        let is_directory = metadata.is_dir();
        let suffix = if is_directory { "/" } else { "" };
        matched.push(json!({
            "text": format!("{prefix}{name}{suffix}"),
            "display": format!("{name}{suffix}"),
            "meta": if is_directory { "directory" } else { "file" },
        }));
    }
    matched.sort_by(|left, right| {
        left.get("text")
            .and_then(Value::as_str)
            .cmp(&right.get("text").and_then(Value::as_str))
    });
    let truncated = scan_truncated || matched.len() > MAX_COMPLETION_ITEMS;
    matched.truncate(MAX_COMPLETION_ITEMS);
    Ok((matched, truncated))
}

fn complete_path(state: &RuntimeState, object: &Map<String, Value>) -> RpcResult {
    let root = state
        .agent
        .workspace_root()
        .ok_or_else(|| invalid("workspace completion is not configured"))?;
    let root = canonical_workspace(root)?;
    let cwd = optional_raw_string(object, "cwd", 1_024)?.unwrap_or("");
    let directory = confined_directory(&root, Path::new(cwd))?;
    let word = optional_raw_string(object, "word", 1_024)?.unwrap_or("");
    let (relative_parent, needle, prefix) = split_completion_word(word);
    if relative_parent.is_absolute() || has_parent_component(&relative_parent) {
        return Err(workspace_confined_error());
    }
    let listing = directory.join(&relative_parent);
    let listing = confined_existing_path(&root, &listing)?;
    let (items, truncated) =
        completion_items(&root, &listing, &needle, &prefix, state.agent.hermes_home())?;
    Ok(json!({"items": items, "truncated": truncated}))
}

fn owned_child(
    state: &RuntimeState,
    conn_id: u64,
    parent: &SessionId,
    child_id: &str,
) -> Result<Option<SessionMetadata>, (i64, String)> {
    if !crate::server::valid_session_id(child_id) {
        return Ok(None);
    }
    let child = SessionId(child_id.to_owned());
    if ensure_ws_session_access(state, conn_id, child_id).is_err() {
        return Ok(None);
    }
    let metadata = state
        .store
        .get_session_snapshot(&child)
        .map_err(|error| internal_error(&error))?;
    Ok(metadata.filter(|metadata| metadata.parent_session_id.as_ref() == Some(parent)))
}

fn utf8_tail(mut text: String, maximum: usize) -> (String, bool) {
    if text.len() <= maximum {
        return (text, false);
    }
    let boundary = text.floor_char_boundary(text.len() - maximum);
    let tail = text[boundary..].to_owned();
    text.clear();
    (tail, true)
}

/// Redact the complete input first, then apply the byte budget so a secret
/// straddling the truncation boundary cannot leak as a partial value.
fn redacted_bounded(state: &RuntimeState, text: &str, maximum: usize) -> (String, bool) {
    let redacted = redacted_text(state, text);
    let boundary = redacted.floor_char_boundary(redacted.len().min(maximum));
    let truncated = boundary < redacted.len();
    (redacted[..boundary].to_owned(), truncated)
}

fn subagent_tail(state: &RuntimeState, conn_id: u64, object: &Map<String, Value>) -> RpcResult {
    let parent = checked_session_snapshot(state, conn_id, object)?;
    let child_id = bounded_string(object, "subagent_id", 128)?
        .ok_or_else(|| invalid("subagent_id is required"))?;
    let Some(child) = owned_child(state, conn_id, &parent, child_id)? else {
        return Ok(json!({
            "subagent_id": child_id,
            "available": false,
            "text": "",
            "truncated": false,
        }));
    };
    let offset = child.message_count.saturating_sub(64);
    let page = state
        .store
        .load_messages_page_bounded_snapshot(&child.id, None, offset, 64, 64 * 1024)
        .map_err(|error| internal_error(&error))?;
    let text = page
        .messages
        .iter()
        .map(|message| message.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let text = redacted_text(state, &text);
    let (text, mut truncated) = utf8_tail(text, MAX_TRANSCRIPT_TAIL_BYTES);
    truncated |= offset > 0 || page.has_more;
    Ok(json!({
        "subagent_id": child_id,
        "available": true,
        "text": text,
        "truncated": truncated,
    }))
}

fn checkpoint_json(info: &CheckpointInfo) -> Value {
    json!({
        "hash": info.commit,
        "id": info.id,
        "turn": info.turn,
        "timestamp": info.created_at_epoch_secs.to_string(),
        "message": info.summary,
    })
}

async fn session_checkpoints(
    state: &Arc<RuntimeState>,
    session_id: &SessionId,
) -> Result<Option<Vec<CheckpointInfo>>, (i64, String)> {
    state
        .agent
        .list_checkpoints(session_id)
        .await
        .map_err(|error| internal_error(&error))
}

async fn rollback_list(state: &Arc<RuntimeState>, session_id: SessionId) -> RpcResult {
    let Some(checkpoints) = session_checkpoints(state, &session_id).await? else {
        return Ok(json!({"enabled": false, "checkpoints": [], "undo_hint": null}));
    };
    let hint = checkpoints.first().map(undo_hint);
    let rows = checkpoints.iter().map(checkpoint_json).collect::<Vec<_>>();
    Ok(json!({"enabled": true, "checkpoints": rows, "undo_hint": hint}))
}

fn selector_index(object: &Map<String, Value>) -> Result<Option<usize>, (i64, String)> {
    let Some(value) = object.get("index") else {
        return Ok(None);
    };
    let Some(index) = value.as_u64().filter(|index| *index > 0) else {
        return Err(invalid("checkpoint index must be a positive integer"));
    };
    Ok(Some(
        usize::try_from(index).map_err(|_| invalid("checkpoint index is too large"))?,
    ))
}

async fn resolve_checkpoint(
    state: &Arc<RuntimeState>,
    session_id: &SessionId,
    object: &Map<String, Value>,
) -> Result<CheckpointInfo, (i64, String)> {
    let hash = bounded_string(object, "hash", 128)?;
    let alternate = bounded_string(object, "checkpoint_id", 128)?;
    if hash.is_some() && alternate.is_some() && hash != alternate {
        return Err(invalid("hash and checkpoint_id must match"));
    }
    let selector = hash.or(alternate);
    let index = selector_index(object)?;
    if selector.is_none() && index.is_none() {
        return Err(invalid("hash, checkpoint_id, or index is required"));
    }
    if selector.is_some_and(|selector| !selector.bytes().all(|byte| byte.is_ascii_digit()))
        && index.is_some()
    {
        return Err(invalid("a hash cannot be combined with a checkpoint index"));
    }
    let checkpoints = session_checkpoints(state, session_id)
        .await?
        .ok_or_else(|| invalid("checkpointing is disabled"))?;
    let numeric_index = selector
        .filter(|selector| selector.bytes().all(|byte| byte.is_ascii_digit()))
        .map(|selector| {
            selector
                .parse::<usize>()
                .map_err(|_| invalid("checkpoint index is too large"))
        })
        .transpose()?;
    let index = numeric_index.or(index);
    if let Some(index) = index {
        if index == 0 {
            return Err(invalid("checkpoint index must be positive"));
        }
        return checkpoints
            .get(index - 1)
            .cloned()
            .ok_or((NOT_FOUND, "Checkpoint not found".to_owned()));
    }
    let Some(selector) = selector else {
        return Err(invalid("checkpoint selector is required"));
    };
    checkpoints
        .into_iter()
        .find(|info| info.id == selector || info.commit == selector)
        .ok_or((NOT_FOUND, "Checkpoint not found".to_owned()))
}

async fn rollback_diff(
    state: &Arc<RuntimeState>,
    session_id: SessionId,
    object: &Map<String, Value>,
) -> RpcResult {
    let checkpoint = resolve_checkpoint(state, &session_id, object).await?;
    let diff = state
        .agent
        .checkpoint_diff(&session_id, &checkpoint.id)
        .await
        .map_err(|error| internal_error(&error))?;
    let (stat, stat_truncated) = redacted_bounded(state, &diff.stat, MAX_DIFF_STAT_BYTES);
    let (patch, patch_truncated) = redacted_bounded(state, &diff.diff, MAX_DIFF_PATCH_BYTES);
    Ok(json!({
        "stat": stat,
        "diff": patch,
        "truncated": diff.truncated || stat_truncated || patch_truncated,
    }))
}

async fn rollback_session_diff(state: &Arc<RuntimeState>, session_id: SessionId) -> RpcResult {
    let enabled = session_checkpoints(state, &session_id).await?.is_some();
    if !enabled {
        return Ok(json!({
            "enabled": false,
            "has_diff": false,
            "stat": "",
            "diff": "",
            "diff_lines": 0,
            "truncated": false,
        }));
    }
    let diff = state
        .agent
        .checkpoint_session_diff(&session_id)
        .await
        .map_err(|error| internal_error(&error))?;
    let Some(diff) = diff else {
        return Ok(json!({
            "enabled": true,
            "has_diff": false,
            "stat": "",
            "diff": "",
            "diff_lines": 0,
            "truncated": false,
        }));
    };
    let (stat, stat_truncated) = redacted_bounded(state, &diff.stat, MAX_DIFF_STAT_BYTES);
    let (patch, patch_truncated) = redacted_bounded(state, &diff.diff, MAX_DIFF_PATCH_BYTES);
    let has_diff = !(stat.trim().is_empty() && patch.trim().is_empty());
    Ok(json!({
        "enabled": true,
        "has_diff": has_diff,
        "stat": stat,
        "diff": patch,
        "diff_lines": patch.lines().count(),
        "truncated": diff.truncated || stat_truncated || patch_truncated,
    }))
}

fn file_version_string<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    required: bool,
) -> Result<Option<&'a str>, (i64, String)> {
    let Some(value) = object.get(key) else {
        return if required {
            Err(invalid(format!("{key} is required")))
        } else {
            Ok(None)
        };
    };
    if value.is_null() && !required {
        return Ok(None);
    }
    let Some(text) = value.as_str() else {
        return Err(invalid(format!("{key} must be a string")));
    };
    if text.trim().is_empty() || text.contains('\0') || text.len() > 32 * 1024 {
        return Err(invalid(format!("{key} must be a valid non-blank string")));
    }
    Ok(Some(text))
}

fn check_file_version_profile(
    state: &RuntimeState,
    object: &Map<String, Value>,
) -> Result<(), (i64, String)> {
    let Some(profile) = file_version_string(object, "profile", false)? else {
        return Ok(());
    };
    let active = state
        .agent
        .hermes_home()
        .map_or("default", |home| home.profile());
    if profile == active {
        Ok(())
    } else {
        Err((FORBIDDEN, "profile_mismatch".to_owned()))
    }
}

fn file_history_error(error: &HermesError) -> (i64, String) {
    match error {
        HermesError::Validation(message) => (INVALID_PARAMS, message.clone()),
        HermesError::NotFound(message) => (NOT_FOUND, message.clone()),
        HermesError::Security(message) => (FORBIDDEN, message.clone()),
        _ => internal_error(error),
    }
}

fn preview_json(preview: FileVersionPreview) -> Value {
    let mut object = Map::new();
    if let Some(text) = preview.text {
        object.insert("text".to_owned(), Value::String(text));
    }
    if let Some(image) = preview.image {
        object.insert("image".to_owned(), Value::String(image));
    }
    if let Some(diff) = preview.diff {
        object.insert("diff".to_owned(), Value::String(diff));
    }
    if let Some(unavailable) = preview.unavailable {
        object.insert("unavailable".to_owned(), Value::String(unavailable));
    }
    Value::Object(object)
}

fn enabled_file_history_json(history: FileHistory) -> Value {
    let mut object = Map::new();
    object.insert("enabled".to_owned(), Value::Bool(true));
    object.insert(
        "current_hash".to_owned(),
        Value::String(history.current_hash),
    );
    object.insert(
        "versions".to_owned(),
        Value::Array(
            history
                .versions
                .into_iter()
                .map(|version| {
                    json!({
                        "hash": version.hash,
                        "timestamp": version.timestamp,
                        "reason": version.reason,
                    })
                })
                .collect(),
        ),
    );
    if let Some(matches) = history.matches {
        object.insert("matches".to_owned(), Value::String(matches));
    }
    if let Some(preview) = history.preview {
        object.insert("preview".to_owned(), preview_json(preview));
    }
    Value::Object(object)
}

async fn rollback_file_history(
    state: &Arc<RuntimeState>,
    conn_id: u64,
    object: &Map<String, Value>,
) -> RpcResult {
    let path =
        file_version_string(object, "path", true)?.ok_or_else(|| invalid("path is required"))?;
    let hash = file_version_string(object, "hash", false)?;
    check_file_version_profile(state, object)?;
    let session_id = checked_session(state, conn_id, object)?;
    let history = state
        .agent
        .file_history(&session_id, path, hash)
        .await
        .map_err(|error| file_history_error(&error))?;
    history.map_or_else(
        || {
            Ok(json!({
                "enabled": false,
                "versions": [],
                "current_hash": "",
            }))
        },
        |history| Ok(enabled_file_history_json(history)),
    )
}

fn file_restore_error(error: &HermesError) -> String {
    match error {
        HermesError::Validation(message)
        | HermesError::Conflict(message)
        | HermesError::NotFound(message)
        | HermesError::Security(message)
        | HermesError::Tool(message) => message.clone(),
        _ => error.to_string(),
    }
}

async fn rollback_file_restore(
    state: &Arc<RuntimeState>,
    conn_id: u64,
    object: &Map<String, Value>,
) -> RpcResult {
    let path =
        file_version_string(object, "path", true)?.ok_or_else(|| invalid("path is required"))?;
    let hash =
        file_version_string(object, "hash", true)?.ok_or_else(|| invalid("hash is required"))?;
    let current_hash = file_version_string(object, "current_hash", true)?
        .ok_or_else(|| invalid("current_hash is required"))?;
    check_file_version_profile(state, object)?;
    let session_id = checked_session(state, conn_id, object)?;
    match state
        .agent
        .restore_file_version(&session_id, path, hash, current_hash)
        .await
    {
        Ok(()) => Ok(json!({"ok": true})),
        Err(error) => Ok(json!({"ok": false, "error": file_restore_error(&error)})),
    }
}

pub(super) async fn dispatch_async_read(
    method: &str,
    object: &Map<String, Value>,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<RpcResult> {
    match method {
        "rollback.list" => Some(
            async {
                let session_id = checked_session(state, conn_id, object)?;
                rollback_list(state, session_id).await
            }
            .await,
        ),
        "rollback.diff" => Some(
            async {
                let session_id = checked_session(state, conn_id, object)?;
                rollback_diff(state, session_id, object).await
            }
            .await,
        ),
        "rollback.file_history" => Some(rollback_file_history(state, conn_id, object).await),
        "rollback.session_diff" => Some(
            async {
                let session_id = checked_session(state, conn_id, object)?;
                rollback_session_diff(state, session_id).await
            }
            .await,
        ),
        _ => None,
    }
}

fn process_kill(state: &RuntimeState, conn_id: u64, object: &Map<String, Value>) -> RpcResult {
    let session_id = checked_session(state, conn_id, object)?;
    validate_process_owner_scope(state, object)?;
    let process_id = bounded_string(object, "process_id", 256)?
        .ok_or_else(|| invalid("process_id is required"))?;
    let killed = state
        .agent
        .kill_session_process(&session_id, process_id)
        .map_err(|error| internal_error(&error))?;
    Ok(json!({
        "status": if killed { "killed" } else { "not_found" },
        "session_id": session_id,
        "process_id": process_id,
    }))
}

fn optional_flag(
    object: &Map<String, Value>,
    first: &str,
    second: &str,
) -> Result<bool, (i64, String)> {
    let first_value = object.get(first);
    let second_value = object.get(second);
    if first_value.is_some() && second_value.is_some() && first_value != second_value {
        return Err(invalid(format!("{first} and {second} must match")));
    }
    first_value.or(second_value).map_or(Ok(false), |value| {
        value
            .as_bool()
            .ok_or_else(|| invalid(format!("{first} must be a boolean")))
    })
}

fn process_stop(state: &RuntimeState, conn_id: u64, object: &Map<String, Value>) -> RpcResult {
    let session_id = checked_session(state, conn_id, object)?;
    validate_process_owner_scope(state, object)?;
    let cancel = optional_flag(object, "delegations", "cancel_delegations")?;
    let killed = state
        .agent
        .stop_session_processes(&session_id)
        .map_err(|error| internal_error(&error))?;
    let delegations = if cancel {
        state
            .agent
            .stop_session(&session_id, "process stop requested")
            .map_err(|error| internal_error(&error))?
    } else {
        0
    };
    Ok(json!({"killed": killed, "delegations": delegations}))
}

async fn rollback_restore(
    state: &Arc<RuntimeState>,
    conn_id: u64,
    object: &Map<String, Value>,
) -> RpcResult {
    let session_id = checked_session(state, conn_id, object)?;
    let checkpoint = resolve_checkpoint(state, &session_id, object).await?;
    let restored = state
        .agent
        .rollback_checkpoint_by_id(&session_id, &checkpoint.id)
        .await
        .map_err(|error| internal_error(&error))?;
    // The restored checkpoint removed later transcript rows: the removed
    // turn may hold the result an "unchanged" skill-view stub points at. The
    // reset goes through the one shared helper, which clears the conversation's
    // stored ids - the physical segments whose rows the rewind can prune.
    crate::read_tracking::reset_read_tracking(&state.store, session_id.as_str());
    let directory = state.agent.workspace_root().map_or_else(
        || restored.workspace.to_string_lossy().into_owned(),
        |path| path.to_string_lossy().into_owned(),
    );
    Ok(json!({
        "success": true,
        "restored_to": restored.id,
        "turn": restored.turn,
        "directory": directory,
    }))
}

fn child_id(object: &Map<String, Value>) -> Result<&str, (i64, String)> {
    bounded_string(object, "subagent_id", 128)?.ok_or_else(|| invalid("subagent_id is required"))
}

fn subagent_interrupt(
    state: &RuntimeState,
    conn_id: u64,
    object: &Map<String, Value>,
) -> RpcResult {
    let parent = checked_session(state, conn_id, object)?;
    let child_id = child_id(object)?;
    if owned_child(state, conn_id, &parent, child_id)?.is_none() {
        return Err((NOT_FOUND, "Subagent not found".to_owned()));
    }
    let child = SessionId(child_id.to_owned());
    let delegation = state
        .agent
        .cancel_delegated_child(&parent, child_id)
        .map_err(|error| internal_error(&error))?;
    let active = state.controls.cancel(&child);
    Ok(json!({"found": delegation || active, "subagent_id": child_id}))
}

fn subagent_steer(state: &RuntimeState, conn_id: u64, object: &Map<String, Value>) -> RpcResult {
    let parent = checked_session(state, conn_id, object)?;
    let child_id = child_id(object)?;
    let text = optional_raw_string(object, "text", MAX_STEERING_BYTES)?
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| invalid("text must be non-empty and at most 8192 bytes"))?;
    if owned_child(state, conn_id, &parent, child_id)?.is_none() {
        return Err((NOT_FOUND, "Subagent not found".to_owned()));
    }
    let child = SessionId(child_id.to_owned());
    state
        .agent
        .steer(&child, text)
        .map_err(|error| internal_error(&error))?;
    Ok(json!({"status": "queued", "subagent_id": child_id, "text": text}))
}

pub(super) fn dispatch_read(
    method: &str,
    object: &Map<String, Value>,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<RpcResult> {
    match method {
        "complete.path" => Some(complete_path(state, object)),
        "mcp.catalog" => Some(Ok(mcp_catalog())),
        "subagent.tail" => Some(subagent_tail(state, conn_id, object)),
        _ => None,
    }
}

fn slash_response(
    id: Value,
    state: &RuntimeState,
    result: Result<Value, crate::session_commands::RpcRefusal>,
) -> Value {
    match result {
        Ok(result) => crate::ws_rpc::finish_read(state, id, Ok(result)),
        Err(refusal) => crate::server::ws_rpc_error(
            id,
            refusal.code,
            &refusal.message,
            refusal.data,
            state.secrets(),
        ),
    }
}

fn slash_home(state: &RuntimeState) -> Result<HermesHome, crate::session_commands::RpcRefusal> {
    if let Some(home) = state.agent.hermes_home() {
        return Ok(home.clone());
    }
    if let Some(root) = state.hermes_home.as_ref() {
        return HermesHome::new(root, hermes_core::DEFAULT_PROFILE).map_err(|error| {
            crate::session_commands::RpcRefusal::from((-32603, error.to_string()))
        });
    }
    Err(crate::session_commands::RpcRefusal::ordinary(
        crate::ws_rpc::NOT_FOUND,
        "No profile home is configured".to_owned(),
    ))
}

impl From<(i64, String)> for crate::session_commands::RpcRefusal {
    fn from((code, message): (i64, String)) -> Self {
        Self::ordinary(code, message)
    }
}

async fn execute_slash_read(
    read: crate::session_commands::ViewerRead,
    state: &Arc<RuntimeState>,
    metadata: &SessionMetadata,
    workspace: &Path,
    args: &str,
) -> Result<Value, crate::session_commands::RpcRefusal> {
    use crate::session_commands::ViewerRead;

    let (enabled_toolsets, delivery_adapters) = crate::session_commands::session_info_values(state);
    let mut output = json!({
        "metadata": metadata,
        "enabled_toolsets": enabled_toolsets,
        "delivery_adapters": delivery_adapters,
    });
    match read {
        ViewerRead::Status => {
            output["active"] = json!(state.controls.has_active_turn(&metadata.id));
            output["owned_by_connection"] = json!(state.local_sessions.contains(&metadata.id));
        }
        ViewerRead::Context => {
            output["stored_message_count"] = json!(metadata.message_count);
        }
        ViewerRead::Usage => {
            output["usage"] = json!(metadata.usage);
            output["total_tokens"] = json!(metadata.usage.total());
        }
        ViewerRead::Help => {
            output["text"] = json!(
                "Viewer reads: /status, /context, /usage, /model, /help, /version, /whoami, /profile, /skills"
            );
        }
        ViewerRead::Version => {
            output["version"] = json!(crate::CRATE_VERSION);
        }
        ViewerRead::Whoami | ViewerRead::Profile => {
            output["profile"] = json!(crate::session_commands::active_profile(state));
        }
        ViewerRead::Skills => {
            let home = slash_home(state)?;
            let skills =
                crate::session_commands::chat_workspace_skills(home, workspace.to_path_buf())
                    .await
                    .map_err(|error| {
                        crate::session_commands::RpcRefusal::from(internal_error(&error))
                    })?;
            output["skills"] = json!(skills);
        }
        ViewerRead::Model => {
            let config = state.agent.hermes_config();
            let raw_config = state
                .agent
                .hermes_home()
                .and_then(|home| crate::model_route::raw_config_json(Some(home)));
            let status = crate::session_commands::model_route_status(
                &state.store,
                &metadata.id,
                args,
                config,
                raw_config.as_ref(),
            )?;
            output["model_route"] = status;
        }
    }
    Ok(json!({
        "session_id": metadata.id,
        "command": read.name(),
        "read_only": true,
        "output": output,
    }))
}

/// Dispatch `slash.exec` through the same source admission as direct RPC.
pub(crate) async fn handle_slash_exec(
    value: &Value,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<Value> {
    if value.get("method").and_then(Value::as_str) != Some("slash.exec") {
        return None;
    }
    let id = value.get("id").cloned().unwrap_or(Value::Null);
    let empty = Map::new();
    let params = value.get("params").unwrap_or(&Value::Null);
    let object = params.as_object().unwrap_or(&empty);
    let result = async {
        let session_id =
            required_session(object).map_err(crate::session_commands::RpcRefusal::from)?;
        ensure_ws_session_access(state, conn_id, session_id.as_str())
            .map_err(crate::session_commands::RpcRefusal::from)?;
        let input = crate::session_commands::bounded_slash_command(object)?;
        let command = crate::session_commands::parse_slash_command(input)
            .map_err(crate::session_commands::slash_params_error)?;
        let metadata = stored_session_snapshot(state, &session_id)
            .map_err(crate::session_commands::RpcRefusal::from)?;
        let exact_local = state.local_sessions.contains(&session_id);
        let source =
            crate::session_commands::classify_session_source(exact_local, &metadata.platform);
        let workspace = if source == crate::session_commands::SessionSourceClass::Local {
            state
                .agent
                .workspace_root()
                .map_or_else(|| PathBuf::from(&metadata.cwd), Path::to_path_buf)
        } else {
            PathBuf::from(&metadata.cwd)
        };
        if command.kind() == crate::session_commands::CommandKind::InteractiveSkill
            && source != crate::session_commands::SessionSourceClass::Local
        {
            let home = slash_home(state)?;
            let exists = crate::session_commands::chat_workspace_skill_exists(
                home,
                workspace.clone(),
                command.label().trim_start_matches('/'),
            )
            .await
            .map_err(|error| crate::session_commands::RpcRefusal::from(internal_error(&error)))?;
            if !exists {
                return Err(crate::session_commands::RpcRefusal::unsupported());
            }
        }
        let admission = crate::session_commands::admit_session_command(
            exact_local,
            &metadata.platform,
            &command,
        )
        .map_err(crate::session_commands::RpcRefusal::from)?;
        match command.kind() {
            crate::session_commands::CommandKind::ViewerRead(read) => {
                execute_slash_read(
                    read,
                    state,
                    &metadata,
                    &workspace,
                    crate::session_commands::slash_command_arguments(input),
                )
                .await
            }
            crate::session_commands::CommandKind::WorkspaceDiff
                if admission == crate::session_commands::SessionAdmission::Local =>
            {
                dispatch_async_read("rollback.session_diff", object, state, conn_id)
                    .await
                    .unwrap_or_else(|| {
                        Err((
                            crate::ws_rpc::INTERNAL_ERROR,
                            "workspace diff is unavailable".to_owned(),
                        ))
                    })
                    .map_err(crate::session_commands::RpcRefusal::from)
            }
            _ => Err(crate::session_commands::RpcRefusal::unsupported()),
        }
    }
    .await;
    Some(slash_response(id, state, result))
}

async fn run_blocking_rpc(
    state: Arc<RuntimeState>,
    object: Map<String, Value>,
    operation: fn(&RuntimeState, &Map<String, Value>) -> RpcResult,
    serialize_profile: bool,
) -> RpcResult {
    match tokio::task::spawn_blocking(move || {
        let _profile_guard = serialize_profile.then(profile_lock);
        operation(&state, &object)
    })
    .await
    {
        Ok(result) => result,
        Err(_) => Err((
            crate::ws_rpc::INTERNAL_ERROR,
            "Blocking RPC task failed".to_owned(),
        )),
    }
}

pub(super) async fn dispatch_write(
    method: &str,
    object: &Map<String, Value>,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<RpcResult> {
    if let Err(refusal) = state.check_ws_write_allowed(method) {
        return Some(Err((refusal.ws_code(), refusal.ws_reason().to_owned())));
    }
    match method {
        "process.kill" => Some(process_kill(state, conn_id, object)),
        "process.stop" => Some(process_stop(state, conn_id, object)),
        "rollback.file_restore" => Some(rollback_file_restore(state, conn_id, object).await),
        "rollback.restore" => Some(rollback_restore(state, conn_id, object).await),
        "subagent.interrupt" => Some(subagent_interrupt(state, conn_id, object)),
        "subagent.steer" => Some(subagent_steer(state, conn_id, object)),
        "mcp.servers.add" => {
            Some(run_blocking_rpc(Arc::clone(state), object.clone(), mcp_server_add, true).await)
        }
        "mcp.servers.remove" => {
            Some(run_blocking_rpc(Arc::clone(state), object.clone(), mcp_server_remove, true).await)
        }
        "mcp.servers.set_api_key" => Some(
            run_blocking_rpc(
                Arc::clone(state),
                object.clone(),
                mcp_server_set_api_key,
                true,
            )
            .await,
        ),
        "mcp.servers.test" => {
            Some(run_blocking_rpc(Arc::clone(state), object.clone(), mcp_server_test, false).await)
        }
        _ => None,
    }
}

struct McpPreset {
    name: &'static str,
    description: &'static str,
    transport: &'static str,
    command: Option<&'static str>,
    args: &'static [&'static str],
    env_vars: &'static [&'static str],
    auth: &'static str,
}

const MCP_PRESETS: &[McpPreset] = &[
    McpPreset {
        name: "brave-search",
        description: "Web search through a curated search connector",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-brave-search"],
        env_vars: &["BRAVE_API_KEY"],
        auth: "bearer",
    },
    McpPreset {
        name: "context7",
        description: "Up-to-date library documentation lookup",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@upstash/context7-mcp"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "fetch",
        description: "Bounded HTTP content retrieval",
        transport: "stdio",
        command: Some("uvx"),
        args: &["mcp-server-fetch"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "filesystem",
        description: "Filesystem access with server-side directory confinement",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-filesystem"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "github",
        description: "Repository and issue integration",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-github"],
        env_vars: &["GITHUB_TOKEN"],
        auth: "bearer",
    },
    McpPreset {
        name: "memory",
        description: "Local knowledge graph storage",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-memory"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "playwright",
        description: "Browser automation and page inspection",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@playwright/mcp"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "postgres",
        description: "PostgreSQL schema and query integration",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-postgres"],
        env_vars: &["DATABASE_URL"],
        auth: "none",
    },
    McpPreset {
        name: "sequential-thinking",
        description: "Structured multi-step reasoning support",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-sequential-thinking"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "sqlite",
        description: "Local SQLite database integration",
        transport: "stdio",
        command: Some("uvx"),
        args: &["mcp-server-sqlite"],
        env_vars: &["SQLITE_DB_PATH"],
        auth: "none",
    },
];

fn mcp_catalog() -> Value {
    let presets = MCP_PRESETS
        .iter()
        .map(|preset| {
            json!({
                "name": preset.name,
                "description": preset.description,
                "transport": preset.transport,
                "command": preset.command,
                "args": preset.args,
                "env_vars": preset.env_vars,
                "auth": preset.auth,
                "ws_add_supported": preset.transport != "stdio",
                "requires_cli": preset.transport == "stdio",
            })
        })
        .collect::<Vec<_>>();
    json!({"presets": presets, "count": MCP_PRESETS.len()})
}

fn valid_server_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn server_name(object: &Map<String, Value>) -> Result<&str, (i64, String)> {
    let name = bounded_string(object, "name", 64)?.ok_or_else(|| invalid("name is required"))?;
    if !valid_server_name(name) {
        return Err(invalid("name must match [a-zA-Z0-9._-]{1,64}"));
    }
    Ok(name)
}

fn generated_env_var(name: &str) -> String {
    let normalized = name
        .bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() {
                char::from(byte).to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect::<String>();
    let digest = Redactor::sha256_hex(name.as_bytes());
    let suffix = digest.get(..4).unwrap_or(&digest).to_ascii_uppercase();
    format!("MCP_{normalized}_{suffix}_TOKEN")
}

fn validate_server_owned_env_var(name: &str, env_var: &str) -> Result<(), (i64, String)> {
    let generated = generated_env_var(name);
    if env_var != generated.as_str()
        || !env_var.starts_with("MCP_")
        || is_known_env_secret_key(env_var)
        || is_dangerous_env_key(env_var)
    {
        return Err(invalid(
            "env_var must be the server-owned generated MCP_*_TOKEN value",
        ));
    }
    Ok(())
}

fn validate_api_env_var(name: &str) -> Result<(), (i64, String)> {
    let valid_shape = (2..=MAX_MCP_ENV_BYTES).contains(&name.len())
        && name
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_uppercase())
        && name
            .bytes()
            .skip(1)
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_');
    if !valid_shape || is_dangerous_env_key(name) || is_known_env_secret_key(name) {
        return Err(invalid(
            "env_var must match [A-Z][A-Z0-9_]* and not affect process execution",
        ));
    }
    Ok(())
}

fn validate_reference_env_var(name: &str) -> Result<(), (i64, String)> {
    let valid_shape = (2..=128).contains(&name.len())
        && name
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_uppercase())
        && name
            .bytes()
            .skip(1)
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_');
    if !valid_shape || is_dangerous_env_key(name) {
        return Err(invalid("credential environment reference is invalid"));
    }
    Ok(())
}

fn active_home(state: &RuntimeState) -> Result<HermesHome, (i64, String)> {
    if let Some(home) = state.agent.hermes_home() {
        return Ok(home.clone());
    }
    if let Some(root) = state.hermes_home.as_ref() {
        return HermesHome::new(root, hermes_core::DEFAULT_PROFILE)
            .map_err(|error| internal_error(&error));
    }
    Err((NOT_FOUND, "No profile home is configured".to_owned()))
}

fn profile_lock() -> MutexGuard<'static, ()> {
    match PROFILE_MUTATION_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn map_config_error(error: HermesError) -> (i64, String) {
    match error {
        HermesError::Config(_) | HermesError::Validation(_) => {
            invalid("profile configuration is invalid")
        }
        other => internal_error(&other),
    }
}

fn load_profile_config(home: &HermesHome) -> Result<HermesConfig, (i64, String)> {
    HermesConfig::load(&home.config_file()).map_err(map_config_error)
}

#[cfg(test)]
fn write_profile_secret(
    home: &HermesHome,
    env_var: &str,
    value: &str,
) -> Result<(), (i64, String)> {
    SecretScope::mutate_locked(&home.env_file(), false, |scope| {
        scope.set(env_var, value)?;
        Ok((true, ()))
    })
    .map_err(|error| internal_error(&error))
}

/// Write a profile secret and return its previous value so a failed config save
/// can restore the `.env` file to its original state.
fn write_profile_secret_tracked(
    home: &HermesHome,
    env_var: &str,
    value: &str,
) -> Result<Option<String>, (i64, String)> {
    SecretScope::mutate_locked(&home.env_file(), false, |scope| {
        let previous = scope
            .get_respecting_empty(env_var)
            .map(|value| value.as_str().to_owned());
        scope.set(env_var, value)?;
        Ok((true, previous))
    })
    .map_err(|error| internal_error(&error))
}

fn restore_profile_secret(
    home: &HermesHome,
    env_var: &str,
    previous: Option<String>,
) -> Result<(), (i64, String)> {
    SecretScope::mutate_locked(&home.env_file(), false, |scope| {
        let changed = match previous {
            Some(value) => {
                scope.set(env_var, value)?;
                true
            }
            None => scope.remove(env_var),
        };
        Ok((changed, ()))
    })
    .map_err(|error| internal_error(&error))
}

fn delete_profile_secret(home: &HermesHome, env_var: &str) -> Result<(), (i64, String)> {
    SecretScope::mutate_locked(&home.env_file(), false, |scope| {
        let removed = scope.remove(env_var);
        Ok((removed, ()))
    })
    .map_err(|error| internal_error(&error))
}

fn preset_server(name: &str) -> Option<McpServerConfig> {
    MCP_PRESETS
        .iter()
        .find(|preset| preset.name == name)
        .map(|preset| McpServerConfig {
            transport: preset.transport.to_owned(),
            command: preset.command.map(str::to_owned),
            args: preset.args.iter().map(|arg| (*arg).to_owned()).collect(),
            bearer_token_env: preset.env_vars.first().map(|name| (*name).to_owned()),
            auth: Some(preset.auth.to_owned()),
            description: Some(preset.description.to_owned()),
            ..McpServerConfig::default()
        })
}

fn bounded_config_string(
    value: Option<&Value>,
    key: &str,
) -> Result<Option<String>, (i64, String)> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.as_str() else {
        return Err(invalid(format!("config.{key} must be a string")));
    };
    if text.len() > 4_096 || text.chars().any(char::is_control) {
        return Err(invalid(format!(
            "config.{key} is too long or contains controls"
        )));
    }
    Ok(Some(text.to_owned()))
}

fn parse_args(config: &Map<String, Value>) -> Result<Vec<String>, (i64, String)> {
    let Some(value) = config.get("args") else {
        return Ok(Vec::new());
    };
    let Some(args) = value.as_array() else {
        return Err(invalid("config.args must be an array"));
    };
    if args.len() > MAX_MCP_ARGUMENTS {
        return Err(invalid("config.args is too large"));
    }
    args.iter()
        .map(|arg| {
            let Some(arg) = arg.as_str() else {
                return Err(invalid("config.args entries must be strings"));
            };
            if arg.len() > MAX_MCP_ARGUMENT_BYTES || arg.chars().any(char::is_control) {
                return Err(invalid("config.args entry is invalid"));
            }
            Ok(arg.to_owned())
        })
        .collect()
}

fn secret_like_key(key: &str) -> bool {
    let lowered = key.to_ascii_lowercase();
    [
        "authorization",
        "token",
        "secret",
        "password",
        "credential",
        "cookie",
        "api_key",
        "apikey",
        "api-key",
        "database_url",
        "connection_string",
        "private_key",
        "access_key",
        "client_secret",
    ]
    .iter()
    .any(|needle| lowered.contains(needle))
}

fn placeholder_key(value: &str) -> Option<&str> {
    value
        .strip_prefix("${")
        .and_then(|value| value.strip_suffix('}'))
}

fn header_placeholder_key(value: &str) -> Option<&str> {
    placeholder_key(value).or_else(|| value.strip_prefix("Bearer ").and_then(placeholder_key))
}

fn placeholder_references_in(value: &str) -> Result<Vec<&str>, (i64, String)> {
    let mut references = Vec::new();
    let mut remaining = value;
    while let Some(start) = remaining.find("${") {
        let after = &remaining[start + 2..];
        let Some(end) = after.find('}') else {
            return Err(invalid("environment placeholder is not terminated"));
        };
        references.push(&after[..end]);
        remaining = &after[end + 1..];
    }
    Ok(references)
}

fn validate_value_references(
    field: &str,
    key: &str,
    value: &str,
    allowed_reference: Option<&str>,
    environment: bool,
) -> Result<(), (i64, String)> {
    let references = placeholder_references_in(value)?;
    if references.is_empty() {
        return Ok(());
    }
    let Some(allowed_reference) = allowed_reference else {
        return Err(invalid(format!(
            "config.{field}.{key} may only reference the server-owned MCP token"
        )));
    };
    let placeholder = format!("${{{allowed_reference}}}");
    let bearer_placeholder = format!("Bearer {placeholder}");
    let exact =
        value == placeholder.as_str() || (!environment && value == bearer_placeholder.as_str());
    if !exact {
        return Err(invalid(format!(
            "config.{field}.{key} may only reference the server-owned MCP token"
        )));
    }
    Ok(())
}

fn parse_string_map(
    config: &Map<String, Value>,
    field: &str,
    environment: bool,
    allowed_reference: Option<&str>,
) -> Result<BTreeMap<String, String>, (i64, String)> {
    let Some(value) = config.get(field) else {
        return Ok(BTreeMap::new());
    };
    let Some(entries) = value.as_object() else {
        return Err(invalid(format!("config.{field} must be an object")));
    };
    if entries.len() > MAX_MCP_ARGUMENTS {
        return Err(invalid(format!("config.{field} has too many entries")));
    }
    let mut parsed = BTreeMap::new();
    for (key, value) in entries {
        if key.len() > 128 || key.chars().any(char::is_control) {
            return Err(invalid(format!("config.{field} contains an invalid key")));
        }
        if environment && validate_api_env_var(key).is_err() {
            return Err(invalid("config.env contains an unsafe variable name"));
        }
        let Some(value) = value.as_str() else {
            return Err(invalid(format!("config.{field} values must be strings")));
        };
        if value.len() > MAX_MCP_ARGUMENT_BYTES || value.chars().any(char::is_control) {
            return Err(invalid(format!("config.{field} value is invalid")));
        }
        validate_value_references(field, key, value, allowed_reference, environment)?;
        if secret_like_key(key) {
            let reference = if environment {
                placeholder_key(value)
            } else {
                header_placeholder_key(value)
            };
            let Some(reference) = reference else {
                return Err(invalid(format!(
                    "config.{field}.{key} must reference the server-owned MCP token placeholder"
                )));
            };
            if Some(reference) != allowed_reference {
                return Err(invalid(format!(
                    "config.{field}.{key} may only reference the server-owned MCP token"
                )));
            }
        }
        parsed.insert(key.clone(), value.to_owned());
    }
    Ok(parsed)
}

fn merge_server_config(
    base: &mut McpServerConfig,
    config: &Map<String, Value>,
    allowed_reference: Option<&str>,
) -> Result<(), (i64, String)> {
    if let Some(transport) = bounded_config_string(config.get("transport"), "transport")? {
        base.transport = transport.trim().to_ascii_lowercase();
    }
    if let Some(command) = bounded_config_string(config.get("command"), "command")? {
        base.command = Some(command);
    }
    if let Some(url) = bounded_config_string(config.get("url"), "url")? {
        base.url = Some(url);
    }
    if config.contains_key("args") {
        base.args = parse_args(config)?;
    }
    if config.contains_key("env") {
        base.env = parse_string_map(config, "env", true, allowed_reference)?;
    }
    if config.contains_key("headers") {
        base.headers = parse_string_map(config, "headers", false, allowed_reference)?;
    }
    if let Some(auth) = bounded_config_string(config.get("auth"), "auth")? {
        base.auth = Some(auth);
    }
    if let Some(description) = bounded_config_string(config.get("description"), "description")? {
        base.description = Some(description);
    }
    if let Some(enabled) = config.get("enabled") {
        base.enabled = enabled
            .as_bool()
            .ok_or_else(|| invalid("config.enabled must be a boolean"))?;
    }
    if let Some(allow_private) = config.get("allow_private") {
        base.allow_private = allow_private
            .as_bool()
            .ok_or_else(|| invalid("config.allow_private must be a boolean"))?;
    }
    Ok(())
}

fn validate_server_transport(server: &McpServerConfig) -> Result<(), String> {
    let transport = server.transport.trim().to_ascii_lowercase();
    if transport == "stdio" {
        let Some(command) = server.command.as_deref() else {
            return Err("stdio command is not configured".to_owned());
        };
        if command.trim().is_empty()
            || command.len() > 4_096
            || command.chars().any(char::is_control)
        {
            return Err("stdio command is invalid".to_owned());
        }
        if server.args.len() > MAX_MCP_ARGUMENTS
            || server
                .args
                .iter()
                .any(|arg| arg.len() > MAX_MCP_ARGUMENT_BYTES || arg.chars().any(char::is_control))
        {
            return Err("stdio arguments are invalid".to_owned());
        }
        return Ok(());
    }
    if !matches!(transport.as_str(), "http" | "https" | "sse") {
        return Err("server transport is unsupported".to_owned());
    }
    let Some(url) = server.url.as_deref() else {
        return Err("server URL is not configured".to_owned());
    };
    SsrfPolicy::validate_url(url, server.allow_private)
        .map(|_| ())
        .map_err(|_| "server URL violates the outbound destination policy".to_owned())
}

fn validate_new_server(server: &McpServerConfig) -> Result<(), (i64, String)> {
    validate_server_transport(server).map_err(|error| (INVALID_PARAMS, error))?;
    if let Some(reference) = server.bearer_token_env.as_deref() {
        validate_reference_env_var(reference)?;
    }
    for (key, value) in &server.headers {
        if secret_like_key(key) {
            let Some(reference) = header_placeholder_key(value) else {
                return Err(invalid("secret headers must use environment placeholders"));
            };
            validate_reference_env_var(reference)?;
        }
    }
    Ok(())
}

fn validate_ws_rpc_url(raw: &str) -> Result<(), (i64, String)> {
    if raw.is_empty()
        || raw.len() > MAX_MCP_URL_BYTES
        || raw.trim() != raw
        || raw
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(invalid("MCP endpoint URL is invalid"));
    }
    if !raw.starts_with("https://") {
        return Err(invalid("MCP endpoint URL must use https"));
    }
    let parsed = SsrfPolicy::validate_url(raw, false)
        .map_err(|_| invalid("MCP endpoint URL violates the outbound destination policy"))?;
    if parsed.scheme() != "https"
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || raw.contains('?')
        || raw.contains('#')
    {
        return Err(invalid(
            "MCP endpoint URL must use https without credentials, query, or fragment",
        ));
    }
    Ok(())
}

fn validate_ws_rpc_server_transport(server: &McpServerConfig) -> Result<(), (i64, String)> {
    let transport = server.transport.trim().to_ascii_lowercase();
    if transport == "stdio" || server.command.is_some() || !server.args.is_empty() {
        return Err((FORBIDDEN, STDIO_FORBIDDEN.to_owned()));
    }
    if !matches!(transport.as_str(), "http" | "https" | "sse") {
        return Err(invalid("transport must be http, https, or sse"));
    }
    let Some(url) = server.url.as_deref() else {
        return Err(invalid("MCP endpoint URL is required"));
    };
    validate_ws_rpc_url(url)
}

fn validate_add_config(
    config: &Map<String, Value>,
    preset: Option<&str>,
) -> Result<(), (i64, String)> {
    if let Some(allow_private) = config.get("allow_private") {
        let allow_private = allow_private
            .as_bool()
            .ok_or_else(|| invalid("config.allow_private must be a boolean"))?;
        if allow_private {
            return Err((
                FORBIDDEN,
                "private network MCP endpoints cannot be configured over WS RPC".to_owned(),
            ));
        }
    }
    if preset.is_some_and(|name| {
        MCP_PRESETS
            .iter()
            .any(|preset| preset.name == name && preset.transport == "stdio")
    }) || config.contains_key("command")
        || config.contains_key("args")
    {
        return Err((FORBIDDEN, STDIO_FORBIDDEN.to_owned()));
    }
    if config.contains_key("bearer_token_env") {
        return Err((FORBIDDEN, BEARER_ENV_FORBIDDEN.to_owned()));
    }
    Ok(())
}

fn clean_summary_text(state: &RuntimeState, text: &str, hidden: &[&str]) -> String {
    let cleaned = hidden.iter().fold(text.to_owned(), |text, secret| {
        if secret.is_empty() {
            text
        } else {
            text.replace(secret, "[REDACTED]")
        }
    });
    redacted_text(state, &cleaned)
}

fn url_summary(state: &RuntimeState, raw: &str, hidden: &[&str]) -> String {
    match SsrfPolicy::validate_url(raw, true) {
        Ok(mut url) => {
            url.set_query(None);
            url.set_fragment(None);
            clean_summary_text(state, url.as_str(), hidden)
        }
        Err(_) => "<invalid>".to_owned(),
    }
}

fn server_summary(
    state: &RuntimeState,
    name: &str,
    server: &McpServerConfig,
    hidden: &[&str],
) -> Value {
    let command = server
        .command
        .as_deref()
        .map(|command| clean_summary_text(state, command, hidden));
    let args = server
        .args
        .iter()
        .map(|arg| Value::String(clean_summary_text(state, arg, hidden)))
        .collect::<Vec<_>>();
    let env = server
        .env
        .keys()
        .chain(server.bearer_token_env.iter())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    json!({
        "name": name,
        "transport": server.transport,
        "url": server.url.as_deref().map(|url| url_summary(state, url, hidden)),
        "command": command,
        "args": args,
        "env": env,
        "headers": server.headers.keys().collect::<Vec<_>>(),
        "auth": server.auth,
        "oauth_tokens_present": false,
        "enabled": server.enabled,
        "source": "config",
        "description": server.description.as_deref().map(|text| clean_summary_text(state, text, hidden)),
    })
}

/// Minimal set_api_key response summary. It deliberately omits `command`,
/// `args`, `url`, `description`, and every value so pre-existing CLI-managed
/// configuration strings cannot leak over WS RPC.
fn minimal_server_summary(name: &str, server: &McpServerConfig) -> Value {
    let env = server
        .env
        .keys()
        .chain(server.bearer_token_env.iter())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    json!({
        "name": name,
        "transport": server.transport,
        "enabled": server.enabled,
        "auth": server.auth,
        "env": env,
        "headers": server.headers.keys().collect::<Vec<_>>(),
        "redacted": true,
    })
}

fn optional_secret<'a>(
    object: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, (i64, String)> {
    let Some(value) = object.get(key) else {
        return Ok(None);
    };
    let Some(value) = value.as_str() else {
        return Err(invalid(format!("{key} must be a string")));
    };
    if value.is_empty() || value.len() > MAX_SECRET_BYTES || value.chars().any(char::is_control) {
        return Err(invalid(format!(
            "{key} must be non-empty, at most 4096 bytes, and contain no controls"
        )));
    }
    Ok(Some(value))
}

fn mcp_server_add(state: &RuntimeState, object: &Map<String, Value>) -> RpcResult {
    let name = server_name(object)?;
    let preset = bounded_string(object, "preset", 64)?;
    let config = object
        .get("config")
        .map(|value| {
            value
                .as_object()
                .ok_or_else(|| invalid("config must be an object"))
        })
        .transpose()?;
    if preset.is_none() && config.is_none() {
        return Err(invalid("preset and/or config is required"));
    }
    if let Some(config) = config {
        validate_add_config(config, preset)?;
    }
    let mut server = preset.map_or_else(
        || Ok(McpServerConfig::default()),
        |preset| preset_server(preset).ok_or_else(|| invalid("unknown MCP preset")),
    )?;
    let bearer = optional_secret(object, "bearer_token")?;
    let generated = generated_env_var(name);
    let allowed_reference = bearer.as_ref().map(|_| generated.as_str());
    if let Some(config) = config {
        merge_server_config(&mut server, config, allowed_reference)?;
    }
    server.allow_private = false;
    if bearer.is_some() {
        server.headers.insert(
            "Authorization".to_owned(),
            format!("Bearer ${{{generated}}}"),
        );
        server.bearer_token_env = Some(generated);
    }
    validate_ws_rpc_server_transport(&server)?;
    validate_new_server(&server)?;

    let home = active_home(state)?;
    let config_lock = config_file_lock(&home.config_file());
    let _config_guard = config_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _os_guard =
        hermes_core::config::config_file_os_lock(&home.config_file()).map_err(map_config_error)?;
    let mut config_document = load_profile_config(&home)?;
    if config_document.mcp_servers.contains_key(name) {
        return Err(invalid("MCP server already exists"));
    }
    if let Some(reference) = server.bearer_token_env.as_deref()
        && config_document
            .mcp_servers
            .values()
            .any(|existing| server_placeholder_references(existing).contains(reference))
    {
        return Err(invalid(
            "generated MCP credential key collides with an existing server",
        ));
    }
    config_document
        .mcp_servers
        .insert(name.to_owned(), server.clone());
    config_document
        .validate_serialized_size()
        .map_err(map_config_error)?;
    let written_secret =
        if let (Some(secret), Some(reference)) = (bearer, server.bearer_token_env.as_deref()) {
            Some((
                reference.to_owned(),
                write_profile_secret_tracked(&home, reference, secret)?,
            ))
        } else {
            None
        };
    if let Err(error) = config_document.save_atomic(&home.config_file()) {
        if let Some((reference, previous)) = written_secret {
            let _ = restore_profile_secret(&home, &reference, previous);
        }
        return Err(map_config_error(error));
    }
    let hidden = bearer.into_iter().collect::<Vec<_>>();
    Ok(json!({
        "ok": true,
        "name": name,
        "server": server_summary(state, name, &server, &hidden),
    }))
}

fn mcp_server_remove(state: &RuntimeState, object: &Map<String, Value>) -> RpcResult {
    let name = server_name(object)?;
    let home = active_home(state)?;
    let config_lock = config_file_lock(&home.config_file());
    let _config_guard = config_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _os_guard =
        hermes_core::config::config_file_os_lock(&home.config_file()).map_err(map_config_error)?;
    let mut config = load_profile_config(&home)?;
    let removed_server = config.mcp_servers.remove(name);
    let removed = removed_server.is_some();
    if let Some(removed_server) = removed_server {
        config
            .save_atomic(&home.config_file())
            .map_err(map_config_error)?;
        let generated = generated_env_var(name);
        if let Some(reference) = removed_server
            .bearer_token_env
            .as_deref()
            .filter(|reference| *reference == generated.as_str())
        {
            let still_referenced = config
                .mcp_servers
                .values()
                .any(|server| server_placeholder_references(server).contains(reference));
            if !still_referenced {
                delete_profile_secret(&home, reference)?;
            }
        }
    }
    Ok(json!({"ok": true, "removed": removed}))
}

fn mcp_server_set_api_key(state: &RuntimeState, object: &Map<String, Value>) -> RpcResult {
    let name = server_name(object)?;
    let value = optional_secret(object, "value")?.ok_or_else(|| invalid("value is required"))?;
    let env_var = match bounded_string(object, "env_var", MAX_MCP_ENV_BYTES)? {
        Some(requested) => {
            validate_server_owned_env_var(name, requested)?;
            requested.to_owned()
        }
        None => generated_env_var(name),
    };
    validate_server_owned_env_var(name, &env_var)?;
    let home = active_home(state)?;
    let config_lock = config_file_lock(&home.config_file());
    let _config_guard = config_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _os_guard =
        hermes_core::config::config_file_os_lock(&home.config_file()).map_err(map_config_error)?;
    let mut config = load_profile_config(&home)?;
    let server = config
        .mcp_servers
        .get_mut(name)
        .ok_or((NOT_FOUND, "MCP server not found".to_owned()))?;
    server.bearer_token_env = Some(env_var.clone());
    if server.transport.trim().eq_ignore_ascii_case("stdio") {
        server
            .env
            .insert(env_var.clone(), format!("${{{env_var}}}"));
    } else {
        server
            .headers
            .insert("Authorization".to_owned(), format!("Bearer ${{{env_var}}}"));
    }
    validate_new_server(server)?;
    let summary = minimal_server_summary(name, server);
    config
        .validate_serialized_size()
        .map_err(map_config_error)?;
    let previous = write_profile_secret_tracked(&home, &env_var, value)?;
    if let Err(error) = config.save_atomic(&home.config_file()) {
        let _ = restore_profile_secret(&home, &env_var, previous);
        return Err(map_config_error(error));
    }
    Ok(json!({"ok": true, "name": name, "env_var": env_var, "server": summary}))
}

pub(super) fn config_for_read(state: &RuntimeState) -> Result<HermesConfig, (i64, String)> {
    let home = match active_home(state) {
        Ok(home) => home,
        Err((NOT_FOUND, _)) => {
            return Ok(state.agent.hermes_config().cloned().unwrap_or_default());
        }
        Err(error) => return Err(error),
    };
    match fs::symlink_metadata(home.config_file()) {
        Ok(_) => load_profile_config(&home),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(state.agent.hermes_config().cloned().unwrap_or_default())
        }
        Err(error) => Err(internal_error(&HermesError::Io(error))),
    }
}

fn configured_server(
    state: &RuntimeState,
    home: &HermesHome,
    name: &str,
) -> Result<Option<McpServerConfig>, (i64, String)> {
    if let Some(server) = load_profile_config(home)?.mcp_servers.get(name) {
        return Ok(Some(server.clone()));
    }
    Ok(state
        .agent
        .hermes_config()
        .and_then(|config| config.mcp_servers.get(name))
        .cloned())
}

fn server_placeholder_references(server: &McpServerConfig) -> BTreeSet<String> {
    let mut references = BTreeSet::new();
    if let Some(reference) = server.bearer_token_env.as_ref() {
        references.insert(reference.clone());
    }
    for value in server.env.values().chain(server.headers.values()) {
        if let Ok(found) = placeholder_references_in(value) {
            references.extend(found.into_iter().map(str::to_owned));
        }
    }
    if server
        .env
        .iter()
        .any(|(key, value)| secret_like_key(key) && placeholder_key(value).is_none())
        || server
            .headers
            .iter()
            .any(|(key, value)| secret_like_key(key) && header_placeholder_key(value).is_none())
    {
        references.insert("invalid placeholder".to_owned());
    }
    references
}

fn readiness_error(
    state: &RuntimeState,
    home: &HermesHome,
    server: &McpServerConfig,
) -> Option<String> {
    if let Err(error) = validate_server_transport(server) {
        return Some(error);
    }
    if let Err(error) = validate_new_server(server) {
        return Some(error.1);
    }
    let Ok(scope) = SecretScope::load(&home.env_file(), false) else {
        return Some("profile credential store is unavailable".to_owned());
    };
    if server_placeholder_references(server)
        .iter()
        .any(|reference| scope.get(reference).is_none())
    {
        return Some("required environment value is not configured".to_owned());
    }
    let _ = state;
    None
}

fn mcp_server_test(state: &RuntimeState, object: &Map<String, Value>) -> RpcResult {
    let name = server_name(object)?;
    let home = active_home(state)?;
    let Some(server) = configured_server(state, &home, name)? else {
        return Ok(json!({
            "ok": false,
            "tools": [],
            "error": "MCP server not found",
            "oauth_needed": false,
            "oauth_tokens_present": false,
        }));
    };
    let error = readiness_error(state, &home, &server);
    let oauth = server
        .auth
        .as_deref()
        .is_some_and(|auth| auth.eq_ignore_ascii_case("oauth"));
    let oauth_tokens_present = false;
    Ok(json!({
        "ok": error.is_none(),
        "tools": [],
        "error": error,
        "oauth_needed": oauth && server.bearer_token_env.is_none(),
        "oauth_tokens_present": oauth_tokens_present,
    }))
}

/// Normalize a `theme.apply` RPC answer into a response object.
///
/// An empty or absent answer falls back to `unanswered`. A valid JSON object
/// answer is returned as-is. Any other answer (invalid JSON, or valid
/// non-object JSON such as `null`, `5`, `[]`, or `"ok"`) becomes
/// `{"success": true, "text": <answer>}` so a textual ack still reads as a
/// success instead of failing the RPC.
#[must_use]
pub fn normalize_theme_apply_response(
    answer: Option<&str>,
    unanswered: &Map<String, Value>,
) -> Map<String, Value> {
    let Some(answer) = answer.filter(|answer| !answer.is_empty()) else {
        return unanswered.clone();
    };
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(answer) {
        map
    } else {
        let mut normalized = Map::new();
        normalized.insert("success".to_owned(), Value::Bool(true));
        normalized.insert("text".to_owned(), Value::String(answer.to_owned()));
        normalized
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;
    use std::time::Duration;

    use hermes_security::PairingGate;
    use tokio::sync::watch;

    use crate::server::{
        EventSender, GatewayAgent, TestRouterOptions, TurnOutput,
        build_runtime_for_test_with_options,
    };

    use super::*;

    struct McpTestAgent;

    #[async_trait::async_trait]
    impl GatewayAgent for McpTestAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> Result<TurnOutput, HermesError> {
            Err(HermesError::Validation(
                "test agent does not execute turns".to_owned(),
            ))
        }
    }

    fn mcp_test_state(root: &Path) -> Arc<RuntimeState> {
        let pairing = PairingGate::new(b"mcp-size-test".to_vec()).unwrap();
        build_runtime_for_test_with_options(
            Arc::new(McpTestAgent),
            Arc::new(Mutex::new(pairing)),
            TestRouterOptions {
                hermes_home: Some(root.to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn process_owner_scope_isolates_the_same_session_key_across_profile_homes() {
        let mut object = Map::new();
        object.insert("session_id".to_owned(), json!("same-bare-session-key"));
        object.insert("process_id".to_owned(), json!("same-process-id"));

        for (profile, home) in [
            ("profile-a", Path::new("/profiles/profile-a")),
            ("profile-b", Path::new("/profiles/profile-b")),
        ] {
            let mut owned = object.clone();
            owned.insert("profile".to_owned(), json!(profile));
            owned.insert(
                "owner_home".to_owned(),
                json!(home.to_string_lossy().into_owned()),
            );
            assert!(process_owner_scope_matches(&owned, profile, Some(home)).is_ok());
            assert!(!process_owner_home_matches(
                "/profiles/other",
                Some(home),
                profile
            ));
        }

        assert!(!process_owner_home_matches(
            "/tenants/b/work",
            Some(Path::new("/tenants/a/work")),
            "work"
        ));

        let mut other_home = object.clone();
        other_home.insert("owner_home".to_owned(), json!("/profiles/profile-b"));
        let error = process_owner_scope_matches(
            &other_home,
            "profile-a",
            Some(Path::new("/profiles/profile-a")),
        )
        .unwrap_err();
        assert_eq!(error.0, FORBIDDEN);

        let mut other_profile = object;
        other_profile.insert("profile".to_owned(), json!("profile-b"));
        let error = process_owner_scope_matches(
            &other_profile,
            "profile-a",
            Some(Path::new("/profiles/profile-a")),
        )
        .unwrap_err();
        assert_eq!(error.0, FORBIDDEN);
    }

    fn config_at_yaml_limit() -> HermesConfig {
        let mut config = HermesConfig::default();
        config.mcp_servers.insert(
            "baseline".to_owned(),
            McpServerConfig {
                transport: "stdio".to_owned(),
                command: Some("baseline-server".to_owned()),
                ..McpServerConfig::default()
            },
        );
        let mut low = 0usize;
        let mut high = 2 * 1024 * 1024;
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            if let Some(server) = config.mcp_servers.get_mut("baseline") {
                server.description = Some("x".repeat(mid));
            }
            if config.validate_serialized_size().is_ok() {
                low = mid;
            } else {
                high = mid.saturating_sub(1);
            }
        }
        if let Some(server) = config.mcp_servers.get_mut("baseline") {
            server.description = Some("x".repeat(low));
        }
        assert!(config.validate_serialized_size().is_ok());
        config
    }

    // Passed as a `fn(&RuntimeState, &Map<String, Value>) -> RpcResult` handler to
    // `run_blocking_rpc`, so the `RpcResult` wrapper must stay even though this
    // always returns `Ok`.
    #[allow(clippy::unnecessary_wraps)]
    fn slow_profile_operation(_state: &RuntimeState, _object: &Map<String, Value>) -> RpcResult {
        std::thread::sleep(Duration::from_millis(100));
        Ok(json!({"completed": true}))
    }

    #[tokio::test(flavor = "current_thread")]
    async fn profile_mutations_do_not_block_the_async_runtime_thread() {
        let directory = tempfile::tempdir().unwrap();
        let state = mcp_test_state(directory.path());
        let operation = tokio::spawn(run_blocking_rpc(
            state,
            Map::new(),
            slow_profile_operation,
            true,
        ));
        tokio::time::timeout(
            Duration::from_millis(20),
            tokio::time::sleep(Duration::from_millis(1)),
        )
        .await
        .unwrap();
        let result = tokio::time::timeout(Duration::from_secs(2), operation)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(result["completed"], true);
    }

    #[tokio::test]
    async fn bare_model_executes_as_a_read_only_route_status() {
        let directory = tempfile::tempdir().unwrap();
        let state = mcp_test_state(directory.path());
        let metadata = SessionMetadata {
            id: SessionId("bare-model-read".to_owned()),
            title: "Chat".to_owned(),
            platform: "telegram".to_owned(),
            provider: "custom:typed".to_owned(),
            model: "typed-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: hermes_core::TokenUsage::default(),
            message_count: 0,
            created_at: time::OffsetDateTime::UNIX_EPOCH,
            updated_at: time::OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        };
        state.store.create_session(&metadata).unwrap();
        state
            .store
            .set_session_metadata_value(
                &metadata.id,
                &json!({
                    "_context_route": {
                        "model": "typed-model",
                        "provider": "custom:typed",
                        "base_url": "https://typed.example/v1",
                        "context_length": 128_000
                    }
                }),
            )
            .unwrap();
        let output = execute_slash_read(
            crate::session_commands::ViewerRead::Model,
            &state,
            &metadata,
            Path::new("/"),
            "",
        )
        .await
        .unwrap();
        assert_eq!(output["command"], "model");
        assert_eq!(output["read_only"], true);
        assert_eq!(output["output"]["model_route"]["model"], "typed-model");
        assert_eq!(
            output["output"]["model_route"]["base_url"],
            "https://typed.example/v1"
        );
        assert_eq!(output["output"]["model_route"]["context_max"], 128_000);
    }

    #[test]
    fn physical_segment_targets_cover_every_stored_id_of_a_conversation() {
        let temp = tempfile::tempdir().unwrap();
        let store = hermes_storage::StateStore::open(&temp.path().join("segments.db")).unwrap();
        let session = |id: &str, parent: Option<&str>| SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("session {id}"),
            platform: "fixture".to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
            usage: hermes_core::TokenUsage::default(),
            message_count: 0,
            created_at: time::OffsetDateTime::UNIX_EPOCH,
            updated_at: time::OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        };
        store.create_session(&session("root", None)).unwrap();
        store
            .create_session(&session("middle", Some("root")))
            .unwrap();
        store
            .create_session(&session("tip", Some("middle")))
            .unwrap();

        // A rewind of the current id also prunes rows the conversation left
        // in the segments it rotated away from, so the reset covers them all.
        assert_eq!(
            crate::read_tracking::physical_segment_targets(&store, "tip"),
            vec!["tip".to_owned(), "middle".to_owned(), "root".to_owned()]
        );
        // A conversation that never rotated names only itself.
        assert_eq!(
            crate::read_tracking::physical_segment_targets(&store, "root"),
            vec!["root".to_owned()]
        );
        // An unknown id cannot prove a lineage: the id itself is the whole
        // answer, so the reset still names what the store could prove.
        assert_eq!(
            crate::read_tracking::physical_segment_targets(&store, "missing"),
            vec!["missing".to_owned()]
        );
    }

    #[tokio::test]
    async fn oversized_mcp_add_preserves_config_and_secret_store() {
        let temp = tempfile::tempdir().unwrap();
        let home = HermesHome::new(temp.path().join("home"), hermes_core::DEFAULT_PROFILE).unwrap();
        home.ensure_layout().unwrap();
        config_at_yaml_limit()
            .save_atomic(&home.config_file())
            .unwrap();
        let original = fs::read(home.config_file()).unwrap();
        let state = mcp_test_state(home.root());

        let mut object = Map::new();
        object.insert("name".to_owned(), json!("oversized-add"));
        object.insert("bearer_token".to_owned(), json!("not-a-real-test-token"));
        object.insert(
            "config".to_owned(),
            json!({
                "transport": "https",
                "url": format!("https://mcp.example.invalid/{}", "a".repeat(4_000)),
            }),
        );
        let error = mcp_server_add(&state, &object).unwrap_err();
        assert_eq!(error.0, INVALID_PARAMS);
        assert_eq!(fs::read(home.config_file()).unwrap(), original);
        let reloaded = HermesConfig::load(&home.config_file()).unwrap();
        assert!(!reloaded.mcp_servers.contains_key("oversized-add"));
        assert!(!home.env_file().exists());
    }

    #[tokio::test]
    async fn oversized_mcp_set_api_key_preserves_config_and_secret_store() {
        let temp = tempfile::tempdir().unwrap();
        let home = HermesHome::new(temp.path().join("home"), hermes_core::DEFAULT_PROFILE).unwrap();
        home.ensure_layout().unwrap();
        config_at_yaml_limit()
            .save_atomic(&home.config_file())
            .unwrap();
        let original_config = fs::read(home.config_file()).unwrap();
        let env_var = generated_env_var("baseline");
        write_profile_secret(&home, &env_var, "existing-test-token").unwrap();
        let original_secrets = fs::read(home.env_file()).unwrap();
        let state = mcp_test_state(home.root());

        let mut object = Map::new();
        object.insert("name".to_owned(), json!("baseline"));
        object.insert("value".to_owned(), json!("replacement-test-token"));
        let error = mcp_server_set_api_key(&state, &object).unwrap_err();
        assert_eq!(error.0, INVALID_PARAMS);
        assert_eq!(fs::read(home.config_file()).unwrap(), original_config);
        assert_eq!(fs::read(home.env_file()).unwrap(), original_secrets);
    }

    #[tokio::test]
    async fn mcp_set_api_key_preserves_a_concurrent_config_setting() {
        let temp = tempfile::tempdir().unwrap();
        let home = HermesHome::new(temp.path().join("home"), hermes_core::DEFAULT_PROFILE).unwrap();
        home.ensure_layout().unwrap();
        let mut config = HermesConfig::default();
        config.mcp_servers.insert(
            "baseline".to_owned(),
            McpServerConfig {
                transport: "stdio".to_owned(),
                command: Some("baseline-server".to_owned()),
                ..McpServerConfig::default()
            },
        );
        // Another process saved this setting before the API-key edit reloads
        // the configuration under the lock.
        config.display.language = "zh".to_owned();
        config.save_atomic(&home.config_file()).unwrap();
        let state = mcp_test_state(home.root());

        let mut object = Map::new();
        object.insert("name".to_owned(), json!("baseline"));
        object.insert("value".to_owned(), json!("test-token"));
        mcp_server_set_api_key(&state, &object).unwrap();

        let saved = HermesConfig::load(&home.config_file()).unwrap();
        assert_eq!(saved.display.language, "zh");
        let env_var = generated_env_var("baseline");
        assert_eq!(
            saved
                .mcp_servers
                .get("baseline")
                .and_then(|server| server.bearer_token_env.as_deref()),
            Some(env_var.as_str())
        );
    }

    #[test]
    fn completion_confines_paths_filters_credentials_and_bounds_output() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("workspace");
        let outside = temp.path().join("outside");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(root.join("visible.txt"), "ok").unwrap();
        fs::write(root.join(".env"), "TOKEN=hidden").unwrap();
        fs::write(root.join(".env.local"), "TOKEN=hidden").unwrap();
        fs::write(root.join("auth.json"), "{}").unwrap();
        fs::write(root.join("id_rsa"), "hidden").unwrap();
        for index in 0..70 {
            fs::write(root.join(format!("item-{index:02}.txt")), "ok").unwrap();
        }
        let root = canonical_workspace(&root).unwrap();
        for hidden in [
            ".GIT",
            ".ENV.local",
            ".AUTH.JSON",
            ".CREDENTIALS",
            ".HTPASSWD",
            ".NETRC",
            ".NPMRC",
            ".PGPASS",
            ".PYPIRC",
            ".git-credentials",
            ".op.env",
            ".bash_history",
            ".bashrc",
            "_netrc",
            "AUTH.JSON",
            "CREDENTIALS",
            "CREDENTIALS.JSON",
            "ID_DSA.backup",
            "ID_ECDSA.backup",
            "ID_ED25519.backup",
            "ID_RSA.backup",
            "KUBECONFIG",
            "SECRETS",
            "SECRETS.JSON",
            "SECRETS.YAML",
            "SECRETS.YML",
            "archive.JKS",
            "archive.KDBX",
            "bundle.P12",
            "bundle.PFX",
            "certificate.PEM",
            "cluster.KUBECONFIG",
            "private.KEY",
        ] {
            assert!(hidden_completion_name(hidden), "listed {hidden}");
        }
        for visible in ["visible.txt", "credentials.txt", "environment", "keys.txt"] {
            assert!(!hidden_completion_name(visible), "hid {visible}");
        }
        let uniform = workspace_confined_error();
        let missing_outside = temp.path().join("missing-outside");
        let inside_file = root.join("visible.txt");
        for candidate in [
            Path::new("../outside"),
            Path::new("/definitely/outside"),
            missing_outside.as_path(),
            root.as_path(),
            inside_file.as_path(),
        ] {
            let error = confined_directory(&root, candidate).unwrap_err();
            assert_eq!(error, uniform, "candidate {candidate:?}");
            assert_eq!(error.0, FORBIDDEN);
            assert_eq!(error.1, "directory escapes the workspace");
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, root.join("escape")).unwrap();
            assert_eq!(
                confined_directory(&root, &root.join("escape")).unwrap_err(),
                uniform
            );
        }

        let (items, truncated) = completion_items(&root, &root, "", "", None).unwrap();
        assert_eq!(items.len(), MAX_COMPLETION_ITEMS);
        assert!(truncated);
        let serialized = Value::Array(items).to_string();
        for hidden in [".env", "auth.json", "id_rsa", "escape"] {
            assert!(
                !serialized.contains(hidden),
                "listed {hidden}: {serialized}"
            );
        }
        let (_, needle, prefix) = split_completion_word("@src/al");
        assert_eq!(needle, "al");
        assert_eq!(prefix, "src/");
    }

    #[test]
    fn profile_secret_updates_preserve_entries_and_use_owner_only_files() {
        let temp = tempfile::tempdir().unwrap();
        let home = HermesHome::new(temp.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        write_profile_secret(&home, "MCP_SAMPLE_TOKEN", "first-value").unwrap();
        write_profile_secret(&home, "OTHER_SAFE_VALUE", "second-value").unwrap();
        let saved = fs::read_to_string(home.env_file()).unwrap();
        assert!(saved.contains("MCP_SAMPLE_TOKEN"));
        assert!(saved.contains("OTHER_SAFE_VALUE"));
        assert!(saved.contains("first-value"));
        assert!(saved.contains("second-value"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(home.env_file()).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }

    #[test]
    fn api_key_and_transport_validation_fails_closed() {
        for rejected in [
            "OPENAI_API_KEY",
            "TELEGRAM_BOT_TOKEN",
            "PATH",
            "LD_PRELOAD",
            "DYLD_INSERT_LIBRARIES",
            "HERMES_TOKEN",
            "CARGO_HOME",
            "RUSTFLAGS",
            "A",
            "lower_KEY",
            "BAD-KEY",
        ] {
            assert!(
                validate_api_env_var(rejected).is_err(),
                "accepted {rejected}"
            );
        }
        assert!(validate_api_env_var("SAFE_API_KEY").is_ok());
        let mut newline = Map::new();
        newline.insert("value".to_owned(), json!("first\nINJECTED=1"));
        assert!(optional_secret(&newline, "value").is_err());

        let allowed = "MCP_SAFE_TOKEN";
        let mut headers = Map::new();
        headers.insert(
            "Authorization".to_owned(),
            json!("Bearer plaintext-never-accept"),
        );
        let mut config = Map::new();
        config.insert("headers".to_owned(), Value::Object(headers));
        assert!(parse_string_map(&config, "headers", false, Some(allowed)).is_err());
        config.insert(
            "headers".to_owned(),
            json!({"Authorization": "Bearer ${OPENAI_API_KEY}"}),
        );
        assert!(parse_string_map(&config, "headers", false, Some(allowed)).is_err());
        config.insert(
            "headers".to_owned(),
            json!({"X-Api-Key": "raw-secret-value"}),
        );
        assert!(parse_string_map(&config, "headers", false, Some(allowed)).is_err());
        config.insert(
            "headers".to_owned(),
            json!({"Authorization": format!("Bearer ${{{allowed}}}")}),
        );
        assert!(parse_string_map(&config, "headers", false, Some(allowed)).is_ok());

        let mut env = Map::new();
        env.insert("SAFE_VALUE".to_owned(), json!("${OPENAI_API_KEY}"));
        config.insert("env".to_owned(), Value::Object(env));
        assert!(parse_string_map(&config, "env", true, Some(allowed)).is_err());
        config.insert(
            "env".to_owned(),
            json!({"SAFE_VALUE": format!("${{{allowed}}}")}),
        );
        assert!(parse_string_map(&config, "env", true, Some(allowed)).is_ok());
        let loopback = McpServerConfig {
            transport: "http".to_owned(),
            url: Some("http://127.0.0.1:8080/mcp".to_owned()),
            ..McpServerConfig::default()
        };
        assert!(validate_server_transport(&loopback).is_err());
        let injected = McpServerConfig {
            command: Some("server\nmalicious".to_owned()),
            ..McpServerConfig::default()
        };
        assert!(validate_server_transport(&injected).is_err());

        let dashed = generated_env_var("foo-bar");
        let dotted = generated_env_var("foo.bar");
        let underscored = generated_env_var("foo_bar");
        assert_ne!(dashed, dotted);
        assert_ne!(dashed, underscored);
        assert_ne!(dotted, underscored);
        for (server, reference) in [
            ("foo-bar", dashed.as_str()),
            ("foo.bar", dotted.as_str()),
            ("foo_bar", underscored.as_str()),
        ] {
            assert!(validate_server_owned_env_var(server, reference).is_ok());
            assert!(!is_known_env_secret_key(reference));
        }
        for rejected in ["OPENAI_API_KEY", "TELEGRAM_BOT_TOKEN", "SAFE_API_KEY"] {
            assert!(validate_server_owned_env_var("foo-bar", rejected).is_err());
        }

        let mut private = Map::new();
        private.insert("allow_private".to_owned(), json!(true));
        assert_eq!(
            validate_add_config(&private, None).unwrap_err().0,
            FORBIDDEN
        );
        let mut stdio = Map::new();
        stdio.insert("command".to_owned(), json!("sh"));
        assert_eq!(validate_add_config(&stdio, None).unwrap_err().0, FORBIDDEN);
        assert_eq!(
            validate_add_config(&Map::new(), Some("memory"))
                .unwrap_err()
                .0,
            FORBIDDEN
        );
        let mut chosen = Map::new();
        chosen.insert("bearer_token_env".to_owned(), json!("OPENAI_API_KEY"));
        assert_eq!(validate_add_config(&chosen, None).unwrap_err().0, FORBIDDEN);
        assert!(validate_ws_rpc_url("http://mcp.example.invalid/mcp").is_err());
        assert!(validate_ws_rpc_url("https://mcp.example.invalid/mcp?x=1").is_err());
        assert!(validate_ws_rpc_url("https://user:pass@mcp.example.invalid/mcp").is_err());
        assert!(validate_ws_rpc_url("https://mcp.example.invalid/mcp").is_ok());
        let secure = McpServerConfig {
            transport: "https".to_owned(),
            url: Some("https://mcp.example.invalid/mcp".to_owned()),
            ..McpServerConfig::default()
        };
        assert!(validate_ws_rpc_server_transport(&secure).is_ok());
    }

    #[test]
    fn curated_catalog_is_bounded_deterministic_and_contains_no_secret_values() {
        let first = mcp_catalog();
        assert_eq!(first, mcp_catalog());
        assert_eq!(first["count"], 10);
        assert_eq!(first["presets"].as_array().unwrap().len(), 10);
        for name in [
            "brave-search",
            "context7",
            "fetch",
            "filesystem",
            "github",
            "memory",
            "playwright",
            "postgres",
            "sequential-thinking",
            "sqlite",
        ] {
            assert!(
                first["presets"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|preset| preset["name"] == name)
            );
        }
        let serialized = first.to_string();
        assert!(!serialized.contains("Bearer "));
        assert!(!serialized.contains("${"));
        for preset in first["presets"].as_array().unwrap() {
            if preset["transport"] == "stdio" {
                assert!(preset["requires_cli"].as_bool().unwrap_or(false));
                assert!(!preset["ws_add_supported"].as_bool().unwrap_or(true));
            }
        }
    }

    #[test]
    fn theme_apply_answers_normalize_to_object_responses() {
        let unanswered = json!({"applied": false, "text": "previous"})
            .as_object()
            .cloned()
            .unwrap();

        // An empty or absent answer keeps the unanswered map untouched.
        assert_eq!(
            normalize_theme_apply_response(None, &unanswered),
            unanswered
        );
        assert_eq!(
            normalize_theme_apply_response(Some(""), &unanswered),
            unanswered
        );

        // A valid JSON object answer is returned as-is.
        let object = json!({"success": true, "theme": "dark"})
            .as_object()
            .cloned()
            .unwrap();
        assert_eq!(
            normalize_theme_apply_response(
                Some(r#"{"success": true, "theme": "dark"}"#),
                &unanswered
            ),
            object
        );

        // Valid non-object JSON and plain text normalize to a textual success.
        for answer in ["null", "5", "[]", "\"ok\"", "theme applied, thanks"] {
            let normalized = normalize_theme_apply_response(Some(answer), &unanswered);
            assert_eq!(
                normalized.get("success"),
                Some(&Value::Bool(true)),
                "{answer}"
            );
            assert_eq!(
                normalized.get("text"),
                Some(&Value::String(answer.to_owned())),
                "{answer}"
            );
            assert_eq!(normalized.get("applied"), None, "{answer}");
        }
    }
}
