//! Peer workspace file passes: `/api/peer/files` and
//! `/api/peer/p/{profile}/files`.
//!
//! A peer pass is deliberately narrower than the gateway bearer: it carries
//! explicit scopes, and `agents:control` never implies `agents:files`. Every
//! target is confined to `<profile-home>/workspace` through
//! [`hermes_security::PathPolicy`], which canonicalizes the root and refuses
//! descriptor-relative symlink escapes. Directory reads list names only;
//! regular-file reads return bytes; uploads are bounded multipart writes to a
//! sibling temporary file followed by an atomic rename.
//!
//! The module also owns the peer-pass contract reported by `/api/status`.
//! Configuration and filesystem failures are rendered as neutral JSON errors;
//! profiles, installation identifiers, and host statistics never appear on the
//! signed-out surface.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, LazyLock};

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Request, State};
use axum::http::header::{AUTHORIZATION, CONTENT_DISPOSITION, CONTENT_LENGTH, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use futures_util::StreamExt as _;
use hermes_core::{DEFAULT_PROFILE, HermesError, validate_profile_name};
use hermes_security::PathPolicy;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::Sha256;
use time::OffsetDateTime;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use uuid::Uuid;

use crate::server::RuntimeState;

type HmacSha256 = Hmac<Sha256>;

/// Peer-access contract implemented by this module.
///
/// Contract 1 covered `agents:message` and `agents:control`; contract 2 adds
/// `agents:files`.
pub const PEER_ACCESS_CONTRACT: u32 = 2;

/// Prefix owned by the peer routes.
pub const PEER_PREFIX: &str = "/api/peer/";

/// Messaging scope (contract 1).
pub const SCOPE_MESSAGE: &str = "agents:message";

/// Control scope (contract 1).
pub const SCOPE_CONTROL: &str = "agents:control";

/// Workspace file scope (contract 2). Control does not imply it.
pub const SCOPE_FILES: &str = "agents:files";

/// Maximum bytes accepted for one uploaded file.
pub const MAX_PEER_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum bytes read back for one download.
pub const MAX_PEER_DOWNLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Maximum entries returned by one directory listing.
pub const MAX_PEER_DIRECTORY_ENTRIES: usize = 10_000;

/// Maximum accepted length of a decoded workspace path.
pub const MAX_PEER_PATH_BYTES: usize = 4_096;

/// Maximum concurrent peer file transfers (uploads and downloads).
pub const PEER_FILE_MAX_CONCURRENT_TRANSFERS: usize = 4;

const MAX_PEER_MULTIPART_HEADERS_BYTES: usize = 16 * 1024;
const MAX_PEER_MULTIPART_BYTES: usize = MAX_PEER_FILE_BYTES + 64 * 1024;
const MAX_PEER_PRINCIPAL_BYTES: usize = 128;
const MAX_PEER_PASS_BYTES: usize = 8_192;
const MAX_PEER_PASS_PAYLOAD_BYTES: usize = 4_096;
const MAX_PEER_ENV_FILE_BYTES: u64 = 1024 * 1024;
const PEER_FILE_STREAM_CHUNK_BYTES: usize = 64 * 1024;
const PEER_UPLOAD_STAGING_PREFIX: &str = ".peer-upload-";
const PEER_UPLOAD_STAGING_SUFFIX: &str = ".tmp";
const MAX_PRIVATE_KEY_MARKER_BYTES: usize = 64;
const PEER_PASS_ENV_KEYS: [&str; 2] = ["HERMES_PEER_PASS_SECRET", "HERMES_PEER_PASS_PROVIDER_KEY"];
const PEER_PASS_VERSION: &str = "hpp1";
const PEER_PASS_DEFAULT_TTL_SECONDS: i64 = 10 * 60;

static PEER_FILE_TRANSFERS: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(PEER_FILE_MAX_CONCURRENT_TRANSFERS)));

/// Audit events emitted by the peer file route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditEvent {
    /// One accepted peer request under `/api/peer/files`.
    PeerFile,
    /// A peer request refused for an authentication or scope reason.
    TokenAuthFailure,
}

impl AuditEvent {
    /// Stable event name written to the dashboard-auth audit log.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PeerFile => "peer_file",
            Self::TokenAuthFailure => "token_auth_failure",
        }
    }
}

impl std::fmt::Display for AuditEvent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Verified peer-pass holder and the explicit scopes the pass carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerPrincipal {
    /// Holder identifier written to audit records.
    pub principal: String,
    /// Issuing provider name, or `gateway` for the local key holder.
    pub provider: String,
    /// Explicit scopes. There is no implicit control-to-files expansion.
    pub scopes: BTreeSet<String>,
}

impl PeerPrincipal {
    /// Construct a principal from explicit scope names.
    #[must_use]
    pub fn new(principal: impl Into<String>, provider: impl Into<String>, scopes: &[&str]) -> Self {
        Self {
            principal: principal.into(),
            provider: provider.into(),
            scopes: scopes
                .iter()
                .filter(|scope| valid_scope(scope))
                .map(|scope| (*scope).to_owned())
                .collect(),
        }
    }

    /// Whether this pass carries `scope` exactly.
    #[must_use]
    pub fn has_scope(&self, scope: &str) -> bool {
        self.scopes.contains(scope)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct PeerPassClaims {
    sub: String,
    #[serde(default)]
    provider: String,
    #[serde(default)]
    scopes: Vec<String>,
    exp: i64,
}

/// Whether `scope` is one of the known agent-pass scopes.
#[must_use]
pub fn valid_scope(scope: &str) -> bool {
    matches!(scope, SCOPE_MESSAGE | SCOPE_CONTROL | SCOPE_FILES)
}

/// Return the peer-access contract version exposed by `/api/status`.
///
/// Contract 2 is advertised only when this gateway can actually verify a peer
/// pass: gateway auth must be enabled and at least one peer-pass verifier key
/// must be configured. Otherwise the route reports contract 0 (unavailable).
#[must_use]
pub(crate) fn peer_access_contract(state: &RuntimeState) -> u32 {
    if gateway_auth_enabled(state) && !peer_pass_secrets(state).is_empty() {
        PEER_ACCESS_CONTRACT
    } else {
        0
    }
}

/// Issue one signed peer-pass bearer.
///
/// The token format is `hpp1.<base64url(payload)>.<base64url(hmac)>`, signed
/// with `secret`. Scopes outside the agent-pass vocabulary are ignored. The
/// caller supplies the TTL; pass issuance itself has no ambient authority.
#[must_use]
pub fn issue_peer_pass(
    secret: &[u8],
    principal: &str,
    scopes: &[&str],
    ttl: std::time::Duration,
) -> Option<String> {
    if secret.is_empty() || !valid_principal(principal) {
        return None;
    }
    let ttl = i64::try_from(ttl.as_secs())
        .ok()
        .filter(|ttl| *ttl > 0)
        .unwrap_or(PEER_PASS_DEFAULT_TTL_SECONDS);
    let now = OffsetDateTime::now_utc().unix_timestamp();
    let claims = PeerPassClaims {
        sub: principal.to_owned(),
        provider: "peer".to_owned(),
        scopes: scopes
            .iter()
            .filter(|scope| valid_scope(scope))
            .map(|scope| (*scope).to_owned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect(),
        exp: now.saturating_add(ttl),
    };
    let payload = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&claims).ok()?);
    let signing_input = format!("{PEER_PASS_VERSION}.{payload}");
    let mut mac = HmacSha256::new_from_slice(secret).ok()?;
    mac.update(signing_input.as_bytes());
    let signature = URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes());
    Some(format!("{signing_input}.{signature}"))
}

/// Verify one signed peer pass at `now_unix`.
///
/// Returns `None` for malformed, tampered, expired, or oversized tokens. The
/// HMAC comparison is constant time through [`Mac::verify_slice`].
#[must_use]
pub fn verify_peer_pass(token: &str, secret: &[u8], now_unix: i64) -> Option<PeerPrincipal> {
    if secret.is_empty() || token.len() > MAX_PEER_PASS_BYTES {
        return None;
    }
    let mut parts = token.split('.');
    let version = parts.next()?;
    let payload = parts.next()?;
    let signature = parts.next()?;
    if parts.next().is_some()
        || version != PEER_PASS_VERSION
        || payload.len() > MAX_PEER_PASS_PAYLOAD_BYTES
    {
        return None;
    }
    let signing_input = format!("{version}.{payload}");
    let mut mac = HmacSha256::new_from_slice(secret).ok()?;
    mac.update(signing_input.as_bytes());
    let tag = URL_SAFE_NO_PAD.decode(signature).ok()?;
    mac.verify_slice(&tag).ok()?;

    let raw = URL_SAFE_NO_PAD.decode(payload).ok()?;
    if raw.len() > MAX_PEER_PASS_PAYLOAD_BYTES {
        return None;
    }
    let claims: PeerPassClaims = serde_json::from_slice(&raw).ok()?;
    if claims.exp <= now_unix || !valid_principal(&claims.sub) {
        return None;
    }
    Some(PeerPrincipal {
        principal: claims.sub,
        provider: if claims.provider.trim().is_empty() {
            "peer".to_owned()
        } else {
            claims.provider.trim().chars().take(64).collect()
        },
        scopes: claims
            .scopes
            .into_iter()
            .filter(|scope| valid_scope(scope.as_str()))
            .collect(),
    })
}

fn valid_principal(principal: &str) -> bool {
    !principal.is_empty()
        && principal.len() <= MAX_PEER_PRINCIPAL_BYTES
        && principal.chars().all(|character| !character.is_control())
}

fn peer_pass_secrets(state: &RuntimeState) -> Vec<String> {
    let mut secrets = Vec::new();
    for key in PEER_PASS_ENV_KEYS {
        if let Ok(value) = std::env::var(key) {
            push_peer_secret(&mut secrets, &value);
        }
    }
    let Some(home) = state_home(state) else {
        return secrets;
    };
    if let Some(contents) = read_bounded_optional(&home.join(".env"), MAX_PEER_ENV_FILE_BYTES) {
        for line in contents.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line = line.strip_prefix("export ").unwrap_or(line);
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            if PEER_PASS_ENV_KEYS.contains(&key.trim()) {
                push_peer_secret(&mut secrets, value);
            }
        }
    }
    secrets
}

fn push_peer_secret(secrets: &mut Vec<String>, raw: &str) {
    let value = raw.trim().trim_matches('"').trim_matches('\'');
    if !value.is_empty()
        && value.len() <= MAX_PEER_PASS_BYTES
        && !secrets.iter().any(|existing| existing.as_str() == value)
    {
        secrets.push(value.to_owned());
    }
}

fn read_bounded_optional(path: &Path, max_bytes: u64) -> Option<String> {
    let metadata = std::fs::symlink_metadata(path).ok()?;
    if !metadata.is_file() || metadata.len() > max_bytes {
        return None;
    }
    std::fs::read_to_string(path).ok()
}

fn gateway_auth_enabled(state: &RuntimeState) -> bool {
    crate::server::authenticated_principal(state, "peer") != "peer:anonymous"
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(AUTHORIZATION)?.to_str().ok()?;
    let mut fields = raw.split_whitespace();
    let scheme = fields.next()?;
    let token = fields.next()?;
    if fields.next().is_some() || !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
        return None;
    }
    Some(token)
}

/// Authenticate a peer request from its bearer only.
///
/// `X-Hermes-Peer-*` headers are never consulted: principal and scopes always
/// come from a cryptographically verified peer pass, and the endpoint fails
/// closed when gateway auth or every verifier key is absent.
fn authenticate(state: &RuntimeState, headers: &HeaderMap) -> Result<PeerPrincipal, Response> {
    if !gateway_auth_enabled(state) {
        return Err(unauthenticated_response());
    }
    let token = bearer_token(headers).ok_or_else(unauthenticated_response)?;
    let secrets = peer_pass_secrets(state);
    if secrets.is_empty() {
        return Err(unauthenticated_response());
    }
    let now = OffsetDateTime::now_utc().unix_timestamp();
    for secret in &secrets {
        if let Some(principal) = verify_peer_pass(token, secret.as_bytes(), now) {
            return Ok(principal);
        }
    }
    Err(unauthenticated_response())
}

fn unauthenticated_response() -> Response {
    peer_error(
        StatusCode::UNAUTHORIZED,
        "unauthenticated",
        "A peer pass for this agent is required.",
    )
}

fn insufficient_scope_response() -> Response {
    peer_error(
        StatusCode::FORBIDDEN,
        "insufficient_scope",
        "This pass does not grant agents:files.",
    )
}

fn peer_error(status: StatusCode, error: &'static str, detail: &'static str) -> Response {
    (status, Json(json!({ "error": error, "detail": detail }))).into_response()
}

/// Failures mapping to neutral peer-file responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeerFailure {
    Missing,
    Invalid(&'static str),
    Forbidden(&'static str),
    Conflict(&'static str),
    TooLarge,
    Unavailable,
    Internal,
}

impl PeerFailure {
    const fn status(self) -> StatusCode {
        match self {
            Self::Missing => StatusCode::NOT_FOUND,
            Self::Invalid(_) => StatusCode::BAD_REQUEST,
            Self::Forbidden(_) => StatusCode::FORBIDDEN,
            Self::Conflict(_) => StatusCode::CONFLICT,
            Self::TooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            Self::Unavailable => StatusCode::SERVICE_UNAVAILABLE,
            Self::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    fn into_response(self) -> Response {
        match self {
            Self::Missing => peer_error(
                StatusCode::NOT_FOUND,
                "not_found",
                "File or directory not found",
            ),
            Self::Invalid(detail) => peer_error(StatusCode::BAD_REQUEST, "invalid_path", detail),
            Self::Forbidden(detail) => peer_error(StatusCode::FORBIDDEN, "forbidden", detail),
            Self::Conflict(detail) => peer_error(StatusCode::CONFLICT, "conflict", detail),
            Self::TooLarge => peer_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request_too_large",
                "File is too large",
            ),
            Self::Unavailable => peer_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "peer_workspace_unavailable",
                "This profile's workspace is unavailable.",
            ),
            Self::Internal => peer_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                "Internal error",
            ),
        }
    }
}

fn map_path_failure(error: HermesError) -> PeerFailure {
    match error {
        HermesError::Security(_) => PeerFailure::Forbidden("Path outside the workspace"),
        HermesError::NotFound(_) => PeerFailure::Missing,
        HermesError::Io(error) => map_io_failure(&error),
        _ => PeerFailure::Internal,
    }
}

fn map_io_failure(error: &std::io::Error) -> PeerFailure {
    match error.kind() {
        std::io::ErrorKind::NotFound => PeerFailure::Missing,
        std::io::ErrorKind::PermissionDenied => {
            PeerFailure::Forbidden("File is not readable or writable")
        }
        std::io::ErrorKind::AlreadyExists
        | std::io::ErrorKind::InvalidInput
        | std::io::ErrorKind::NotADirectory => PeerFailure::Conflict("File is not writable"),
        _ => PeerFailure::Internal,
    }
}

fn map_write_failure(error: HermesError) -> PeerFailure {
    match error {
        HermesError::Security(_) => PeerFailure::Forbidden("Path outside the workspace"),
        HermesError::NotFound(_) => PeerFailure::Missing,
        HermesError::Io(error) => match error.kind() {
            std::io::ErrorKind::NotFound => PeerFailure::Missing,
            _ => PeerFailure::Conflict("File is not writable"),
        },
        _ => PeerFailure::Conflict("File is not writable"),
    }
}

/// Host root for an active profile home.
fn host_root(home: &Path) -> PathBuf {
    let named_root = home
        .parent()
        .filter(|parent| parent.file_name() == Some(OsStr::new("profiles")))
        .and_then(|path| path.parent());
    named_root.map_or_else(|| home.to_path_buf(), Path::to_path_buf)
}

fn state_home(state: &RuntimeState) -> Option<PathBuf> {
    state.write_guard_home().or_else(|| {
        std::env::var_os("HERMES_HOME")
            .map(PathBuf::from)
            .filter(|path| !path.as_os_str().is_empty())
    })
}

fn resolve_profile_home(
    state: &RuntimeState,
    profile: Option<&str>,
) -> Result<PathBuf, PeerFailure> {
    let active = state_home(state).ok_or(PeerFailure::Unavailable)?;
    let Some(profile) = profile else {
        return Ok(active);
    };
    if validate_profile_name(profile).is_err() {
        return Err(PeerFailure::Missing);
    }
    let root = host_root(&active);
    let home = if profile == DEFAULT_PROFILE {
        root
    } else {
        root.join("profiles").join(profile)
    };
    if !home.is_dir() {
        return Err(PeerFailure::Missing);
    }
    Ok(home)
}

fn workspace_root(home: &Path, create: bool) -> Result<PathBuf, PeerFailure> {
    let workspace = home.join("workspace");
    match std::fs::symlink_metadata(&workspace) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(PeerFailure::Forbidden("Workspace root is a symlink"));
        }
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => return Err(PeerFailure::Conflict("Workspace path is not a directory")),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && create => {
            std::fs::create_dir_all(&workspace).map_err(|error| map_io_failure(&error))?;
        }
        Err(error) => return Err(map_io_failure(&error)),
    }
    let canonical_workspace =
        std::fs::canonicalize(&workspace).map_err(|error| map_io_failure(&error))?;
    if let Ok(canonical_home) = std::fs::canonicalize(home)
        && !canonical_workspace.starts_with(&canonical_home)
    {
        return Err(PeerFailure::Forbidden("Workspace escaped the profile home"));
    }
    Ok(canonical_workspace)
}

/// Validate a decoded route path into a relative, normalized workspace path.
///
/// The empty string names the workspace root. Absolute paths, empty path
/// segments, `.`, `..`, control characters, backslashes, and drive/ADS colons
/// are refused before any filesystem call.
#[must_use]
pub fn safe_relative_path(raw: &str) -> Option<PathBuf> {
    if raw.len() > MAX_PEER_PATH_BYTES {
        return None;
    }
    if raw.is_empty() {
        return Some(PathBuf::new());
    }
    if raw.starts_with('/')
        || raw.starts_with('\\')
        || raw
            .chars()
            .any(|character| character == '\\' || character.is_control())
    {
        return None;
    }
    let mut path = PathBuf::new();
    for segment in raw.split('/') {
        // Windows drops trailing dots and spaces from every name, so normalize
        // each segment up front: `google_token.json.` must not bypass the
        // denylist as a distinct alias of `google_token.json`.
        let segment = segment
            .trim_end_matches(|character: char| character == '.' || character.is_whitespace());
        if segment.is_empty()
            || segment == "."
            || segment == ".."
            || segment.contains(':')
            || segment.len() > MAX_PEER_PATH_BYTES
        {
            return None;
        }
        path.push(segment);
    }
    Some(path)
}

const SENSITIVE_FILE_BASENAMES: &[&str] = &[
    "auth.json",
    "auth.json.corrupt",
    "auth.lock",
    "credentials",
    "credentials.json",
    "config.yaml",
    "config.yml",
    "secrets",
    "secrets.json",
    "settings-store",
    ".anthropic_oauth.json",
    "google_token.json",
    "google_client_secret.json",
    "google_oauth_pending.json",
    "google_oauth.json",
    "webhook_subscriptions.json",
    ".env",
    ".op.env",
    ".envrc",
    "vault.key",
    "vault.json.enc",
    "bws_cache.json",
    "bws_cache.enc.json",
    "op_cache.json",
    "photon-sidecar.json",
    "proxy_token",
    ".netrc",
    "_netrc",
    ".pgpass",
    ".npmrc",
    ".pypirc",
    ".git-credentials",
    "authorized_keys",
    "known_hosts",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
];

const SENSITIVE_DIR_SEQUENCES: &[&[&str]] = &[
    &[".ssh"],
    &[".aws"],
    &[".gnupg"],
    &[".kube"],
    &[".docker"],
    &[".azure"],
    &[".codex"],
    &[".config"],
    &[".hermes"],
    &[".config", "gh"],
    &[".config", "gcloud"],
    &["mcp-tokens"],
    &["pairing"],
    &["platforms", "pairing"],
    &["whatsapp", "session"],
    &["platforms", "whatsapp", "session"],
    &["matrix", "store"],
    &["platforms", "matrix", "store"],
];

fn normalized_sensitive_name(name: &str) -> Option<String> {
    let trimmed =
        name.trim_end_matches(|character: char| character == '.' || character.is_whitespace());
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.to_ascii_lowercase())
}

fn is_sensitive_component(name: &str) -> bool {
    let Some(lower) = normalized_sensitive_name(name) else {
        return true;
    };
    lower.starts_with(".env.")
        || lower.starts_with(PEER_UPLOAD_STAGING_PREFIX)
        || lower.starts_with("id_rsa")
        || lower.starts_with("id_dsa")
        || lower.starts_with("id_ecdsa")
        || lower.starts_with("id_ed25519")
        || SENSITIVE_FILE_BASENAMES.contains(&lower.as_str())
        || [".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"]
            .iter()
            .any(|suffix| lower.ends_with(*suffix))
}

fn is_sensitive_path(path: &Path, root: Option<&Path>) -> bool {
    let relative = root
        .and_then(|root| path.strip_prefix(root).ok())
        .unwrap_or(path);
    let mut parts = Vec::new();
    for component in relative.components() {
        let Component::Normal(name) = component else {
            continue;
        };
        let Some(name) = name.to_str() else {
            return true;
        };
        let Some(lower) = normalized_sensitive_name(name) else {
            return true;
        };
        parts.push(lower);
    }
    if parts.iter().any(|part| is_sensitive_component(part)) {
        return true;
    }
    SENSITIVE_DIR_SEQUENCES.iter().any(|sequence| {
        let length = sequence.len();
        parts.windows(length).any(|window| {
            window
                .iter()
                .zip(sequence.iter())
                .all(|(part, candidate)| part.as_str() == *candidate)
        })
    })
}

fn is_database_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(OsStr::to_str) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    [
        ".db",
        ".sqlite",
        ".sqlite3",
        ".db-wal",
        ".db-shm",
        ".sqlite-wal",
        ".sqlite-shm",
    ]
    .iter()
    .any(|suffix| lower.ends_with(*suffix))
        || lower.ends_with("-wal")
        || lower.ends_with("-shm")
}

fn contains_private_key(bytes: &[u8]) -> bool {
    [
        concat!("-----BEGIN ", "PRIVATE KEY-----").as_bytes(),
        concat!("-----BEGIN ", "ENCRYPTED PRIVATE KEY-----").as_bytes(),
        concat!("-----BEGIN ", "RSA PRIVATE KEY-----").as_bytes(),
        concat!("-----BEGIN ", "EC PRIVATE KEY-----").as_bytes(),
        concat!("-----BEGIN ", "DSA PRIVATE KEY-----").as_bytes(),
        concat!("-----BEGIN ", "OPENSSH PRIVATE KEY-----").as_bytes(),
        concat!("-----BEGIN ", "PGP PRIVATE KEY BLOCK-----").as_bytes(),
    ]
    .iter()
    .any(|marker| find_bytes(bytes, marker).is_some())
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

async fn run_peer_blocking<T, F>(state: &Arc<RuntimeState>, operation: F) -> Result<T, PeerFailure>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, PeerFailure> + Send + 'static,
{
    let permit = Arc::clone(&state.storage_permits)
        .acquire_owned()
        .await
        .map_err(|_| PeerFailure::Unavailable)?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        operation()
    })
    .await
    .map_err(|_| PeerFailure::Internal)?
}

enum PeerRead {
    Listing(Vec<String>),
    File {
        file: std::fs::File,
        name: String,
        size: u64,
    },
}

#[derive(Default)]
struct PrivateKeyScanner {
    tail: Vec<u8>,
}

impl PrivateKeyScanner {
    fn feed(&mut self, data: &[u8]) -> bool {
        if data.is_empty() {
            return false;
        }
        let mut window = Vec::with_capacity(self.tail.len().saturating_add(data.len()));
        window.extend_from_slice(&self.tail);
        window.extend_from_slice(data);
        let found = contains_private_key(&window);
        let keep = window
            .len()
            .saturating_sub(MAX_PRIVATE_KEY_MARKER_BYTES.saturating_sub(1));
        self.tail = window.get(keep..).map_or_else(Vec::new, <[u8]>::to_vec);
        found
    }
}

fn read_peer_path_blocking(root: &Path, relative: &Path) -> Result<PeerRead, PeerFailure> {
    #[cfg(unix)]
    {
        read_peer_path_unix(root, relative)
    }
    #[cfg(not(unix))]
    {
        read_peer_path_non_unix(root, relative)
    }
}

#[cfg(unix)]
fn read_peer_path_unix(root: &Path, relative: &Path) -> Result<PeerRead, PeerFailure> {
    let policy = PathPolicy::new(root).map_err(map_path_failure)?;
    let target = if relative.as_os_str().is_empty() {
        Path::new(".")
    } else {
        relative
    };
    if is_sensitive_path(relative, None) {
        return Err(PeerFailure::Forbidden(
            "Access to sensitive files is not allowed",
        ));
    }
    // Pin the directory descriptor first and list through it. No pathname is
    // re-traversed after the check, so a concurrent symlink swap cannot redirect
    // the read outside the workspace.
    if let Ok((dir_fd, resolved)) = policy.open_dir(target) {
        if is_sensitive_path(&resolved, Some(policy.root())) {
            return Err(PeerFailure::Forbidden(
                "Access to sensitive files is not allowed",
            ));
        }
        let (entries, _truncated) =
            PathPolicy::read_dir_entries_in_dir_bounded(&dir_fd, MAX_PEER_DIRECTORY_ENTRIES)
                .map_err(|error| map_io_failure(&error))?;
        let mut names = Vec::new();
        for entry in entries {
            let Some(name) = entry.name().to_str() else {
                continue;
            };
            if is_sensitive_component(name) || name.starts_with(PEER_UPLOAD_STAGING_PREFIX) {
                continue;
            }
            let suffix = if entry.is_dir() { "/" } else { "" };
            names.push(format!("{name}{suffix}"));
        }
        names.sort_unstable();
        return Ok(PeerRead::Listing(names));
    }
    open_peer_file(&policy, root, relative)
}

#[cfg(not(unix))]
fn read_peer_path_non_unix(root: &Path, relative: &Path) -> Result<PeerRead, PeerFailure> {
    let policy = PathPolicy::new(root).map_err(map_path_failure)?;
    let target = if relative.as_os_str().is_empty() {
        Path::new(".")
    } else {
        relative
    };
    if is_sensitive_path(relative, None) {
        return Err(PeerFailure::Forbidden(
            "Access to sensitive files is not allowed",
        ));
    }
    // Other platforms have no descriptor-relative directory read. Still refuse
    // every symlink component explicitly instead of letting the canonicalizing
    // read follow one, and keep the PathPolicy containment check in force.
    let resolved = policy.check_read(target).map_err(map_path_failure)?;
    if path_traverses_symlink(root, relative) {
        return Err(PeerFailure::Forbidden("Workspace path is a symlink"));
    }
    let metadata = std::fs::symlink_metadata(&resolved).map_err(|error| map_io_failure(&error))?;
    if metadata.file_type().is_symlink() {
        return Err(PeerFailure::Forbidden("Workspace path is a symlink"));
    }
    if is_sensitive_path(&resolved, Some(policy.root())) {
        return Err(PeerFailure::Forbidden(
            "Access to sensitive files is not allowed",
        ));
    }
    if metadata.is_dir() {
        let entries = std::fs::read_dir(&resolved).map_err(|error| map_io_failure(&error))?;
        let mut names = Vec::new();
        for entry in entries.take(MAX_PEER_DIRECTORY_ENTRIES) {
            let entry = entry.map_err(|error| map_io_failure(&error))?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if is_sensitive_component(&name) || name.starts_with(PEER_UPLOAD_STAGING_PREFIX) {
                continue;
            }
            let suffix = if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                "/"
            } else {
                ""
            };
            names.push(format!("{name}{suffix}"));
        }
        names.sort_unstable();
        return Ok(PeerRead::Listing(names));
    }
    if !metadata.is_file() {
        return Err(PeerFailure::Invalid("Only regular files can be read"));
    }
    open_peer_file(&policy, root, relative)
}

#[cfg(not(unix))]
fn path_traverses_symlink(root: &Path, relative: &Path) -> bool {
    let mut probe = root.to_path_buf();
    for component in relative.components() {
        probe.push(component);
        if std::fs::symlink_metadata(&probe).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return true;
        }
    }
    false
}

fn open_peer_file(
    policy: &PathPolicy,
    root: &Path,
    relative: &Path,
) -> Result<PeerRead, PeerFailure> {
    if is_sensitive_path(relative, None) {
        return Err(PeerFailure::Forbidden(
            "Access to sensitive files is not allowed",
        ));
    }
    let (mut file, resolved) = policy
        .open_read_resolved(relative)
        .map_err(map_path_failure)?;
    if is_sensitive_path(&resolved, Some(root)) {
        return Err(PeerFailure::Forbidden(
            "Access to sensitive files is not allowed",
        ));
    }
    if is_database_name(&resolved) {
        return Err(PeerFailure::Conflict(
            "A live database or database sidecar is not downloadable",
        ));
    }
    let metadata = file.metadata().map_err(|error| map_io_failure(&error))?;
    if !metadata.is_file() {
        return Err(PeerFailure::Invalid("Only regular files can be read"));
    }
    if metadata.len() > MAX_PEER_DOWNLOAD_BYTES as u64 {
        return Err(PeerFailure::TooLarge);
    }
    let mut prefix = [0_u8; 16];
    let read = file
        .read(&mut prefix)
        .map_err(|error| map_io_failure(&error))?;
    let head = prefix.get(..read).unwrap_or(&[]);
    if head == b"SQLite format 3\0" {
        return Err(PeerFailure::Conflict(
            "A live database or database sidecar is not downloadable",
        ));
    }
    let mut scanner = PrivateKeyScanner::default();
    if scanner.feed(head) {
        return Err(PeerFailure::Forbidden("Private keys are not readable"));
    }
    let mut scanned_bytes = u64::try_from(read).unwrap_or(u64::MAX);
    let mut buffer = vec![0_u8; PEER_FILE_STREAM_CHUNK_BYTES];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| map_io_failure(&error))?;
        if read == 0 {
            break;
        }
        scanned_bytes = scanned_bytes.saturating_add(u64::try_from(read).unwrap_or(u64::MAX));
        if scanned_bytes > MAX_PEER_DOWNLOAD_BYTES as u64 {
            return Err(PeerFailure::TooLarge);
        }
        let Some(chunk) = buffer.get(..read) else {
            return Err(PeerFailure::Internal);
        };
        if scanner.feed(chunk) {
            return Err(PeerFailure::Forbidden("Private keys are not readable"));
        }
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|error| map_io_failure(&error))?;
    let name = resolved
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("download")
        .to_owned();
    Ok(PeerRead::File {
        file,
        name,
        size: metadata.len(),
    })
}

fn validate_upload_target_blocking(root: &Path, relative: &Path) -> Result<(), PeerFailure> {
    let policy = PathPolicy::new(root).map_err(map_path_failure)?;
    let resolved = policy.check_write(relative).map_err(map_path_failure)?;
    if is_sensitive_path(relative, None) || is_sensitive_path(&resolved, Some(root)) {
        return Err(PeerFailure::Forbidden(
            "Writing sensitive files is not allowed",
        ));
    }
    match std::fs::symlink_metadata(&resolved) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(PeerFailure::Forbidden(
            "Writing through a symlink is not allowed",
        )),
        Ok(metadata) if metadata.is_dir() => Err(PeerFailure::Conflict(
            "A directory already exists at that path",
        )),
        Ok(metadata) if !metadata.is_file() => {
            Err(PeerFailure::Conflict("The target is not a regular file"))
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(map_io_failure(&error)),
    }
}

fn create_upload_staging_blocking(root: &Path) -> Result<(PathBuf, std::fs::File), PeerFailure> {
    let policy = PathPolicy::new(root).map_err(map_path_failure)?;
    let relative = PathBuf::from(format!(
        "{PEER_UPLOAD_STAGING_PREFIX}{}{PEER_UPLOAD_STAGING_SUFFIX}",
        Uuid::new_v4().simple()
    ));
    let resolved = policy.check_write(&relative).map_err(map_path_failure)?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let file = options
        .open(&resolved)
        .map_err(|error| map_io_failure(&error))?;
    Ok((resolved, file))
}

fn commit_upload_blocking(
    root: &Path,
    relative: &Path,
    staged: &Path,
) -> Result<(String, usize), PeerFailure> {
    let policy = PathPolicy::new(root).map_err(map_path_failure)?;
    let resolved = policy.check_write(relative).map_err(map_path_failure)?;
    if is_sensitive_path(relative, None) || is_sensitive_path(&resolved, Some(root)) {
        return Err(PeerFailure::Forbidden(
            "Writing sensitive files is not allowed",
        ));
    }
    // Read the staging file through the pinned root descriptor and publish the
    // bytes through `PathPolicy`'s descriptor-relative atomic write. The target
    // parent is never resolved again by pathname, so a concurrent symlink swap
    // cannot redirect the upload outside the workspace.
    let staged_relative = staged
        .strip_prefix(policy.root())
        .map_err(|_| PeerFailure::Internal)?;
    let staged_file = policy
        .open_read(staged_relative)
        .map_err(map_path_failure)?;
    let read_limit = u64::try_from(MAX_PEER_FILE_BYTES.saturating_add(1)).unwrap_or(u64::MAX);
    let mut staged_bytes = Vec::new();
    staged_file
        .take(read_limit)
        .read_to_end(&mut staged_bytes)
        .map_err(|error| map_io_failure(&error))?;
    if staged_bytes.len() > MAX_PEER_FILE_BYTES {
        return Err(PeerFailure::TooLarge);
    }
    let size = staged_bytes.len();
    let outcome = policy
        .write_atomic_with_status(relative, &staged_bytes, true)
        .map_err(map_write_failure)?;
    let _ = std::fs::remove_file(staged);
    Ok((outcome.path.to_string_lossy().into_owned(), size))
}

fn multipart_boundary(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(CONTENT_TYPE)?.to_str().ok()?;
    let mut parts = raw.split(';');
    if !parts
        .next()?
        .trim()
        .eq_ignore_ascii_case("multipart/form-data")
    {
        return None;
    }
    for part in parts {
        let Some((name, value)) = part.split_once('=') else {
            continue;
        };
        if !name.trim().eq_ignore_ascii_case("boundary") {
            continue;
        }
        let value = value.trim().trim_matches('"');
        if value.is_empty()
            || value.len() > 70
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_graphic() && byte != b'"')
        {
            return None;
        }
        return Some(value.to_owned());
    }
    None
}

fn disposition_parameter(value: &str, name: &str) -> Option<String> {
    for part in value.split(';').skip(1) {
        let Some((parameter, raw)) = part.split_once('=') else {
            continue;
        };
        if !parameter.trim().eq_ignore_ascii_case(name) {
            continue;
        }
        let raw = raw.trim();
        let unquoted = raw
            .strip_prefix('"')
            .and_then(|rest| rest.strip_suffix('"'))
            .unwrap_or(raw);
        if unquoted.is_empty() || unquoted.len() > 256 {
            return None;
        }
        return Some(unquoted.to_owned());
    }
    None
}

fn part_is_file(headers: &[u8]) -> bool {
    let Ok(headers) = std::str::from_utf8(headers) else {
        return false;
    };
    for line in headers.split("\r\n") {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-disposition") {
            return disposition_parameter(value, "name")
                .is_some_and(|name| name.eq_ignore_ascii_case("file"));
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MultipartState {
    Initial,
    AfterBoundary,
    Headers,
    Content,
    Done,
}

struct StreamingMultipart {
    marker: Vec<u8>,
    delimiter: Vec<u8>,
    buffer: Vec<u8>,
    state: MultipartState,
    writing: bool,
    file_found: bool,
    written: u64,
    total: u64,
    scanner: PrivateKeyScanner,
}

impl StreamingMultipart {
    fn new(boundary: &str) -> Self {
        let marker = format!("--{boundary}").into_bytes();
        let mut delimiter = Vec::with_capacity(marker.len().saturating_add(2));
        delimiter.extend_from_slice(b"\r\n");
        delimiter.extend_from_slice(&marker);
        Self {
            marker,
            delimiter,
            buffer: Vec::new(),
            state: MultipartState::Initial,
            writing: false,
            file_found: false,
            written: 0,
            total: 0,
            scanner: PrivateKeyScanner::default(),
        }
    }

    fn malformed() -> PeerFailure {
        PeerFailure::Invalid("Malformed multipart body")
    }

    fn missing_file_field() -> PeerFailure {
        PeerFailure::Invalid("Send the file as multipart form data, in the field 'file'.")
    }

    async fn feed(&mut self, data: &[u8], sink: &mut tokio::fs::File) -> Result<(), PeerFailure> {
        self.total = self
            .total
            .saturating_add(u64::try_from(data.len()).unwrap_or(u64::MAX));
        if self.total > MAX_PEER_MULTIPART_BYTES as u64 {
            return Err(PeerFailure::TooLarge);
        }
        self.buffer.extend_from_slice(data);
        loop {
            match self.state {
                MultipartState::Initial => {
                    if self.buffer.len() < self.marker.len() {
                        break;
                    }
                    if !self.buffer.starts_with(&self.marker) {
                        return Err(Self::malformed());
                    }
                    self.buffer.drain(..self.marker.len());
                    self.state = MultipartState::AfterBoundary;
                }
                MultipartState::AfterBoundary => {
                    if self.buffer.len() < 2 {
                        break;
                    }
                    if self.buffer.starts_with(b"--") {
                        self.buffer.drain(..2);
                        self.state = MultipartState::Done;
                        break;
                    }
                    if self.buffer.starts_with(b"\r\n") {
                        self.buffer.drain(..2);
                        self.state = MultipartState::Headers;
                    } else {
                        return Err(Self::malformed());
                    }
                }
                MultipartState::Headers => {
                    let Some(position) = find_bytes(&self.buffer, b"\r\n\r\n") else {
                        if self.buffer.len() > MAX_PEER_MULTIPART_HEADERS_BYTES {
                            return Err(PeerFailure::Invalid("Multipart headers are too large"));
                        }
                        break;
                    };
                    if position > MAX_PEER_MULTIPART_HEADERS_BYTES {
                        return Err(PeerFailure::Invalid("Multipart headers are too large"));
                    }
                    let headers = self
                        .buffer
                        .get(..position)
                        .ok_or_else(Self::malformed)?
                        .to_vec();
                    self.buffer.drain(..position.saturating_add(4));
                    self.writing = part_is_file(&headers);
                    if self.writing {
                        if self.file_found {
                            return Err(Self::malformed());
                        }
                        self.file_found = true;
                    }
                    self.state = MultipartState::Content;
                }
                MultipartState::Content => {
                    if let Some(position) = find_bytes(&self.buffer, &self.delimiter) {
                        let rest = self
                            .buffer
                            .split_off(position.saturating_add(self.delimiter.len()));
                        let content = std::mem::take(&mut self.buffer);
                        let content = content.get(..position).ok_or_else(Self::malformed)?;
                        self.write_content(content, sink).await?;
                        self.buffer = rest;
                        self.writing = false;
                        self.state = MultipartState::AfterBoundary;
                    } else {
                        let keep = self.delimiter.len().saturating_sub(1);
                        if self.buffer.len() > keep {
                            let drain_to = self.buffer.len().saturating_sub(keep);
                            let chunk: Vec<u8> = self.buffer.drain(..drain_to).collect();
                            self.write_content(&chunk, sink).await?;
                        }
                        break;
                    }
                }
                MultipartState::Done => break,
            }
        }
        Ok(())
    }

    async fn write_content(
        &mut self,
        data: &[u8],
        sink: &mut tokio::fs::File,
    ) -> Result<(), PeerFailure> {
        if !self.writing || data.is_empty() {
            return Ok(());
        }
        let length = u64::try_from(data.len()).map_err(|_| PeerFailure::TooLarge)?;
        let total = self
            .written
            .checked_add(length)
            .ok_or(PeerFailure::TooLarge)?;
        if total > MAX_PEER_FILE_BYTES as u64 {
            return Err(PeerFailure::TooLarge);
        }
        if self.scanner.feed(data) {
            return Err(PeerFailure::Forbidden("Private keys are not writable"));
        }
        sink.write_all(data)
            .await
            .map_err(|error| map_io_failure(&error))?;
        self.written = total;
        Ok(())
    }

    async fn finish(&mut self, sink: &mut tokio::fs::File) -> Result<u64, PeerFailure> {
        if self.state != MultipartState::Done {
            return Err(if self.file_found {
                Self::malformed()
            } else {
                Self::missing_file_field()
            });
        }
        if !self.file_found {
            return Err(Self::missing_file_field());
        }
        sink.flush().await.map_err(|error| map_io_failure(&error))?;
        sink.sync_all()
            .await
            .map_err(|error| map_io_failure(&error))?;
        Ok(self.written)
    }
}

async fn receive_upload_body(
    sink: &mut tokio::fs::File,
    boundary: &str,
    body: Body,
) -> Result<u64, PeerFailure> {
    let mut parser = StreamingMultipart::new(boundary);
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| StreamingMultipart::malformed())?;
        parser.feed(&chunk, sink).await?;
    }
    parser.finish(sink).await
}

fn safe_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .take(128)
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-') {
                character
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "download".to_owned()
    } else {
        cleaned
    }
}

fn file_stream_response(
    file: std::fs::File,
    name: &str,
    size: u64,
    permit: OwnedSemaphorePermit,
) -> Response {
    let mut response = Response::new(file_body(file, size, permit));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    let disposition = format!("attachment; filename=\"{}\"", safe_filename(name));
    if let Ok(value) = HeaderValue::from_str(&disposition) {
        response.headers_mut().insert(CONTENT_DISPOSITION, value);
    }
    if let Ok(value) = HeaderValue::from_str(&size.to_string()) {
        response.headers_mut().insert(CONTENT_LENGTH, value);
    }
    response
}

fn file_body(file: std::fs::File, size: u64, permit: OwnedSemaphorePermit) -> Body {
    let file = tokio::fs::File::from_std(file);
    let stream = futures_util::stream::unfold(
        (file, size, permit),
        |(mut file, remaining, permit)| async move {
            if remaining == 0 {
                drop(permit);
                return None;
            }
            let chunk = usize::try_from(remaining.min(PEER_FILE_STREAM_CHUNK_BYTES as u64))
                .unwrap_or(PEER_FILE_STREAM_CHUNK_BYTES);
            let mut buffer = vec![0_u8; chunk];
            match file.read(&mut buffer).await {
                Ok(0) => {
                    drop(permit);
                    None
                }
                Ok(read) => {
                    buffer.truncate(read);
                    let remaining =
                        remaining.saturating_sub(u64::try_from(read).unwrap_or(remaining));
                    Some((
                        Ok::<Bytes, std::io::Error>(Bytes::from(buffer)),
                        (file, remaining, permit),
                    ))
                }
                Err(error) => Some((Err(error), (file, 0, permit))),
            }
        },
    );
    Body::from_stream(stream)
}

fn audit_peer_file(
    home: Option<&Path>,
    event: AuditEvent,
    principal: &PeerPrincipal,
    method: &str,
    path: &str,
    status: u16,
) {
    tracing::info!(
        target: "hermes::audit::peer_file",
        event = event.as_str(),
        principal = %principal.principal,
        provider = %principal.provider,
        method = %method,
        path = %path,
        status,
        "peer file audit"
    );
    let Some(home) = home else {
        return;
    };
    let logs = home.join("logs");
    if std::fs::create_dir_all(&logs).is_err() {
        return;
    }
    let record = json!({
        "event": event.as_str(),
        "principal": principal.principal.as_str(),
        "provider": principal.provider.as_str(),
        "method": method,
        "path": path,
        "status": status,
    });
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs.join("dashboard-auth.log"))
    else {
        return;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
    }
    let _ = writeln!(file, "{record}");
}

async fn serve_get(
    state: Arc<RuntimeState>,
    home: &Path,
    principal: &PeerPrincipal,
    method_text: &str,
    request_path: &str,
    relative: PathBuf,
) -> Response {
    let root = match workspace_root(home, true) {
        Ok(root) => root,
        Err(failure) => {
            audit_peer_file(
                Some(home),
                AuditEvent::PeerFile,
                principal,
                method_text,
                request_path,
                failure.status().as_u16(),
            );
            return failure.into_response();
        }
    };
    // Take the tight transfer permit before opening any file, so at most a
    // handful of downloads can pin descriptors or stream at once.
    let Ok(transfer) = Arc::clone(&*PEER_FILE_TRANSFERS).acquire_owned().await else {
        return audited_peer_failure(
            home,
            principal,
            method_text,
            request_path,
            PeerFailure::Unavailable,
        );
    };
    let read = run_peer_blocking(&state, move || read_peer_path_blocking(&root, &relative)).await;
    match read {
        Ok(PeerRead::Listing(entries)) => {
            audit_peer_file(
                Some(home),
                AuditEvent::PeerFile,
                principal,
                method_text,
                request_path,
                StatusCode::OK.as_u16(),
            );
            Json(json!({ "entries": entries })).into_response()
        }
        Ok(PeerRead::File { file, name, size }) => {
            audit_peer_file(
                Some(home),
                AuditEvent::PeerFile,
                principal,
                method_text,
                request_path,
                StatusCode::OK.as_u16(),
            );
            file_stream_response(file, &name, size, transfer)
        }
        Err(failure) => {
            audit_peer_file(
                Some(home),
                AuditEvent::PeerFile,
                principal,
                method_text,
                request_path,
                failure.status().as_u16(),
            );
            failure.into_response()
        }
    }
}

fn audited_peer_failure(
    home: &Path,
    principal: &PeerPrincipal,
    method_text: &str,
    request_path: &str,
    failure: PeerFailure,
) -> Response {
    audit_peer_file(
        Some(home),
        AuditEvent::PeerFile,
        principal,
        method_text,
        request_path,
        failure.status().as_u16(),
    );
    failure.into_response()
}

async fn serve_post(
    state: Arc<RuntimeState>,
    home: &Path,
    principal: &PeerPrincipal,
    method_text: &str,
    request_path: &str,
    relative: PathBuf,
    request: Request,
) -> Response {
    if relative.as_os_str().is_empty() {
        return PeerFailure::Invalid("A file path is required").into_response();
    }
    if request
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .is_some_and(|length| length > MAX_PEER_MULTIPART_BYTES as u64)
    {
        return audited_peer_failure(
            home,
            principal,
            method_text,
            request_path,
            PeerFailure::TooLarge,
        );
    }
    let Some(boundary) = multipart_boundary(request.headers()) else {
        return audited_peer_failure(
            home,
            principal,
            method_text,
            request_path,
            PeerFailure::Invalid("Send the file as multipart form data, in the field 'file'."),
        );
    };
    let root = match workspace_root(home, true) {
        Ok(root) => root,
        Err(failure) => {
            return audited_peer_failure(home, principal, method_text, request_path, failure);
        }
    };
    let target_root = root.clone();
    let target_relative = relative.clone();
    if let Err(failure) = run_peer_blocking(&state, move || {
        validate_upload_target_blocking(&target_root, &target_relative)
    })
    .await
    {
        return audited_peer_failure(home, principal, method_text, request_path, failure);
    }

    // The permit is held for the whole transfer, including while the request
    // body is read; upload bytes never accumulate before this point.
    let Ok(transfer) = Arc::clone(&*PEER_FILE_TRANSFERS).acquire_owned().await else {
        return audited_peer_failure(
            home,
            principal,
            method_text,
            request_path,
            PeerFailure::Unavailable,
        );
    };
    let staging_root = root.clone();
    let (staging_path, staging_file) = match run_peer_blocking(&state, move || {
        create_upload_staging_blocking(&staging_root)
    })
    .await
    {
        Ok(value) => value,
        Err(failure) => {
            drop(transfer);
            return audited_peer_failure(home, principal, method_text, request_path, failure);
        }
    };

    let mut sink = tokio::fs::File::from_std(staging_file);
    let received = receive_upload_body(&mut sink, &boundary, request.into_body()).await;
    if let Err(failure) = received {
        drop(sink);
        let _ = std::fs::remove_file(&staging_path);
        drop(transfer);
        return audited_peer_failure(home, principal, method_text, request_path, failure);
    }
    drop(sink);

    let commit_root = root.clone();
    let commit_relative = relative.clone();
    let staged = staging_path.clone();
    let written = run_peer_blocking(&state, move || {
        commit_upload_blocking(&commit_root, &commit_relative, &staged)
    })
    .await;
    match written {
        Ok((path, size)) => {
            drop(transfer);
            audit_peer_file(
                Some(home),
                AuditEvent::PeerFile,
                principal,
                method_text,
                request_path,
                StatusCode::OK.as_u16(),
            );
            (StatusCode::OK, Json(json!({ "path": path, "size": size }))).into_response()
        }
        Err(failure) => {
            let _ = std::fs::remove_file(&staging_path);
            drop(transfer);
            audited_peer_failure(home, principal, method_text, request_path, failure)
        }
    }
}

async fn serve(
    state: Arc<RuntimeState>,
    profile: Option<&str>,
    raw_path: String,
    request: Request,
) -> Response {
    let principal = match authenticate(&state, request.headers()) {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    let method = request.method().clone();
    let method_text = method.as_str().to_owned();
    let request_path = request.uri().path().to_owned();
    let home = match resolve_profile_home(&state, profile) {
        Ok(home) => home,
        Err(failure) => return failure.into_response(),
    };

    if !principal.has_scope(SCOPE_FILES) {
        audit_peer_file(
            Some(&home),
            AuditEvent::TokenAuthFailure,
            &principal,
            &method_text,
            &request_path,
            StatusCode::FORBIDDEN.as_u16(),
        );
        audit_peer_file(
            Some(&home),
            AuditEvent::PeerFile,
            &principal,
            &method_text,
            &request_path,
            StatusCode::FORBIDDEN.as_u16(),
        );
        return insufficient_scope_response();
    }

    let Some(relative) = safe_relative_path(&raw_path) else {
        audit_peer_file(
            Some(&home),
            AuditEvent::PeerFile,
            &principal,
            &method_text,
            &request_path,
            StatusCode::BAD_REQUEST.as_u16(),
        );
        return PeerFailure::Invalid("Path must be a normalized workspace path").into_response();
    };

    if method == Method::GET {
        return serve_get(
            state,
            &home,
            &principal,
            &method_text,
            &request_path,
            relative,
        )
        .await;
    }
    if method == Method::POST {
        return serve_post(
            state,
            &home,
            &principal,
            &method_text,
            &request_path,
            relative,
            request,
        )
        .await;
    }
    PeerFailure::Invalid("Only GET and POST are supported").into_response()
}

async fn peer_files_root(State(state): State<Arc<RuntimeState>>, request: Request) -> Response {
    serve(state, None, String::new(), request).await
}

async fn peer_files_path(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(path): AxumPath<String>,
    request: Request,
) -> Response {
    serve(state, None, path, request).await
}

async fn peer_profile_root(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(profile): AxumPath<String>,
    request: Request,
) -> Response {
    serve(state, Some(&profile), String::new(), request).await
}

async fn peer_profile_path(
    State(state): State<Arc<RuntimeState>>,
    AxumPath((profile, path)): AxumPath<(String, String)>,
    request: Request,
) -> Response {
    serve(state, Some(&profile), path, request).await
}

/// Build the peer file routes. They intentionally sit outside the dashboard
/// bearer middleware: the peer pass and its explicit scopes are checked here.
pub(crate) fn routes() -> Router<Arc<RuntimeState>> {
    Router::new()
        .route(
            "/api/peer/files",
            get(peer_files_root).post(peer_files_root),
        )
        .route(
            "/api/peer/files/{*path}",
            get(peer_files_path).post(peer_files_path),
        )
        .route(
            "/api/peer/p/{profile}/files",
            get(peer_profile_root).post(peer_profile_root),
        )
        .route(
            "/api/peer/p/{profile}/files/{*path}",
            get(peer_profile_path).post(peer_profile_path),
        )
        .layer(DefaultBodyLimit::max(MAX_PEER_MULTIPART_BYTES))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use hermes_core::{HermesResult, SessionId};
    use hermes_security::PairingGate;
    use serde_json::Value;
    use tokio::sync::watch;
    use tokio::task::JoinHandle;
    use zeroize::Zeroizing;

    use crate::server::{
        GatewayAgent, TestRouterOptions, TurnOutput, build_runtime_for_test_with_options,
    };

    struct PeerAgent;

    #[async_trait]
    impl GatewayAgent for PeerAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "unused".to_owned(),
                usage: hermes_core::TokenUsage::default(),
            })
        }
    }

    struct PeerFixture {
        base: String,
        home: tempfile::TempDir,
        server: JoinHandle<()>,
    }

    impl Drop for PeerFixture {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    const TEST_PEER_PASS_SECRET: &str = "peer-pass-test-secret";
    const TEST_GATEWAY_TOKEN: &str = "peer-gateway-token";

    async fn peer_fixture() -> PeerFixture {
        peer_fixture_with(Some(TEST_PEER_PASS_SECRET), Some(TEST_GATEWAY_TOKEN)).await
    }

    async fn peer_fixture_with(verifier: Option<&str>, bearer: Option<&str>) -> PeerFixture {
        let home = tempfile::tempdir().unwrap();
        if let Some(secret) = verifier {
            std::fs::write(
                home.path().join(".env"),
                format!("HERMES_PEER_PASS_SECRET={secret}\n"),
            )
            .unwrap();
        }
        let pairing = Arc::new(std::sync::Mutex::new(
            PairingGate::new(b"peer-files-test-pairing").unwrap(),
        ));
        let runtime = build_runtime_for_test_with_options(
            Arc::new(PeerAgent),
            pairing,
            TestRouterOptions {
                bearer_token: bearer.map(|token| Zeroizing::new(token.to_owned())),
                hermes_home: Some(home.path().to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        // The feature router carries the public status gate and peer routes
        // without the gateway-wide bearer guard, which is what these loopback
        // tests exercise.
        let router = crate::dashboard_api::routes(Arc::clone(&runtime)).with_state(runtime);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        PeerFixture {
            base: format!("http://{address}"),
            home,
            server,
        }
    }

    fn client() -> reqwest::Client {
        reqwest::Client::builder().no_proxy().build().unwrap()
    }

    fn multipart_body(field: &str, filename: &str, data: &[u8]) -> (String, Vec<u8>) {
        let boundary = "hermes-peer-test-boundary";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(data);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        (boundary.to_owned(), body)
    }

    fn peer_pass(scopes: &[&str]) -> String {
        issue_peer_pass(
            TEST_PEER_PASS_SECRET.as_bytes(),
            "peer-test",
            scopes,
            std::time::Duration::from_secs(600),
        )
        .unwrap()
    }

    fn peer_get(fixture: &PeerFixture, path: &str, scopes: &[&str]) -> reqwest::RequestBuilder {
        client()
            .get(format!("{}/api/peer/{path}", fixture.base))
            .bearer_auth(peer_pass(scopes))
    }

    fn peer_post(
        fixture: &PeerFixture,
        path: &str,
        scopes: &[&str],
        boundary: &str,
        body: Vec<u8>,
    ) -> reqwest::RequestBuilder {
        client()
            .post(format!("{}/api/peer/{path}", fixture.base))
            .bearer_auth(peer_pass(scopes))
            .header(
                "content-type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
    }

    fn forged_peer_get(fixture: &PeerFixture, path: &str) -> reqwest::RequestBuilder {
        client()
            .get(format!("{}/api/peer/{path}", fixture.base))
            .bearer_auth(TEST_GATEWAY_TOKEN)
            .header("x-hermes-peer-scope", SCOPE_FILES)
            .header("x-hermes-peer-scopes", SCOPE_FILES)
            .header("x-hermes-peer-principal", "forged")
    }

    #[test]
    fn contract_two_adds_files_but_control_does_not_imply_it() {
        assert_eq!(PEER_ACCESS_CONTRACT, 2);
        assert_eq!(AuditEvent::PeerFile.as_str(), "peer_file");
        let control = PeerPrincipal::new("user", "test", &[SCOPE_MESSAGE, SCOPE_CONTROL]);
        assert!(control.has_scope(SCOPE_CONTROL));
        assert!(!control.has_scope(SCOPE_FILES));
    }

    #[test]
    fn signed_passes_round_trip_and_expire() {
        let token = issue_peer_pass(
            b"peer-pass-test-secret",
            "user-1",
            &[SCOPE_CONTROL, SCOPE_FILES],
            std::time::Duration::from_secs(600),
        )
        .unwrap();
        let claims = URL_SAFE_NO_PAD
            .decode(token.split('.').nth(1).unwrap())
            .unwrap();
        let claims: PeerPassClaims = serde_json::from_slice(&claims).unwrap();
        let verified = verify_peer_pass(&token, b"peer-pass-test-secret", claims.exp - 1).unwrap();
        assert_eq!(verified.principal, "user-1");
        assert!(verified.has_scope(SCOPE_FILES));
        assert!(verify_peer_pass(&token, b"peer-pass-test-secret", claims.exp).is_none());
        assert!(verify_peer_pass(&token, b"wrong-secret", claims.exp - 1).is_none());
        assert!(
            verify_peer_pass(
                &token.replacen("hpp1.", "hpp2.", 1),
                b"peer-pass-test-secret",
                claims.exp - 1
            )
            .is_none()
        );
    }

    #[test]
    fn paths_reject_traversal_absolute_control_and_windows_forms() {
        assert_eq!(safe_relative_path(""), Some(PathBuf::new()));
        assert_eq!(
            safe_relative_path("build/data.bin"),
            Some(PathBuf::from("build").join("data.bin"))
        );
        assert_eq!(
            safe_relative_path("google_token.json."),
            Some(PathBuf::from("google_token.json"))
        );
        assert_eq!(
            safe_relative_path("build/data.bin. "),
            Some(PathBuf::from("build").join("data.bin"))
        );
        for raw in [
            "..",
            "../config.yaml",
            "build/../config.yaml",
            "build//data.bin",
            "build/",
            "/etc/hosts",
            "\\etc\\hosts",
            "C:/Windows",
            "build\\data.bin",
            "bad\u{7f}name",
        ] {
            assert_eq!(safe_relative_path(raw), None, "{raw:?}");
        }
    }

    #[test]
    fn sensitive_names_and_private_key_contents_are_refused() {
        for name in [
            ".env",
            ".env.local",
            "config.yaml",
            "credentials.json",
            "id_ed25519",
            "client.pem",
            ".ssh",
            ".anthropic_oauth.json",
            "webhook_subscriptions.json",
            "auth.lock",
            "google_token.json",
            "google_client_secret.json",
            "google_token.json.",
        ] {
            assert!(is_sensitive_path(Path::new(name), None), "{name}");
        }
        assert!(!is_sensitive_path(Path::new("build/data.bin"), None));
        assert!(contains_private_key(
            b"prefix\n-----BEGIN PRIVATE KEY-----\nbody\n"
        ));
        assert!(!contains_private_key(b"ordinary workspace text"));
    }

    #[tokio::test]
    async fn streaming_multipart_parser_finds_only_the_file_field() {
        let directory = tempfile::tempdir().unwrap();

        let (boundary, body) = multipart_body("file", "data.bin", b"\x00\xff");
        let path = directory.path().join("file.bin");
        let mut sink = tokio::fs::File::create(&path).await.unwrap();
        let written = receive_upload_body(&mut sink, &boundary, Body::from(body))
            .await
            .unwrap();
        drop(sink);
        assert_eq!(written, 2);
        assert_eq!(std::fs::read(&path).unwrap(), b"\x00\xff");

        let (boundary, body) = multipart_body("other", "data.bin", b"ignored");
        let path = directory.path().join("other.bin");
        let mut sink = tokio::fs::File::create(&path).await.unwrap();
        assert!(
            receive_upload_body(&mut sink, &boundary, Body::from(body))
                .await
                .is_err()
        );
        drop(sink);

        let (boundary, body) = multipart_body("file", "data.bin", b"");
        let path = directory.path().join("empty.bin");
        let mut sink = tokio::fs::File::create(&path).await.unwrap();
        assert_eq!(
            receive_upload_body(&mut sink, &boundary, Body::from(body))
                .await
                .unwrap(),
            0
        );
    }

    #[test]
    fn workspace_resolution_never_reaches_skills() {
        let home = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(home.path().join("workspace")).unwrap();
        std::fs::create_dir_all(home.path().join("skills")).unwrap();
        let root = workspace_root(home.path(), false).unwrap();
        assert_eq!(
            hermes_security::strip_windows_verbatim_drive(&root),
            hermes_security::strip_windows_verbatim_drive(
                &home.path().join("workspace").canonicalize().unwrap()
            )
        );

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                home.path().join("skills"),
                home.path().join("workspace").join("skills-link"),
            )
            .unwrap();
            let policy = PathPolicy::new(&root).unwrap();
            assert!(policy.check_read(Path::new("skills-link")).is_err());
        }
    }

    #[tokio::test]
    async fn files_pass_uploads_lists_downloads_and_audits() {
        let fixture = peer_fixture().await;
        let (boundary, body) = multipart_body("file", "data.bin", b"old");
        let uploaded = peer_post(
            &fixture,
            "files/build/data.bin",
            &[SCOPE_FILES],
            &boundary,
            body,
        )
        .send()
        .await
        .unwrap();
        assert_eq!(uploaded.status(), reqwest::StatusCode::OK);
        let saved = fixture
            .home
            .path()
            .join("workspace")
            .join("build")
            .join("data.bin");
        assert_eq!(std::fs::read(&saved).unwrap(), b"old");

        let (boundary, body) = multipart_body("file", "data.bin", b"\x00\xff");
        let uploaded: Value = peer_post(
            &fixture,
            "files/build/data.bin",
            &[SCOPE_FILES],
            &boundary,
            body,
        )
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
        let expected_path =
            hermes_security::strip_windows_verbatim_drive(&saved.canonicalize().unwrap());
        assert_eq!(uploaded["path"].as_str(), expected_path.to_str());
        assert_eq!(uploaded["size"], 2);
        assert_eq!(std::fs::read(&saved).unwrap(), b"\x00\xff");

        let listing: Value = peer_get(&fixture, "files", &[SCOPE_FILES])
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(listing, json!({ "entries": ["build/"] }));

        let downloaded = peer_get(&fixture, "files/build/data.bin", &[SCOPE_FILES])
            .send()
            .await
            .unwrap();
        assert_eq!(downloaded.status(), reqwest::StatusCode::OK);
        let downloaded_bytes = downloaded.bytes().await.unwrap();
        assert_eq!(downloaded_bytes.to_vec(), b"\x00\xff".to_vec());

        let audit =
            std::fs::read_to_string(fixture.home.path().join("logs").join("dashboard-auth.log"))
                .unwrap();
        assert!(audit.contains("peer_file"), "{audit}");
    }

    #[tokio::test]
    async fn control_message_and_dashboard_passes_never_open_files() {
        let fixture = peer_fixture().await;
        for scopes in [SCOPE_MESSAGE, SCOPE_CONTROL, "agent_dashboard:access"] {
            let response = peer_get(&fixture, "files", &[scopes]).send().await.unwrap();
            assert_eq!(response.status(), reqwest::StatusCode::FORBIDDEN);
            let body: Value = response.json().await.unwrap();
            assert_eq!(body["error"], "insufficient_scope");
        }
        let response = peer_get(&fixture, "v1/capabilities", &[SCOPE_FILES])
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn credentials_databases_directories_and_symlink_escapes_are_refused() {
        let fixture = peer_fixture().await;
        let workspace = fixture.home.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join(".env"), b"K=v").unwrap();
        std::fs::write(workspace.join("kanban.db"), b"SQLite format 3\0payload").unwrap();
        std::fs::write(workspace.join("kanban.db-wal"), b"wal").unwrap();
        std::fs::create_dir_all(workspace.join("existing-dir")).unwrap();

        for path in ["files/.env", "files/kanban.db", "files/kanban.db-wal"] {
            let response = peer_get(&fixture, path, &[SCOPE_FILES])
                .send()
                .await
                .unwrap();
            assert!(
                response.status() == reqwest::StatusCode::FORBIDDEN
                    || response.status() == reqwest::StatusCode::CONFLICT,
                "{path}: {}",
                response.status()
            );
        }

        let (boundary, body) = multipart_body("file", "data.bin", b"x");
        let response = peer_post(
            &fixture,
            "files/existing-dir",
            &[SCOPE_FILES],
            &boundary,
            body,
        )
        .send()
        .await
        .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::CONFLICT);

        let (boundary, body) = multipart_body("file", "data.bin", b"x");
        let response = peer_post(&fixture, "files/.env", &[SCOPE_FILES], &boundary, body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::FORBIDDEN);

        let (boundary, body) = multipart_body("not-file", "data.bin", b"x");
        let response = peer_post(&fixture, "files/other.bin", &[SCOPE_FILES], &boundary, body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);

        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            std::fs::write(outside.path().join("secret.txt"), b"outside").unwrap();
            std::os::unix::fs::symlink(outside.path(), workspace.join("out")).unwrap();
            let response = peer_get(&fixture, "files/out/secret.txt", &[SCOPE_FILES])
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), reqwest::StatusCode::FORBIDDEN);
        }
    }

    #[tokio::test]
    async fn named_profile_routes_bind_current_literally() {
        let fixture = peer_fixture().await;
        let named = fixture.home.path().join("profiles").join("current");
        std::fs::create_dir_all(named.join("workspace")).unwrap();
        std::fs::write(named.join("config.yaml"), "cron:\n  provider: builtin\n").unwrap();

        let (boundary, body) = multipart_body("file", "data.bin", b"named");
        let response = peer_post(
            &fixture,
            "p/current/files/build/data.bin",
            &[SCOPE_FILES],
            &boundary,
            body,
        )
        .send()
        .await
        .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        assert_eq!(
            std::fs::read(named.join("workspace").join("build").join("data.bin")).unwrap(),
            b"named"
        );
        assert!(
            !fixture
                .home
                .path()
                .join("workspace")
                .join("build")
                .join("data.bin")
                .exists()
        );
    }

    #[tokio::test]
    async fn signed_out_status_exposes_only_the_peer_contract() {
        let fixture = peer_fixture().await;
        let response = client()
            .get(format!("{}/api/status", fixture.base))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let body = response.text().await.unwrap();
        let status: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            status["peer_access"].as_u64(),
            Some(u64::from(PEER_ACCESS_CONTRACT))
        );
        assert!(status.get("session_count").is_none(), "{body}");
        assert!(status.get("job_count").is_none(), "{body}");
        assert!(status.get("profiles").is_none(), "{body}");
        let home_text = fixture.home.path().to_string_lossy().to_string();
        assert!(!body.contains(home_text.as_str()), "{body}");
    }

    #[tokio::test]
    async fn authenticated_status_keeps_the_full_snapshot() {
        let fixture = peer_fixture().await;
        let status: Value = client()
            .get(format!("{}/api/status", fixture.base))
            .bearer_auth("peer-gateway-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            status["peer_access"].as_u64(),
            Some(u64::from(PEER_ACCESS_CONTRACT))
        );
        assert!(status.get("session_count").is_some());
        assert!(status.get("job_count").is_some());
    }

    #[test]
    fn multipart_boundary_parser_is_strict() {
        let mut headers = HeaderMap::new();
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("multipart/form-data; boundary=Safe-._123"),
        );
        assert_eq!(multipart_boundary(&headers).as_deref(), Some("Safe-._123"));

        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        assert_eq!(multipart_boundary(&headers), None);

        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("multipart/form-data; boundary=\"bad boundary\""),
        );
        assert_eq!(multipart_boundary(&headers), None);
    }

    #[tokio::test]
    async fn oversized_uploads_are_rejected_without_replacing_the_target() {
        let fixture = peer_fixture().await;
        let (boundary, body) =
            multipart_body("file", "large.bin", &vec![b'x'; MAX_PEER_FILE_BYTES + 1]);
        let response = peer_post(&fixture, "files/large.bin", &[SCOPE_FILES], &boundary, body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::PAYLOAD_TOO_LARGE);
        assert!(
            !fixture
                .home
                .path()
                .join("workspace")
                .join("large.bin")
                .exists()
        );
    }

    #[tokio::test]
    async fn forged_scope_and_principal_headers_never_authenticate_peer_files() {
        let fixture = peer_fixture().await;
        let response = forged_peer_get(&fixture, "files").send().await.unwrap();
        assert!(
            matches!(
                response.status(),
                reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
            ),
            "{}",
            response.status()
        );

        let response = client()
            .get(format!("{}/api/peer/files", fixture.base))
            .bearer_auth("arbitrary-gateway-looking-token")
            .header("x-hermes-peer-scope", SCOPE_FILES)
            .header("x-hermes-peer-principal", "forged")
            .send()
            .await
            .unwrap();
        assert!(
            matches!(
                response.status(),
                reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
            ),
            "{}",
            response.status()
        );
    }

    #[tokio::test]
    async fn disabled_gateway_auth_fails_closed_for_peer_files() {
        let fixture = peer_fixture_with(Some(TEST_PEER_PASS_SECRET), None).await;
        let response = forged_peer_get(&fixture, "files").send().await.unwrap();
        assert!(
            matches!(
                response.status(),
                reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
            ),
            "{}",
            response.status()
        );

        let response = peer_get(&fixture, "files", &[SCOPE_FILES])
            .send()
            .await
            .unwrap();
        assert!(
            matches!(
                response.status(),
                reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
            ),
            "{}",
            response.status()
        );
    }

    #[tokio::test]
    async fn sensitive_credential_names_and_windows_aliases_are_refused_over_get_and_post() {
        let fixture = peer_fixture().await;
        let workspace = fixture.home.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        for name in [
            "google_token.json",
            "google_client_secret.json",
            ".anthropic_oauth.json",
            "webhook_subscriptions.json",
            "auth.lock",
        ] {
            std::fs::write(workspace.join(name), b"secret").unwrap();
        }
        for name in [
            "google_token.json",
            "google_client_secret.json",
            ".anthropic_oauth.json",
            "webhook_subscriptions.json",
            "auth.lock",
            "google_token.json.",
        ] {
            let response = peer_get(&fixture, &format!("files/{name}"), &[SCOPE_FILES])
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                reqwest::StatusCode::FORBIDDEN,
                "GET {name}"
            );

            let (boundary, body) = multipart_body("file", "data.bin", b"x");
            let response = peer_post(
                &fixture,
                &format!("files/{name}"),
                &[SCOPE_FILES],
                &boundary,
                body,
            )
            .send()
            .await
            .unwrap();
            assert_eq!(
                response.status(),
                reqwest::StatusCode::FORBIDDEN,
                "POST {name}"
            );
        }
    }

    #[tokio::test]
    async fn status_advertises_contract_zero_without_a_peer_pass_verifier() {
        let fixture = peer_fixture_with(None, Some(TEST_GATEWAY_TOKEN)).await;
        let status: Value = client()
            .get(format!("{}/api/status", fixture.base))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status["peer_access"].as_u64(), Some(0));
    }

    #[tokio::test]
    async fn status_advertises_contract_two_with_a_peer_pass_verifier() {
        let fixture = peer_fixture().await;
        let status: Value = client()
            .get(format!("{}/api/status", fixture.base))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            status["peer_access"].as_u64(),
            Some(u64::from(PEER_ACCESS_CONTRACT))
        );
    }
}
