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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, PoisonError};
use std::time::Duration;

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
use hermes_core::{DEFAULT_PROFILE, HermesError, SecretScope, validate_profile_name};
use hermes_security::PathPolicy;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::Sha256;
use time::OffsetDateTime;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use uuid::Uuid;
use zeroize::Zeroizing;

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
const PEER_FILE_STREAM_CHUNK_BYTES: usize = 64 * 1024;
const PEER_TRANSFER_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(2);
const PEER_TRANSFER_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const PEER_TRANSFER_TOTAL_TIMEOUT: Duration = Duration::from_secs(120);
const PEER_UPLOAD_STAGING_PREFIX: &str = ".peer-upload-";
const PEER_UPLOAD_STAGING_SUFFIX: &str = ".tmp";
const MAX_PRIVATE_KEY_MARKER_BYTES: usize = 64;
const SQLITE_HEADER: &[u8; 16] = b"SQLite format 3\0";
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

fn peer_pass_secrets(state: &RuntimeState) -> Vec<Zeroizing<String>> {
    let mut secrets = Vec::new();
    for key in PEER_PASS_ENV_KEYS {
        if let Ok(value) = std::env::var(key) {
            let value = Zeroizing::new(value);
            push_peer_secret(&mut secrets, value.as_str());
        }
    }
    let Some(home) = state_home(state) else {
        return secrets;
    };
    if let Ok(scope) = SecretScope::load(&home.join(".env"), false) {
        for key in PEER_PASS_ENV_KEYS {
            if let Some(value) = scope.get(key) {
                push_peer_secret(&mut secrets, value.as_str());
            }
        }
    }
    secrets
}

fn push_peer_secret(secrets: &mut Vec<Zeroizing<String>>, raw: &str) {
    let value = raw.trim().trim_matches('"').trim_matches('\'');
    if !value.is_empty()
        && value.len() <= MAX_PEER_PASS_BYTES
        && !secrets.iter().any(|existing| existing.as_str() == value)
    {
        secrets.push(Zeroizing::new(value.to_owned()));
    }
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

/// Verify that `path` exists as a plain directory and not a symlink or reparse point.
fn ensure_real_directory(path: &Path, symlink_detail: &'static str) -> Result<(), PeerFailure> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if PathPolicy::metadata_is_link_or_reparse(&metadata) => {
            Err(PeerFailure::Forbidden(symlink_detail))
        }
        Ok(metadata) if metadata.is_dir() => Ok(()),
        Ok(_) => Err(PeerFailure::Missing),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Err(PeerFailure::Missing),
        Err(error) => Err(map_io_failure(&error)),
    }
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
    // The host root itself must be a plain directory before any profile
    // branch runs: a symlinked root would silently relocate every profile
    // home, default and named alike, and the canonical-prefix check below
    // cannot see it because both sides resolve through the same link.
    ensure_real_directory(&root, "Profile root is a symlink")?;
    let home = if profile == DEFAULT_PROFILE {
        root.clone()
    } else {
        let profiles_dir = root.join("profiles");
        ensure_real_directory(&profiles_dir, "Profiles directory is a symlink")?;
        let candidate = profiles_dir.join(profile);
        ensure_real_directory(&candidate, "Profile home is a symlink")?;
        candidate
    };
    let canonical_root = std::fs::canonicalize(&root).map_err(|error| map_io_failure(&error))?;
    let canonical_home = std::fs::canonicalize(&home).map_err(|error| map_io_failure(&error))?;
    if !canonical_home.starts_with(&canonical_root) {
        return Err(PeerFailure::Forbidden("Profile home escaped the host root"));
    }
    Ok(canonical_home)
}

fn workspace_root(home: &Path, create: bool) -> Result<PathBuf, PeerFailure> {
    let workspace = home.join("workspace");
    match std::fs::symlink_metadata(&workspace) {
        Ok(metadata) if PathPolicy::metadata_is_link_or_reparse(&metadata) => {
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
    let canonical_home = std::fs::canonicalize(home).map_err(|error| map_io_failure(&error))?;
    if !canonical_workspace.starts_with(&canonical_home) {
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
    // Windows keeps gcloud, the GitHub CLI, and GnuPG credentials under
    // %APPDATA% instead of ~/.config or ~/.gnupg; every part is compared
    // lowercased, so the entries are spelled that way.
    &["appdata", "roaming", "gcloud"],
    &["appdata", "roaming", "github cli"],
    &["appdata", "roaming", "gnupg"],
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

#[derive(Clone, Copy)]
struct StreamFileVersion {
    len: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    mtime_secs: i64,
    #[cfg(unix)]
    mtime_nanos: i64,
    #[cfg(unix)]
    ctime_secs: i64,
    #[cfg(unix)]
    ctime_nanos: i64,
}

impl StreamFileVersion {
    fn from_metadata(metadata: &std::fs::Metadata) -> std::io::Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt as _;

        Ok(Self {
            len: metadata.len(),
            modified: metadata.modified()?,
            #[cfg(unix)]
            dev: metadata.dev(),
            #[cfg(unix)]
            ino: metadata.ino(),
            #[cfg(unix)]
            mtime_secs: metadata.mtime(),
            #[cfg(unix)]
            mtime_nanos: metadata.mtime_nsec(),
            #[cfg(unix)]
            ctime_secs: metadata.ctime(),
            #[cfg(unix)]
            ctime_nanos: metadata.ctime_nsec(),
        })
    }

    fn matches(&self, metadata: &std::fs::Metadata) -> bool {
        if self.len != metadata.len() || metadata.modified().ok() != Some(self.modified) {
            return false;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;

            self.dev == metadata.dev()
                && self.ino == metadata.ino()
                && self.mtime_secs == metadata.mtime()
                && self.mtime_nanos == metadata.mtime_nsec()
                && self.ctime_secs == metadata.ctime()
                && self.ctime_nanos == metadata.ctime_nsec()
        }
        #[cfg(not(unix))]
        {
            true
        }
    }
}

enum PeerRead {
    Listing(Vec<String>),
    File {
        file: std::fs::File,
        name: String,
        size: u64,
        expected_version: StreamFileVersion,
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
    let expected_version =
        StreamFileVersion::from_metadata(&metadata).map_err(|error| map_io_failure(&error))?;
    let mut prefix = [0_u8; 16];
    let mut read = 0;
    while read < prefix.len() {
        let Some(remaining) = prefix.get_mut(read..) else {
            return Err(PeerFailure::Internal);
        };
        let count = file
            .read(remaining)
            .map_err(|error| map_io_failure(&error))?;
        if count == 0 {
            break;
        }
        read = read.saturating_add(count);
    }
    let head = prefix.get(..read).unwrap_or(&[]);
    if head == SQLITE_HEADER {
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
    let current_metadata = file.metadata().map_err(|error| map_io_failure(&error))?;
    if !expected_version.matches(&current_metadata) {
        return Err(PeerFailure::Forbidden("File changed during download"));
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
        expected_version,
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

struct StagingFileGuard(Option<PathBuf>);

impl StagingFileGuard {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for StagingFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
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
) -> Result<(String, usize, bool), PeerFailure> {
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
    let mut staged_file = policy
        .open_read(staged_relative)
        .map_err(map_path_failure)?;
    let read_limit = u64::try_from(MAX_PEER_FILE_BYTES.saturating_add(1)).unwrap_or(u64::MAX);
    let mut staged_bytes = Vec::new();
    std::io::Read::by_ref(&mut staged_file)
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
    drop(staged_file);
    let staging_removed = match std::fs::remove_file(staged) {
        Ok(()) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
        Err(_) => false,
    };
    Ok((
        outcome.path.to_string_lossy().into_owned(),
        size,
        staging_removed,
    ))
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
        if self.state == MultipartState::Done {
            return Ok(());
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
    receive_upload_body_with_timeouts(
        sink,
        boundary,
        body,
        PEER_TRANSFER_IDLE_TIMEOUT,
        PEER_TRANSFER_TOTAL_TIMEOUT,
    )
    .await
}

async fn receive_upload_body_with_timeouts(
    sink: &mut tokio::fs::File,
    boundary: &str,
    body: Body,
    idle_timeout: Duration,
    total_timeout: Duration,
) -> Result<u64, PeerFailure> {
    let deadline = tokio::time::Instant::now() + total_timeout;
    let mut parser = StreamingMultipart::new(boundary);
    let mut stream = body.into_data_stream();
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let wait = idle_timeout.min(remaining);
        if wait.is_zero() {
            return Err(PeerFailure::Unavailable);
        }
        let next = tokio::time::timeout(wait, stream.next())
            .await
            .map_err(|_| PeerFailure::Unavailable)?;
        let Some(chunk) = next else {
            break;
        };
        let chunk = chunk.map_err(|_| StreamingMultipart::malformed())?;
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Err(PeerFailure::Unavailable);
        }
        tokio::time::timeout(remaining, parser.feed(&chunk, sink))
            .await
            .map_err(|_| PeerFailure::Unavailable)??;
    }
    tokio::time::timeout_at(deadline, parser.finish(sink))
        .await
        .map_err(|_| PeerFailure::Unavailable)?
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
    expected_version: StreamFileVersion,
    permit: OwnedSemaphorePermit,
) -> Response {
    let mut response = Response::new(file_body(file, size, expected_version, permit));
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

type TransferPermitSlot = Arc<std::sync::Mutex<Option<OwnedSemaphorePermit>>>;

fn release_transfer_permit(permit_slot: &TransferPermitSlot) {
    let permit = permit_slot
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    drop(permit);
}

struct FileStreamState {
    file: tokio::fs::File,
    remaining: u64,
    permit_slot: TransferPermitSlot,
    expired: Arc<AtomicBool>,
    watchdog_cancel: Option<tokio::sync::oneshot::Sender<()>>,
    expected_version: StreamFileVersion,
    scanner: PrivateKeyScanner,
    initial_buf: Vec<u8>,
    initial_scanned: bool,
    terminated: bool,
    chunk_bytes: usize,
    deadline: tokio::time::Instant,
    idle_timeout: Duration,
}

impl FileStreamState {
    fn finish(&mut self) {
        release_transfer_permit(&self.permit_slot);
        drop(self.watchdog_cancel.take());
    }
}

impl Drop for FileStreamState {
    fn drop(&mut self) {
        self.finish();
    }
}

fn peer_download_timeout() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::TimedOut, "peer download timed out")
}

#[cfg(test)]
fn body_io_error_kind(error: &axum::Error) -> std::io::ErrorKind {
    let mut cur = std::error::Error::source(error);
    while let Some(src) = cur {
        if let Some(io_error) = src.downcast_ref::<std::io::Error>() {
            return io_error.kind();
        }
        cur = src.source();
    }
    panic!("body error did not contain an io::Error source: {error}");
}

fn check_file_stream_deadline(state: &mut FileStreamState) -> std::io::Result<()> {
    if state.expired.load(Ordering::Acquire) || tokio::time::Instant::now() >= state.deadline {
        state.finish();
        return Err(peer_download_timeout());
    }
    Ok(())
}

async fn read_verified_file_chunk(
    state: &mut FileStreamState,
    chunk_bytes: usize,
) -> std::io::Result<Vec<u8>> {
    check_file_stream_deadline(state)?;
    let remaining = state
        .deadline
        .saturating_duration_since(tokio::time::Instant::now());
    let wait = state.idle_timeout.min(remaining);
    if wait.is_zero() {
        state.finish();
        return Err(peer_download_timeout());
    }
    let mut buffer = vec![0_u8; chunk_bytes];
    let Ok(read) = tokio::time::timeout(wait, state.file.read(&mut buffer)).await else {
        state.finish();
        return Err(peer_download_timeout());
    };
    let read = read?;
    buffer.truncate(read);
    check_file_stream_deadline(state)?;
    let metadata = state.file.metadata().await?;
    check_file_stream_deadline(state)?;
    if !state.expected_version.matches(&metadata) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "file changed during download",
        ));
    }
    Ok(buffer)
}

fn stream_read_size(state: &FileStreamState, limit: usize) -> usize {
    usize::try_from(state.remaining.min(state.chunk_bytes as u64))
        .unwrap_or(state.chunk_bytes)
        .min(limit)
}

async fn read_file_stream_chunk(state: &mut FileStreamState) -> std::io::Result<Option<Bytes>> {
    if state.terminated {
        return Ok(None);
    }
    if state.remaining == 0 {
        state.finish();
        return Ok(None);
    }
    check_file_stream_deadline(state)?;
    if !state.initial_scanned {
        while state.initial_buf.len() < SQLITE_HEADER.len() && state.remaining > 0 {
            let needed = SQLITE_HEADER.len().saturating_sub(state.initial_buf.len());
            let chunk_bytes = stream_read_size(state, needed);
            let buffer = read_verified_file_chunk(state, chunk_bytes).await?;
            if buffer.is_empty() {
                state.remaining = 0;
                break;
            }
            state.initial_buf.extend_from_slice(&buffer);
            let read = u64::try_from(buffer.len()).unwrap_or(state.remaining);
            state.remaining = state.remaining.saturating_sub(read);
        }
        check_file_stream_deadline(state)?;
        if state.initial_buf.starts_with(SQLITE_HEADER) || state.scanner.feed(&state.initial_buf) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "stream aborted by security check",
            ));
        }
        state.initial_scanned = true;
        if !state.initial_buf.is_empty() {
            if state.remaining == 0 {
                state.finish();
            }
            return Ok(Some(Bytes::from(std::mem::take(&mut state.initial_buf))));
        }
    }
    if state.remaining == 0 {
        return Ok(None);
    }
    let chunk_bytes = stream_read_size(state, state.chunk_bytes);
    let buffer = read_verified_file_chunk(state, chunk_bytes).await?;
    if buffer.is_empty() {
        state.remaining = 0;
        return Ok(None);
    }
    let read = u64::try_from(buffer.len()).unwrap_or(state.remaining);
    state.remaining = state.remaining.saturating_sub(read);
    check_file_stream_deadline(state)?;
    if state.scanner.feed(&buffer) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "stream aborted by security check",
        ));
    }
    if state.remaining == 0 {
        state.finish();
    }
    Ok(Some(Bytes::from(buffer)))
}

fn file_body(
    file: std::fs::File,
    size: u64,
    expected_version: StreamFileVersion,
    permit: OwnedSemaphorePermit,
) -> Body {
    file_body_with_timeouts(
        file,
        size,
        expected_version,
        permit,
        PEER_TRANSFER_IDLE_TIMEOUT,
        PEER_TRANSFER_TOTAL_TIMEOUT,
    )
}

fn file_body_with_timeouts(
    file: std::fs::File,
    size: u64,
    expected_version: StreamFileVersion,
    permit: OwnedSemaphorePermit,
    idle_timeout: Duration,
    total_timeout: Duration,
) -> Body {
    file_body_using_timeouts(
        file,
        size,
        expected_version,
        permit,
        idle_timeout,
        total_timeout,
        PEER_FILE_STREAM_CHUNK_BYTES,
    )
}

#[cfg(test)]
fn file_body_with_timeouts_and_chunk_size(
    file: std::fs::File,
    size: u64,
    expected_version: StreamFileVersion,
    permit: OwnedSemaphorePermit,
    idle_timeout: Duration,
    total_timeout: Duration,
    chunk_bytes: usize,
) -> Body {
    file_body_using_timeouts(
        file,
        size,
        expected_version,
        permit,
        idle_timeout,
        total_timeout,
        chunk_bytes,
    )
}

fn file_body_using_timeouts(
    file: std::fs::File,
    size: u64,
    expected_version: StreamFileVersion,
    permit: OwnedSemaphorePermit,
    idle_timeout: Duration,
    total_timeout: Duration,
    chunk_bytes: usize,
) -> Body {
    let permit_slot = Arc::new(std::sync::Mutex::new(Some(permit)));
    let expired = Arc::new(AtomicBool::new(false));
    let deadline = tokio::time::Instant::now() + total_timeout;
    let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        let watchdog_permit = Arc::clone(&permit_slot);
        let watchdog_expired = Arc::clone(&expired);
        let _watchdog_task = handle.spawn(async move {
            tokio::select! {
                () = tokio::time::sleep_until(deadline) => {
                    watchdog_expired.store(true, Ordering::Release);
                    release_transfer_permit(&watchdog_permit);
                }
                _ = cancel_rx => {}
            }
        });
    } else {
        drop(cancel_rx);
    }
    let state = FileStreamState {
        file: tokio::fs::File::from_std(file),
        remaining: size,
        permit_slot,
        expired,
        watchdog_cancel: Some(cancel_tx),
        expected_version,
        scanner: PrivateKeyScanner::default(),
        initial_buf: Vec::with_capacity(SQLITE_HEADER.len()),
        initial_scanned: false,
        terminated: false,
        chunk_bytes,
        deadline,
        idle_timeout,
    };
    let stream = futures_util::stream::unfold(state, |mut state| async move {
        match read_file_stream_chunk(&mut state).await {
            Ok(Some(chunk)) => Some((Ok(chunk), state)),
            Ok(None) => {
                state.finish();
                None
            }
            Err(error) => {
                state.remaining = 0;
                state.terminated = true;
                state.finish();
                Some((Err(error), state))
            }
        }
    });
    Body::from_stream(stream)
}

async fn audit_peer_file(
    state: &Arc<RuntimeState>,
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
    let Some(home) = home.map(Path::to_path_buf) else {
        return;
    };
    let principal = principal.clone();
    let method = method.to_owned();
    let path = path.to_owned();
    let _ = run_peer_blocking(state, move || {
        audit_peer_file_blocking(&home, event, &principal, &method, &path, status);
        Ok(())
    })
    .await;
}

fn audit_peer_file_blocking(
    home: &Path,
    event: AuditEvent,
    principal: &PeerPrincipal,
    method: &str,
    path: &str,
    status: u16,
) {
    let logs = home.join("logs");
    match std::fs::symlink_metadata(&logs) {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Ok(_) | Err(_) => return,
    }
    if std::fs::create_dir_all(&logs).is_err() {
        return;
    }
    let audit_path = logs.join("dashboard-auth.log");
    match std::fs::symlink_metadata(&audit_path) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Ok(_) | Err(_) => return,
    }
    let record = json!({
        "event": event.as_str(),
        "principal": principal.principal.as_str(),
        "provider": principal.provider.as_str(),
        "method": method,
        "path": path,
        "status": status,
    });
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let Ok(mut file) = options.open(&audit_path) else {
        return;
    };
    let Ok(metadata) = file.metadata() else {
        return;
    };
    if !metadata.is_file() {
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;

        let Ok(path_metadata) = std::fs::symlink_metadata(&audit_path) else {
            return;
        };
        if path_metadata.file_type().is_symlink()
            || metadata.dev() != path_metadata.dev()
            || metadata.ino() != path_metadata.ino()
        {
            return;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
    }
    let _ = writeln!(file, "{record}");
}

async fn acquire_peer_transfer(
    semaphore: Arc<Semaphore>,
    timeout: Duration,
) -> Result<OwnedSemaphorePermit, PeerFailure> {
    match tokio::time::timeout(timeout, semaphore.acquire_owned()).await {
        Ok(Ok(permit)) => Ok(permit),
        Ok(Err(_)) | Err(_) => Err(PeerFailure::Unavailable),
    }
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
            let status = failure.status().as_u16();
            audit_peer_file(
                &state,
                Some(home),
                AuditEvent::PeerFile,
                principal,
                method_text,
                request_path,
                status,
            )
            .await;
            return failure.into_response();
        }
    };
    // Take the tight transfer permit before opening any file, so at most a
    // handful of downloads can pin descriptors or stream at once.
    let transfer = match acquire_peer_transfer(
        Arc::clone(&*PEER_FILE_TRANSFERS),
        PEER_TRANSFER_ACQUIRE_TIMEOUT,
    )
    .await
    {
        Ok(transfer) => transfer,
        Err(failure) => {
            return audited_peer_failure(
                &state,
                home,
                principal,
                method_text,
                request_path,
                failure,
            )
            .await;
        }
    };
    let read = run_peer_blocking(&state, move || read_peer_path_blocking(&root, &relative)).await;
    match read {
        Ok(PeerRead::Listing(entries)) => {
            drop(transfer);
            audit_peer_file(
                &state,
                Some(home),
                AuditEvent::PeerFile,
                principal,
                method_text,
                request_path,
                StatusCode::OK.as_u16(),
            )
            .await;
            Json(json!({ "entries": entries })).into_response()
        }
        Ok(PeerRead::File {
            file,
            name,
            size,
            expected_version,
        }) => {
            audit_peer_file(
                &state,
                Some(home),
                AuditEvent::PeerFile,
                principal,
                method_text,
                request_path,
                StatusCode::OK.as_u16(),
            )
            .await;
            file_stream_response(file, &name, size, expected_version, transfer)
        }
        Err(failure) => {
            drop(transfer);
            let status = failure.status().as_u16();
            audit_peer_file(
                &state,
                Some(home),
                AuditEvent::PeerFile,
                principal,
                method_text,
                request_path,
                status,
            )
            .await;
            failure.into_response()
        }
    }
}

async fn audited_peer_failure(
    state: &Arc<RuntimeState>,
    home: &Path,
    principal: &PeerPrincipal,
    method_text: &str,
    request_path: &str,
    failure: PeerFailure,
) -> Response {
    let status = failure.status().as_u16();
    audit_peer_file(
        state,
        Some(home),
        AuditEvent::PeerFile,
        principal,
        method_text,
        request_path,
        status,
    )
    .await;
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
    match serve_post_inner(&state, home, relative, request).await {
        Ok((path, size)) => {
            audit_peer_file(
                &state,
                Some(home),
                AuditEvent::PeerFile,
                principal,
                method_text,
                request_path,
                StatusCode::OK.as_u16(),
            )
            .await;
            (StatusCode::OK, Json(json!({ "path": path, "size": size }))).into_response()
        }
        Err(failure) => {
            audited_peer_failure(&state, home, principal, method_text, request_path, failure).await
        }
    }
}

async fn serve_post_inner(
    state: &Arc<RuntimeState>,
    home: &Path,
    relative: PathBuf,
    request: Request,
) -> Result<(String, u64), PeerFailure> {
    if request
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .is_some_and(|length| length > MAX_PEER_MULTIPART_BYTES as u64)
    {
        return Err(PeerFailure::TooLarge);
    }
    let boundary = multipart_boundary(request.headers()).ok_or(PeerFailure::Invalid(
        "Send the file as multipart form data, in the field 'file'.",
    ))?;
    let root = workspace_root(home, true)?;
    let target_root = root.clone();
    let target_relative = relative.clone();
    run_peer_blocking(state, move || {
        validate_upload_target_blocking(&target_root, &target_relative)
    })
    .await?;

    // The permit is held for the whole transfer, including while the request
    // body is read; upload bytes never accumulate before this point.
    let transfer = acquire_peer_transfer(
        Arc::clone(&*PEER_FILE_TRANSFERS),
        PEER_TRANSFER_ACQUIRE_TIMEOUT,
    )
    .await?;
    let staging_root = root.clone();
    let (staging_path, mut staging_guard, staging_file) = run_peer_blocking(state, move || {
        let (staging_path, staging_file) = create_upload_staging_blocking(&staging_root)?;
        let staging_guard = StagingFileGuard(Some(staging_path.clone()));
        Ok((staging_path, staging_guard, staging_file))
    })
    .await?;

    let mut sink = tokio::fs::File::from_std(staging_file);
    receive_upload_body(&mut sink, &boundary, request.into_body()).await?;
    drop(sink);

    let commit_root = root.clone();
    let commit_relative = relative.clone();
    let staged = staging_path.clone();
    let (path, size, staging_removed) = run_peer_blocking(state, move || {
        commit_upload_blocking(&commit_root, &commit_relative, &staged)
    })
    .await?;
    if staging_removed {
        staging_guard.disarm();
    }
    drop(staging_guard);
    drop(transfer);
    Ok((path, u64::try_from(size).unwrap_or(u64::MAX)))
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
            &state,
            Some(&home),
            AuditEvent::TokenAuthFailure,
            &principal,
            &method_text,
            &request_path,
            StatusCode::FORBIDDEN.as_u16(),
        )
        .await;
        audit_peer_file(
            &state,
            Some(&home),
            AuditEvent::PeerFile,
            &principal,
            &method_text,
            &request_path,
            StatusCode::FORBIDDEN.as_u16(),
        )
        .await;
        return insufficient_scope_response();
    }

    let Some(relative) = safe_relative_path(&raw_path) else {
        audit_peer_file(
            &state,
            Some(&home),
            AuditEvent::PeerFile,
            &principal,
            &method_text,
            &request_path,
            StatusCode::BAD_REQUEST.as_u16(),
        )
        .await;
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
                served_model: None,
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
            let env_path = home.path().join(".env");
            std::fs::write(&env_path, format!("HERMES_PEER_PASS_SECRET={secret}\n")).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;

                std::fs::set_permissions(&env_path, std::fs::Permissions::from_mode(0o600))
                    .unwrap();
            }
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

    #[test]
    fn windows_roaming_credential_stores_are_refused() {
        for name in [
            "AppData/Roaming/gcloud/credentials.db",
            "AppData/Roaming/gcloud/application_default_credentials.json",
            "AppData/Roaming/GitHub CLI/hosts.yml",
            "appdata/roaming/GNUPG/x",
            "backup/AppData/Roaming/gcloud/credentials.db",
        ] {
            assert!(is_sensitive_path(Path::new(name), None), "{name}");
        }
        assert!(!is_sensitive_path(
            Path::new("AppData/Roaming/notes/todo.txt"),
            None
        ));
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

    #[tokio::test]
    async fn saturated_transfer_semaphores_return_service_unavailable_immediately() {
        let Err(failure) =
            acquire_peer_transfer(Arc::new(Semaphore::new(0)), Duration::from_millis(10)).await
        else {
            panic!("a saturated transfer semaphore granted a permit");
        };
        assert_eq!(failure, PeerFailure::Unavailable);
        assert_eq!(failure.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[test]
    fn staging_guard_removes_armed_files_and_preserves_disarmed_commits() {
        let directory = tempfile::tempdir().unwrap();
        let staging = directory.path().join("staging.tmp");
        std::fs::write(&staging, b"partial").unwrap();
        {
            let _guard = StagingFileGuard(Some(staging.clone()));
        }
        assert!(!staging.exists());

        let target = directory.path().join("committed.bin");
        std::fs::write(&staging, b"complete").unwrap();
        let mut guard = StagingFileGuard(Some(staging.clone()));
        std::fs::rename(&staging, &target).unwrap();
        guard.disarm();
        drop(guard);
        assert_eq!(std::fs::read(&target).unwrap(), b"complete");
    }

    fn stalled_body() -> Body {
        Body::from_stream(futures_util::stream::pending::<Result<Bytes, std::io::Error>>())
    }

    #[tokio::test]
    async fn upload_idle_and_total_timeouts_release_transfer_permits() {
        let directory = tempfile::tempdir().unwrap();
        let cases = [
            (Duration::from_millis(25), Duration::from_millis(200)),
            (Duration::from_millis(200), Duration::from_millis(25)),
        ];
        for (idle_timeout, total_timeout) in cases {
            let mut sink = tokio::fs::File::create(directory.path().join("upload.bin"))
                .await
                .unwrap();
            let semaphore = Arc::new(Semaphore::new(1));
            let permit = Arc::clone(&semaphore).try_acquire_owned().unwrap();
            let result = async move {
                let _permit = permit;
                receive_upload_body_with_timeouts(
                    &mut sink,
                    "stalled-upload",
                    stalled_body(),
                    idle_timeout,
                    total_timeout,
                )
                .await
            }
            .await;
            assert_eq!(result, Err(PeerFailure::Unavailable));
            assert_eq!(semaphore.available_permits(), 1);
        }
    }

    fn test_file_version(file: &std::fs::File) -> StreamFileVersion {
        let metadata = file.metadata().unwrap();
        StreamFileVersion::from_metadata(&metadata).unwrap()
    }

    #[tokio::test]
    async fn download_idle_and_total_timeouts_abort_and_release_transfer_permits() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("download.bin");
        std::fs::write(&path, b"data").unwrap();
        let cases = [
            (Duration::ZERO, Duration::from_secs(60)),
            (Duration::from_secs(60), Duration::ZERO),
        ];
        for (idle_timeout, total_timeout) in cases {
            let file = std::fs::File::open(&path).unwrap();
            let expected_version = test_file_version(&file);
            let semaphore = Arc::new(Semaphore::new(1));
            let permit = Arc::clone(&semaphore).try_acquire_owned().unwrap();
            let body = file_body_with_timeouts(
                file,
                4,
                expected_version,
                permit,
                idle_timeout,
                total_timeout,
            );
            let mut stream = body.into_data_stream();
            let error = match stream.next().await {
                Some(Err(error)) => error,
                Some(Ok(_)) => panic!("an expired download emitted bytes"),
                None => panic!("an expired download ended without an error"),
            };
            assert_eq!(body_io_error_kind(&error), std::io::ErrorKind::TimedOut);
            assert_eq!(error.to_string(), "peer download timed out");
            assert_eq!(semaphore.available_permits(), 1);
            assert!(stream.next().await.is_none());
        }
    }

    #[tokio::test]
    async fn unpolled_stalled_download_releases_transfer_permit_at_deadline() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("stalled.bin");
        let contents = vec![b'x'; PEER_FILE_STREAM_CHUNK_BYTES];
        std::fs::write(&path, &contents).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let expected_version = test_file_version(&file);
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = Arc::clone(&semaphore).try_acquire_owned().unwrap();
        let body = file_body_with_timeouts(
            file,
            u64::try_from(contents.len()).unwrap(),
            expected_version,
            permit,
            Duration::from_millis(120),
            Duration::from_millis(120),
        );
        let mut stream = body.into_data_stream();
        match stream.next().await {
            Some(Ok(chunk)) => {
                assert_eq!(chunk.len(), SQLITE_HEADER.len());
                assert!(chunk.iter().all(|byte| *byte == b'x'));
            }
            Some(Err(error)) => panic!("the first download chunk failed: {error}"),
            None => panic!("a non-empty download ended without a chunk"),
        }

        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(semaphore.available_permits(), 1);
        let error = match stream.next().await {
            Some(Err(error)) => error,
            Some(Ok(_)) => panic!("an expired download emitted another chunk"),
            None => panic!("an expired download ended without an error"),
        };
        assert_eq!(body_io_error_kind(&error), std::io::ErrorKind::TimedOut);
        assert_eq!(error.to_string(), "peer download timed out");
        assert_eq!(semaphore.available_permits(), 1);
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn split_sqlite_header_emits_zero_bytes_before_permission_denied() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("split.bin");
        let mut contents = SQLITE_HEADER.to_vec();
        contents.extend_from_slice(b"payload");
        std::fs::write(&path, &contents).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let expected_version = test_file_version(&file);
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = Arc::clone(&semaphore).try_acquire_owned().unwrap();
        let body = file_body_with_timeouts_and_chunk_size(
            file,
            u64::try_from(contents.len()).unwrap(),
            expected_version,
            permit,
            Duration::from_secs(60),
            Duration::from_secs(60),
            8,
        );
        let mut stream = body.into_data_stream();
        let error = match stream.next().await {
            Some(Err(error)) => error,
            Some(Ok(_)) => panic!("a split SQLite header emitted bytes"),
            None => panic!("a split SQLite header ended without an error"),
        };
        assert_eq!(
            body_io_error_kind(&error),
            std::io::ErrorKind::PermissionDenied
        );
        assert_eq!(error.to_string(), "stream aborted by security check");
        assert_eq!(semaphore.available_permits(), 1);
        assert!(stream.next().await.is_none());
    }

    async fn assert_replaced_download_is_blocked(replacement: &[u8]) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("data.bin");
        std::fs::write(&path, vec![b'x'; replacement.len().saturating_add(1)]).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let PeerRead::File {
            file,
            size,
            expected_version,
            ..
        } = open_peer_file(&policy, directory.path(), Path::new("data.bin")).unwrap()
        else {
            panic!("a regular test file was listed as a directory");
        };

        std::fs::write(&path, replacement).unwrap();
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = Arc::clone(&semaphore).try_acquire_owned().unwrap();
        let body = file_body_with_timeouts(
            file,
            size,
            expected_version,
            permit,
            Duration::from_secs(60),
            Duration::from_secs(60),
        );
        let mut stream = body.into_data_stream();
        let error = match stream.next().await {
            Some(Err(error)) => error,
            Some(Ok(_)) => panic!("a replaced download emitted sensitive bytes"),
            None => panic!("a replaced download ended without an error"),
        };
        assert_eq!(
            body_io_error_kind(&error),
            std::io::ErrorKind::PermissionDenied
        );
        assert_eq!(error.to_string(), "file changed during download");
        assert_eq!(semaphore.available_permits(), 1);
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn file_body_blocks_private_keys_and_sqlite_written_after_the_initial_scan() {
        let mut pem_header = Vec::from(&b"-----"[..]);
        pem_header.extend_from_slice(b"BEGIN PRIVATE ");
        pem_header.extend_from_slice(b"KEY-----");
        for replacement in [pem_header.as_slice(), SQLITE_HEADER.as_slice()] {
            assert_replaced_download_is_blocked(replacement).await;
        }
    }

    #[tokio::test]
    async fn in_place_overwrite_between_chunks_aborts_without_emitting_mutated_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("data.bin");
        let contents = vec![b'x'; PEER_FILE_STREAM_CHUNK_BYTES.saturating_mul(2) + 31];
        std::fs::write(&path, &contents).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let PeerRead::File {
            file,
            size,
            expected_version,
            ..
        } = open_peer_file(&policy, directory.path(), Path::new("data.bin")).unwrap()
        else {
            panic!("a regular test file was listed as a directory");
        };
        let semaphore = Arc::new(Semaphore::new(1));
        let permit = Arc::clone(&semaphore).try_acquire_owned().unwrap();
        let body = file_body_with_timeouts(
            file,
            size,
            expected_version,
            permit,
            Duration::from_secs(60),
            Duration::from_secs(60),
        );
        let mut stream = body.into_data_stream();
        match stream.next().await {
            Some(Ok(chunk)) => {
                assert_eq!(chunk.len(), SQLITE_HEADER.len());
                assert!(chunk.iter().all(|byte| *byte == b'x'));
            }
            Some(Err(error)) => panic!("the first download chunk failed: {error}"),
            None => panic!("a non-empty download ended without a chunk"),
        }

        let mut replacement = SQLITE_HEADER.to_vec();
        replacement.resize(contents.len().saturating_add(1), b'y');
        std::fs::write(&path, &replacement).unwrap();
        let error = match stream.next().await {
            Some(Err(error)) => error,
            Some(Ok(chunk)) => panic!("a replaced download emitted {} mutated bytes", chunk.len()),
            None => panic!("a replaced download ended without an error"),
        };
        assert_eq!(
            body_io_error_kind(&error),
            std::io::ErrorKind::PermissionDenied
        );
        assert_eq!(error.to_string(), "file changed during download");
        assert_eq!(semaphore.available_permits(), 1);
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn multipart_done_discards_trailers_but_still_enforces_the_byte_limit() {
        let directory = tempfile::tempdir().unwrap();
        let mut sink = tokio::fs::File::create(directory.path().join("upload.bin"))
            .await
            .unwrap();
        let (boundary, body) = multipart_body("file", "data.bin", b"contents");
        let mut parser = StreamingMultipart::new(&boundary);
        parser.feed(&body, &mut sink).await.unwrap();
        assert_eq!(parser.state, MultipartState::Done);
        let buffered = parser.buffer.clone();
        let total = parser.total;
        let trailer = b"trailing bytes that must not be buffered";
        parser.feed(trailer, &mut sink).await.unwrap();
        assert_eq!(parser.buffer, buffered);
        assert_eq!(
            parser.total,
            total.saturating_add(u64::try_from(trailer.len()).unwrap())
        );

        parser.total = MAX_PEER_MULTIPART_BYTES as u64;
        assert_eq!(
            parser.feed(b"x", &mut sink).await,
            Err(PeerFailure::TooLarge)
        );
        assert_eq!(parser.buffer, buffered);
    }

    #[test]
    fn audit_files_are_private_and_symlink_targets_are_not_written() {
        let home = tempfile::tempdir().unwrap();
        let principal = PeerPrincipal::new("peer-test", "test", &[SCOPE_FILES]);
        audit_peer_file_blocking(
            home.path(),
            AuditEvent::PeerFile,
            &principal,
            "GET",
            "/api/peer/files/data.bin",
            StatusCode::OK.as_u16(),
        );
        let audit_path = home.path().join("logs").join("dashboard-auth.log");
        assert!(
            std::fs::read_to_string(&audit_path)
                .unwrap()
                .contains("peer_file")
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let mode = std::fs::metadata(&audit_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);

            let linked_home = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(linked_home.path().join("logs")).unwrap();
            let outside = home.path().join("outside.log");
            std::fs::write(&outside, b"").unwrap();
            std::os::unix::fs::symlink(
                &outside,
                linked_home.path().join("logs").join("dashboard-auth.log"),
            )
            .unwrap();
            audit_peer_file_blocking(
                linked_home.path(),
                AuditEvent::PeerFile,
                &principal,
                "GET",
                "/api/peer/files/data.bin",
                StatusCode::OK.as_u16(),
            );
            assert_eq!(std::fs::read(&outside).unwrap(), b"");

            let linked_logs_home = tempfile::tempdir().unwrap();
            let outside_logs = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(outside_logs.path(), linked_logs_home.path().join("logs"))
                .unwrap();
            audit_peer_file_blocking(
                linked_logs_home.path(),
                AuditEvent::PeerFile,
                &principal,
                "GET",
                "/api/peer/files/data.bin",
                StatusCode::OK.as_u16(),
            );
            assert!(!outside_logs.path().join("dashboard-auth.log").exists());
        }
    }

    fn test_runtime_for_home(home: &Path) -> Arc<RuntimeState> {
        let pairing = Arc::new(std::sync::Mutex::new(
            PairingGate::new(b"peer-files-test-pairing").unwrap(),
        ));
        build_runtime_for_test_with_options(
            Arc::new(PeerAgent),
            pairing,
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new(TEST_GATEWAY_TOKEN.to_owned())),
                hermes_home: Some(home.to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn resolve_profile_home_confines_profiles_and_rejects_symlinks() {
        let home = tempfile::tempdir().unwrap();
        let valid_profile = home.path().join("profiles").join("valid");
        std::fs::create_dir_all(&valid_profile).unwrap();
        let runtime = test_runtime_for_home(home.path());

        let resolved = resolve_profile_home(&runtime, Some("valid")).unwrap();
        let canonical_root = std::fs::canonicalize(home.path()).unwrap();
        assert!(resolved.starts_with(&canonical_root));
        assert_eq!(resolved, std::fs::canonicalize(&valid_profile).unwrap());
        assert_eq!(
            resolve_profile_home(&runtime, Some("missing")),
            Err(PeerFailure::Missing)
        );

        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(outside.path().join("workspace")).unwrap();
            std::os::unix::fs::symlink(outside.path(), home.path().join("profiles").join("escape"))
                .unwrap();
            assert_eq!(
                resolve_profile_home(&runtime, Some("escape")),
                Err(PeerFailure::Forbidden("Profile home is a symlink"))
            );

            let linked_profiles_home = tempfile::tempdir().unwrap();
            let outside_profiles = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(outside_profiles.path().join("nested")).unwrap();
            std::os::unix::fs::symlink(
                outside_profiles.path(),
                linked_profiles_home.path().join("profiles"),
            )
            .unwrap();
            let linked_runtime = test_runtime_for_home(linked_profiles_home.path());
            assert_eq!(
                resolve_profile_home(&linked_runtime, Some("nested")),
                Err(PeerFailure::Forbidden("Profiles directory is a symlink"))
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn resolve_profile_home_rejects_symlinked_host_root_for_default_and_named_profiles() {
        // The real root holds an entirely ordinary profile tree, including a
        // regular `profiles/victim/.env` file. Only the root itself is a
        // symlink, so every component below it passes its own check while the
        // root check must still fail closed for both profile branches.
        let real_root = tempfile::tempdir().unwrap();
        let victim = real_root.path().join("profiles").join("victim");
        std::fs::create_dir_all(&victim).unwrap();
        std::fs::write(victim.join(".env"), "OPENAI_API_KEY=ordinary-value\n").unwrap();
        let holder = tempfile::tempdir().unwrap();
        let linked_root = holder.path().join("root");
        std::os::unix::fs::symlink(real_root.path(), &linked_root).unwrap();
        let runtime = test_runtime_for_home(&linked_root);

        assert_eq!(
            resolve_profile_home(&runtime, Some("victim")),
            Err(PeerFailure::Forbidden("Profile root is a symlink"))
        );
        assert_eq!(
            resolve_profile_home(&runtime, Some(DEFAULT_PROFILE)),
            Err(PeerFailure::Forbidden("Profile root is a symlink"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn peer_pass_secrets_refuses_symlinked_and_group_or_world_readable_env_files() {
        use std::os::unix::fs::PermissionsExt as _;

        // Valid 0600 regular .env file is loaded into Zeroizing storage.
        let good_home = tempfile::tempdir().unwrap();
        let good_env = good_home.path().join(".env");
        let good_secret = concat!("peer-pass-", "valid-0600-test");
        std::fs::write(
            &good_env,
            format!("HERMES_PEER_PASS_SECRET={good_secret}\n"),
        )
        .unwrap();
        std::fs::set_permissions(&good_env, std::fs::Permissions::from_mode(0o600)).unwrap();
        let good_runtime = test_runtime_for_home(good_home.path());
        assert!(
            peer_pass_secrets(&good_runtime)
                .iter()
                .any(|secret| secret.as_str() == good_secret)
        );

        // Mode 0644 .env is refused by SecretScope::load.
        let wide_home = tempfile::tempdir().unwrap();
        let wide_env = wide_home.path().join(".env");
        let wide_secret = "peer-pass-insecure-0644-secret";
        std::fs::write(
            &wide_env,
            format!("HERMES_PEER_PASS_SECRET={wide_secret}\n"),
        )
        .unwrap();
        std::fs::set_permissions(&wide_env, std::fs::Permissions::from_mode(0o644)).unwrap();
        let wide_runtime = test_runtime_for_home(wide_home.path());
        assert!(
            !peer_pass_secrets(&wide_runtime)
                .iter()
                .any(|secret| secret.as_str() == wide_secret)
        );

        // Symlinked .env pointing to an external 0600 file is refused.
        let link_home = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_env = outside.path().join("external.env");
        let link_secret = "peer-pass-symlink-secret";
        std::fs::write(
            &outside_env,
            format!("HERMES_PEER_PASS_SECRET={link_secret}\n"),
        )
        .unwrap();
        std::fs::set_permissions(&outside_env, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(&outside_env, link_home.path().join(".env")).unwrap();
        let link_runtime = test_runtime_for_home(link_home.path());
        assert!(
            !peer_pass_secrets(&link_runtime)
                .iter()
                .any(|secret| secret.as_str() == link_secret)
        );
    }
}
