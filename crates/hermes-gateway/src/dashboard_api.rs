//! Authenticated dashboard REST API and shared managed-installation write guard.
//!
//! Every route in this module uses the same bearer-token check as the existing
//! `/v1/models` and `/v1/chat/completions` endpoints. Mutating routes also call
//! [`check_managed_write_allowed`] before touching durable state.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use hermes_core::{
    DEFAULT_PROFILE, HermesConfig, HermesError, HermesHome, HermesResult, Message, SecretScope,
    SessionId, validate_profile_name,
};
use hermes_platforms::{
    MAX_PLATFORM_LOOKUP_BYTES, PlatformDescriptor, PlatformRegistry, PlatformRuntimeStatus,
};
use hermes_security::Redactor;
use hermes_storage::{
    CronJobRecord, CronRunRecord, MemoryEntry, MemoryScope, MessagePage, StateStore,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::detached::{DetachedDeliveryOutcome, DetachedDeliveryRequest, DetachedDisplayKind};
use crate::server::{RuntimeState, normalize_session_turn_started_at, now_epoch_seconds};
use crate::transports::{MAX_OUTBOX_PENDING, OutboundEnqueueError, OutboundPlatformMessage};

/// Maximum JSON request body accepted by dashboard mutation routes.
const DASHBOARD_BODY_LIMIT_BYTES: usize = 16 * 1024;
/// Maximum JSON request body accepted by `PUT /api/skills/content`.
///
/// A valid skill document may itself be [`hermes_skills::frontmatter::MAX_SKILL_FILE_BYTES`];
/// the extra headroom covers JSON escaping plus the `name` and `path` fields.
const SKILL_CONTENT_BODY_LIMIT_BYTES: usize =
    hermes_skills::frontmatter::MAX_SKILL_FILE_BYTES + 16 * 1024;
/// Maximum JSON request body accepted by `POST /api/files/upload`.
///
/// A base64 payload expands by 4/3, so this limit comfortably carries one
/// [`DASHBOARD_FILES_MAX_BYTES`]-sized file plus multipart-free JSON overhead.
#[cfg(unix)]
const DASHBOARD_FILES_UPLOAD_BODY_LIMIT_BYTES: usize = 8 * 1024 * 1024;
/// Maximum raw file size accepted or returned by the dashboard files API.
#[cfg(unix)]
const DASHBOARD_FILES_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Maximum directory entries returned by one `GET /api/files` page.
#[cfg(unix)]
const DASHBOARD_FILES_MAX_ENTRIES: usize = 1_000;
/// Maximum accepted workspace path length, in bytes, for a files API request.
const DASHBOARD_FILES_MAX_PATH_BYTES: usize = 4_096;
/// Maximum direct sibling profiles inspected beneath one Hermes root.
#[cfg(unix)]
const DASHBOARD_FILES_MAX_PROFILES: usize = 256;
/// Default number of sessions returned by `GET /api/sessions`.
const DEFAULT_SESSION_LIMIT: usize = 50;
/// Maximum number of sessions returned by `GET /api/sessions`.
const MAX_SESSION_LIMIT: usize = 200;
/// Maximum accepted `GET /api/sessions/search` query length in bytes.
const MAX_SESSION_SEARCH_QUERY_BYTES: usize = 256;
/// Default number of rows returned by `GET /api/sessions/search`.
const DEFAULT_SESSION_SEARCH_LIMIT: usize = 20;
/// Maximum number of rows returned by `GET /api/sessions/search`.
const MAX_SESSION_SEARCH_LIMIT: usize = 50;
/// Default number of messages returned by `GET /api/sessions/{id}/messages`.
const DEFAULT_MESSAGE_LIMIT: usize = 200;
/// Maximum number of messages returned by `GET /api/sessions/{id}/messages`.
const MAX_MESSAGE_LIMIT: usize = 1_000;
/// Maximum accepted cron job identifier length in bytes.
const MAX_JOB_ID_BYTES: usize = 256;
/// Default number of cron runs returned by `GET /api/jobs/{id}/runs`.
const DEFAULT_JOB_RUN_LIMIT: usize = 20;
/// Maximum number of cron runs returned by `GET /api/jobs/{id}/runs`.
const MAX_JOB_RUN_LIMIT: usize = 100;
/// Maximum number of cron jobs returned by `GET /api/jobs`.
const MAX_JOB_LIST_LIMIT: usize = 500;
/// Maximum accepted cron job name length in characters.
const MAX_JOB_NAME_CHARS: usize = 128;
/// Maximum accepted cron job schedule length in characters.
const MAX_JOB_SCHEDULE_CHARS: usize = 256;
/// Maximum accepted cron job prompt length in bytes.
const MAX_JOB_PROMPT_BYTES: usize = 12_288;
/// Maximum accepted cron job platform length in characters.
const MAX_JOB_PLATFORM_CHARS: usize = 64;
/// Maximum accepted cron job delivery target length in characters.
const MAX_JOB_TARGET_CHARS: usize = 256;
/// Maximum characters retained in a sanitized dashboard validation error.
const MAX_VALIDATION_MESSAGE_CHARS: usize = 512;
/// Maximum characters retained in a redacted dashboard error log line.
const MAX_LOG_ERROR_CHARS: usize = 512;
/// Default number of memory entries returned by `GET /api/memory`.
const DEFAULT_MEMORY_LIMIT: usize = 50;
/// Maximum number of memory entries returned by `GET /api/memory`.
const MAX_MEMORY_LIMIT: usize = 200;
/// Maximum accepted memory key length in bytes (aligned with `MemoryTool`).
const MAX_MEMORY_KEY_BYTES: usize = 128;
/// Maximum accepted memory content length in bytes (aligned with `MemoryTool`).
const MAX_MEMORY_CONTENT_BYTES: usize = 4_096;
/// Maximum number of tags accepted on one memory entry (aligned with `MemoryTool`).
const MAX_MEMORY_TAGS: usize = 16;
/// Maximum accepted memory tag length in bytes (aligned with `MemoryTool`).
const MAX_MEMORY_TAG_BYTES: usize = 48;
/// Maximum accepted memory search query length in bytes.
const MAX_MEMORY_QUERY_BYTES: usize = 256;
/// Maximum accepted model identifier length in bytes.
const MAX_MODEL_NAME_BYTES: usize = 128;
/// Maximum accepted fork title length in bytes.
const MAX_FORK_TITLE_BYTES: usize = 256;
/// Maximum JSON nodes inspected by [`redact_json_strings`] before failing closed.
const MAX_JSON_REDACT_NODES: usize = 200_000;
/// Maximum JSON nesting depth tolerated by [`redact_json_strings`] before failing
/// closed. Stored tool-call arguments are deserialized by `serde_json`, whose own
/// recursion limit is lower, so legitimate payloads never reach this ceiling.
const MAX_JSON_REDACT_DEPTH: usize = 256;
/// Maximum accepted outbound destination length in bytes.
const MAX_PLATFORM_OUTBOX_DESTINATION_BYTES: usize = 256;
/// Maximum accepted outbound message text length in bytes.
const MAX_PLATFORM_OUTBOX_TEXT_BYTES: usize = 12 * 1024;
/// Maximum accepted outbound reply-token length in bytes.
const MAX_PLATFORM_OUTBOX_REPLY_TOKEN_BYTES: usize = 1_024;
/// Maximum accepted outbound thread identifier length in bytes.
const MAX_PLATFORM_OUTBOX_THREAD_BYTES: usize = 256;
/// Maximum clean skills returned by `GET /v1/skills`; revoked notices are all retained.
const MAX_SKILLS_CATALOG: usize = 500;
/// Maximum characters retained per skill name or category in `GET /v1/skills`.
const MAX_SKILL_LABEL_CHARS: usize = 128;
/// Maximum characters retained per skill description in `GET /v1/skills`.
const MAX_SKILL_DESCRIPTION_CHARS: usize = 512;
/// Maximum number of MCP servers returned by `GET /api/mcp`.
const MAX_MCP_LIST_ENTRIES: usize = 256;
/// Maximum directory entries inspected when enumerating `profiles/` in `GET /api/profiles`.
const MAX_PROFILE_SCAN_ENTRIES: usize = 10_000;
/// Maximum number of profiles returned by `GET /api/profiles`.
const MAX_PROFILE_LIST_ENTRIES: usize = 1_000;

const DOCUMENT_ASSET_SUFFIXES: &[&str] = &[
    ".js",
    ".mjs",
    ".map",
    ".css",
    ".json",
    ".webmanifest",
    ".wasm",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".ico",
    ".webp",
    ".avif",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
];

/// Whether a request is a real top-level page navigation on which automatic
/// SSO may start. XHR, worker, manifest, and asset requests never qualify.
#[must_use]
pub fn is_document_navigation(method: &Method, path: &str, headers: &HeaderMap) -> bool {
    if *method != Method::GET {
        return false;
    }
    let destination = headers
        .get("sec-fetch-dest")
        .map(|value| value.to_str().map(str::trim).map(str::to_ascii_lowercase));
    let mode = headers
        .get("sec-fetch-mode")
        .map(|value| value.to_str().map(str::trim).map(str::to_ascii_lowercase));
    if destination.as_ref().is_some_and(|value| {
        value.as_ref().is_err()
            || value
                .as_ref()
                .is_ok_and(|destination| destination != "document")
    }) || mode.as_ref().is_some_and(|value| {
        value.as_ref().is_err() || value.as_ref().is_ok_and(|mode| mode != "navigate")
    }) {
        return false;
    }
    if let Some(accept) = headers.get(axum::http::header::ACCEPT) {
        let Ok(accept) = accept.to_str() else {
            return false;
        };
        let accept = accept.to_ascii_lowercase();
        if !accept.is_empty()
            && !["text/html", "application/xhtml+xml", "*/*"]
                .iter()
                .any(|kind| accept.contains(kind))
        {
            return false;
        }
    }
    if destination
        .as_ref()
        .and_then(|value| value.as_ref().ok())
        .map(String::as_str)
        == Some("document")
        && mode
            .as_ref()
            .and_then(|value| value.as_ref().ok())
            .map(String::as_str)
            == Some("navigate")
    {
        return true;
    }
    let path = path.to_ascii_lowercase();
    let path = path.trim_end_matches('/');
    !DOCUMENT_ASSET_SUFFIXES
        .iter()
        .any(|suffix| path.ends_with(suffix))
}

/// Whether the dashboard's automatic SSO redirect is eligible for this path.
#[must_use]
pub fn auto_sso_navigation_allowed(method: &Method, path: &str, headers: &HeaderMap) -> bool {
    !path.starts_with("/api/") && is_document_navigation(method, path, headers)
}

/// Refuse dashboard mutations on managed installations or pinned environment keys.
///
/// A `.managed` sentinel inside `hermes_home` blocks every write regardless of
/// whether it is a regular file, directory, or symbolic link. An unreadable
/// sentinel path also fails closed. An explicitly supplied `env_key` is refused
/// when it is blank or appears in `pinned_env_keys`.
pub fn check_managed_write_allowed<S: std::hash::BuildHasher>(
    hermes_home: &Path,
    pinned_env_keys: &HashSet<String, S>,
    env_key: Option<&str>,
) -> Result<(), (StatusCode, &'static str)> {
    match std::fs::symlink_metadata(hermes_home.join(".managed")) {
        Ok(_) => {
            return Err((
                StatusCode::CONFLICT,
                "installation is managed; write refused",
            ));
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(_) => {
            return Err((StatusCode::CONFLICT, "unable to verify managed lock state"));
        }
    }
    if let Some(raw_key) = env_key {
        let key = raw_key.trim();
        if key.is_empty() {
            return Err((StatusCode::BAD_REQUEST, "environment key must not be empty"));
        }
        if pinned_env_keys.contains(key) {
            return Err((
                StatusCode::CONFLICT,
                "environment key is pinned; write refused",
            ));
        }
    }
    Ok(())
}

/// Build the authenticated dashboard REST routes around gateway runtime state.
pub(crate) fn routes(state: Arc<RuntimeState>) -> Router<Arc<RuntimeState>> {
    // `/api/status` gates its own sensitive snapshot so a signed-out webapp
    // caller can still learn the version and peer-pass contract. Peer file
    // routes likewise authenticate their own pass and scopes.
    let public = Router::new()
        .route("/api/status", get(api_status))
        .merge(crate::peer_files::routes());
    let dashboard = Router::new()
        .route("/v1/capabilities", get(capabilities))
        .route("/v1/toolsets", get(list_toolsets))
        .route("/v1/skills", get(list_skills))
        .route("/api/skills", get(list_skills))
        .route(
            "/api/skills/content",
            get(get_skill_content)
                .put(update_skill_content)
                .layer(DefaultBodyLimit::max(SKILL_CONTENT_BODY_LIMIT_BYTES)),
        )
        .route("/api/skills/toggle", axum::routing::put(toggle_skill))
        .route("/api/skills/lock", axum::routing::put(lock_skill))
        .route("/api/skills/hub/update-one", post(update_one_skill_hub))
        .route("/api/sessions", get(list_sessions))
        .route("/api/sessions/search", get(search_sessions))
        .route(
            "/api/sessions/{id}",
            get(get_session).delete(delete_session),
        )
        .route("/api/sessions/{id}/messages", get(session_messages))
        .route(
            "/api/sessions/{id}/detached-results",
            post(deliver_detached_result),
        )
        .route("/api/sessions/{id}/fork", post(fork_session))
        .route("/api/sessions/{id}/model", post(set_session_model))
        .route("/api/sessions/{id}/compact", post(compact_session))
        .route("/api/sessions/{id}/undo", post(undo_session))
        .route("/api/jobs", get(list_jobs).post(create_job))
        .route("/api/jobs/{id}", delete(delete_job))
        .route("/api/jobs/{id}/runs", get(job_runs))
        .route("/api/jobs/{id}/pause", post(pause_job))
        .route("/api/jobs/{id}/resume", post(resume_job))
        .route("/api/jobs/{id}/run", post(run_job))
        .route("/api/config", get(get_config))
        .route("/api/voice/config", get(get_voice_config))
        .route("/api/mode", get(get_mode))
        .route("/api/mcp", get(list_mcp))
        .route("/api/profiles", get(list_profiles))
        .route("/api/memory", get(list_memory).put(upsert_memory))
        .route("/api/memory/search", get(search_memory))
        .route("/api/memory/pending", get(list_pending_memory))
        .route(
            "/api/memory/pending/{pending_id}/approve",
            post(approve_pending_memory),
        )
        .route(
            "/api/memory/pending/{pending_id}/discard",
            post(discard_pending_memory),
        )
        .route("/api/memory/{scope}/{key}", delete(delete_memory))
        .route("/api/memory/providers/{*path}", get(memory_provider_read))
        .route("/api/pairing", get(pairing_status))
        .route("/api/platforms", get(list_platforms))
        .route("/api/platforms/outbox", post(enqueue_platform_outbox))
        .merge(files_api::files_routes())
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            dashboard_auth,
        ))
        .layer(DefaultBodyLimit::max(DASHBOARD_BODY_LIMIT_BYTES));
    // The upload and Library routes carry their own, larger body limits. They
    // are registered separately so the global 16 KiB limit cannot wrap them.
    public
        .merge(merge_upload_routes(dashboard, Arc::clone(&state)))
        .merge(library_items_routes(state))
}

fn library_items_routes(state: Arc<RuntimeState>) -> Router<Arc<RuntimeState>> {
    Router::new()
        .route(
            "/api/sessions/{id}/library-items",
            get(get_library_items).put(put_library_items),
        )
        .route_layer(middleware::from_fn_with_state(state, dashboard_auth))
        .layer(DefaultBodyLimit::max(
            crate::session_routes_and_sse::MAX_LIBRARY_ITEMS_ENTRY_BYTES,
        ))
}

/// Attach the upload route and its larger body limit on Unix, where the files
/// API registers real routes. On non-Unix the upload router is empty, so adding
/// a `route_layer` before any route would panic at runtime; leave it detached.
#[cfg(unix)]
fn merge_upload_routes(
    dashboard: Router<Arc<RuntimeState>>,
    state: Arc<RuntimeState>,
) -> Router<Arc<RuntimeState>> {
    dashboard.merge(
        files_api::upload_routes()
            .route_layer(middleware::from_fn_with_state(state, dashboard_auth))
            .layer(DefaultBodyLimit::max(
                DASHBOARD_FILES_UPLOAD_BODY_LIMIT_BYTES,
            )),
    )
}

/// Non-Unix builds have no upload routes to merge.
#[cfg(not(unix))]
fn merge_upload_routes(
    dashboard: Router<Arc<RuntimeState>>,
    _state: Arc<RuntimeState>,
) -> Router<Arc<RuntimeState>> {
    dashboard
}

async fn dashboard_auth(
    State(state): State<Arc<RuntimeState>>,
    mut request: Request,
    next: Next,
) -> Response {
    if let Err(mut response) = crate::server::require_auth_once(&state, &mut request) {
        // Only a real document navigation may advertise the automatic SSO
        // transition. API, asset, manifest, and subresource requests receive
        // the plain bearer challenge so a service worker or bundle fetch is
        // never bounced into a sign-in flow it cannot follow.
        let sso =
            auto_sso_navigation_allowed(request.method(), request.uri().path(), request.headers());
        let challenge = if sso { "sso" } else { "bearer" };
        response.headers_mut().insert(
            "x-hermes-auth-challenge",
            HeaderValue::from_static(challenge),
        );
        if !sso {
            response.headers_mut().insert(
                axum::http::header::WWW_AUTHENTICATE,
                HeaderValue::from_static("Bearer"),
            );
        }
        return response;
    }
    if !crate::server::request_origin_allowed(request.headers(), &state) {
        return crate::server::error_response(StatusCode::FORBIDDEN, "Forbidden origin");
    }
    // A reverse proxy may mount the dashboard under a path of its own site.
    // The prefix it declares must be canonical: a header carrying a
    // traversal, a backslash, or an empty segment would otherwise steer
    // generated links and cookie scopes off the dashboard's own origin.
    if let Some(prefix) = request
        .headers()
        .get("x-forwarded-prefix")
        .and_then(|value| value.to_str().ok())
    {
        let trimmed = prefix.trim();
        let declared = !trimmed.is_empty() && trimmed != "/";
        if declared
            && crate::dashboard_auth_contract::normalize_forwarded_prefix(Some(trimmed)).is_empty()
        {
            return crate::server::error_response(
                StatusCode::BAD_REQUEST,
                "Invalid x-forwarded-prefix",
            );
        }
    }
    if matches!(
        *request.method(),
        Method::GET | Method::HEAD | Method::OPTIONS
    ) && memory_provider_read_refused(request.uri().path(), request.headers())
    {
        return crate::server::error_response(StatusCode::FORBIDDEN, OTHER_PAGE_READ_DETAIL);
    }
    let json_body_route = matches!(*request.method(), Method::POST | Method::PUT)
        && !is_pending_memory_action_path(request.uri().path());
    if (json_body_route
        || (*request.method() == Method::DELETE && request.uri().path() == "/api/files"))
        && !crate::server::has_json_content_type(request.headers())
    {
        return crate::server::error_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
        );
    }
    next.run(request).await
}

/// Whether `path` is a pending memory approve/discard route with an optional body.
fn is_pending_memory_action_path(path: &str) -> bool {
    let Some(rest) = path.strip_prefix("/api/memory/pending/") else {
        return false;
    };
    let mut segments = rest.split('/');
    matches!(
        (segments.next(), segments.next(), segments.next()),
        (Some(pending_id), Some(verb), None)
            if !pending_id.is_empty() && matches!(verb, "approve" | "discard")
    )
}

/// The memory provider reads under this path follow the own-page rule.
const MEMORY_PROVIDER_READ_PREFIX: &str = "/api/memory/providers/";

/// The 403 detail for a read the browser itself says another page made.
const OTHER_PAGE_READ_DETAIL: &str =
    "Cookie-authenticated writes must come from this dashboard's own page.";

/// Whether a safe read under the memory provider path was made by another page.
///
/// The browser's own `Sec-Fetch-Site` verdict names another page. Pages cannot
/// set the header and the browser computes it against the URL it addressed, so
/// it holds behind any proxy; a request without Fetch Metadata (a plain-HTTP
/// origin, a non-browser client) is not judged. A bearer client is served
/// whatever the header says, and the path is the decoded one the router
/// matches, without a server root path in front of it.
fn memory_provider_read_refused(path: &str, headers: &HeaderMap) -> bool {
    if !path.starts_with("/api/memory") {
        return false;
    }
    if !decode_route_path(path).starts_with(MEMORY_PROVIDER_READ_PREFIX) {
        return false;
    }
    if headers.contains_key(axum::http::header::AUTHORIZATION) {
        return false;
    }
    headers.get_all("sec-fetch-site").iter().any(|value| {
        value.to_str().is_ok_and(|site| {
            matches!(
                site.trim().to_ascii_lowercase().as_str(),
                "same-site" | "cross-site"
            )
        })
    })
}

/// Decode percent-escapes in a URI path the way the router matches it.
fn decode_route_path(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 3 <= bytes.len() {
            let high = (bytes[index + 1] as char).to_digit(16);
            let low = (bytes[index + 2] as char).to_digit(16);
            if let (Some(high), Some(low)) = (high, low) {
                decoded.push(u8::try_from(high * 16 + low).unwrap_or(b'?'));
                index += 3;
                continue;
            }
        }
        decoded.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

#[derive(Debug, Default, Deserialize)]
struct LimitQuery {
    limit: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ForkRequest {
    title: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CreateJobRequest {
    name: String,
    schedule: String,
    prompt: String,
    platform: Option<String>,
    target: Option<String>,
}

#[derive(Deserialize)]
struct PlatformOutboxRequest {
    platform: String,
    #[serde(alias = "target", alias = "to")]
    destination: String,
    #[serde(alias = "message", alias = "body")]
    text: String,
    #[serde(default)]
    thread_id: Option<String>,
    #[serde(default)]
    reply_token: Option<String>,
}

#[derive(Serialize)]
struct JobResponse {
    job: Value,
}

#[derive(Serialize)]
struct JobRunsResponse {
    runs: Vec<CronRunRecord>,
}

#[derive(Debug, Default, Deserialize)]
struct MemoryQuery {
    scope: Option<String>,
    limit: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct MemorySearchQuery {
    q: Option<String>,
    scope: Option<String>,
    limit: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UpsertMemoryRequest {
    scope: String,
    key: String,
    content: String,
    tags: Option<Vec<String>>,
}

#[derive(Debug, Default, Deserialize)]
struct PendingMemoryActionBody {
    #[serde(default)]
    ids: Option<Vec<String>>,
}

#[derive(Serialize)]
struct MemoryResponse {
    memory: MemoryEntry,
}

#[derive(Serialize)]
struct MemoryListResponse {
    memories: Vec<MemoryEntry>,
    pending_count: usize,
    /// Exact way back on when the selected external provider is parked.
    memory_provider_notice: Option<String>,
}

#[derive(Serialize)]
struct MemorySearchResponse {
    entries: Vec<MemoryEntry>,
    count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
struct VoiceTtsConfig {
    mode: &'static str,
    available: bool,
    /// Gateway relay readiness. Present only in direct mode; relay mode
    /// reports readiness through `available`.
    #[serde(skip_serializing_if = "Option::is_none")]
    relay_available: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
struct VoiceClientConfig {
    client_direct: bool,
    tts: VoiceTtsConfig,
}

#[derive(Serialize)]
struct PairingStatusResponse {
    tracked_senders: usize,
    locked: bool,
}

#[derive(Serialize)]
pub(crate) struct GatewayMessage<'a> {
    #[serde(flatten)]
    message: &'a Message,
    #[serde(rename = "message_uid", skip_serializing_if = "Option::is_none")]
    message_uid: Option<&'a str>,
}

impl<'a> From<&'a Message> for GatewayMessage<'a> {
    fn from(message: &'a Message) -> Self {
        Self {
            message,
            message_uid: message.uid.as_deref().filter(|uid| !uid.is_empty()),
        }
    }
}

#[derive(Serialize)]
pub(crate) struct GatewayMessagePage<'a> {
    messages: Vec<GatewayMessage<'a>>,
    has_more: bool,
    next_after_seq: Option<i64>,
}

impl<'a> From<&'a MessagePage> for GatewayMessagePage<'a> {
    fn from(page: &'a MessagePage) -> Self {
        Self {
            messages: page.messages.iter().map(GatewayMessage::from).collect(),
            has_more: page.has_more,
            next_after_seq: page.next_after_seq,
        }
    }
}

#[derive(Serialize)]
struct MessagesResponse<'a> {
    messages: Vec<GatewayMessage<'a>>,
}

#[derive(Serialize)]
struct SessionsResponse {
    sessions: Vec<hermes_core::SessionMetadata>,
}

#[derive(Serialize)]
struct JobsResponse {
    jobs: Vec<Value>,
}

#[derive(Serialize)]
struct ModeResponse {
    mode: &'static str,
    configured: bool,
    available_modes: Vec<&'static str>,
    scope: &'static str,
}

#[derive(Serialize)]
#[allow(clippy::struct_excessive_bools)]
struct McpServerSummary {
    name: String,
    transport: String,
    enabled: bool,
    has_command: bool,
    argument_count: usize,
    has_endpoint: bool,
    pinned_tool_count: usize,
    require_pinned_tools: bool,
    allow_private: bool,
}

#[derive(Serialize)]
struct McpListResponse {
    count: usize,
    total_count: usize,
    truncated: bool,
    configured: bool,
    servers: Vec<McpServerSummary>,
}

#[derive(Serialize)]
struct ProfileSummary {
    name: String,
    active: bool,
}

#[derive(Serialize)]
struct ProfilesResponse {
    count: usize,
    active: Option<String>,
    truncated: bool,
    profiles: Vec<ProfileSummary>,
}

#[derive(Serialize)]
struct ToolsetSummary {
    name: String,
    tool_count: usize,
    tools: Vec<String>,
}

#[derive(Serialize)]
struct ToolsetsResponse {
    toolsets: Vec<ToolsetSummary>,
    count: usize,
    total_tools: usize,
}

#[derive(Serialize)]
struct SkillSummary {
    name: String,
    description: String,
    category: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    revoked: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    locked: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hub_name: Option<String>,
}

#[derive(Serialize)]
struct SkillsResponse {
    skills: Vec<SkillSummary>,
    count: usize,
}

#[derive(Debug, Deserialize)]
struct SkillContentQuery {
    name: String,
    path: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SkillContentUpdate {
    name: String,
    content: String,
    path: Option<String>,
    #[allow(dead_code)]
    profile: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SkillToggleRequest {
    name: String,
    enabled: bool,
    path: Option<String>,
    #[allow(dead_code)]
    profile: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SkillLockRequest {
    name: String,
    locked: bool,
    path: Option<String>,
    #[allow(dead_code)]
    profile: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SkillUpdateOneRequest {
    name: String,
    #[serde(default)]
    profile: Option<String>,
    /// Optional Skills Hub source selector (`official` or `github`).
    #[serde(default)]
    source: Option<String>,
    /// Optional index URL registering the selected source, mirroring the
    /// CLI's `--index-url` flag.
    #[serde(default)]
    index_url: Option<String>,
}

/// The Skills Hub source a one-skill update names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SkillUpdateSource {
    /// The bundled official registry.
    Official,
    /// The GitHub community registry.
    GitHub,
}

impl SkillUpdateSource {
    /// The ecosystem source this selector names.
    const fn to_source(self) -> hermes_ecosystem::SkillHubSource {
        match self {
            Self::Official => hermes_ecosystem::SkillHubSource::Official,
            Self::GitHub => hermes_ecosystem::SkillHubSource::GitHub,
        }
    }
}

#[derive(Debug, Deserialize)]
struct SkillProfileQuery {
    #[serde(default)]
    profile: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SetSessionModelRequest {
    model: String,
}

#[derive(Serialize)]
struct SetSessionModelResponse {
    session_id: String,
    model: String,
    scope: &'static str,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeliverDetachedResultRequest {
    result_key: String,
    display_kind: String,
    content: String,
    #[serde(default)]
    process_ids: Vec<String>,
}

impl std::fmt::Debug for DeliverDetachedResultRequest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DeliverDetachedResultRequest")
            .field("result_key", &self.result_key)
            .field("display_kind", &self.display_kind)
            .field("content_len", &self.content.len())
            .field("process_ids_len", &self.process_ids.len())
            .finish()
    }
}

fn parse_limit(
    query: &LimitQuery,
    default_limit: usize,
    maximum: usize,
) -> Result<usize, Response> {
    parse_limit_value(query.limit.as_deref(), default_limit, maximum)
}

fn parse_limit_value(
    raw: Option<&str>,
    default_limit: usize,
    maximum: usize,
) -> Result<usize, Response> {
    let Some(raw) = raw else {
        return Ok(default_limit);
    };
    let parsed = raw.parse::<usize>().map_err(|_| {
        crate::server::error_response(StatusCode::BAD_REQUEST, "limit must be an integer")
    })?;
    Ok(parsed.clamp(1, maximum))
}

fn parse_session_id(raw: &str) -> Result<SessionId, Response> {
    if crate::server::valid_session_id(raw) {
        Ok(SessionId(raw.to_owned()))
    } else {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid session id",
        ))
    }
}

fn validate_job_id(raw: &str) -> Result<(), Response> {
    if raw.is_empty() || raw.len() > MAX_JOB_ID_BYTES || raw.chars().any(char::is_control) {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid job id",
        ))
    } else {
        Ok(())
    }
}

fn validate_job_text_field(
    value: &str,
    field: &'static str,
    max_chars: usize,
) -> Result<(), Response> {
    let invalid = value.chars().count() > max_chars
        || value
            .chars()
            .any(|character| character.is_control() || is_forbidden_memory_char(character));
    if invalid {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            format!("Invalid job {field}"),
        ))
    } else {
        Ok(())
    }
}

fn validate_job_prompt(prompt: &str) -> Result<(), Response> {
    let invalid = prompt.len() > MAX_JOB_PROMPT_BYTES
        || prompt.chars().any(|character| {
            !matches!(character, '\n' | '\t')
                && (character.is_control() || is_forbidden_memory_char(character))
        });
    if invalid {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid job prompt",
        ))
    } else {
        Ok(())
    }
}

fn validate_create_job_fields(
    name: &str,
    schedule: &str,
    prompt: &str,
    platform: &str,
    target: Option<&str>,
) -> Result<(), Response> {
    validate_job_text_field(name, "name", MAX_JOB_NAME_CHARS)?;
    validate_job_text_field(schedule, "schedule", MAX_JOB_SCHEDULE_CHARS)?;
    validate_job_text_field(platform, "platform", MAX_JOB_PLATFORM_CHARS)?;
    if let Some(target) = target {
        validate_job_text_field(target, "target", MAX_JOB_TARGET_CHARS)?;
    }
    validate_job_prompt(prompt)
}

fn validate_fork_title(title: &str) -> Result<(), Response> {
    if title.len() > MAX_FORK_TITLE_BYTES
        || title
            .chars()
            .any(|character| character.is_control() || is_forbidden_memory_char(character))
    {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid session title",
        ))
    } else {
        Ok(())
    }
}

fn validate_memory_search_query(raw: &str) -> Result<String, Response> {
    let query = raw.trim();
    if raw.len() > MAX_MEMORY_QUERY_BYTES
        || query.is_empty()
        || raw
            .chars()
            .any(|character| character.is_control() || is_forbidden_memory_char(character))
    {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid search query",
        ))
    } else {
        Ok(query.to_owned())
    }
}

fn validate_model_name(raw: &str) -> Result<String, Response> {
    let trimmed = raw.trim();
    if raw.len() > MAX_MODEL_NAME_BYTES
        || trimmed.is_empty()
        || raw
            .chars()
            .any(|character| character.is_control() || is_forbidden_memory_char(character))
        || trimmed.chars().any(char::is_whitespace)
    {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid model name",
        ))
    } else {
        Ok(trimmed.to_owned())
    }
}

fn approx_memory_bytes(entry: &MemoryEntry) -> usize {
    let tag_bytes = entry
        .tags
        .iter()
        .map(String::len)
        .fold(0_usize, usize::saturating_add);
    entry
        .id
        .len()
        .saturating_add(entry.scope.as_str().len())
        .saturating_add(entry.key.len())
        .saturating_add(entry.content.len())
        .saturating_add(tag_bytes)
}

fn parse_memory_scope(raw: &str) -> Option<MemoryScope> {
    if raw.chars().any(char::is_control) {
        return None;
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "user" => Some(MemoryScope::User),
        "agent" | "memory" => Some(MemoryScope::Agent),
        _ => None,
    }
}

/// Return true for default-ignorable, zero-width, bidi, variation-selector, and
/// assigned format (`Cf`) code points that can hide, reorder, or split
/// otherwise visible text.
fn is_forbidden_memory_char(character: char) -> bool {
    matches!(
        character,
        '\u{0085}'
            | '\u{00ad}'
            | '\u{034f}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061c}'
            | '\u{06dd}'
            | '\u{070f}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08e2}'
            | '\u{115f}'..='\u{1160}'
            | '\u{17b4}'..='\u{17b5}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202f}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
            | '\u{fff0}'..='\u{fff8}'
            | '\u{fff9}'..='\u{fffb}'
            | '\u{110bd}'
            | '\u{110cd}'
            | '\u{13430}'..='\u{1343f}'
            | '\u{1bca0}'..='\u{1bca3}'
            | '\u{1d173}'..='\u{1d17a}'
            | '\u{e0000}'..='\u{e01ef}'
            | '\u{e01f0}'..='\u{e0fff}'
    )
}

/// Strip every default-ignorable, zero-width, bidi, variation-selector, and
/// assigned format (`Cf`) character covered by
/// [`is_forbidden_memory_char`].
#[cfg(any(unix, test))]
fn clean_invisible_chars(text: &str) -> String {
    text.chars()
        .filter(|character| !is_forbidden_memory_char(*character))
        .collect()
}

/// Minimum normalized secret length retained for split-secret scanning.
#[cfg(any(unix, test))]
const MIN_NORMALIZED_SECRET_CHARS: usize = 4;

/// Remove invisible formatting characters directly from raw bytes without a
/// lossy UTF-8 conversion.
///
/// Valid UTF-8 chunks contribute their non-forbidden characters unchanged, and
/// invalid byte slices pass through verbatim. The result is therefore never
/// longer than `bytes`, which keeps every normalized scan within the original
/// payload limit.
#[cfg(any(unix, test))]
fn normalize_scan_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut normalized = Vec::with_capacity(bytes.len());
    for chunk in bytes.utf8_chunks() {
        for character in chunk.valid().chars() {
            if is_forbidden_memory_char(character) {
                continue;
            }
            let mut encoded = [0_u8; 4];
            normalized.extend_from_slice(character.encode_utf8(&mut encoded).as_bytes());
        }
        normalized.extend_from_slice(chunk.invalid());
    }
    normalized
}

/// Build a scope whose values have invisible characters stripped so scanning
/// normalized file bytes can match secrets that were configured with the same
/// formatting characters.
///
/// Values shorter than [`MIN_NORMALIZED_SECRET_CHARS`] are omitted to keep the
/// normalized scan from rejecting on very short, common byte sequences.
#[cfg(any(unix, test))]
fn normalized_secret_scope(scope: Option<&SecretScope>) -> Option<SecretScope> {
    let scope = scope?;
    if scope.allows_process_env_fallback() {
        normalized_secret_scope_with_env(scope, std::env::vars())
    } else {
        normalized_secret_scope_with_env(scope, std::iter::empty())
    }
}

/// Build a normalized scope from every stored value plus known process-environment
/// secret values not already configured in `scope`.
///
/// An environment entry is consulted only when [`SecretScope::allows_process_env_fallback`]
/// is true and the key is absent from `scope`, matching
/// [`SecretScope::get_respecting_empty`] so an explicitly stored empty `.env`
/// entry suppresses the process-environment fallback.
#[cfg(any(unix, test))]
fn normalized_secret_scope_with_env<I>(scope: &SecretScope, env_entries: I) -> Option<SecretScope>
where
    I: IntoIterator<Item = (String, String)>,
{
    let stored_keys: BTreeSet<String> = scope.keys().into_iter().collect();
    let mut values = BTreeSet::new();
    for value in scope.redaction_values() {
        values.insert(value.as_str().to_owned());
    }
    for key in &stored_keys {
        if let Some(value) = scope.get_respecting_empty(key)
            && !value.is_empty()
        {
            values.insert(value.as_str().to_owned());
        }
    }
    if scope.allows_process_env_fallback() {
        for (key, env_value) in env_entries {
            if env_value.is_empty()
                || !hermes_core::is_known_env_secret_key(&key)
                || stored_keys.contains(&key)
            {
                continue;
            }
            values.insert(env_value);
        }
    }

    let mut normalized = SecretScope::in_memory();
    let mut inserted = false;
    for (index, value) in values.into_iter().enumerate() {
        let cleaned = clean_invisible_chars(&value);
        if cleaned.chars().count() < MIN_NORMALIZED_SECRET_CHARS {
            continue;
        }
        let key = format!("DASHBOARD_NORMALIZED_SECRET_{index}");
        if normalized.set(key.as_str(), cleaned).is_ok() {
            inserted = true;
        }
    }
    inserted.then_some(normalized)
}

fn validate_memory_key(raw: &str) -> Result<String, Response> {
    let key = raw.trim();
    if key.is_empty()
        || raw.len() > MAX_MEMORY_KEY_BYTES
        || raw
            .chars()
            .any(|character| character.is_control() || is_forbidden_memory_char(character))
    {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid memory key",
        ))
    } else {
        Ok(key.to_owned())
    }
}

fn validate_memory_tags(raw_tags: Vec<String>) -> Result<Vec<String>, Response> {
    if raw_tags.len() > MAX_MEMORY_TAGS {
        return Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Too many memory tags",
        ));
    }
    let mut tags = Vec::with_capacity(raw_tags.len());
    for raw in raw_tags {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || raw.len() > MAX_MEMORY_TAG_BYTES
            || raw
                .chars()
                .any(|character| character.is_control() || is_forbidden_memory_char(character))
        {
            return Err(crate::server::error_response(
                StatusCode::BAD_REQUEST,
                "Invalid memory tag",
            ));
        }
        tags.push(trimmed.to_owned());
    }
    Ok(tags)
}

fn enforce_managed_write(state: &RuntimeState) -> Result<(), Response> {
    if state.hermes_home.is_none() {
        return Err(crate::server::GatewayWriteRefusal::ManagedStateUnknown.http_response());
    }
    if let Err(refusal) = state.check_write_allowed() {
        return Err(refusal.http_response());
    }
    Ok(())
}

/// Redact and bound one error string before it reaches tracing output.
///
/// Every remaining control character is replaced with a space before the
/// length bound so a crafted error cannot inject forged multiline tracing
/// records.
fn sanitize_log_text(
    text: &str,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> String {
    redact_cleaned_text(text, gateway_secrets, profile_secrets)
        .chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .take(MAX_LOG_ERROR_CHARS)
        .collect()
}

fn sanitize_log_error(
    error: &HermesError,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> String {
    sanitize_log_text(&error.to_string(), gateway_secrets, profile_secrets)
}

fn store_failure(
    error: &HermesError,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> Response {
    let sanitized = sanitize_log_error(error, gateway_secrets, profile_secrets);
    tracing::warn!(error = %sanitized, "dashboard storage operation failed");
    let (status, message) = match error {
        HermesError::Validation(_) | HermesError::Protocol(_) => {
            (StatusCode::BAD_REQUEST, "Invalid request")
        }
        HermesError::NotFound(_) => (StatusCode::NOT_FOUND, "Not found"),
        HermesError::Security(_) => (StatusCode::FORBIDDEN, "Forbidden"),
        HermesError::Conflict(_) => (StatusCode::CONFLICT, "Conflict"),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "Internal server error"),
    };
    crate::server::error_response(status, message)
}

async fn capabilities() -> Response {
    (
        StatusCode::OK,
        Json(json!({
            "api_version": "v1",
            "endpoints": [
                "/v1/capabilities",
                "/v1/toolsets",
                "/v1/skills",
                "/api/skills/hub/update-one",
                "/v1/models",
                "/v1/chat/completions",
                "/v1/responses",
                "/v1/responses/{id}",
                "/v1/runs",
                "/v1/runs/{run_id}/cancel",
                "/api/status",
                "/api/sessions",
                "/api/sessions/{id}",
                "/api/sessions/{id}/messages",
                "/api/sessions/{id}/fork",
                "/api/sessions/{id}/model",
                "/api/sessions/{id}/compact",
                "/api/sessions/{id}/undo",
                "/api/jobs",
                "/api/jobs/{id}",
                "/api/jobs/{id}/runs",
                "/api/jobs/{id}/pause",
                "/api/jobs/{id}/resume",
                "/api/jobs/{id}/run",
                "/api/config",
                "/api/voice/config",
                "/api/mode",
                "/api/mcp",
                "/api/profiles",
                "/api/memory",
                "/api/memory/search",
                "/api/memory/pending",
                "/api/memory/pending/{pending_id}/approve",
                "/api/memory/pending/{pending_id}/discard",
                "/api/memory/{scope}/{key}",
                "/api/pairing",
                "/api/platforms",
                "/api/platforms/outbox",
                "/api/files",
                "/api/files/read",
                "/api/files/upload",
                "/api/files/mkdir"
            ],
            "features": {
                "sessions_fork": true,
                "session_model_switch": true,
                "toolsets_api": true,
                "responses_api": true,
                "responses_store": true,
                "run_submission": true,
                "run_if_busy": true,
                "run_cancel": true,
                "memory_api": true,
                "memory_search": true,
                "pairing_status": true,
                "platforms_api": true,
                "platforms_outbox": true,
                "jobs_crud": true,
                "jobs_run": true,
                "config_api": true,
                "voice_config": true,
                "managed_lock_guard": true,
                "files_api": true,
                "jobs": true
            }
        })),
    )
        .into_response()
}

async fn list_toolsets(State(state): State<Arc<RuntimeState>>) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let mut grouped: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (raw_name, raw_tools) in state.agent.toolset_catalog() {
        let name = redact_cleaned_text(&raw_name, gateway_secrets, profile_secrets);
        let entry = grouped.entry(name).or_default();
        for raw_tool in raw_tools {
            entry.insert(redact_cleaned_text(
                &raw_tool,
                gateway_secrets,
                profile_secrets,
            ));
        }
    }
    let mut total_tools = 0_usize;
    let toolsets: Vec<ToolsetSummary> = grouped
        .into_iter()
        .map(|(name, tools_set)| {
            let tools: Vec<String> = tools_set.into_iter().collect();
            let tool_count = tools.len();
            total_tools = total_tools.saturating_add(tool_count);
            ToolsetSummary {
                name,
                tool_count,
                tools,
            }
        })
        .collect();
    let count = toolsets.len();
    (
        StatusCode::OK,
        Json(ToolsetsResponse {
            toolsets,
            count,
            total_tools,
        }),
    )
        .into_response()
}

fn sanitize_catalog_field(
    raw: &str,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
    max_chars: usize,
) -> String {
    let initial = redact_text_with_scopes(raw, gateway_secrets, profile_secrets);
    let stripped: String = initial
        .chars()
        .filter(|character| !character.is_control() && !is_forbidden_memory_char(*character))
        .collect();
    redact_text_with_scopes(&stripped, gateway_secrets, profile_secrets)
        .trim()
        .chars()
        .take(max_chars)
        .collect()
}

fn redact_memory_entry(
    entry: &mut MemoryEntry,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) {
    entry.id = redact_cleaned_text(&entry.id, gateway_secrets, profile_secrets);
    entry.key = redact_cleaned_text(&entry.key, gateway_secrets, profile_secrets);
    entry.content = redact_cleaned_text(&entry.content, gateway_secrets, profile_secrets);
    for tag in &mut entry.tags {
        *tag = redact_cleaned_text(tag.as_str(), gateway_secrets, profile_secrets);
    }
}

fn redact_cron_job(
    job: &mut CronJobRecord,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) {
    job.id = redact_cleaned_text(&job.id, gateway_secrets, profile_secrets);
    job.name = redact_cleaned_text(&job.name, gateway_secrets, profile_secrets);
    job.schedule = redact_cleaned_text(&job.schedule, gateway_secrets, profile_secrets);
    job.prompt = redact_cleaned_text(&job.prompt, gateway_secrets, profile_secrets);
    job.platform = redact_cleaned_text(&job.platform, gateway_secrets, profile_secrets);
    if let Some(target) = job.target.as_mut() {
        *target = redact_cleaned_text(target.as_str(), gateway_secrets, profile_secrets);
    }
    if let Some(status) = job.last_status.as_mut() {
        *status = redact_cleaned_text(status.as_str(), gateway_secrets, profile_secrets);
    }
}

/// Ticker age and config-only external-scheduler flag for one cron response.
///
/// Both lookups are best effort. A missing home, unreadable config, or
/// unreadable heartbeat marker leaves the already loaded job list intact.
/// The same marker directory holds the last redacted tick failure, so the job
/// list explains a dead ticker instead of only reporting its age.
fn cron_scheduler_annotations(state: &RuntimeState) -> (Option<f64>, bool, Option<String>) {
    let Some(home) = state.write_guard_home() else {
        return (None, false, None);
    };
    let heartbeat_age = hermes_cron::ticker_heartbeat_age(&home);
    let external = hermes_cron::uses_external_scheduler(&home, heartbeat_age);
    let ticker_error = hermes_cron::ticker_last_error(&home);
    (heartbeat_age, external, ticker_error)
}

/// Serialize one cron job with the dashboard scheduler annotations.
fn annotated_cron_job(
    job: &CronJobRecord,
    heartbeat_age: Option<f64>,
    external_scheduler: bool,
    ticker_error: Option<&str>,
) -> Value {
    let Ok(mut value) = serde_json::to_value(job) else {
        return Value::Null;
    };
    if let Some(object) = value.as_object_mut() {
        object.insert("scheduler_heartbeat_age_s".to_owned(), json!(heartbeat_age));
        object.insert("external_scheduler".to_owned(), json!(external_scheduler));
        object.insert("ticker_last_error".to_owned(), json!(ticker_error));
    }
    value
}

/// Redact the free-form text fields of one dashboard session.
///
/// Numeric fields, including the normalized `turn_started_at` clock, are
/// preserved unchanged so the dashboard sees the exact epoch the store issued.
fn redact_session_metadata(
    session: &mut hermes_core::SessionMetadata,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) {
    session.title = redact_cleaned_text(&session.title, gateway_secrets, profile_secrets);
    session.cwd = redact_cleaned_text(&session.cwd, gateway_secrets, profile_secrets);
}

/// Apply every configured secret scope to `text` once.
fn redact_text_with_scopes(
    text: &str,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> String {
    let gateway_pass = Redactor::redact_text(text, gateway_secrets);
    Redactor::redact_text(&gateway_pass, profile_secrets)
}

/// Redact `text` with both scopes, strip zero-width, bidi, and control
/// obfuscation, then redact the cleaned result with both scopes again.
///
/// The first pass removes configured secrets exactly as supplied, including
/// values that themselves contain invisible characters. One cleaning pass then
/// neutralizes obfuscation inserted into an otherwise plain secret, and the
/// second pass catches the now-exposed value. Both scopes run before and after
/// that single cleaning pass so a character removed for one value cannot hide a
/// differently split value from the other scope. Surviving newline, carriage
/// return, and tab characters keep messages readable.
fn redact_cleaned_text(
    text: &str,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> String {
    let first_pass = redact_text_with_scopes(text, gateway_secrets, profile_secrets);
    let cleaned: String = first_pass
        .chars()
        .filter(|character| {
            !is_forbidden_memory_char(*character)
                && (!character.is_control() || matches!(*character, '\n' | '\r' | '\t'))
        })
        .collect();
    redact_text_with_scopes(&cleaned, gateway_secrets, profile_secrets)
}

/// Redact secrets from every string and object key of a JSON value.
///
/// The walk is iterative through an explicit worklist, so deeply nested JSON
/// cannot overflow the call stack, and depth/node ceilings fail closed to
/// `null` for adversarial payloads. Object keys are redacted like values, and
/// distinct keys that collide after redaction keep the first occurrence while
/// later duplicates are dropped.
fn redact_json_strings(
    value: &mut serde_json::Value,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) {
    let mut pending: Vec<(usize, &mut serde_json::Value)> = vec![(0_usize, value)];
    let mut visited = 0_usize;
    while let Some((depth, current)) = pending.pop() {
        visited = visited.saturating_add(1);
        if visited > MAX_JSON_REDACT_NODES || depth >= MAX_JSON_REDACT_DEPTH {
            *current = serde_json::Value::Null;
            continue;
        }
        match current {
            serde_json::Value::String(text) => {
                *text = redact_cleaned_text(text.as_str(), gateway_secrets, profile_secrets);
            }
            serde_json::Value::Array(items) => {
                for item in items.iter_mut() {
                    pending.push((depth.saturating_add(1), item));
                }
            }
            serde_json::Value::Object(entries) => {
                let source = std::mem::take(entries);
                let mut redacted = serde_json::Map::new();
                for (key, child) in source {
                    let cleaned_key = redact_cleaned_text(&key, gateway_secrets, profile_secrets);
                    if redacted.contains_key(&cleaned_key) {
                        continue;
                    }
                    redacted.insert(cleaned_key, child);
                }
                *entries = redacted;
                for child in entries.values_mut() {
                    pending.push((depth.saturating_add(1), child));
                }
            }
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            }
        }
    }
}

fn redact_message(
    message: &mut Message,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) {
    message.content = redact_cleaned_text(&message.content, gateway_secrets, profile_secrets);
    if let Some(reasoning) = message.reasoning.as_mut() {
        *reasoning = redact_cleaned_text(reasoning.as_str(), gateway_secrets, profile_secrets);
    }
    if let Some(tool_call_id) = message.tool_call_id.as_mut() {
        *tool_call_id =
            redact_cleaned_text(tool_call_id.as_str(), gateway_secrets, profile_secrets);
    }
    if let Some(name) = message.name.as_mut() {
        *name = redact_cleaned_text(name.as_str(), gateway_secrets, profile_secrets);
    }
    if let Some(display_kind) = message.display_kind.as_mut() {
        *display_kind =
            redact_cleaned_text(display_kind.as_str(), gateway_secrets, profile_secrets);
    }
    if let Some(metadata) = message.display_metadata.as_mut() {
        for value in metadata.values_mut() {
            redact_json_strings(value, gateway_secrets, profile_secrets);
        }
    }
    for call in &mut message.tool_calls {
        call.id = redact_cleaned_text(&call.id, gateway_secrets, profile_secrets);
        call.name = redact_cleaned_text(&call.name, gateway_secrets, profile_secrets);
        redact_json_strings(&mut call.arguments, gateway_secrets, profile_secrets);
    }
}

fn detached_delivery_failure(
    error: &HermesError,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> Response {
    match error {
        HermesError::NotFound(_) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Session not found")
        }
        HermesError::Validation(message) => {
            let sanitized = sanitize_catalog_field(
                message,
                gateway_secrets,
                profile_secrets,
                MAX_VALIDATION_MESSAGE_CHARS,
            );
            let sanitized = if sanitized.is_empty() {
                "Invalid request".to_owned()
            } else {
                sanitized
            };
            crate::server::error_response(StatusCode::BAD_REQUEST, sanitized)
        }
        _ => {
            let sanitized = sanitize_log_error(error, gateway_secrets, profile_secrets);
            tracing::warn!(error = %sanitized, "detached dashboard delivery failed");
            crate::server::error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal server error",
            )
        }
    }
}

#[allow(clippy::too_many_lines)]
async fn list_skills(State(state): State<Arc<RuntimeState>>) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    if let Some(manager) = state.agent.skill_manager() {
        let (entries, locked, disabled, hub_names) =
            match crate::server::run_blocking_storage(&state.storage_permits, move || {
                let locked = manager.locked_skill_names();
                let disabled = load_disabled_skill_names(&manager)?;
                let entries = skill_configuration(&manager)?;
                let hub_names = hub_lock_names(&manager);
                Ok((entries, locked, disabled, hub_names))
            })
            .await
            {
                Ok(entries) => entries,
                Err(error) => return store_failure(&error, gateway_secrets, profile_secrets),
            };
        let mut skills = Vec::new();
        for entry in entries.entries() {
            let name = sanitize_catalog_field(
                &entry.load_name,
                gateway_secrets,
                profile_secrets,
                MAX_SKILL_LABEL_CHARS,
            );
            let Some(folder) = entry.folder() else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            let path = sanitize_catalog_field(
                &folder.to_string_lossy(),
                gateway_secrets,
                profile_secrets,
                DASHBOARD_FILES_MAX_PATH_BYTES,
            );
            let revoked = entry.revoked.as_deref().map(|notice| {
                sanitize_catalog_field(notice, gateway_secrets, profile_secrets, usize::MAX)
            });
            let raw_description = revoked.as_deref().unwrap_or(&entry.record.description);
            let description = if revoked.is_some() {
                raw_description.to_owned()
            } else {
                sanitize_catalog_field(
                    raw_description,
                    gateway_secrets,
                    profile_secrets,
                    MAX_SKILL_DESCRIPTION_CHARS,
                )
            };
            let category = entry
                .record
                .category
                .as_deref()
                .map(|value| {
                    sanitize_catalog_field(
                        value,
                        gateway_secrets,
                        profile_secrets,
                        MAX_SKILL_LABEL_CHARS,
                    )
                })
                .filter(|value| !value.is_empty());
            let disabled_name = entry
                .managed_record
                .as_ref()
                .map_or(&entry.record.name, |record| &record.name);
            let lock_key = entry
                .managed_record
                .as_ref()
                .and_then(|record| record.path.parent())
                .and_then(Path::file_name)
                .map(|name| name.to_string_lossy().into_owned());
            let folder_key = std::fs::canonicalize(folder).unwrap_or_else(|_| folder.to_path_buf());
            let hub_name = hub_names.get(&folder_key).cloned();
            skills.push(SkillSummary {
                enabled: Some(!disabled.contains(disabled_name) && revoked.is_none()),
                name,
                description,
                category,
                path: Some(path),
                revoked,
                locked: Some(lock_key.is_some_and(|key| locked.contains(&key))),
                hub_name,
            });
        }
        skills.sort_by(|left, right| {
            left.name
                .cmp(&right.name)
                .then_with(|| left.path.cmp(&right.path))
        });
        let mut clean_rows = 0_usize;
        skills.retain(|skill| {
            if skill.revoked.is_some() {
                return true;
            }
            clean_rows = clean_rows.saturating_add(1);
            clean_rows <= MAX_SKILLS_CATALOG
        });
        let count = skills.len();
        return (StatusCode::OK, Json(SkillsResponse { skills, count })).into_response();
    }
    let agent = Arc::clone(&state.agent);
    let entries = match crate::server::run_blocking_storage(&state.storage_permits, move || {
        agent.skills_catalog()
    })
    .await
    {
        Ok(entries) => entries,
        Err(error) => return store_failure(&error, gateway_secrets, profile_secrets),
    };
    let mut catalog: BTreeMap<String, (String, Option<String>)> = BTreeMap::new();
    for (raw_name, raw_description, raw_category) in entries {
        let name = sanitize_catalog_field(
            &raw_name,
            gateway_secrets,
            profile_secrets,
            MAX_SKILL_LABEL_CHARS,
        );
        if name.is_empty() {
            continue;
        }
        let description = sanitize_catalog_field(
            &raw_description,
            gateway_secrets,
            profile_secrets,
            MAX_SKILL_DESCRIPTION_CHARS,
        );
        let category = raw_category
            .map(|value| {
                sanitize_catalog_field(
                    &value,
                    gateway_secrets,
                    profile_secrets,
                    MAX_SKILL_LABEL_CHARS,
                )
            })
            .filter(|value| !value.is_empty());
        catalog.entry(name).or_insert((description, category));
    }
    let skills: Vec<SkillSummary> = catalog
        .into_iter()
        .take(MAX_SKILLS_CATALOG)
        .map(|(name, (description, category))| SkillSummary {
            name,
            description,
            category,
            path: None,
            revoked: None,
            enabled: None,
            locked: None,
            hub_name: None,
        })
        .collect();
    let count = skills.len();
    (StatusCode::OK, Json(SkillsResponse { skills, count })).into_response()
}

fn configured_disabled_skills(config: Option<&HermesConfig>) -> BTreeSet<String> {
    config
        .and_then(|config| config.upstream.get("skills"))
        .and_then(|skills| skills.get("disabled"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
}

fn live_skill_manager(state: &RuntimeState) -> Result<Arc<hermes_skills::SkillManager>, Response> {
    state.agent.skill_manager().ok_or_else(|| {
        crate::server::error_response(
            StatusCode::NOT_FOUND,
            "Skill management is unavailable on this backend",
        )
    })
}

fn skill_configuration(
    manager: &hermes_skills::SkillManager,
) -> HermesResult<hermes_skills::SkillConfigCatalog> {
    let mut gates = hermes_skills::EnvironmentGates::new();
    manager.configuration_catalog(&mut gates, true)
}

fn resolve_skill_path(
    manager: &hermes_skills::SkillManager,
    catalog: &hermes_skills::SkillConfigCatalog,
    name: &str,
    path: Option<&str>,
) -> HermesResult<PathBuf> {
    catalog
        .resolve_managed_skill(manager, name, path, Some(manager.skills_root()))
        .map_err(|error| match error {
            hermes_skills::SkillLookupError::Ambiguous { name } => HermesError::Conflict(format!(
                "Multiple skills share the name '{name}'; specify 'path' to select one."
            )),
            hermes_skills::SkillLookupError::Missing { name } => {
                HermesError::NotFound(format!("Skill '{name}' not found."))
            }
            hermes_skills::SkillLookupError::Discovery(error) => error,
        })
}

fn skill_failure(
    error: &HermesError,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> Response {
    let status = match error {
        HermesError::NotFound(_) => StatusCode::NOT_FOUND,
        HermesError::Conflict(_) => StatusCode::CONFLICT,
        HermesError::Validation(_) => StatusCode::BAD_REQUEST,
        HermesError::Security(_) => StatusCode::FORBIDDEN,
        _ => return store_failure(error, gateway_secrets, profile_secrets),
    };
    let message = sanitize_catalog_field(
        &error.to_string(),
        gateway_secrets,
        profile_secrets,
        usize::MAX,
    );
    crate::server::error_response(status, message)
}

fn validate_skill_name(name: &str) -> Result<(), Response> {
    if name.trim().is_empty()
        || name.chars().count() > MAX_SKILL_LABEL_CHARS
        || name.chars().any(char::is_control)
    {
        return Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid skill name",
        ));
    }
    Ok(())
}

/// Locate the profile configuration holding the disabled-skills list.
fn skill_config_path(manager: &hermes_skills::SkillManager) -> HermesResult<PathBuf> {
    manager
        .home_root()
        .map(|home| home.join("config.yaml"))
        .ok_or_else(|| HermesError::NotFound("profile home for skill configuration".to_owned()))
}

/// Load the profile configuration holding the disabled-skills list.
fn load_skill_config(manager: &hermes_skills::SkillManager) -> HermesResult<HermesConfig> {
    HermesConfig::load(&skill_config_path(manager)?)
}

fn load_disabled_skill_names(
    manager: &hermes_skills::SkillManager,
) -> HermesResult<BTreeSet<String>> {
    let config = load_skill_config(manager)?;
    Ok(configured_disabled_skills(Some(&config)))
}

/// Persist the disabled-skills list through a serialized read-modify-write.
///
/// The whole cycle runs under the shared per-path config lock, so a
/// concurrent writer of the same file (an expired-approval rule, an MCP
/// server change, or any other config update) can neither interleave its
/// save between this read and this write nor lose its own update to one made
/// here.
fn save_disabled_skill_names(
    manager: &hermes_skills::SkillManager,
    disabled: &BTreeSet<String>,
) -> HermesResult<()> {
    let path = skill_config_path(manager)?;
    let config_lock = hermes_core::config::config_file_lock(&path);
    let _config_guard = config_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _os_guard = hermes_core::config::config_file_os_lock(&path)?;
    let mut config = HermesConfig::load(&path)?;
    let skills = config
        .upstream
        .entry("skills".to_owned())
        .or_insert_with(|| json!({}));
    let object = skills.as_object_mut().ok_or_else(|| {
        HermesError::Validation("skills configuration must be an object".to_owned())
    })?;
    let names: Vec<&str> = disabled.iter().map(String::as_str).collect();
    object.insert("disabled".to_owned(), json!(names));
    config.save_atomic(&path)
}

async fn get_skill_content(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<SkillContentQuery>,
) -> Response {
    if let Err(response) = validate_skill_name(&query.name) {
        return response;
    }
    let manager = match live_skill_manager(&state) {
        Ok(manager) => manager,
        Err(response) => return response,
    };
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let name = query.name.clone();
    let path = query.path.clone();
    let result = crate::server::run_blocking_storage(&state.storage_permits, move || {
        let catalog = skill_configuration(&manager)?;
        let directory = resolve_skill_path(&manager, &catalog, &name, path.as_deref())?;
        let content = manager.read_at(&directory)?;
        Ok((name, directory, content))
    })
    .await;
    match result {
        Ok((name, directory, content)) => (
            StatusCode::OK,
            Json(json!({
                "name": name,
                "content": content,
                "path": directory.join("SKILL.md"),
            })),
        )
            .into_response(),
        Err(error) => skill_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn update_skill_content(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<SkillContentUpdate>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    if let Err(response) = validate_skill_name(&request.name) {
        return response;
    }
    let manager = match live_skill_manager(&state) {
        Ok(manager) => manager,
        Err(response) => return response,
    };
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let SkillContentUpdate {
        name,
        content,
        path,
        profile: _,
    } = request;
    let result = crate::server::run_blocking_storage(&state.storage_permits, move || {
        let catalog = skill_configuration(&manager)?;
        let directory = resolve_skill_path(&manager, &catalog, &name, path.as_deref())?;
        manager.rewrite_at(&directory, &content)?;
        Ok((name, directory))
    })
    .await;
    match result {
        Ok((name, directory)) => (
            StatusCode::OK,
            Json(json!({
                "success": true,
                "name": name,
                "path": directory,
            })),
        )
            .into_response(),
        Err(error) => skill_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn lock_skill(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<SkillLockRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    if let Err(response) = validate_skill_name(&request.name) {
        return response;
    }
    let manager = match live_skill_manager(&state) {
        Ok(manager) => manager,
        Err(response) => return response,
    };
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let SkillLockRequest {
        name,
        locked,
        path,
        profile: _,
    } = request;
    let result = crate::server::run_blocking_storage(&state.storage_permits, move || {
        let catalog = skill_configuration(&manager)?;
        let directory = resolve_skill_path(&manager, &catalog, &name, path.as_deref())?;
        let key = manager.set_skill_locked_at(&directory, locked)?;
        Ok((name, key))
    })
    .await;
    match result {
        Ok((name, key)) => (
            StatusCode::OK,
            Json(json!({"ok": true, "name": name, "locked": locked, "key": key})),
        )
            .into_response(),
        Err(error) => skill_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn toggle_skill(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<SkillToggleRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    if let Err(response) = validate_skill_name(&request.name) {
        return response;
    }
    let manager = match live_skill_manager(&state) {
        Ok(manager) => manager,
        Err(response) => return response,
    };
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let SkillToggleRequest {
        name,
        enabled,
        path,
        profile: _,
    } = request;
    let result = crate::server::run_blocking_storage(&state.storage_permits, move || {
        let catalog = skill_configuration(&manager)?;
        let mut target_name = name.clone();
        if let Some(path) = path.as_deref() {
            let entry = catalog
                .find_by_path(Path::new(path))
                .ok_or_else(|| HermesError::NotFound(format!("Skill '{name}' not found.")))?;
            let resolved = entry
                .managed_record
                .as_ref()
                .ok_or_else(|| HermesError::NotFound(format!("Skill '{name}' not found.")))?;
            if let Some(notice) = &entry.revoked {
                if enabled {
                    return Err(HermesError::Conflict(notice.clone()));
                }
                return Ok((name, false, false));
            }
            target_name.clone_from(&resolved.name);
        } else {
            let named: Vec<_> = catalog
                .entries()
                .iter()
                .filter(|entry| entry.load_name == name)
                .collect();
            if enabled
                && !named.is_empty()
                && named.iter().all(|entry| entry.revoked.is_some())
                && let Some(notice) = named.iter().find_map(|entry| entry.revoked.as_deref())
            {
                return Err(HermesError::Conflict(notice.to_owned()));
            }
            if let Some(resolved) =
                catalog.unambiguous_managed_record(&name, Some(manager.skills_root()))
            {
                target_name = resolved.name;
            }
        }
        let mut disabled = load_disabled_skill_names(&manager)?;
        if enabled {
            disabled.remove(&target_name);
        } else {
            disabled.insert(target_name);
        }
        save_disabled_skill_names(&manager, &disabled)?;
        Ok((name, enabled, true))
    })
    .await;
    match result {
        Ok((name, enabled, saved)) => (
            StatusCode::OK,
            Json(json!({"ok": true, "name": name, "enabled": enabled, "saved": saved})),
        )
            .into_response(),
        Err(error) => skill_failure(&error, gateway_secrets, profile_secrets),
    }
}

/// Validate a single-skill hub update name.
///
/// Hub skill names may be Unicode and may contain spaces or `a..b`, but never
/// a leading `-` (option injection), path separators, `:`, control characters,
/// or more than 128 characters.
fn validate_hub_skill_name(raw: &str) -> Result<String, Response> {
    let name = raw.trim();
    if name.is_empty()
        || name.starts_with('-')
        || name.chars().count() > MAX_SKILL_LABEL_CHARS
        || name.chars().any(char::is_control)
        || name
            .chars()
            .any(|character| matches!(character, '/' | '\\' | ':'))
    {
        return Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid skill name",
        ));
    }
    Ok(name.to_owned())
}

/// Maximum characters of one skill error echoed in an HTTP response body.
const MAX_SKILL_ERROR_CHARS: usize = 240;

/// Update exactly one hub-installed skill through its lock record.
///
/// The single-skill route exists so a server without it refuses the call
/// instead of falling back to the bulk update route, which would ignore
/// `name` and update every skill. The request runs the real Skills Hub
/// update for the validated name and reports success only after the update
/// completed; unknown, uninstalled, and failed updates fail closed.
async fn update_one_skill_hub(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<SkillProfileQuery>,
    body: Bytes,
) -> Response {
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<SkillUpdateOneRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    let Ok(name) = validate_hub_skill_name(&request.name) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid skill name");
    };
    let target_profile = request
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|profile| !profile.is_empty())
        .or_else(|| {
            query
                .profile
                .as_deref()
                .map(str::trim)
                .filter(|profile| !profile.is_empty())
        });
    if let Some(profile) = target_profile
        && profile != crate::session_commands::active_profile(&state)
    {
        return crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Skill updates run in the gateway's active profile",
        );
    }
    let hub_source = match request.source.as_deref().map(str::trim) {
        None | Some("") => None,
        Some("official") => Some(SkillUpdateSource::Official),
        Some("github") => Some(SkillUpdateSource::GitHub),
        Some(_) => {
            return crate::server::error_response(
                StatusCode::BAD_REQUEST,
                "source must be official or github",
            );
        }
    };
    let index_url = request
        .index_url
        .as_deref()
        .map(str::trim)
        .filter(|url| !url.is_empty());
    if index_url.is_some() && hub_source.is_none() {
        return crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "index_url requires source to be specified",
        );
    }
    if hub_source == Some(SkillUpdateSource::Official) && index_url.is_some() {
        return crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "the official Skills Hub source is bundled and trusted; index_url may only \
             register the untrusted GitHub remote source",
        );
    }
    let Some(manager) = state.agent.skill_manager() else {
        return crate::server::error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Skills are unavailable",
        );
    };
    let record = match manager.find(&name) {
        Ok(Some(record)) => record,
        Ok(None) => {
            return crate::server::error_response(
                StatusCode::NOT_FOUND,
                format!("Skill '{name}' is not installed"),
            );
        }
        Err(error) => {
            return crate::server::error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                sanitize_skill_error(&error),
            );
        }
    };
    let Some((lock_path, lock_name)) = hub_update_target(&manager, &record) else {
        return crate::server::error_response(
            StatusCode::NOT_FOUND,
            format!("Skill '{name}' is not installed from the Skills Hub"),
        );
    };
    let client = hub_update_client(&state, hub_source, index_url);
    match client
        .update(&lock_name, manager.skills_root(), &lock_path)
        .await
    {
        Ok(installed) => {
            let mut payload = json!({
                "ok": true,
                "updated": true,
                "action": "skills",
                "name": installed.entry.name,
                "version": installed.entry.version,
                "source": installed.entry.source.policy_id(),
                "installed_dir": installed.installed_dir,
            });
            if let Some(profile) = target_profile {
                payload["profile"] = json!(profile);
            }
            (StatusCode::OK, Json(payload)).into_response()
        }
        Err(error) => skill_update_error_response(&error),
    }
}

/// Build the Skills Hub client one update runs with.
///
/// The request's TLS and private-address policy comes from the gateway
/// config; a remote `index_url` makes the update online, so it opts into the
/// bounded revoked-list refresh the CLI install runs.
fn hub_update_client(
    state: &RuntimeState,
    hub_source: Option<SkillUpdateSource>,
    index_url: Option<&str>,
) -> hermes_ecosystem::SkillsHubClient {
    let (require_https, allow_private) =
        state.agent.hermes_config().map_or((true, false), |config| {
            (
                config.security.require_https_downloads,
                config.security.allow_private_urls,
            )
        });
    let mut client = hermes_ecosystem::SkillsHubClient::new()
        .with_require_https_downloads(require_https)
        .with_allow_private(allow_private);
    // A remote index URL makes the update online, so it opts into the bounded
    // revoked list refresh the CLI install runs; an offline update never
    // spends the request.
    if index_url.is_some() {
        client = client.with_revocation_list_refresh(true);
    }
    if let Some(dir) = state
        .agent
        .hermes_home()
        .map(|home| home.cache_dir().join("skills-hub"))
    {
        client = client.with_index_cache_dir(dir);
    }
    if let (Some(source), Some(url)) = (hub_source, index_url) {
        client = client.with_source_url(source.to_source(), url);
    }
    client
}

/// Map one failed Skills Hub update onto its HTTP error response.
fn skill_update_error_response(error: &HermesError) -> Response {
    let (status, message) = match error {
        HermesError::NotFound(_) => (StatusCode::NOT_FOUND, sanitize_skill_error(error)),
        HermesError::Validation(_) => (StatusCode::BAD_REQUEST, sanitize_skill_error(error)),
        _ => (
            StatusCode::INTERNAL_SERVER_ERROR,
            sanitize_skill_error(error),
        ),
    };
    crate::server::error_response(status, message)
}

/// The lock file and recorded lock name that own one installed skill.
///
/// The declared skill name may differ from the lock name, and updates only
/// know the recorded name. The skill's own install folder decides the record;
/// a lock row that names a different folder never claims the skill.
fn hub_update_target(
    manager: &hermes_skills::SkillManager,
    record: &hermes_skills::SkillRecord,
) -> Option<(PathBuf, String)> {
    let tree = manager.skills_root();
    let folder = record.path.parent()?;
    let folder_key = std::fs::canonicalize(folder).ok()?;
    let mut lock_paths = vec![tree.join(".hub").join("lock.json")];
    if let Some(home) = manager.home_root() {
        let cli_lock = home.join("skills.lock.json");
        if !lock_paths.contains(&cli_lock) {
            lock_paths.push(cli_lock);
        }
    }
    for lock_path in lock_paths {
        for entry in hermes_skills::read_lock_records(&lock_path) {
            let Some(install) = hermes_skills::resolve_install_dir(
                tree,
                &entry.name,
                entry.install_path.as_deref(),
            ) else {
                continue;
            };
            let Ok(key) = std::fs::canonicalize(&install) else {
                continue;
            };
            if key == folder_key {
                return Some((lock_path, entry.name));
            }
        }
    }
    None
}

/// Redact and bound one skill error for an HTTP response body.
fn sanitize_skill_error(error: &HermesError) -> String {
    let text = error.to_string();
    let redacted = Redactor::redact_text(&text, None);
    text_limit(&redacted, MAX_SKILL_ERROR_CHARS)
}

fn text_limit(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_owned();
    }
    let mut bounded: String = text.chars().take(limit).collect();
    bounded.push('…');
    bounded
}

/// Map each installed hub folder to the name its lock file records.
///
/// The declared skill name may differ from the lock name, and updates and
/// uninstalls only know the recorded name. Damaged entries are skipped.
fn hub_lock_names(manager: &hermes_skills::SkillManager) -> BTreeMap<PathBuf, String> {
    let tree = manager.skills_root();
    let mut lock_paths = vec![tree.join(".hub").join("lock.json")];
    if let Some(home) = manager.home_root() {
        let cli_lock = home.join("skills.lock.json");
        if !lock_paths.contains(&cli_lock) {
            lock_paths.push(cli_lock);
        }
    }
    let mut names = BTreeMap::new();
    for lock_path in lock_paths {
        for record in hermes_skills::read_lock_records(&lock_path) {
            let Some(folder) = hermes_skills::resolve_install_dir(
                tree,
                &record.name,
                record.install_path.as_deref(),
            ) else {
                continue;
            };
            if !folder.is_dir() {
                continue;
            }
            if let Ok(key) = std::fs::canonicalize(&folder) {
                names.insert(key, record.name.clone());
            }
        }
    }
    names
}

/// Switch the agent's active model after verifying that session `id` exists.
///
/// `AIAgent::set_model` mutates the shared agent-level model and `StateStore`
/// has no per-session model update method, so responses report `"scope": "agent"`.
async fn set_session_model(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<SetSessionModelRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    let model = match validate_model_name(&request.model) {
        Ok(model) => model,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let lookup_id = session_id.clone();
    let exists = crate::server::run_blocking_storage(&state.storage_permits, move || {
        Ok(store.get_session(&lookup_id)?.is_some())
    })
    .await;
    match exists {
        Ok(true) => {}
        Ok(false) => {
            return crate::server::error_response(StatusCode::NOT_FOUND, "Session not found");
        }
        Err(error) => return store_failure(&error, gateway_secrets, profile_secrets),
    }
    match state.agent.set_model(&model) {
        Ok(()) => (
            StatusCode::OK,
            Json(SetSessionModelResponse {
                session_id: session_id.0,
                model: redact_cleaned_text(&model, gateway_secrets, profile_secrets),
                scope: "agent",
            }),
        )
            .into_response(),
        Err(HermesError::Validation(_)) => {
            crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid model name")
        }
        Err(HermesError::Conflict(_)) => {
            crate::server::error_response(StatusCode::CONFLICT, "Conflict")
        }
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn deliver_detached_result(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<DeliverDetachedResultRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    let Ok(display_kind) = DetachedDisplayKind::parse(&request.display_kind) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid display_kind");
    };
    let content = redact_cleaned_text(&request.content, gateway_secrets, profile_secrets);
    let delivery = DetachedDeliveryRequest {
        result_key: request.result_key,
        session_id,
        display_kind,
        content,
        process_ids: request.process_ids,
        recorded_at: None,
    };
    match state.detached_dispatcher().deliver(delivery).await {
        Ok(DetachedDeliveryOutcome::Recorded {
            message_id,
            payload_sha256,
            truncated,
        }) => (
            StatusCode::CREATED,
            Json(json!({
                "status": "recorded",
                "message_id": message_id,
                "payload_sha256": payload_sha256,
                "truncated": truncated
            })),
        )
            .into_response(),
        Ok(DetachedDeliveryOutcome::WithdrawnAlreadyRead { payload_sha256 }) => (
            StatusCode::OK,
            Json(json!({
                "status": "withdrawn",
                "payload_sha256": payload_sha256
            })),
        )
            .into_response(),
        Ok(DetachedDeliveryOutcome::Duplicate { payload_sha256 }) => (
            StatusCode::OK,
            Json(json!({
                "status": "duplicate",
                "payload_sha256": payload_sha256
            })),
        )
            .into_response(),
        Ok(DetachedDeliveryOutcome::DigestConflict { .. }) => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": "Detached result key already recorded with different session or payload",
                "code": "digest_conflict",
                "retryable": false
            })),
        )
            .into_response(),
        Ok(DetachedDeliveryOutcome::DeferredActiveTurn) => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": "Session has an active turn; retry detached delivery later",
                "code": "active_turn",
                "retryable": true
            })),
        )
            .into_response(),
        Err(error) => detached_delivery_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn prepare_session_action(
    state: &RuntimeState,
    id: &str,
) -> Result<(SessionId, tokio::sync::OwnedSemaphorePermit), Response> {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    if crate::server::shutdown_requested(state.shutdown.as_ref()) {
        return Err(crate::server::error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Gateway is shutting down",
        ));
    }
    let session_id = parse_session_id(id)?;
    enforce_managed_write(state)?;
    let Ok(turn_permit) = Arc::clone(&state.turn_permits).try_acquire_owned() else {
        return Err(crate::server::error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "Too many concurrent turns",
        ));
    };
    let store = Arc::clone(&state.store);
    let lookup_id = session_id.clone();
    match crate::server::run_blocking_storage(&state.storage_permits, move || {
        Ok(store.get_session(&lookup_id)?.is_some())
    })
    .await
    {
        Ok(true) => Ok((session_id, turn_permit)),
        Ok(false) => Err(crate::server::error_response(
            StatusCode::NOT_FOUND,
            "Session not found",
        )),
        Err(error) => Err(store_failure(&error, gateway_secrets, profile_secrets)),
    }
}

async fn compact_session(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let (session_id, _turn_permit) = match prepare_session_action(&state, &id).await {
        Ok(ready) => ready,
        Err(response) => return response,
    };
    let (_cancel_tx, cancel_rx) = if let Some(shutdown) = state.shutdown.as_ref() {
        (None, shutdown.clone())
    } else {
        let (tx, rx) = tokio::sync::watch::channel(false);
        (Some(tx), rx)
    };
    match state
        .agent
        .compact_session_resolving(&session_id, cancel_rx)
        .await
    {
        Ok((effective_id, summary)) => {
            if effective_id != session_id {
                state
                    .notifications()
                    .adopt_continuation_key(session_id.as_str(), effective_id.as_str());
            }
            (
                StatusCode::OK,
                Json(json!({
                    "session_id": effective_id.0,
                    "compressed": summary.compressed,
                    "before_messages": summary.before_messages,
                    "after_messages": summary.after_messages,
                })),
            )
                .into_response()
        }
        Err(HermesError::Conflict(_)) => crate::server::error_response(
            StatusCode::CONFLICT,
            "Session is busy or changed concurrently",
        ),
        Err(HermesError::NotFound(_)) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Session not found")
        }
        Err(HermesError::Validation(_)) => crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Session compaction is unavailable",
        ),
        Err(HermesError::Cancelled(_)) => {
            crate::server::error_response(StatusCode::CONFLICT, "Session compaction cancelled")
        }
        Err(other) => store_failure(&other, gateway_secrets, profile_secrets),
    }
}

async fn undo_session(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let (session_id, _turn_permit) = match prepare_session_action(&state, &id).await {
        Ok(ready) => ready,
        Err(response) => return response,
    };
    // The rollback response carries only a numeric turn index, so no stored
    // free-form text can echo a secret here.
    match state.agent.rollback_latest_checkpoint(&session_id).await {
        Ok(Some(turn)) => {
            // The restored turn boundary removed later transcript rows: the
            // removed turn may hold the result an "unchanged" skill-view stub
            // points at, so the next view must serve full content again. The
            // reset goes through the one shared helper, which clears the
            // conversation's stored ids and keeps every file view.
            crate::read_tracking::reset_read_tracking(&state.store, session_id.as_str());
            (
                StatusCode::OK,
                Json(json!({
                    "session_id": session_id.0,
                    "restored": true,
                    "turn": turn,
                })),
            )
                .into_response()
        }
        Ok(None) => (
            StatusCode::OK,
            Json(json!({
                "session_id": session_id.0,
                "restored": false,
                "turn": null,
            })),
        )
            .into_response(),
        Err(HermesError::Conflict(_)) => {
            crate::server::error_response(StatusCode::CONFLICT, "Session is busy")
        }
        Err(HermesError::NotFound(_)) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Checkpoint or session not found")
        }
        Err(HermesError::Validation(_)) => crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Checkpoint rollback is unavailable",
        ),
        Err(other) => store_failure(&other, gateway_secrets, profile_secrets),
    }
}

async fn api_status(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    peer: crate::server::PeerSocketAddr,
) -> Response {
    let draining = state.drain_requested();
    let gateway_state = if draining {
        "draining"
    } else {
        match state.gateway_state.as_deref() {
            Some(gateway_state) => gateway_state,
            None if state.gateway_running => "running",
            None => "stopped",
        }
    };
    let peer_access = crate::peer_files::peer_access_contract(&state);

    // The signed-out webapp surface carries liveness and the peer-pass
    // contract only. Profile names, the install id, platform entries, and
    // host counts stay behind an actually supplied bearer credential.
    let authenticated = headers.contains_key(axum::http::header::AUTHORIZATION)
        && crate::server::require_auth(
            &state,
            &headers,
            crate::server::AuthPeer::from_socket_addr(peer.0),
        )
        .is_ok();
    if !authenticated {
        return (
            StatusCode::OK,
            Json(json!({
                "status": "ok",
                "version": env!("CARGO_PKG_VERSION"),
                "gateway_running": state.gateway_running,
                "gateway_state": gateway_state,
                "peer_access": peer_access
            })),
        )
            .into_response();
    }

    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let store = Arc::clone(&state.store);
    let counts = crate::server::run_blocking_storage(&state.storage_permits, move || {
        let session_count = store.count_sessions()?;
        let job_count = store.list_cron_jobs()?.len();
        Ok((session_count, job_count))
    })
    .await;
    match counts {
        Ok((session_count, job_count)) => {
            let mut gateway_platforms = state.gateway_platforms.clone();
            if let Some(health) = state.telegram_health.as_ref() {
                let telegram_state = match health.status() {
                    crate::telegram_poller::TelegramHealthStatus::Starting => "connecting",
                    crate::telegram_poller::TelegramHealthStatus::Ready => "connected",
                    crate::telegram_poller::TelegramHealthStatus::Degraded => "retrying",
                    crate::telegram_poller::TelegramHealthStatus::Stopped => "disconnected",
                };
                if !gateway_platforms.contains_key("telegram") {
                    gateway_platforms.insert(
                        "telegram".to_owned(),
                        json!({
                            "state": telegram_state,
                            "needs_attention": !health.is_ready(),
                        }),
                    );
                }
            }
            let platforms = crate::public_status::project_public_platform_map(
                &gateway_platforms,
                state.configured_platforms.as_ref(),
                state.gateway_running,
                state.gateway_state.as_deref(),
            );
            (
                StatusCode::OK,
                Json(json!({
                    "status": "ok",
                    "version": env!("CARGO_PKG_VERSION"),
                    "session_count": session_count,
                    "job_count": job_count,
                    "platforms": platforms,
                    "draining": draining,
                    "gateway_state": gateway_state,
                    "peer_access": peer_access
                })),
            )
                .into_response()
        }
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

fn config_section_value<'a>(
    config: Option<&'a HermesConfig>,
    section: &str,
    key: &str,
) -> Option<&'a Value> {
    config
        .and_then(|config| config.upstream.get(section))
        .and_then(|section| section.get(key))
}

fn config_section_bool(config: Option<&HermesConfig>, section: &str, key: &str) -> Option<bool> {
    config_section_value(config, section, key).and_then(Value::as_bool)
}

fn config_section_str<'a>(
    config: Option<&'a HermesConfig>,
    section: &str,
    key: &str,
) -> Option<&'a str> {
    config_section_value(config, section, key).and_then(Value::as_str)
}

#[cfg(not(feature = "media-stt"))]
fn relay_available_without_media(
    provider: &str,
    credential_present: bool,
    command_present: bool,
) -> bool {
    match provider.trim().to_ascii_lowercase().as_str() {
        "" | "openai" | "elevenlabs" | "eleven_labs" | "gemini" | "google" => credential_present,
        "command" | "local" => command_present,
        _ => false,
    }
}

/// Build the voice client contract from the live profile configuration.
///
/// A direct renderer entry stays available without this host's speech
/// packages. `relay_available` says whether this gateway can synthesize a
/// direct entry when the desktop chooses to relay it.
fn voice_client_config(
    config: Option<&HermesConfig>,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> VoiceClientConfig {
    let client_direct = config_section_bool(config, "voice", "client_direct").unwrap_or(true);
    let provider = config_section_str(config, "tts", "provider")
        .or_else(|| config_section_str(config, "tts", "backend"))
        .unwrap_or("openai");
    let api_key_env = config_section_str(config, "tts", "api_key_env").unwrap_or_else(|| {
        match provider.trim().to_ascii_lowercase().as_str() {
            "elevenlabs" | "eleven_labs" => "ELEVENLABS_API_KEY",
            "gemini" | "google" => "GEMINI_API_KEY",
            _ => "OPENAI_API_KEY",
        }
    });
    let credential_present = gateway_secrets
        .and_then(|secrets| secrets.get(api_key_env))
        .or_else(|| profile_secrets.and_then(|secrets| secrets.get(api_key_env)))
        .is_some_and(|value| !value.is_empty())
        || config_section_str(config, "tts", "api_key").is_some_and(|value| !value.is_empty());
    let command_present =
        config_section_str(config, "tts", "command").is_some_and(|value| !value.trim().is_empty());
    #[cfg(feature = "media-stt")]
    let relay = hermes_media::tts::relay_available(provider, credential_present, command_present);
    #[cfg(not(feature = "media-stt"))]
    let relay = relay_available_without_media(provider, credential_present, command_present);
    let (mode, available, relay_available) = if client_direct {
        ("direct", true, Some(relay))
    } else {
        ("relay", relay, None)
    };
    VoiceClientConfig {
        client_direct,
        tts: VoiceTtsConfig {
            mode,
            available,
            relay_available,
        },
    }
}

async fn get_voice_config(State(state): State<Arc<RuntimeState>>) -> Response {
    let config = state.agent.hermes_config();
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    (
        StatusCode::OK,
        Json(voice_client_config(
            config,
            gateway_secrets,
            profile_secrets.as_deref(),
        )),
    )
        .into_response()
}

async fn get_config(State(state): State<Arc<RuntimeState>>) -> Response {
    let managed_locked = managed_lock_state(&state).await;
    let speech_endpoints =
        crate::live_probe_targets::profile_speech_endpoints(state.hermes_home.as_deref());
    let memory_provider = state.hermes_home.as_deref().and_then(|home| {
        hermes_ecosystem::plugin_inventory_and_profile_env::memory_provider_state(
            &home.join("config.yaml"),
            home,
        )
    });
    let memory_provider = memory_provider.as_ref().map(|provider| {
        json!({
            "name": provider.name,
            "install_kind": provider.install_kind.as_str(),
            "disabled": provider.is_disabled(),
            "disabled_entries": provider.disabled_entries,
            "disabled_error": provider.disabled_error,
            "reenable_hint": provider.reenable_hint(),
            "notice": provider.notice(),
        })
    });
    (
        StatusCode::OK,
        Json(json!({
            "bind": &state.config.bind,
            "port": state.config.port,
            "enable_openai_api": state.config.enable_openai_api,
            "allow_from_count": state.config.allow_from.len(),
            "allow_admin_from_count": state.config.allow_admin_from.len(),
            "whatsapp_configured": state.config.whatsapp_phone_number_id.is_some(),
            "msgraph_configured": state.config.msgraph_tenant_id.is_some(),
            "memory_enabled": state.store.memory_enabled(),
            "memory_max_entries": state.store.memory_max_entries(),
            "memory_provider": memory_provider,
            "cron_max_concurrency": state.cron.max_concurrency(),
            "cron_job_timeout_secs": state.cron.job_timeout().as_secs(),
            "live_probe_targets": crate::live_probe_targets::live_probe_targets(
                crate::live_probe_targets::process_environment(),
                &speech_endpoints
            ),
            "managed_locked": managed_locked
        })),
    )
        .into_response()
}

async fn get_mode(State(state): State<Arc<RuntimeState>>) -> Response {
    let configured = state.agent.plan_mode_configured();
    let enabled = state.agent.plan_mode_enabled();
    let mode = if enabled { "plan" } else { "standard" };
    let available_modes = if configured {
        vec!["standard", "plan"]
    } else {
        vec!["standard"]
    };
    (
        StatusCode::OK,
        Json(ModeResponse {
            mode,
            configured,
            available_modes,
            scope: "agent",
        }),
    )
        .into_response()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DirProbe {
    Dir,
    Missing,
    Symlink,
    NotDir,
}

fn probe_dir_nofollow(path: &Path, label: &str) -> HermesResult<DirProbe> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Ok(DirProbe::Symlink),
        Ok(meta) if meta.is_dir() => Ok(DirProbe::Dir),
        Ok(_) => Ok(DirProbe::NotDir),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(DirProbe::Missing),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect {label}: {}", error.kind()),
        ))),
    }
}

fn sanitize_config_load_error(error: &HermesError) -> HermesError {
    match error {
        HermesError::Security(_) => HermesError::Security("refusing unsafe config file".to_owned()),
        HermesError::Validation(_) | HermesError::Protocol(_) => {
            HermesError::Validation("invalid config file".to_owned())
        }
        HermesError::NotFound(_) => HermesError::NotFound("config file not found".to_owned()),
        HermesError::Conflict(_) => HermesError::Conflict("config conflict".to_owned()),
        HermesError::Io(io) => HermesError::Io(std::io::Error::new(
            io.kind(),
            format!("read config file: {}", io.kind()),
        )),
        _ => HermesError::Config("failed to load config file".to_owned()),
    }
}

fn load_config_for_mcp(hermes_home: &Path) -> HermesResult<Option<HermesConfig>> {
    match probe_dir_nofollow(hermes_home, "hermes home directory")? {
        DirProbe::Dir => {}
        DirProbe::Missing => return Ok(None),
        DirProbe::Symlink => {
            return Err(HermesError::Security(
                "refusing symlink hermes home directory".to_owned(),
            ));
        }
        DirProbe::NotDir => {
            return Err(HermesError::Security(
                "refusing non-directory hermes home path".to_owned(),
            ));
        }
    }
    let config_path = hermes_home.join("config.yaml");
    match std::fs::symlink_metadata(&config_path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(HermesError::Security(
                "refusing symlink config file".to_owned(),
            ));
        }
        Ok(meta) if !meta.is_file() => {
            return Err(HermesError::Security(
                "refusing non-regular config file".to_owned(),
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(HermesError::Io(std::io::Error::new(
                error.kind(),
                format!("inspect config file: {}", error.kind()),
            )));
        }
    }
    HermesConfig::load(&config_path)
        .map(Some)
        .map_err(|error| sanitize_config_load_error(&error))
}

async fn list_mcp(State(state): State<Arc<RuntimeState>>) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let Some(hermes_home) = state.hermes_home.clone() else {
        return (
            StatusCode::OK,
            Json(McpListResponse {
                count: 0,
                total_count: 0,
                truncated: false,
                configured: false,
                servers: Vec::new(),
            }),
        )
            .into_response();
    };
    let loaded = match crate::server::run_blocking_storage(&state.storage_permits, move || {
        load_config_for_mcp(&hermes_home)
    })
    .await
    {
        Ok(config) => config,
        Err(error) => return store_failure(&error, gateway_secrets, profile_secrets),
    };
    let Some(config) = loaded else {
        return (
            StatusCode::OK,
            Json(McpListResponse {
                count: 0,
                total_count: 0,
                truncated: false,
                configured: false,
                servers: Vec::new(),
            }),
        )
            .into_response();
    };
    let total_count = config.mcp_servers.len();
    let truncated = total_count > MAX_MCP_LIST_ENTRIES;
    let servers: Vec<McpServerSummary> = config
        .mcp_servers
        .iter()
        .take(MAX_MCP_LIST_ENTRIES)
        .map(|(raw_name, server)| McpServerSummary {
            name: sanitize_catalog_field(
                raw_name,
                gateway_secrets,
                profile_secrets,
                MAX_SKILL_LABEL_CHARS,
            ),
            transport: sanitize_catalog_field(
                &server.transport,
                gateway_secrets,
                profile_secrets,
                MAX_SKILL_LABEL_CHARS,
            ),
            enabled: server.enabled,
            has_command: server.command.is_some(),
            argument_count: server.args.len(),
            has_endpoint: server.url.is_some(),
            pinned_tool_count: server.pinned_tool_hashes.len(),
            require_pinned_tools: server.require_pinned_tools,
            allow_private: server.allow_private,
        })
        .collect();
    let count = servers.len();
    (
        StatusCode::OK,
        Json(McpListResponse {
            count,
            total_count,
            truncated,
            configured: true,
            servers,
        }),
    )
        .into_response()
}

fn resolve_profile_base(hermes_home: &Path) -> (PathBuf, String) {
    if let (Some(raw_name), Some(profiles_dir)) = (
        hermes_home.file_name().and_then(|name| name.to_str()),
        hermes_home.parent(),
    ) && profiles_dir.file_name().and_then(|name| name.to_str()) == Some("profiles")
        && let Some(base_dir) = profiles_dir.parent()
        && !base_dir.as_os_str().is_empty()
        && raw_name != DEFAULT_PROFILE
        && validate_profile_name(raw_name).is_ok()
    {
        return (base_dir.to_path_buf(), raw_name.to_owned());
    }
    (hermes_home.to_path_buf(), DEFAULT_PROFILE.to_owned())
}

fn insert_bounded_profile_name(
    names: &mut BTreeSet<String>,
    candidate: String,
    limit: usize,
    truncated: &mut bool,
) {
    if names.contains(&candidate) {
        return;
    }
    if names.len() < limit {
        names.insert(candidate);
        return;
    }
    *truncated = true;
    if names.last().is_some_and(|largest| candidate < *largest) {
        let _ = names.pop_last();
        names.insert(candidate);
    }
}

fn read_profiles_for_home(hermes_home: &Path, limit: usize) -> HermesResult<ProfilesResponse> {
    let (base_dir, active) = resolve_profile_base(hermes_home);
    match probe_dir_nofollow(&base_dir, "profile root directory")? {
        DirProbe::Dir => {}
        DirProbe::Missing => {
            return Ok(ProfilesResponse {
                count: 0,
                active: Some(active),
                truncated: false,
                profiles: Vec::new(),
            });
        }
        DirProbe::Symlink => {
            return Err(HermesError::Security(
                "refusing symlink profile directory".to_owned(),
            ));
        }
        DirProbe::NotDir => {
            return Err(HermesError::Validation(
                "profile root must be a directory".to_owned(),
            ));
        }
    }
    let mut names = BTreeSet::new();
    let mut truncated = false;
    insert_bounded_profile_name(
        &mut names,
        DEFAULT_PROFILE.to_owned(),
        limit,
        &mut truncated,
    );
    let profiles_dir = base_dir.join("profiles");
    match probe_dir_nofollow(&profiles_dir, "profiles directory")? {
        DirProbe::Dir => {
            if hermes_home != base_dir
                && probe_dir_nofollow(hermes_home, "hermes home directory")? == DirProbe::Symlink
            {
                return Err(HermesError::Security(
                    "refusing symlink hermes home directory".to_owned(),
                ));
            }
            let reader = std::fs::read_dir(&profiles_dir).map_err(|error| {
                HermesError::Io(std::io::Error::new(
                    error.kind(),
                    format!("read profiles directory: {}", error.kind()),
                ))
            })?;
            for (scanned, entry) in reader.enumerate() {
                if scanned >= MAX_PROFILE_SCAN_ENTRIES {
                    truncated = true;
                    break;
                }
                let Ok(entry) = entry else {
                    continue;
                };
                let raw_name = entry.file_name();
                let Some(name_str) = raw_name.to_str() else {
                    continue;
                };
                if validate_profile_name(name_str).is_err() {
                    continue;
                }
                if probe_dir_nofollow(&entry.path(), "profile entry")? != DirProbe::Dir {
                    continue;
                }
                insert_bounded_profile_name(&mut names, name_str.to_owned(), limit, &mut truncated);
            }
        }
        DirProbe::Missing => {}
        DirProbe::Symlink => {
            return Err(HermesError::Security(
                "refusing symlink profiles directory".to_owned(),
            ));
        }
        DirProbe::NotDir => {
            return Err(HermesError::Validation(
                "profiles path must be a directory".to_owned(),
            ));
        }
    }
    let profiles: Vec<ProfileSummary> = names
        .into_iter()
        .map(|name| ProfileSummary {
            active: name == active,
            name,
        })
        .collect();
    let count = profiles.len();
    Ok(ProfilesResponse {
        count,
        active: Some(active),
        truncated,
        profiles,
    })
}

async fn list_profiles(State(state): State<Arc<RuntimeState>>) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let Some(hermes_home) = state.hermes_home.clone() else {
        return (
            StatusCode::OK,
            Json(ProfilesResponse {
                count: 0,
                active: None,
                truncated: false,
                profiles: Vec::new(),
            }),
        )
            .into_response();
    };
    match crate::server::run_blocking_storage(&state.storage_permits, move || {
        read_profiles_for_home(&hermes_home, MAX_PROFILE_LIST_ENTRIES)
    })
    .await
    {
        Ok(response) => (StatusCode::OK, Json(response)).into_response(),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn managed_lock_state(state: &RuntimeState) -> bool {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let Some(hermes_home) = state.hermes_home.clone() else {
        return true;
    };
    match crate::server::run_blocking_storage(&state.storage_permits, move || {
        let pinned_env_keys = HashSet::new();
        Ok(check_managed_write_allowed(&hermes_home, &pinned_env_keys, None).is_err())
    })
    .await
    {
        Ok(locked) => locked,
        Err(error) => {
            let sanitized = sanitize_log_error(&error, gateway_secrets, profile_secrets);
            tracing::warn!(
                error = %sanitized,
                "unable to determine managed lock state"
            );
            true
        }
    }
}

async fn list_sessions(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<LimitQuery>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let limit = match parse_limit(&query, DEFAULT_SESSION_LIMIT, MAX_SESSION_LIMIT) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let sessions = crate::server::run_blocking_storage(&state.storage_permits, move || {
        // The dashboard list answers a waiting client: take the committed
        // rows instead of queueing behind token accounting.
        store.list_sessions_snapshot(limit, 0)
    })
    .await;
    match sessions {
        Ok(mut sessions) => {
            let now = now_epoch_seconds();
            for session in &mut sessions {
                normalize_session_turn_started_at(&state, session, now);
                redact_session_metadata(session, gateway_secrets, profile_secrets);
            }
            Json(SessionsResponse { sessions }).into_response()
        }
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

#[derive(Debug, Default, Deserialize)]
struct SessionSearchQuery {
    q: Option<String>,
    limit: Option<String>,
}

/// Search root-session message content for the dashboard.
///
/// One bounded FTS read pairs every hit with the terminal session a viewer
/// opens and the compression root clients key it by, so a rotated chat's
/// shared lineage never repeats and a segment its root cannot reach stays
/// listed under its own tip.
async fn search_sessions(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<SessionSearchQuery>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let Some(raw) = query
        .q
        .as_deref()
        .map(str::trim)
        .filter(|raw| !raw.is_empty())
    else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Missing search query");
    };
    if raw.len() > MAX_SESSION_SEARCH_QUERY_BYTES || raw.chars().any(char::is_control) {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid search query");
    }
    let limit = match parse_limit_value(
        query.limit.as_deref(),
        DEFAULT_SESSION_SEARCH_LIMIT,
        MAX_SESSION_SEARCH_LIMIT,
    ) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let search_query = raw.to_owned();
    let store = Arc::clone(&state.store);
    let (hits, title_matches) =
        match crate::server::run_blocking_storage(&state.storage_permits, move || {
            let hits = store.search_sessions_with_lineage(&search_query, limit)?;
            let title_matches = store.search_sessions_by_title(&search_query, limit, None)?;
            Ok((hits, title_matches))
        })
        .await
        {
            Ok(result) => result,
            Err(error) => return store_failure(&error, gateway_secrets, profile_secrets),
        };
    let mut rows: Vec<Value> = hits
        .iter()
        .map(|hit| {
            json!({
                "session_id": hit.session_id.as_str(),
                "lineage_root": hit.lineage_root.as_str(),
                "message_id": hit.hit.message_id,
                "session_title": redact_cleaned_text(
                    &hit.hit.session_title,
                    gateway_secrets,
                    profile_secrets
                ),
                "role": hit.hit.role,
                "snippet": redact_cleaned_text(
                    &hit.hit.snippet,
                    gateway_secrets,
                    profile_secrets
                ),
                "timestamp": hit.hit.timestamp,
            })
        })
        .collect();
    let mut seen_sessions = rows
        .iter()
        .filter_map(|row| row.get("session_id").and_then(Value::as_str))
        .map(str::to_owned)
        .collect::<HashSet<_>>();
    for session in title_matches {
        if rows.len() >= limit || !seen_sessions.insert(session.id.as_str().to_owned()) {
            continue;
        }
        rows.push(json!({
            "session_id": session.id.as_str(),
            "lineage_root": session.id.as_str(),
            "message_id": Value::Null,
            "session_title": redact_cleaned_text(
                &session.title,
                gateway_secrets,
                profile_secrets
            ),
            "role": "title",
            "snippet": redact_cleaned_text(
                &session.title,
                gateway_secrets,
                profile_secrets
            ),
            "timestamp": session.updated_at.unix_timestamp(),
        }));
    }
    let count = rows.len();
    Json(json!({"query": raw, "count": count, "rows": rows})).into_response()
}

async fn get_session(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let detail = crate::server::run_blocking_storage(&state.storage_permits, move || {
        // One session view also answers a waiting client. The session row and
        // the lineage verdict share one snapshot connection and one read
        // transaction, so the verdict can never describe a different commit
        // than the row. A compacted chat opened by id continues its parent
        // segment instead of branching from it; the parent link alone cannot
        // tell the two apart, so the parent stop reason decides the lineage
        // kind.
        store.get_session_with_continuation_snapshot(&session_id)
    })
    .await;
    match detail {
        Ok(Some((mut session, continued))) => {
            normalize_session_turn_started_at(&state, &mut session, now_epoch_seconds());
            redact_session_metadata(&mut session, gateway_secrets, profile_secrets);
            let mut body = json!({ "session": session });
            if continued {
                body["session"]["continuation_kind"] = json!("compression");
            }
            Json(body).into_response()
        }
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Session not found"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn delete_session(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let deleted = crate::server::delete_session_with_cleanup(&state, &session_id).await;
    match deleted {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => crate::server::error_response(StatusCode::NOT_FOUND, "Session not found"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

#[derive(Debug, Deserialize)]
struct LibraryItemsQuery {
    version: u32,
}

fn library_transcript_revision(
    store: &StateStore,
    session_id: &SessionId,
) -> HermesResult<Option<(SessionId, String)>> {
    let Some((session, _continued)) = store.get_session_with_continuation_snapshot(session_id)?
    else {
        return Ok(None);
    };
    let target = session.id;
    let messages = store
        .load_display_history_page_bounded(
            &target,
            None,
            0,
            usize::MAX,
            crate::server::SESSION_HISTORY_MAX_BYTES,
        )?
        .messages;
    let rows = messages
        .iter()
        .map(|message| {
            serde_json::to_value(message).map_err(|error| {
                HermesError::Storage(format!("could not serialize transcript: {error}"))
            })
        })
        .collect::<HermesResult<Vec<_>>>()?;
    let revision = crate::session_routes_and_sse::library_items_revision(&rows);
    Ok(Some((target, revision)))
}

async fn get_library_items(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    Query(query): Query<LibraryItemsQuery>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    let Some(home) = state.write_guard_home() else {
        return crate::server::error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Profile home is unavailable",
        );
    };
    let store = Arc::clone(&state.store);
    let result = crate::server::run_blocking_storage(&state.storage_permits, move || {
        let Some((target, revision)) = library_transcript_revision(&store, &session_id)? else {
            return Ok(None);
        };
        let entry = crate::session_routes_and_sse::read_library_items_entry(
            &home,
            target.as_str(),
            query.version,
            &revision,
        );
        Ok(Some(
            crate::session_routes_and_sse::library_items_get_payload(entry.as_ref(), &revision),
        ))
    })
    .await;
    match result {
        Ok(Some(payload)) => Json(payload).into_response(),
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Session not found"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn put_library_items(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    if body.len() > crate::session_routes_and_sse::MAX_LIBRARY_ITEMS_ENTRY_BYTES {
        return crate::server::error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Library items entry exceeds 4 MiB",
        );
    }
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    let Ok(entry) =
        serde_json::from_slice::<crate::session_routes_and_sse::LibraryItemsEntry>(&body)
    else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    let Some(home) = state.write_guard_home() else {
        return crate::server::error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Profile home is unavailable",
        );
    };
    let store = Arc::clone(&state.store);
    let result = crate::server::run_blocking_storage(&state.storage_permits, move || {
        let Some((target, revision)) = library_transcript_revision(&store, &session_id)? else {
            return Ok(None);
        };
        Ok(Some(crate::session_routes_and_sse::store_library_items(
            &home,
            target.as_str(),
            &entry,
            &revision,
        )))
    })
    .await;
    match result {
        Ok(Some(Ok(payload))) => Json(payload).into_response(),
        Ok(Some(Err(crate::session_routes_and_sse::LibraryItemsWriteError::RevisionConflict))) => {
            crate::server::error_response(
                StatusCode::CONFLICT,
                "The chat changed since it was read",
            )
        }
        Ok(Some(Err(crate::session_routes_and_sse::LibraryItemsWriteError::EntryTooLarge))) => {
            crate::server::error_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Library items entry exceeds 4 MiB",
            )
        }
        Ok(Some(Err(crate::session_routes_and_sse::LibraryItemsWriteError::Invalid(_)))) => {
            crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid Library items entry")
        }
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Session not found"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn session_messages(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    Query(query): Query<LimitQuery>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    let limit = match parse_limit(&query, DEFAULT_MESSAGE_LIMIT, MAX_MESSAGE_LIMIT) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let messages = crate::server::run_blocking_storage(&state.storage_permits, move || {
        load_session_messages_page(&store, &session_id, limit)
    })
    .await;
    match messages {
        Ok(Some(mut messages)) => {
            for message in &mut messages {
                redact_message(message, gateway_secrets, profile_secrets);
            }
            Json(MessagesResponse {
                messages: messages.iter().map(GatewayMessage::from).collect(),
            })
            .into_response()
        }
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Session not found"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

fn load_session_messages_page(
    store: &StateStore,
    session_id: &SessionId,
    limit: usize,
) -> hermes_core::HermesResult<Option<Vec<Message>>> {
    if store.get_session(session_id)?.is_none() {
        return Ok(None);
    }
    // The dashboard renders the display projection: taken-back identities and
    // producer bookkeeping never take a display slot.
    let page = store.load_display_history_page_bounded(
        session_id,
        None,
        0,
        limit,
        crate::server::SESSION_HISTORY_MAX_BYTES,
    )?;
    Ok(Some(page.messages))
}

async fn fork_session(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let source_id = match parse_session_id(&id) {
        Ok(source_id) => source_id,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let title = if body.is_empty() {
        None
    } else {
        match serde_json::from_slice::<ForkRequest>(&body) {
            Ok(request) => request.title,
            Err(_) => {
                return crate::server::error_response(
                    StatusCode::BAD_REQUEST,
                    "Invalid JSON request body",
                );
            }
        }
    };
    if let Some(title) = title.as_deref()
        && let Err(response) = validate_fork_title(title)
    {
        return response;
    }
    let agent = Arc::clone(&state.agent);
    let store = Arc::clone(&state.store);
    let forked = crate::server::run_blocking_storage(&state.storage_permits, move || {
        agent.fork_session(store.as_ref(), &source_id, title.as_deref())
    })
    .await;
    match forked {
        Ok(mut session) => {
            normalize_session_turn_started_at(&state, &mut session, now_epoch_seconds());
            redact_session_metadata(&mut session, gateway_secrets, profile_secrets);
            (StatusCode::CREATED, Json(json!({ "session": session }))).into_response()
        }
        Err(HermesError::NotFound(_)) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Session not found")
        }
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn list_jobs(State(state): State<Arc<RuntimeState>>) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let store = Arc::clone(&state.store);
    let jobs =
        crate::server::run_blocking_storage(&state.storage_permits, move || store.list_cron_jobs())
            .await;
    // Scheduler metadata is an optional annotation: an unreadable config or
    // heartbeat must never replace the job records that were already loaded.
    match jobs {
        Ok(jobs) => {
            let (heartbeat_age, external_scheduler, ticker_error) =
                cron_scheduler_annotations(&state);
            let jobs = jobs
                .into_iter()
                .take(MAX_JOB_LIST_LIMIT)
                .map(|mut job| {
                    redact_cron_job(&mut job, gateway_secrets, profile_secrets);
                    annotated_cron_job(
                        &job,
                        heartbeat_age,
                        external_scheduler,
                        ticker_error.as_deref(),
                    )
                })
                .collect();
            Json(JobsResponse { jobs }).into_response()
        }
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn create_job(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<CreateJobRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    let CreateJobRequest {
        name,
        schedule,
        prompt,
        platform,
        target,
    } = request;
    let platform = platform.unwrap_or_else(|| "cli".to_owned());
    if let Err(response) =
        validate_create_job_fields(&name, &schedule, &prompt, &platform, target.as_deref())
    {
        return response;
    }
    let cron = Arc::clone(&state.cron);
    let created = crate::server::run_blocking_storage(&state.storage_permits, move || {
        cron.create_job(&name, &schedule, &prompt, &platform, target)
    })
    .await;
    match created {
        Ok(mut job) => {
            redact_cron_job(&mut job, gateway_secrets, profile_secrets);
            let (heartbeat_age, external_scheduler, ticker_error) =
                cron_scheduler_annotations(&state);
            (
                StatusCode::CREATED,
                Json(JobResponse {
                    job: annotated_cron_job(
                        &job,
                        heartbeat_age,
                        external_scheduler,
                        ticker_error.as_deref(),
                    ),
                }),
            )
                .into_response()
        }
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn delete_job(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    if let Err(response) = validate_job_id(&id) {
        return response;
    }
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    // Two profiles can hold the same id (a copied profile), so the delete is
    // resolved inside exactly this profile's own store: a repeated delete
    // must find the job gone here, never in another profile's copy.
    let profile = crate::session_commands::active_profile(&state);
    let store = Arc::clone(&state.store);
    let job_id = id.clone();
    let owning_profile = crate::server::run_blocking_storage(&state.storage_permits, move || {
        let jobs = store.list_cron_jobs()?;
        // Every row of this store belongs to the running profile.
        let identities = jobs
            .iter()
            .map(|job| crate::session_runtime_contract::CronJobIdentity {
                profile: profile.clone(),
                id: job.id.clone(),
            })
            .collect::<Vec<_>>();
        crate::session_runtime_contract::exact_cron_job_profile(
            &job_id,
            Some(&profile),
            &identities,
        )
        .map_err(|_| HermesError::NotFound(format!("cron job {job_id}")))
    })
    .await;
    if owning_profile.is_err() {
        return crate::server::error_response(StatusCode::NOT_FOUND, "Job not found");
    }
    let cron = Arc::clone(&state.cron);
    let deleted =
        crate::server::run_blocking_storage(&state.storage_permits, move || cron.delete_job(&id))
            .await;
    match deleted {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => crate::server::error_response(StatusCode::NOT_FOUND, "Job not found"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn job_runs(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    Query(query): Query<LimitQuery>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    if let Err(response) = validate_job_id(&id) {
        return response;
    }
    let limit = match parse_limit(&query, DEFAULT_JOB_RUN_LIMIT, MAX_JOB_RUN_LIMIT) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let runs = crate::server::run_blocking_storage(&state.storage_permits, move || {
        if store.get_cron_job(&id)?.is_none() {
            return Ok(None);
        }
        store.list_cron_runs(&id, limit).map(Some)
    })
    .await;
    match runs {
        Ok(Some(mut runs)) => {
            for run in &mut runs {
                run.summary = redact_cleaned_text(&run.summary, gateway_secrets, profile_secrets);
            }
            Json(JobRunsResponse { runs }).into_response()
        }
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Job not found"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn list_memory(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<MemoryQuery>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let scope = match query.scope.as_deref() {
        Some(raw) => match parse_memory_scope(raw) {
            Some(scope) => Some(scope),
            None => {
                return crate::server::error_response(
                    StatusCode::BAD_REQUEST,
                    "Invalid memory scope",
                );
            }
        },
        None => None,
    };
    let limit = match parse_limit_value(
        query.limit.as_deref(),
        DEFAULT_MEMORY_LIMIT,
        MAX_MEMORY_LIMIT,
    ) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let home_root = state.write_guard_home();
    let store = Arc::clone(&state.store);
    let memories = crate::server::run_blocking_storage(&state.storage_permits, move || {
        if !store.memory_enabled() {
            return Ok(None);
        }
        let memories =
            store.list_memory_bounded(scope, limit, crate::server::SESSION_HISTORY_MAX_BYTES)?;
        let pending_count = home_root
            .as_deref()
            .map_or(0, hermes_tools::pending_memory_count);
        Ok(Some((memories, pending_count)))
    })
    .await;
    let memory_provider_notice = state.hermes_home.as_deref().and_then(|home| {
        hermes_ecosystem::plugin_inventory_and_profile_env::memory_provider_state(
            &home.join("config.yaml"),
            home,
        )
        .and_then(|provider| provider.notice())
    });
    match memories {
        Ok(Some((mut memories, pending_count))) => {
            for memory in &mut memories {
                redact_memory_entry(memory, gateway_secrets, profile_secrets);
            }
            Json(MemoryListResponse {
                memories,
                pending_count,
                memory_provider_notice,
            })
            .into_response()
        }
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Memory is disabled"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

/// Answer a memory provider read only for the dashboard's own page.
///
/// The own-page guard in [`dashboard_auth`] refuses a cross-site read before
/// this handler runs. The Rust port has no memory provider plugin surface, so
/// the read itself is not implemented and answers 404.
async fn memory_provider_read() -> Response {
    crate::server::error_response(
        StatusCode::NOT_FOUND,
        "memory provider reads are not available in this build",
    )
}

async fn search_memory(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<MemorySearchQuery>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let Some(raw_query) = query.q.as_deref() else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid search query");
    };
    let search_query = match validate_memory_search_query(raw_query) {
        Ok(search_query) => search_query,
        Err(response) => return response,
    };
    let scope = match query.scope.as_deref() {
        Some(raw) => match parse_memory_scope(raw) {
            Some(scope) => Some(scope),
            None => {
                return crate::server::error_response(
                    StatusCode::BAD_REQUEST,
                    "Invalid memory scope",
                );
            }
        },
        None => None,
    };
    let limit = match parse_limit_value(
        query.limit.as_deref(),
        DEFAULT_MEMORY_LIMIT,
        MAX_MEMORY_LIMIT,
    ) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let fetch_limit = if scope.is_some() {
        MAX_MEMORY_LIMIT
    } else {
        limit
    };
    let store = Arc::clone(&state.store);
    let entries = crate::server::run_blocking_storage(&state.storage_permits, move || {
        if !store.memory_enabled() {
            return Ok(None);
        }
        let mut entries = store.search_memory(&search_query, fetch_limit)?;
        if let Some(scope) = scope {
            entries.retain(|entry| entry.scope == scope);
        }
        entries.truncate(limit);
        let mut bounded = Vec::new();
        let mut used_bytes = 0_usize;
        for entry in entries {
            let entry_bytes = approx_memory_bytes(&entry);
            if used_bytes.saturating_add(entry_bytes) > crate::server::SESSION_HISTORY_MAX_BYTES {
                break;
            }
            used_bytes = used_bytes.saturating_add(entry_bytes);
            bounded.push(entry);
        }
        Ok(Some(bounded))
    })
    .await;
    match entries {
        Ok(Some(mut entries)) => {
            for entry in &mut entries {
                redact_memory_entry(entry, gateway_secrets, profile_secrets);
            }
            let count = entries.len();
            Json(MemorySearchResponse { entries, count }).into_response()
        }
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Memory is disabled"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn upsert_memory(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<UpsertMemoryRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    let UpsertMemoryRequest {
        scope: raw_scope,
        key: raw_key,
        content,
        tags,
    } = request;
    let Some(scope) = parse_memory_scope(&raw_scope) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid memory scope");
    };
    let key = match validate_memory_key(&raw_key) {
        Ok(key) => key,
        Err(response) => return response,
    };
    if content.len() > MAX_MEMORY_CONTENT_BYTES
        || content.chars().any(|character| {
            (character.is_control() && character != '\n' && character != '\t')
                || is_forbidden_memory_char(character)
        })
    {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid memory content");
    }
    let tags = match validate_memory_tags(tags.unwrap_or_default()) {
        Ok(tags) => tags,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let saved = crate::server::run_blocking_storage(&state.storage_permits, move || {
        if !store.memory_enabled() {
            return Ok(None);
        }
        store
            .upsert_memory_bounded(scope, &key, &content, &tags, store.memory_max_entries())
            .map(Some)
    })
    .await;
    match saved {
        Ok(Some(mut memory)) => {
            redact_memory_entry(&mut memory, gateway_secrets, profile_secrets);
            Json(MemoryResponse { memory }).into_response()
        }
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Memory is disabled"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn delete_memory(
    State(state): State<Arc<RuntimeState>>,
    AxumPath((raw_scope, raw_key)): AxumPath<(String, String)>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let Some(scope) = parse_memory_scope(&raw_scope) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid memory scope");
    };
    let key = match validate_memory_key(&raw_key) {
        Ok(key) => key,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let store = Arc::clone(&state.store);
    let deleted = crate::server::run_blocking_storage(&state.storage_permits, move || {
        if !store.memory_enabled() {
            return Ok(None);
        }
        store.delete_memory(scope, &key).map(Some)
    })
    .await;
    match deleted {
        Ok(Some(true)) => StatusCode::NO_CONTENT.into_response(),
        Ok(Some(false)) => crate::server::error_response(StatusCode::NOT_FOUND, "Memory not found"),
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Memory is disabled"),
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

fn normalize_pending_write_approval(value: &Value) -> bool {
    match value {
        Value::Bool(flag) => *flag,
        Value::String(text) => matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "on" | "true" | "yes" | "1" | "approve" | "enabled"
        ),
        _ => false,
    }
}

fn write_approval_from_config(config: &HermesConfig) -> bool {
    if let Some(value) = config
        .upstream
        .get("memory")
        .and_then(|section| section.get("write_approval"))
    {
        return normalize_pending_write_approval(value);
    }
    config.memory.write_approval
}

fn pending_memory_write_approval(state: &RuntimeState, home_root: &Path) -> bool {
    if let Some(config) = state.agent.hermes_config() {
        return write_approval_from_config(config);
    }
    let config_path = match state.agent.hermes_home() {
        Some(home) => home.config_file(),
        None => home_root.join("config.yaml"),
    };
    HermesConfig::load(&config_path).is_ok_and(|config| write_approval_from_config(&config))
}

fn parse_pending_memory_action_body(
    headers: &HeaderMap,
    body: &Bytes,
) -> Result<Option<PendingMemoryActionBody>, Response> {
    if body.is_empty() {
        return Ok(None);
    }
    if !crate::server::has_json_content_type(headers) {
        return Err(crate::server::error_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
        ));
    }
    serde_json::from_slice::<Option<PendingMemoryActionBody>>(body).map_err(|_| {
        crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body")
    })
}

fn validate_pending_memory_target(raw: &str) -> Result<String, Response> {
    if raw.eq_ignore_ascii_case("all") {
        return Ok("all".to_owned());
    }
    if hermes_tools::is_valid_pending_memory_id(raw) {
        Ok(raw.to_owned())
    } else {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid pending memory write id",
        ))
    }
}

fn selected_pending_memory_ids(
    target: &str,
    body: Option<PendingMemoryActionBody>,
) -> Result<Option<Vec<String>>, Response> {
    if target != "all" {
        return Ok(None);
    }
    let Some(ids) = body.and_then(|body| body.ids) else {
        return Ok(None);
    };
    let mut selected: Vec<String> = Vec::new();
    for pending_id in ids {
        if !hermes_tools::is_valid_pending_memory_id(&pending_id) {
            return Err(crate::server::error_response(
                StatusCode::BAD_REQUEST,
                "Invalid pending memory write id",
            ));
        }
        if !selected.contains(&pending_id) {
            selected.push(pending_id);
        }
    }
    Ok(Some(selected))
}

/// Resolve the pending records one review action applies to.
///
/// `all` covers every record currently on disk, or only the reviewed ids when
/// supplied so writes staged after that list stay pending. Each target carries
/// the exact raw bytes read for review so queue cleanup is content-bound.
fn pending_memory_targets(
    home_root: &Path,
    target: &str,
    selected_ids: Option<&[String]>,
) -> Vec<hermes_tools::PendingMemoryRecord> {
    if target == "all" {
        let records = hermes_tools::list_pending_memory_records_with_bytes(home_root);
        if let Some(selected_ids) = selected_ids {
            let mut by_id: BTreeMap<String, hermes_tools::PendingMemoryRecord> = records
                .into_iter()
                .map(|record| (record.id.clone(), record))
                .collect();
            return selected_ids
                .iter()
                .filter_map(|id| by_id.remove(id))
                .collect();
        }
        return records;
    }
    hermes_tools::get_pending_memory_record_with_bytes(home_root, target)
        .into_iter()
        .collect()
}

struct PendingApproveOutcome {
    applied: usize,
    failed: Vec<(String, String)>,
    warnings: Vec<String>,
    remaining: usize,
}

struct PendingDiscardOutcome {
    discarded: usize,
    failed: Vec<(String, String)>,
    remaining: usize,
}

fn pending_failed_json(
    failed: &[(String, String)],
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> Vec<Value> {
    failed
        .iter()
        .map(|(id, error)| {
            json!({
                "id": id,
                "error": redact_cleaned_text(error, gateway_secrets, profile_secrets),
            })
        })
        .collect()
}

async fn list_pending_memory(State(state): State<Arc<RuntimeState>>) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let Some(home_root) = state.write_guard_home() else {
        return (
            StatusCode::OK,
            Json(json!({ "write_approval": false, "items": [] })),
        )
            .into_response();
    };
    let write_approval = pending_memory_write_approval(&state, &home_root);
    let built = crate::server::run_blocking_storage(
        &state.storage_permits,
        move || -> HermesResult<Vec<Value>> {
            let records = hermes_tools::list_pending_memory_records(&home_root);
            if records.is_empty() {
                return Ok(Vec::new());
            }
            let home = HermesHome::new(home_root, DEFAULT_PROFILE)?;
            let mut store = hermes_tools::MemoryStore::from_home(&home);
            store.load_from_disk()?;
            let mut live_cache = BTreeMap::new();
            let mut items = Vec::with_capacity(records.len());
            for record in &records {
                items.push(hermes_tools::build_pending_memory_item(
                    record,
                    &store,
                    &mut live_cache,
                ));
            }
            Ok(items)
        },
    )
    .await;
    match built {
        Ok(mut items) => {
            for item in &mut items {
                redact_json_strings(item, gateway_secrets, profile_secrets);
            }
            (
                StatusCode::OK,
                Json(json!({ "write_approval": write_approval, "items": items })),
            )
                .into_response()
        }
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

#[allow(clippy::too_many_lines)]
async fn approve_pending_memory(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(raw_pending_id): AxumPath<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let target = match validate_pending_memory_target(&raw_pending_id) {
        Ok(target) => target,
        Err(response) => return response,
    };
    let body = match parse_pending_memory_action_body(&headers, &body) {
        Ok(body) => body,
        Err(response) => return response,
    };
    let selected_ids = match selected_pending_memory_ids(&target, body) {
        Ok(selected) => selected,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Some(home_root) = state.write_guard_home() else {
        return crate::server::GatewayWriteRefusal::ManagedStateUnknown.http_response();
    };
    let work_target = target.clone();
    let work_home = home_root;
    let pending_memory_lock = Arc::clone(&state.pending_memory_lock);
    let outcome = crate::server::run_blocking_storage(
        &state.storage_permits,
        move || -> HermesResult<Option<PendingApproveOutcome>> {
            let _guard = pending_memory_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let targets = pending_memory_targets(&work_home, &work_target, selected_ids.as_deref());
            if work_target != "all" && targets.is_empty() {
                return Ok(None);
            }
            let mut applied = 0_usize;
            let mut failed: Vec<(String, String)> = Vec::new();
            let mut warnings: Vec<String> = Vec::new();
            if !targets.is_empty() {
                let home = HermesHome::new(work_home.clone(), DEFAULT_PROFILE)?;
                let mut store = hermes_tools::MemoryStore::from_home(&home);
                match store.load_from_disk() {
                    Ok(()) => {
                        for loaded in &targets {
                            match hermes_tools::apply_pending_memory_record(
                                &mut store,
                                &loaded.record,
                            ) {
                                Ok(_) => {
                                    applied = applied.saturating_add(1);
                                    if !hermes_tools::discard_pending_memory_record_matching(
                                        &work_home,
                                        &loaded.id,
                                        Some(&loaded.raw_bytes),
                                    ) {
                                        let id = loaded.id.as_str();
                                        warnings.push(format!(
                                            "{id}: Memory change was applied, but the pending entry could not be cleared from the queue."
                                        ));
                                    }
                                }
                                Err(message) => failed.push((loaded.id.clone(), message)),
                            }
                        }
                    }
                    Err(error) => {
                        for loaded in &targets {
                            failed.push((
                                loaded.id.clone(),
                                format!("Memory store could not be loaded: {error}"),
                            ));
                        }
                    }
                }
            }
            let remaining = hermes_tools::pending_memory_count(&work_home);
            Ok(Some(PendingApproveOutcome {
                applied,
                failed,
                warnings,
                remaining,
            }))
        },
    )
    .await;
    let outcome = match outcome {
        Ok(Some(outcome)) => outcome,
        Ok(None) => {
            return crate::server::error_response(
                StatusCode::NOT_FOUND,
                format!("No pending memory write with id '{target}'."),
            );
        }
        Err(error) => return store_failure(&error, gateway_secrets, profile_secrets),
    };
    let ok = outcome.failed.is_empty();
    let failed = pending_failed_json(&outcome.failed, gateway_secrets, profile_secrets);
    let warnings: Vec<Value> = outcome
        .warnings
        .iter()
        .map(|warning| {
            json!(redact_cleaned_text(
                warning,
                gateway_secrets,
                profile_secrets
            ))
        })
        .collect();
    (
        StatusCode::OK,
        Json(json!({
            "ok": ok,
            "applied": outcome.applied,
            "failed": failed,
            "warnings": warnings,
            "remaining": outcome.remaining,
        })),
    )
        .into_response()
}

async fn discard_pending_memory(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(raw_pending_id): AxumPath<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    let target = match validate_pending_memory_target(&raw_pending_id) {
        Ok(target) => target,
        Err(response) => return response,
    };
    let body = match parse_pending_memory_action_body(&headers, &body) {
        Ok(body) => body,
        Err(response) => return response,
    };
    let selected_ids = match selected_pending_memory_ids(&target, body) {
        Ok(selected) => selected,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Some(home_root) = state.write_guard_home() else {
        return crate::server::GatewayWriteRefusal::ManagedStateUnknown.http_response();
    };
    let work_target = target.clone();
    let work_home = home_root;
    let pending_memory_lock = Arc::clone(&state.pending_memory_lock);
    let outcome = crate::server::run_blocking_storage(
        &state.storage_permits,
        move || -> HermesResult<Option<PendingDiscardOutcome>> {
            let _guard = pending_memory_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let targets = pending_memory_targets(&work_home, &work_target, selected_ids.as_deref());
            if work_target != "all" && targets.is_empty() {
                return Ok(None);
            }
            let mut discarded = 0_usize;
            let mut failed: Vec<(String, String)> = Vec::new();
            for loaded in &targets {
                if hermes_tools::discard_pending_memory_record_matching(
                    &work_home,
                    &loaded.id,
                    Some(&loaded.raw_bytes),
                ) {
                    discarded = discarded.saturating_add(1);
                } else {
                    failed.push((
                        loaded.id.clone(),
                        "Could not discard pending memory write.".to_owned(),
                    ));
                }
            }
            let remaining = hermes_tools::pending_memory_count(&work_home);
            Ok(Some(PendingDiscardOutcome {
                discarded,
                failed,
                remaining,
            }))
        },
    )
    .await;
    let outcome = match outcome {
        Ok(Some(outcome)) => outcome,
        Ok(None) => {
            return crate::server::error_response(
                StatusCode::NOT_FOUND,
                format!("No pending memory write with id '{target}'."),
            );
        }
        Err(error) => return store_failure(&error, gateway_secrets, profile_secrets),
    };
    let ok = outcome.failed.is_empty();
    let failed = pending_failed_json(&outcome.failed, gateway_secrets, profile_secrets);
    (
        StatusCode::OK,
        Json(json!({
            "ok": ok,
            "discarded": outcome.discarded,
            "failed": failed,
            "remaining": outcome.remaining,
        })),
    )
        .into_response()
}

async fn pairing_status(State(state): State<Arc<RuntimeState>>) -> Response {
    (StatusCode::OK, Json(pairing_summary(&state))).into_response()
}

fn pairing_summary(state: &RuntimeState) -> PairingStatusResponse {
    let guard = match state.pairing.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    PairingStatusResponse {
        tracked_senders: guard.tracked_sender_count(),
        locked: guard.is_locked(),
    }
}

fn platform_runtime_status(
    descriptor: &PlatformDescriptor,
    configured: bool,
    outbound_transport_active: bool,
) -> PlatformRuntimeStatus {
    let mut status = descriptor.default_runtime_status();
    if configured {
        status = status.max(PlatformRuntimeStatus::Configured);
    }
    if outbound_transport_active {
        status = status.max(PlatformRuntimeStatus::Running);
    }
    status
}

fn platform_outbound_transport_label(slug: &str) -> Option<&'static str> {
    match slug {
        "whatsapp" => Some("whatsapp_cloud"),
        "line" => Some("line_messaging"),
        _ => None,
    }
}

async fn list_platforms(State(state): State<Arc<RuntimeState>>) -> Response {
    let outbox = state.platform_outbox.as_ref();
    let active_transports =
        outbox.map_or_else(Vec::new, |outbox| outbox.active_transport_platforms());
    let platforms: Vec<Value> = PlatformRegistry::all()
        .iter()
        .map(|descriptor| {
            let native_loop_active = state.native_loop_mounted(descriptor.slug);
            let outbound_transport_active = native_loop_active
                || outbox.is_some_and(|outbox| outbox.has_transport(descriptor.slug));
            let inbound_ready = state.platform_inbound_configured(descriptor);
            let configured = state.platform_configured(descriptor)
                || descriptor.is_configured_by(|key| {
                    state
                        .secrets()
                        .is_some_and(|secrets| secrets.get(key).is_some())
                });
            let runtime_status =
                platform_runtime_status(descriptor, configured, outbound_transport_active);
            let outbound_transport = if native_loop_active {
                Some(crate::native_loops::NATIVE_LOOP_TRANSPORT)
            } else {
                platform_outbound_transport_label(descriptor.slug)
                    .filter(|_| outbound_transport_active)
            };
            json!({
                "slug": descriptor.slug,
                "platform": descriptor.slug,
                "display_name": descriptor.display_name,
                "webhook_path": descriptor.webhook_path,
                "tier": descriptor.tier,
                "transport_tier": descriptor.tier.as_str(),
                "capabilities": descriptor.capabilities,
                "default_parity_tier": descriptor.default_parity_tier,
                "parity_tier": descriptor.default_parity_tier.as_str(),
                "required_secret_keys": descriptor.required_secret_keys,
                "outbound_config_keys": descriptor.outbound_config_keys,
                "alternate_config_key_sets": descriptor.alternate_config_key_sets(),
                "configured": configured,
                "runtime_status": runtime_status,
                "ready": runtime_status.is_at_least(PlatformRuntimeStatus::Configured),
                "inbound_ready": inbound_ready,
                "outbound_ready": outbound_transport_active,
                "outbound_transport_active": outbound_transport_active,
                "outbound_transport": outbound_transport,
                "native_loop_active": native_loop_active,
            })
        })
        .collect();
    (
        StatusCode::OK,
        Json(json!({
            "count": platforms.len(),
            "platforms": platforms,
            "outbox": {
                "enabled": outbox.is_some(),
                "pending_capacity": MAX_OUTBOX_PENDING,
                "transports": active_transports,
                "whatsapp_cloud": outbox.is_some_and(|outbox| outbox.has_transport("whatsapp")),
                "whatsapp_cloud_active": outbox.is_some_and(|outbox| outbox.has_transport("whatsapp")),
                "line_messaging": outbox.is_some_and(|outbox| outbox.has_transport("line")),
                "line_messaging_active": outbox.is_some_and(|outbox| outbox.has_transport("line")),
            }
        })),
    )
        .into_response()
}

fn platform_outbox_error(
    status: StatusCode,
    code: &'static str,
    message: &'static str,
    retryable: bool,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "code": code,
                "retryable": retryable,
            }
        })),
    )
        .into_response()
}

fn valid_platform_target(value: &str, max_bytes: usize) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty() && trimmed.len() <= max_bytes && !trimmed.chars().any(char::is_control)
}

#[allow(clippy::too_many_lines)]
async fn enqueue_platform_outbox(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<PlatformOutboxRequest>(&body) else {
        return platform_outbox_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "Invalid JSON request body",
            false,
        );
    };
    if request.platform.len() > MAX_PLATFORM_LOOKUP_BYTES {
        return platform_outbox_error(
            StatusCode::BAD_REQUEST,
            "unknown_platform",
            "Unknown platform",
            false,
        );
    }
    let Some(descriptor) = PlatformRegistry::find(&request.platform) else {
        return platform_outbox_error(
            StatusCode::BAD_REQUEST,
            "unknown_platform",
            "Unknown platform",
            false,
        );
    };
    if !valid_platform_target(&request.destination, MAX_PLATFORM_OUTBOX_DESTINATION_BYTES) {
        return platform_outbox_error(
            StatusCode::BAD_REQUEST,
            "invalid_destination",
            "Invalid destination",
            false,
        );
    }
    if request.text.is_empty()
        || request.text.len() > MAX_PLATFORM_OUTBOX_TEXT_BYTES
        || request.text.contains('\0')
    {
        return platform_outbox_error(
            StatusCode::BAD_REQUEST,
            "invalid_text",
            "Invalid message text",
            false,
        );
    }
    if request.reply_token.as_deref().is_some_and(|token| {
        token.trim().is_empty()
            || token.len() > MAX_PLATFORM_OUTBOX_REPLY_TOKEN_BYTES
            || token.chars().any(char::is_control)
    }) {
        return platform_outbox_error(
            StatusCode::BAD_REQUEST,
            "invalid_reply_token",
            "Invalid reply token",
            false,
        );
    }
    if request.thread_id.as_deref().is_some_and(|thread| {
        thread.trim().is_empty()
            || thread.len() > MAX_PLATFORM_OUTBOX_THREAD_BYTES
            || thread.chars().any(char::is_control)
    }) {
        return platform_outbox_error(
            StatusCode::BAD_REQUEST,
            "invalid_thread",
            "Invalid thread identifier",
            false,
        );
    }
    let Some(outbox) = state.platform_outbox.as_ref() else {
        return platform_outbox_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "outbox_unavailable",
            "Platform outbox is not available",
            true,
        );
    };
    if !outbox.has_transport(descriptor.slug) {
        return platform_outbox_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "platform_unconfigured",
            "Platform outbound transport is not configured",
            false,
        );
    }

    let mut message = OutboundPlatformMessage::new(
        descriptor.slug,
        request.destination.trim(),
        request.text.as_str(),
    );
    if let Some(thread_id) = request.thread_id {
        message = message.with_thread_id(thread_id.trim());
    }
    if let Some(reply_token) = request.reply_token {
        message = message.with_reply_token(reply_token.trim());
    }
    let idempotency_key = message.idempotency_key().to_owned();
    match outbox.try_enqueue_configured(message) {
        Ok(_receipt) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "status": "accepted",
                "platform": descriptor.slug,
                "idempotency_key": idempotency_key,
            })),
        )
            .into_response(),
        Err(OutboundEnqueueError::QueueFull) => platform_outbox_error(
            StatusCode::TOO_MANY_REQUESTS,
            "outbox_full",
            "Platform outbox is full",
            true,
        ),
        Err(OutboundEnqueueError::Unconfigured) => platform_outbox_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "platform_unconfigured",
            "Platform outbound transport is not configured",
            false,
        ),
        Err(OutboundEnqueueError::UnknownPlatform) => platform_outbox_error(
            StatusCode::BAD_REQUEST,
            "unknown_platform",
            "Unknown platform",
            false,
        ),
    }
}

async fn pause_job(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    set_job_enabled(state, id, false).await
}

async fn resume_job(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    set_job_enabled(state, id, true).await
}

async fn set_job_enabled(state: Arc<RuntimeState>, id: String, enabled: bool) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    if let Err(response) = validate_job_id(&id) {
        return response;
    }
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let cron = Arc::clone(&state.cron);
    let updated = crate::server::run_blocking_storage(&state.storage_permits, move || {
        cron.set_enabled(&id, enabled)
    })
    .await;
    match updated {
        Ok(job) => {
            let (heartbeat_age, external_scheduler, ticker_error) =
                cron_scheduler_annotations(&state);
            (
                StatusCode::OK,
                Json(json!({
                    "id": job.id,
                    "enabled": job.enabled,
                    "scheduler_heartbeat_age_s": heartbeat_age,
                    "external_scheduler": external_scheduler,
                    "ticker_last_error": ticker_error
                })),
            )
                .into_response()
        }
        Err(HermesError::NotFound(_)) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Job not found")
        }
        Err(error) => store_failure(&error, gateway_secrets, profile_secrets),
    }
}

async fn run_job(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let gateway_secrets = state.secrets();
    let profile_secrets = state.agent.profile_secrets();
    let profile_secrets = profile_secrets.as_deref();
    if let Err(response) = validate_job_id(&id) {
        return response;
    }
    if let Err(response) = enforce_managed_write(&state) {
        return response;
    }
    let Ok(_turn_permit) = Arc::clone(&state.turn_permits).try_acquire_owned() else {
        return crate::server::error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "Too many concurrent requests",
        );
    };
    run_job_now_response(state.cron.as_ref(), &id, gateway_secrets, profile_secrets).await
}

async fn run_job_now_response(
    cron: &hermes_cron::CronScheduler,
    id: &str,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> Response {
    match cron.run_now(id).await {
        Ok(record) => {
            let CronRunRecord {
                id: run_id,
                job_id,
                started_at,
                finished_at,
                status,
                summary,
            } = record;
            let summary = redact_cleaned_text(&summary, gateway_secrets, profile_secrets);
            let diagnostic_run_id = run_id;
            let diagnostic_job_id = job_id.clone();
            (
                StatusCode::OK,
                Json(json!({
                    "run": {
                        "id": run_id,
                        "job_id": job_id,
                        "started_at": started_at,
                        "finished_at": finished_at,
                        "status": status,
                        "summary": summary
                    },
                    "diagnostics": {
                        "executor": "attached",
                        "dispatched": true,
                        "job_id": diagnostic_job_id,
                        "run_id": diagnostic_run_id
                    }
                })),
            )
                .into_response()
        }
        Err(error) => job_run_failure(id, &error, gateway_secrets, profile_secrets),
    }
}

fn job_run_failure(
    id: &str,
    error: &HermesError,
    gateway_secrets: Option<&SecretScope>,
    profile_secrets: Option<&SecretScope>,
) -> Response {
    let sanitized = sanitize_log_error(error, gateway_secrets, profile_secrets);
    tracing::warn!(error = %sanitized, "dashboard manual cron run failed");
    match error {
        HermesError::NotFound(_) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Job not found")
        }
        HermesError::Validation(_) => {
            crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid request")
        }
        HermesError::Tool(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "error": "Cron scheduler executor is unavailable",
                "code": "cron_executor_unattached",
                "diagnostics": {
                    "executor": "unattached",
                    "dispatched": false,
                    "job_id": id
                }
            })),
        )
            .into_response(),
        HermesError::Conflict(_) => crate::server::error_response(StatusCode::CONFLICT, "Conflict"),
        HermesError::Timeout(_) => crate::server::error_response(
            StatusCode::GATEWAY_TIMEOUT,
            "Cron job execution timed out",
        ),
        _ => store_failure(error, gateway_secrets, profile_secrets),
    }
}

/// Authenticated dashboard files API.
///
/// Every route resolves one authoritative `(workspace_root, hermes_home)` pair
/// per request, confines every target through [`PathPolicy`], and re-checks it
/// through [`OutboundSafetyPolicy`] so credential stores, sensitive home
/// directories, and protected filenames stay unreachable even inside the
/// workspace. All filesystem work runs on the blocking pool under the shared
/// storage permits.
#[cfg(unix)]
mod files_api {
    use std::collections::HashSet;
    use std::ffi::OsStr;
    use std::io::ErrorKind;
    use std::path::{Component, Path, PathBuf};
    use std::sync::Arc;

    use axum::body::Bytes;
    use axum::extract::{Query, State};
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use base64::Engine;
    use hermes_core::{HermesError, SecretScope};
    use hermes_security::{
        OutboundPathDenial, OutboundSafetyPolicy, OutboundUploadScanner, PathPolicy,
        UploadScanOutcome,
    };
    use serde::{Deserialize, Serialize};
    use serde_json::{Value, json};

    use super::{
        DASHBOARD_FILES_MAX_BYTES, DASHBOARD_FILES_MAX_ENTRIES, DASHBOARD_FILES_MAX_PATH_BYTES,
        DASHBOARD_FILES_MAX_PROFILES, check_managed_write_allowed, normalize_scan_bytes,
        normalized_secret_scope,
    };
    use crate::server::{RuntimeState, run_blocking_storage};

    /// Maximum accepted upload media-type length in bytes.
    const MAX_MEDIA_TYPE_BYTES: usize = 128;

    /// Register every JSON-bodied files route except `POST /api/files/upload`.
    pub(super) fn files_routes() -> Router<Arc<RuntimeState>> {
        Router::new()
            .route("/api/files", get(list_files).delete(delete_entry))
            .route("/api/files/read", get(read_file))
            .route("/api/files/mkdir", post(make_directory))
    }

    /// Register file and prompt attachment uploads, which need their own body limit.
    pub(super) fn upload_routes() -> Router<Arc<RuntimeState>> {
        Router::new()
            .route("/api/files/upload", post(upload_file))
            .route("/api/files/attach", post(attach_file))
    }

    /// Scan normalized bytes and fail closed on every rejection reason.
    ///
    /// The normalized buffer can never be larger than the already bounded
    /// payload, so any unexpected scanner error is a contract violation and
    /// must not let the file through.
    fn scan_normalized_payload(
        scanner: &OutboundUploadScanner<'_>,
        normalized: &[u8],
        scope: Option<&SecretScope>,
    ) -> Result<(), FilesFailure> {
        match scanner.scan_bytes_with_scope(normalized, scope) {
            Ok(()) => Ok(()),
            Err("private_key_material" | "scoped_secret_match" | "redactor_secret_match") => {
                Err(FilesFailure::Forbidden)
            }
            Err(_) => Err(FilesFailure::Internal),
        }
    }

    /// Neutral, path-redacted failure returned by every files handler.
    enum FilesFailure {
        Missing,
        Invalid(&'static str),
        Forbidden,
        Conflict(&'static str),
        TooLarge,
        Unavailable,
        Status(StatusCode, &'static str),
        Internal,
    }

    impl FilesFailure {
        fn into_response(self) -> Response {
            match self {
                Self::Missing => crate::server::error_response(
                    StatusCode::NOT_FOUND,
                    "File or directory not found",
                ),
                Self::Invalid(message) => {
                    crate::server::error_response(StatusCode::BAD_REQUEST, message)
                }
                Self::Forbidden => {
                    crate::server::error_response(StatusCode::FORBIDDEN, "Forbidden")
                }
                Self::Conflict(message) => {
                    crate::server::error_response(StatusCode::CONFLICT, message)
                }
                Self::TooLarge => crate::server::error_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "File exceeds the maximum allowed size",
                ),
                Self::Unavailable => crate::server::error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "File operations are unavailable",
                ),
                Self::Status(status, message) => crate::server::error_response(status, message),
                Self::Internal => crate::server::error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Internal error",
                ),
            }
        }
    }

    /// Authoritative filesystem context for one request.
    struct FilesContext {
        policy: PathPolicy,
        outbound: OutboundSafetyPolicy,
        root: PathBuf,
    }

    #[derive(Debug, Default, Deserialize)]
    struct FilesQuery {
        path: Option<String>,
    }

    #[derive(Debug, Deserialize)]
    struct UploadFileRequest {
        path: String,
        data_url: String,
        #[serde(default = "default_overwrite")]
        overwrite: bool,
    }

    #[derive(Debug, Deserialize)]
    struct AttachFileRequest {
        path: Option<String>,
        name: Option<String>,
        data_url: String,
        #[serde(default)]
        staged: bool,
    }

    #[derive(Debug, Deserialize)]
    struct MkdirRequest {
        path: String,
    }

    #[derive(Debug, Deserialize)]
    struct DeleteEntryRequest {
        path: String,
        #[serde(default)]
        recursive: bool,
    }

    #[derive(Debug, Serialize)]
    struct FilesEntry {
        name: String,
        path: String,
        is_directory: bool,
        size: u64,
    }

    #[derive(Debug, Serialize)]
    struct FilesListing {
        path: String,
        parent: Option<String>,
        entries: Vec<FilesEntry>,
        truncated: bool,
    }

    #[derive(Debug, Serialize)]
    struct FileContent {
        name: String,
        path: String,
        size: u64,
        mime_type: &'static str,
        data_url: String,
    }

    fn default_overwrite() -> bool {
        true
    }

    /// `GET /api/files` - list one workspace directory.
    async fn list_files(
        State(state): State<Arc<RuntimeState>>,
        Query(query): Query<FilesQuery>,
    ) -> Response {
        match list_files_inner(state.as_ref(), query).await {
            Ok(listing) => (StatusCode::OK, Json(listing)).into_response(),
            Err(failure) => failure.into_response(),
        }
    }

    async fn list_files_inner(
        state: &RuntimeState,
        query: FilesQuery,
    ) -> Result<FilesListing, FilesFailure> {
        let context = files_context(state).await?;
        let relative = request_path(query.path.as_deref())?;
        let requested = display_path(&relative);
        let parent = if relative.as_os_str().is_empty() {
            None
        } else {
            Some(display_path(
                relative.parent().unwrap_or_else(|| Path::new("")),
            ))
        };
        let root = context.root.clone();
        let target = if relative.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            relative
        };
        run_blocking_files(&state.storage_permits, move || {
            let (dir_fd, resolved) = context.policy.open_dir(&target).map_err(map_open_error)?;
            let (entries, truncated) =
                PathPolicy::read_dir_entries_in_dir_bounded(&dir_fd, DASHBOARD_FILES_MAX_ENTRIES)
                    .map_err(|_| FilesFailure::Internal)?;
            let listing_scope = context.outbound.prepare_listing_scope(&resolved).ok();
            let mut listing = Vec::with_capacity(entries.len());
            for entry in entries {
                let Some(name) = entry.name().to_str() else {
                    continue;
                };
                let child = resolved.join(entry.name());
                let is_regular_or_dir = entry.is_regular_file() || entry.is_dir();
                if listing_scope.as_ref().is_none_or(|scope| {
                    scope.check_listed_entry(&child, is_regular_or_dir).is_err()
                }) {
                    continue;
                }
                let child_relative = child
                    .strip_prefix(&root)
                    .map_err(|_| FilesFailure::Internal)?;
                let size = if entry.is_dir() { 0 } else { entry.byte_len() };
                listing.push(FilesEntry {
                    name: name.to_owned(),
                    path: display_path(child_relative),
                    is_directory: entry.is_dir(),
                    size,
                });
            }
            listing.sort_by(|left, right| {
                right
                    .is_directory
                    .cmp(&left.is_directory)
                    .then_with(|| left.name.to_lowercase().cmp(&right.name.to_lowercase()))
                    .then_with(|| left.name.cmp(&right.name))
            });
            Ok(FilesListing {
                path: requested,
                parent,
                entries: listing,
                truncated,
            })
        })
        .await
    }

    /// `GET /api/files/read` - read one workspace file as a base64 data URL.
    async fn read_file(
        State(state): State<Arc<RuntimeState>>,
        Query(query): Query<FilesQuery>,
    ) -> Response {
        match read_file_inner(state.as_ref(), query).await {
            Ok(content) => (StatusCode::OK, Json(content)).into_response(),
            Err(failure) => failure.into_response(),
        }
    }

    async fn read_file_inner(
        state: &RuntimeState,
        query: FilesQuery,
    ) -> Result<FileContent, FilesFailure> {
        let context = files_context(state).await?;
        let relative = request_path(query.path.as_deref())?;
        let Some(name) = relative.file_name().and_then(OsStr::to_str) else {
            return Err(FilesFailure::Invalid("Path must name a file"));
        };
        let name = name.to_owned();
        let displayed = display_path(&relative);
        let secrets = Arc::clone(&state.redaction_secrets);
        let profile_secrets = state.agent.profile_secrets();
        run_blocking_files(&state.storage_permits, move || {
            let target = context.root.join(&relative);
            let metadata = std::fs::symlink_metadata(&target).map_err(|error| {
                if error.kind() == ErrorKind::NotFound {
                    FilesFailure::Missing
                } else {
                    FilesFailure::Internal
                }
            })?;
            if metadata.file_type().is_symlink() {
                return Err(FilesFailure::Forbidden);
            }
            if metadata.is_dir() {
                return Err(FilesFailure::Invalid("Path is a directory"));
            }
            if !metadata.is_file() {
                return Err(FilesFailure::Invalid("Path is not a regular file"));
            }
            // Pin the workspace-confined descriptor first; every byte below is
            // read from this exact handle, never from a re-resolved pathname.
            let (file, canonical_path) = context
                .policy
                .open_read_resolved(&relative)
                .map_err(map_open_error)?;
            if !canonical_path.starts_with(context.policy.root()) {
                return Err(FilesFailure::Forbidden);
            }
            context
                .outbound
                .check_read_path(&target)
                .map_err(|_| FilesFailure::Forbidden)?;
            context
                .outbound
                .check_outbound_upload(&target)
                .map_err(|_| FilesFailure::Forbidden)?;
            context
                .outbound
                .check_read_path(&canonical_path)
                .map_err(|_| FilesFailure::Forbidden)?;
            let scanner = OutboundUploadScanner::with_max_bytes(
                &context.outbound,
                Some(secrets.as_ref()),
                DASHBOARD_FILES_MAX_BYTES,
            )
            .map_err(|_| FilesFailure::Internal)?;
            let payload = match scanner.scan_and_read_pinned_file(&target, &canonical_path, &file) {
                Ok(payload) => payload,
                Err(UploadScanOutcome::BlockedPath(denial)) => {
                    return Err(map_denial(denial));
                }
                Err(UploadScanOutcome::BlockedSecretContent { .. }) => {
                    return Err(FilesFailure::Forbidden);
                }
                Err(UploadScanOutcome::FileTooLarge { .. }) => {
                    return Err(FilesFailure::TooLarge);
                }
                // `scan_and_read_pinned_file` reports a clean scan as
                // `Ok`, so `Clean` reaching the error channel is a broken
                // scanner contract. Refuse instead of serving unverified
                // bytes.
                Err(UploadScanOutcome::Clean { .. }) => return Err(FilesFailure::Internal),
            };
            if let Some(profile_scope) = profile_secrets.as_deref() {
                match scanner.scan_bytes_with_scope(&payload.bytes, Some(profile_scope)) {
                    Ok(()) => {}
                    Err("payload_too_large") => return Err(FilesFailure::TooLarge),
                    Err(_) => return Err(FilesFailure::Forbidden),
                }
            }
            // Invisible formatting characters can split a configured secret
            // across otherwise harmless UTF-8 bytes. Scan normalized bytes
            // that are never longer than the original bounded payload against
            // both the configured scopes and scopes whose values were cleaned
            // the same way. Benign files keep their exact bytes.
            let normalized = normalize_scan_bytes(&payload.bytes);
            for scope in [Some(secrets.as_ref()), profile_secrets.as_deref()] {
                scan_normalized_payload(&scanner, &normalized, scope)?;
                if let Some(cleaned_scope) = normalized_secret_scope(scope) {
                    scan_normalized_payload(&scanner, &normalized, Some(&cleaned_scope))?;
                }
            }
            let mime_type = sniff_mime_type(&payload.bytes);
            let data_url = format!(
                "data:{mime_type};base64,{}",
                base64::engine::general_purpose::STANDARD.encode(&payload.bytes)
            );
            Ok(FileContent {
                name,
                path: displayed,
                size: u64::try_from(payload.bytes.len()).unwrap_or(u64::MAX),
                mime_type,
                data_url,
            })
        })
        .await
    }

    /// `POST /api/files/upload` - write one base64 data URL into the workspace.
    async fn upload_file(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
        match upload_file_inner(state.as_ref(), &body).await {
            Ok(response) => (StatusCode::OK, Json(response)).into_response(),
            Err(failure) => failure.into_response(),
        }
    }

    async fn upload_file_inner(state: &RuntimeState, body: &Bytes) -> Result<Value, FilesFailure> {
        let request: UploadFileRequest = serde_json::from_slice(body)
            .map_err(|_| FilesFailure::Invalid("Request body must be a JSON object"))?;
        let context = files_context(state).await?;
        let relative = request_path(Some(&request.path))?;
        if relative.file_name().is_none() {
            return Err(FilesFailure::Invalid("Path must name a file"));
        }
        enforce_files_write_guard(state, &context.root).await?;
        let bytes = decode_data_url(&request.data_url)?;
        let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let displayed = display_path(&relative);
        let overwrite = request.overwrite;
        run_blocking_files(&state.storage_permits, move || {
            let target = context.root.join(&relative);
            context
                .policy
                .check_write(&relative)
                .map_err(map_check_error)?;
            context
                .outbound
                .check_write_path(&target)
                .map_err(|_| FilesFailure::Forbidden)?;
            if overwrite {
                context
                    .policy
                    .write_atomic(&relative, &bytes, true)
                    .map_err(map_write_error)?;
            } else {
                context
                    .policy
                    .write_new_atomic(&relative, &bytes, true)
                    .map_err(map_write_error)?;
            }
            Ok(json!({ "ok": true, "path": displayed, "size": size }))
        })
        .await
    }

    /// `POST /api/files/attach` - stage one inline prompt attachment.
    async fn attach_file(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
        let result = async {
            let request: AttachFileRequest = serde_json::from_slice(&body)
                .map_err(|_| FilesFailure::Invalid("Request body must be a JSON object"))?;
            let context = files_context(state.as_ref()).await?;
            enforce_files_write_guard(state.as_ref(), &context.root).await?;
            let bytes = decode_data_url(&request.data_url)?;
            let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
            run_blocking_files(&state.storage_permits, move || {
                let attachment_root = context.root.join("attachments");
                context
                    .policy
                    .check_write(Path::new("attachments"))
                    .map_err(map_check_error)?;
                context
                    .outbound
                    .check_write_path(&attachment_root)
                    .map_err(|_| FilesFailure::Forbidden)?;
                let staged = crate::prompt_attachments::stage_prompt_attachment(
                    crate::prompt_attachments::PromptAttachment {
                        host_path: request.path.as_deref().map(Path::new),
                        name: request.name.as_deref(),
                        uploaded_bytes: Some(&bytes),
                        staged: request.staged,
                    },
                    &context.root,
                    &attachment_root,
                    u64::try_from(DASHBOARD_FILES_MAX_BYTES).unwrap_or(u64::MAX),
                )
                .map_err(|error| match error {
                    HermesError::Validation(_) => {
                        FilesFailure::Invalid("Attachment could not be staged")
                    }
                    HermesError::Security(_) => FilesFailure::Forbidden,
                    _ => FilesFailure::Internal,
                })?;
                let source = match staged.source {
                    crate::prompt_attachments::PromptAttachmentSource::WorkspaceReference => {
                        "workspace_reference"
                    }
                    crate::prompt_attachments::PromptAttachmentSource::StoredCopy => "stored_copy",
                };
                Ok(json!({
                    "ok": true,
                    "path": staged.path,
                    "source": source,
                    "size": size
                }))
            })
            .await
        }
        .await;
        match result {
            Ok(response) => (StatusCode::OK, Json(response)).into_response(),
            Err(failure) => failure.into_response(),
        }
    }

    /// `POST /api/files/mkdir` - create one workspace directory.
    async fn make_directory(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
        match make_directory_inner(state.as_ref(), &body).await {
            Ok(response) => (StatusCode::OK, Json(response)).into_response(),
            Err(failure) => failure.into_response(),
        }
    }

    async fn make_directory_inner(
        state: &RuntimeState,
        body: &Bytes,
    ) -> Result<Value, FilesFailure> {
        let request: MkdirRequest = serde_json::from_slice(body)
            .map_err(|_| FilesFailure::Invalid("Request body must be a JSON object"))?;
        let context = files_context(state).await?;
        let relative = request_path(Some(&request.path))?;
        if relative.file_name().is_none() {
            return Err(FilesFailure::Invalid("Path must name a directory"));
        }
        enforce_files_write_guard(state, &context.root).await?;
        let displayed = display_path(&relative);
        run_blocking_files(&state.storage_permits, move || {
            let target = context.root.join(&relative);
            context
                .policy
                .check_write(&relative)
                .map_err(map_check_error)?;
            context
                .outbound
                .check_write_path(&target)
                .map_err(|_| FilesFailure::Forbidden)?;
            match std::fs::symlink_metadata(&target) {
                Ok(metadata) if metadata.is_dir() => {
                    return Ok(json!({ "ok": true, "path": displayed }));
                }
                Ok(_) => {
                    return Err(FilesFailure::Conflict(
                        "Path already exists and is not a directory",
                    ));
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Err(_) => return Err(FilesFailure::Internal),
            }
            let (parent_fd, leaf) = context
                .policy
                .ensure_dir_and_open_parent(&relative, true)
                .map_err(map_write_error)?;
            let leaf_name = leaf
                .to_str()
                .ok_or(FilesFailure::Invalid("Path must name a directory"))?;
            match PathPolicy::mkdir_private_at(&parent_fd, leaf_name) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    return Err(FilesFailure::Conflict(
                        "Path already exists and is not a directory",
                    ));
                }
                Err(_) => return Err(FilesFailure::Internal),
            }
            Ok(json!({ "ok": true, "path": displayed }))
        })
        .await
    }

    /// `DELETE /api/files` - remove one workspace file or directory.
    async fn delete_entry(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
        match delete_entry_inner(state.as_ref(), &body).await {
            Ok(response) => (StatusCode::OK, Json(response)).into_response(),
            Err(failure) => failure.into_response(),
        }
    }

    async fn delete_entry_inner(state: &RuntimeState, body: &Bytes) -> Result<Value, FilesFailure> {
        let request: DeleteEntryRequest = serde_json::from_slice(body)
            .map_err(|_| FilesFailure::Invalid("Request body must be a JSON object"))?;
        let context = files_context(state).await?;
        let relative = request_path(Some(&request.path))?;
        if relative.as_os_str().is_empty() {
            return Err(FilesFailure::Invalid(
                "Refusing to remove the workspace root",
            ));
        }
        enforce_files_write_guard(state, &context.root).await?;
        let recursive = request.recursive;
        let displayed = display_path(&relative);
        run_blocking_files(&state.storage_permits, move || {
            let target = context.root.join(&relative);
            context
                .policy
                .check_write(&relative)
                .map_err(map_check_error)?;
            context
                .outbound
                .check_write_path(&target)
                .map_err(|_| FilesFailure::Forbidden)?;
            let metadata = std::fs::symlink_metadata(&target).map_err(|error| {
                if error.kind() == ErrorKind::NotFound {
                    FilesFailure::Missing
                } else {
                    FilesFailure::Internal
                }
            })?;
            if metadata.file_type().is_symlink() {
                return Err(FilesFailure::Forbidden);
            }
            let (parent_fd, file_name) = open_parent(&context.policy, &relative)?;
            if metadata.is_file() {
                PathPolicy::unlink_regular_in_dir(&parent_fd, file_name)
                    .map_err(map_io_delete_error)?;
                return Ok(json!({ "ok": true, "path": displayed }));
            }
            if !metadata.is_dir() {
                return Err(FilesFailure::Invalid(
                    "Path is not a regular file or directory",
                ));
            }
            if recursive {
                context
                    .policy
                    .remove_dir_recursive(&relative)
                    .map_err(map_delete_error)?;
            } else {
                match PathPolicy::remove_empty_dir_in_dir(&parent_fd, file_name) {
                    Ok(true) => {}
                    Ok(false) => return Err(FilesFailure::Missing),
                    Err(error) if error.kind() == ErrorKind::DirectoryNotEmpty => {
                        return Err(FilesFailure::Conflict("Directory is not empty"));
                    }
                    Err(_) => return Err(FilesFailure::Internal),
                }
            }
            Ok(json!({ "ok": true, "path": displayed }))
        })
        .await
    }

    /// Open the pinned parent directory of `relative` and return its final name.
    fn open_parent<'a>(
        policy: &PathPolicy,
        relative: &'a Path,
    ) -> Result<(std::os::fd::OwnedFd, &'a str), FilesFailure> {
        let parent = relative.parent().unwrap_or_else(|| Path::new(""));
        let parent = if parent.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            parent.to_path_buf()
        };
        let (parent_fd, _) = policy.open_dir(&parent).map_err(map_open_error)?;
        let file_name = relative
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or(FilesFailure::Invalid("Path must name an entry"))?;
        Ok((parent_fd, file_name))
    }

    /// Resolve one authoritative files context, failing closed without a root.
    async fn files_context(state: &RuntimeState) -> Result<FilesContext, FilesFailure> {
        let workspace_root = state
            .workspace_root
            .clone()
            .or_else(|| state.agent.workspace_root().map(Path::to_path_buf));
        let Some(workspace_root) = workspace_root else {
            return Err(FilesFailure::Unavailable);
        };
        let hermes_home = state.hermes_home.clone().or_else(|| {
            state
                .agent
                .hermes_home()
                .map(|home| home.root().to_path_buf())
        });
        run_blocking_files(&state.storage_permits, move || {
            build_files_context(&workspace_root, hermes_home.as_deref())
        })
        .await
    }

    fn build_files_context(
        workspace_root: &Path,
        hermes_home: Option<&Path>,
    ) -> Result<FilesContext, FilesFailure> {
        let policy = PathPolicy::new(workspace_root).map_err(|_| FilesFailure::Unavailable)?;
        let root = policy.root().to_path_buf();
        let mut homes = vec![root.clone()];
        if let Some(home) = std::env::var_os("HOME").filter(|value| !value.is_empty()) {
            homes.push(PathBuf::from(home));
        }
        let mut hermes_roots = Vec::new();
        push_unique_root(&mut hermes_roots, root.join(".hermes"));
        if let Some(home) = hermes_home {
            push_unique_root(&mut hermes_roots, home.to_path_buf());
            if let Some(base) = parent_hermes_base_root(home) {
                push_unique_root(&mut hermes_roots, base);
            }
        }
        let discovery_roots = hermes_roots.clone();
        for discovery_root in discovery_roots {
            for profile in discover_direct_profiles(&discovery_root)? {
                push_unique_root(&mut hermes_roots, profile);
            }
        }
        Ok(FilesContext {
            policy,
            outbound: OutboundSafetyPolicy::new(homes, hermes_roots),
            root,
        })
    }

    fn push_unique_root(roots: &mut Vec<PathBuf>, candidate: PathBuf) {
        if !roots.iter().any(|root| root == &candidate) {
            roots.push(candidate);
        }
    }

    /// Return the base Hermes home for a named profile root `<base>/profiles/<name>`.
    fn parent_hermes_base_root(path: &Path) -> Option<PathBuf> {
        let profiles_dir = path.parent()?;
        if profiles_dir.file_name() == Some(OsStr::new("profiles")) {
            profiles_dir.parent().map(Path::to_path_buf)
        } else {
            None
        }
    }

    /// Discover direct sibling profiles beneath one Hermes root, failing closed.
    ///
    /// A missing `profiles/` directory yields an empty list. An unreadable entry,
    /// a dangling `profiles` symlink, any other filesystem error, or more than
    /// [`DASHBOARD_FILES_MAX_PROFILES`] entries refuses the whole request instead
    /// of silently omitting a profile's credential store.
    fn discover_direct_profiles(root: &Path) -> Result<Vec<PathBuf>, FilesFailure> {
        let profiles_dir = root.join("profiles");
        let entries = match std::fs::read_dir(&profiles_dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                match std::fs::symlink_metadata(&profiles_dir) {
                    Err(metadata_error) if metadata_error.kind() == ErrorKind::NotFound => {
                        return Ok(Vec::new());
                    }
                    Ok(_) | Err(_) => return Err(FilesFailure::Unavailable),
                }
            }
            Err(_) => return Err(FilesFailure::Unavailable),
        };
        let mut profiles = vec![profiles_dir];
        let mut count = 0_usize;
        for entry in entries {
            let entry = entry.map_err(|_| FilesFailure::Unavailable)?;
            count = count.saturating_add(1);
            if count > DASHBOARD_FILES_MAX_PROFILES {
                return Err(FilesFailure::Unavailable);
            }
            profiles.push(entry.path());
        }
        Ok(profiles)
    }

    /// Enforce the shared managed/drain write guard for one files mutation.
    async fn enforce_files_write_guard(
        state: &RuntimeState,
        workspace_root: &Path,
    ) -> Result<(), FilesFailure> {
        if let Err(refusal) = state.check_write_allowed() {
            return Err(FilesFailure::Status(
                refusal.status_code(),
                refusal.message(),
            ));
        }
        let hermes_home = state.hermes_home.clone().or_else(|| {
            state
                .agent
                .hermes_home()
                .map(|home| home.root().to_path_buf())
        });
        let workspace_root = workspace_root.to_path_buf();
        let checked = run_blocking_storage(&state.storage_permits, move || {
            let pinned_env_keys = HashSet::new();
            if let Some(hermes_home) = hermes_home.as_deref() {
                return Ok(check_managed_write_allowed(
                    hermes_home,
                    &pinned_env_keys,
                    None,
                ));
            }
            Ok(check_managed_sentinel(&workspace_root.join(".managed")))
        })
        .await;
        match checked {
            Ok(Ok(())) => Ok(()),
            Ok(Err((status, message))) => Err(FilesFailure::Status(status, message)),
            Err(_) => Err(FilesFailure::Internal),
        }
    }

    /// Refuse writes when the workspace carries its own `.managed` sentinel.
    fn check_managed_sentinel(sentinel: &Path) -> Result<(), (StatusCode, &'static str)> {
        match std::fs::symlink_metadata(sentinel) {
            Ok(_) => Err((
                StatusCode::CONFLICT,
                "installation is managed; write refused",
            )),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(_) => Err((StatusCode::CONFLICT, "unable to verify managed lock state")),
        }
    }

    /// Offload one filesystem operation onto the blocking pool under `permits`.
    async fn run_blocking_files<T, F>(
        permits: &Arc<tokio::sync::Semaphore>,
        operation: F,
    ) -> Result<T, FilesFailure>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T, FilesFailure> + Send + 'static,
    {
        let permit = Arc::clone(permits)
            .acquire_owned()
            .await
            .map_err(|_| FilesFailure::Internal)?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            operation()
        })
        .await
        .map_err(|_| FilesFailure::Internal)?
    }

    /// Normalize a request path into a workspace-relative, normalized path.
    ///
    /// A leading `/` denotes the workspace root. Only `Normal` components are
    /// accepted, so `..`, drive prefixes, and embedded control characters are
    /// rejected before any filesystem access.
    fn request_path(raw: Option<&str>) -> Result<PathBuf, FilesFailure> {
        let Some(raw) = raw else {
            return Ok(PathBuf::new());
        };
        if raw.len() > DASHBOARD_FILES_MAX_PATH_BYTES {
            return Err(FilesFailure::Invalid("Path is too long"));
        }
        if raw.chars().any(char::is_control) {
            return Err(FilesFailure::Invalid(
                "Path contains unsupported characters",
            ));
        }
        let candidate = Path::new(raw.trim_start_matches('/'));
        if candidate.as_os_str().is_empty() {
            return Ok(PathBuf::new());
        }
        if candidate
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
        {
            return Err(FilesFailure::Invalid(
                "Path must be a normalized workspace path",
            ));
        }
        Ok(candidate.to_path_buf())
    }

    /// Render a workspace-relative path as a root-anchored JSON path.
    fn display_path(relative: &Path) -> String {
        let mut out = String::from("/");
        for component in relative.components() {
            let Component::Normal(part) = component else {
                continue;
            };
            if out.len() > 1 {
                out.push('/');
            }
            out.push_str(&part.to_string_lossy());
        }
        out
    }

    #[allow(clippy::needless_pass_by_value)]
    fn map_open_error(error: HermesError) -> FilesFailure {
        match &error {
            HermesError::Io(io) if io.kind() == ErrorKind::NotFound => FilesFailure::Missing,
            HermesError::Io(io) if io.kind() == ErrorKind::NotADirectory => {
                FilesFailure::Invalid("Path is not a directory")
            }
            HermesError::Io(_) => FilesFailure::Invalid("Path cannot be opened as a directory"),
            HermesError::Security(_) => FilesFailure::Forbidden,
            _ => FilesFailure::Internal,
        }
    }

    #[allow(clippy::needless_pass_by_value)]
    fn map_check_error(error: HermesError) -> FilesFailure {
        match error {
            HermesError::Security(_) => FilesFailure::Forbidden,
            _ => FilesFailure::Internal,
        }
    }

    #[allow(clippy::needless_pass_by_value)]
    fn map_write_error(error: HermesError) -> FilesFailure {
        match &error {
            HermesError::Io(io) if io.kind() == ErrorKind::AlreadyExists => {
                FilesFailure::Conflict("File already exists")
            }
            HermesError::Security(_) => FilesFailure::Forbidden,
            _ => FilesFailure::Internal,
        }
    }

    #[allow(clippy::needless_pass_by_value)]
    fn map_delete_error(error: HermesError) -> FilesFailure {
        match &error {
            HermesError::Io(io) if io.kind() == ErrorKind::NotFound => FilesFailure::Missing,
            HermesError::Io(io) if io.kind() == ErrorKind::DirectoryNotEmpty => {
                FilesFailure::Conflict("Directory is not empty")
            }
            HermesError::Security(_) => FilesFailure::Forbidden,
            _ => FilesFailure::Internal,
        }
    }

    /// Map a descriptor-relative delete failure reported as a bare OS error.
    fn map_io_delete_error(error: std::io::Error) -> FilesFailure {
        map_delete_error(HermesError::Io(error))
    }

    fn map_denial(denial: OutboundPathDenial) -> FilesFailure {
        match denial {
            OutboundPathDenial::NotRegularFile => {
                FilesFailure::Invalid("Path is not a regular file")
            }
            OutboundPathDenial::IoError | OutboundPathDenial::InvalidPath => FilesFailure::Internal,
            _ => FilesFailure::Forbidden,
        }
    }

    /// Decode a strict `data:<mime>;base64,<payload>` URL with a bounded size.
    fn decode_data_url(data_url: &str) -> Result<Vec<u8>, FilesFailure> {
        let Some(head) = data_url.get(..5) else {
            return Err(FilesFailure::Invalid("Upload must be a base64 data URL"));
        };
        if !head.eq_ignore_ascii_case("data:") {
            return Err(FilesFailure::Invalid("Upload must be a base64 data URL"));
        }
        let Some((header, payload)) = data_url.get(5..).and_then(|rest| rest.split_once(','))
        else {
            return Err(FilesFailure::Invalid("Upload must be a base64 data URL"));
        };
        let Some((media_type, marker)) = header.rsplit_once(';') else {
            return Err(FilesFailure::Invalid("Upload must use base64 encoding"));
        };
        if !marker.eq_ignore_ascii_case("base64") {
            return Err(FilesFailure::Invalid("Upload must use base64 encoding"));
        }
        validate_media_type(media_type)?;
        let encoded = payload.trim();
        let max_encoded = DASHBOARD_FILES_MAX_BYTES.div_ceil(3).saturating_mul(4);
        if encoded.len() > max_encoded {
            return Err(FilesFailure::TooLarge);
        }
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|_| FilesFailure::Invalid("Upload payload is not valid base64"))?;
        if decoded.len() > DASHBOARD_FILES_MAX_BYTES {
            return Err(FilesFailure::TooLarge);
        }
        Ok(decoded)
    }

    /// Reject media types that cannot be embedded verbatim in a `data:` URL.
    fn validate_media_type(media_type: &str) -> Result<(), FilesFailure> {
        let valid = !media_type.is_empty()
            && media_type.len() <= MAX_MEDIA_TYPE_BYTES
            && media_type.bytes().all(|byte| {
                byte.is_ascii_alphanumeric()
                    || matches!(byte, b'/' | b'.' | b'+' | b'-' | b'_' | b' ')
            });
        if valid {
            Ok(())
        } else {
            Err(FilesFailure::Invalid("Upload media type is not acceptable"))
        }
    }

    /// Map the leading magic bytes of one workspace file to a neutral MIME type.
    fn sniff_mime_type(bytes: &[u8]) -> &'static str {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            "image/png"
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            "image/jpeg"
        } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            "image/gif"
        } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
            "image/webp"
        } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE" {
            "audio/wav"
        } else if bytes.starts_with(b"%PDF-") {
            "application/pdf"
        } else if bytes.starts_with(b"OggS") {
            "audio/ogg"
        } else if bytes.starts_with(b"ID3") || bytes.starts_with(&[0xFF, 0xFB]) {
            "audio/mpeg"
        } else if bytes.starts_with(b"fLaC") {
            "audio/flac"
        } else if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
            "audio/mp4"
        } else if !bytes.contains(&0) && std::str::from_utf8(bytes).is_ok() {
            "text/plain"
        } else {
            "application/octet-stream"
        }
    }
}

/// Non-Unix builds cannot provide descriptor-relative, no-follow filesystem
/// operations, so the dashboard files API registers no routes and fails closed.
#[cfg(not(unix))]
mod files_api {
    use std::sync::Arc;

    use axum::Router;

    use crate::server::RuntimeState;

    /// Non-Unix builds expose no JSON-bodied files routes.
    pub(super) fn files_routes() -> Router<Arc<RuntimeState>> {
        Router::new()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, RwLock};

    use async_trait::async_trait;
    use axum::Router;
    use axum::extract::Path as AxumPath;
    use axum::extract::State;
    use axum::http::StatusCode;
    use axum::routing::{get, post};
    use hermes_core::{
        GatewayConfig, HermesResult, Message, SecretScope, SessionId, SessionMetadata, TokenUsage,
        ToolCall,
    };
    use hermes_cron::{CronScheduler, JobDispatchResult, JobExecutor, JobFuture, MissedRunPolicy};
    use hermes_security::{PairingGate, strip_windows_verbatim_drive};
    use hermes_storage::{CronJobRecord, CronRunRecord, StateStore};
    use serde_json::{Map, Value, json};
    use tempfile::{TempDir, tempdir};
    use time::{Duration, OffsetDateTime};
    use tokio::net::TcpListener;
    use tokio::sync::watch;
    use tokio::task::JoinHandle;
    use zeroize::Zeroizing;

    use super::*;
    use crate::server::{
        CompactSummary, EventSender, GatewayAgent, TestRouterOptions, TurnControls, TurnOutput,
        build_router_for_test_with_options,
    };

    struct DashboardAgent;

    #[async_trait]
    impl GatewayAgent for DashboardAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "unused".to_owned(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }
    }

    /// Test backend exposing a real skill registry over a throwaway home.
    struct SkillHubAgent {
        _home_dir: TempDir,
        home: hermes_core::HermesHome,
        skills: Arc<hermes_skills::SkillManager>,
        config: HermesConfig,
    }

    impl SkillHubAgent {
        fn new() -> Self {
            let home_dir = tempdir().unwrap();
            let home = hermes_core::HermesHome::new(home_dir.path(), "default").unwrap();
            home.ensure_layout().unwrap();
            let skills = Arc::new(hermes_skills::SkillManager::new(&home, Vec::new()));
            let mut config = HermesConfig::default();
            // The hub fixture serves its index over loopback HTTP, which the
            // default SSRF policy refuses.
            config.security.allow_private_urls = true;
            config.security.require_https_downloads = false;
            Self {
                _home_dir: home_dir,
                home,
                skills,
                config,
            }
        }
    }

    #[async_trait]
    impl GatewayAgent for SkillHubAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "unused".to_owned(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        fn skill_manager(&self) -> Option<Arc<hermes_skills::SkillManager>> {
            Some(Arc::clone(&self.skills))
        }

        fn hermes_home(&self) -> Option<&hermes_core::HermesHome> {
            Some(&self.home)
        }

        fn hermes_config(&self) -> Option<&HermesConfig> {
            Some(&self.config)
        }
    }

    fn skill_hub_agent() -> SkillHubAgent {
        SkillHubAgent::new()
    }

    /// Serve one Skills Hub index and distinct v1 and v2 bundle bodies.
    async fn serve_hub_index(skill_body_v1: &str, skill_body_v2: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let entry = json!({
            "name": "test-skill",
            "version": "2.0.0",
            "description": "Test skill",
            "source": "git_hub",
            "download_url": format!("{base}/SKILL.md"),
            "sha256": Redactor::sha256_hex(skill_body_v2.as_bytes()),
        });
        let shared = Arc::new((
            json!([entry]),
            skill_body_v1.to_owned(),
            skill_body_v2.to_owned(),
        ));
        let app =
            Router::new()
                .route(
                    "/index.json",
                    get(
                        |State(state): State<Arc<(Value, String, String)>>| async move {
                            axum::Json(state.0.clone())
                        },
                    ),
                )
                .route(
                    "/v1/SKILL.md",
                    get(
                        |State(state): State<Arc<(Value, String, String)>>| async move {
                            state.1.clone()
                        },
                    ),
                )
                .route(
                    "/SKILL.md",
                    get(
                        |State(state): State<Arc<(Value, String, String)>>| async move {
                            state.2.clone()
                        },
                    ),
                )
                .with_state(shared);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        base
    }

    /// A dashboard fixture whose backend exposes the given agent.
    async fn skill_hub_fixture(agent: Arc<dyn GatewayAgent>) -> DashboardFixture {
        let home = tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let session = test_session();
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("dashboard message"))
            .unwrap();
        store.upsert_cron_job(&test_job()).unwrap();
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"dashboard-test-pairing").unwrap(),
        ));
        let (router, _, controls) = build_router_for_test_with_options(
            agent,
            Arc::clone(&pairing),
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new("dashboard-token".to_owned())),
                store: Some(Arc::clone(&store)),
                hermes_home: Some(home.path().to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        DashboardFixture {
            base: format!("http://{address}"),
            session,
            home,
            store,
            controls,
            pairing,
            server,
        }
    }

    #[test]
    fn voice_config_keeps_direct_available_and_reports_gateway_relay_readiness() {
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        assert!(secrets.set("OPENAI_API_KEY", "fixture-key").is_ok());

        let direct = voice_client_config(Some(&config), Some(&secrets), None);
        assert_eq!(direct.tts.mode, "direct");
        assert!(direct.tts.available);
        assert_eq!(direct.tts.relay_available, Some(true));

        config
            .upstream
            .insert("voice".to_owned(), json!({"client_direct": false}));
        let relay = voice_client_config(Some(&config), Some(&secrets), None);
        assert_eq!(relay.tts.mode, "relay");
        assert!(relay.tts.available);
        assert_eq!(relay.tts.relay_available, None);

        let none = SecretScope::in_memory();
        let missing = voice_client_config(Some(&config), Some(&none), None);
        assert_eq!(missing.tts.mode, "relay");
        assert!(!missing.tts.available);
        assert_eq!(missing.tts.relay_available, None);

        let mut profile_secrets = SecretScope::in_memory();
        assert!(profile_secrets.set("OPENAI_API_KEY", "profile-key").is_ok());
        let fallback = voice_client_config(Some(&config), Some(&none), Some(&profile_secrets));
        assert!(fallback.tts.available);
        assert_eq!(fallback.tts.relay_available, None);

        config
            .upstream
            .insert("tts".to_owned(), json!({"provider": "unknown"}));
        let unknown = voice_client_config(Some(&config), Some(&secrets), None);
        assert_eq!(unknown.tts.mode, "relay");
        assert!(!unknown.tts.available);
        assert_eq!(unknown.tts.relay_available, None);
    }

    fn test_session() -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId("dashboard-source".to_owned()),
            title: "Dashboard source".to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/workspace".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        }
    }

    fn test_job() -> CronJobRecord {
        let now = OffsetDateTime::now_utc();
        CronJobRecord {
            id: "dashboard-job".to_owned(),
            name: "Dashboard job".to_owned(),
            schedule: "0 8 * * *".to_owned(),
            prompt: "Run the dashboard test job".to_owned(),
            platform: "cli".to_owned(),
            target: None,
            enabled: true,
            next_run_at: Some(now + Duration::hours(1)),
            last_run_at: None,
            last_status: None,
            created_at: now,
        }
    }

    struct SecretSummaryExecutor {
        secret: String,
    }

    impl JobExecutor for SecretSummaryExecutor {
        fn execute(&self, _job: CronJobRecord) -> JobFuture<'_> {
            let summary = format!("completed with token {}", self.secret);
            Box::pin(async move {
                Ok(JobDispatchResult {
                    ok: true,
                    summary,
                    ..JobDispatchResult::default()
                })
            })
        }
    }

    #[test]
    fn managed_guard_missing_regular_symlink_and_pinned_keys() {
        let directory = tempdir().unwrap();
        let empty = HashSet::new();
        assert_eq!(
            check_managed_write_allowed(directory.path(), &empty, None),
            Ok(())
        );

        std::fs::write(directory.path().join(".managed"), b"managed").unwrap();
        assert_eq!(
            check_managed_write_allowed(directory.path(), &empty, None),
            Err((
                StatusCode::CONFLICT,
                "installation is managed; write refused"
            ))
        );
        std::fs::remove_file(directory.path().join(".managed")).unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                directory.path().join("missing-target"),
                directory.path().join(".managed"),
            )
            .unwrap();
            assert_eq!(
                check_managed_write_allowed(directory.path(), &empty, None),
                Err((
                    StatusCode::CONFLICT,
                    "installation is managed; write refused"
                ))
            );
            std::fs::remove_file(directory.path().join(".managed")).unwrap();
        }

        let pinned = HashSet::from(["HERMES_PINNED_KEY".to_owned()]);
        assert_eq!(
            check_managed_write_allowed(directory.path(), &pinned, Some("HERMES_PINNED_KEY")),
            Err((
                StatusCode::CONFLICT,
                "environment key is pinned; write refused"
            ))
        );
        assert_eq!(
            check_managed_write_allowed(directory.path(), &pinned, Some("   ")),
            Err((StatusCode::BAD_REQUEST, "environment key must not be empty"))
        );
        assert_eq!(
            check_managed_write_allowed(directory.path(), &pinned, Some("HERMES_OTHER_KEY")),
            Ok(())
        );
    }

    #[test]
    fn detached_dashboard_request_debug_reports_content_length_without_content() {
        let secret = "opaque-dashboard-debug-557";
        let request = DeliverDetachedResultRequest {
            result_key: "dashboard-debug-key".to_owned(),
            display_kind: "hidden".to_owned(),
            content: format!("prefix {secret} suffix"),
            process_ids: Vec::new(),
        };

        let rendered = format!("{request:?}");
        assert!(rendered.contains("content_len"));
        assert!(!rendered.contains(secret));
    }

    struct DashboardFixture {
        base: String,
        session: SessionMetadata,
        home: TempDir,
        store: Arc<StateStore>,
        controls: Arc<TurnControls>,
        pairing: Arc<Mutex<PairingGate>>,
        server: JoinHandle<()>,
    }

    impl Drop for DashboardFixture {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    fn test_client() -> reqwest::Client {
        reqwest::Client::builder().no_proxy().build().unwrap()
    }

    /// Canonical spelling of a path as the discovery catalog records it.
    ///
    /// Windows canonicalization returns the extended-length `\\?\` form and
    /// resolves an 8.3 short tempdir name to its long form, so responses must
    /// be compared against this spelling instead of the lexical test path.
    /// The skills catalog strips the verbatim `\\?\` introducer from every
    /// recorded root (`hermes_security::strip_windows_verbatim_drive`), so the
    /// same rewrite is applied here to match the plain `C:\...` drive form the
    /// catalog reports and accepts from callers.
    fn canonical_path(path: &Path) -> PathBuf {
        let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        strip_windows_verbatim_drive(&canonical)
    }

    async fn dashboard_fixture_with_options(
        bearer_token: Option<&str>,
        attach_home: bool,
    ) -> DashboardFixture {
        dashboard_fixture_with_config(bearer_token, None, attach_home, GatewayConfig::default())
            .await
    }

    async fn dashboard_fixture_with_config(
        bearer_token: Option<&str>,
        webhook_secret: Option<&str>,
        attach_home: bool,
        config: GatewayConfig,
    ) -> DashboardFixture {
        let home = tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let session = test_session();
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("dashboard message"))
            .unwrap();
        store.upsert_cron_job(&test_job()).unwrap();
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"dashboard-test-pairing").unwrap(),
        ));
        let (router, _, controls) = build_router_for_test_with_options(
            Arc::new(DashboardAgent),
            Arc::clone(&pairing),
            TestRouterOptions {
                bearer_token: bearer_token.map(|token| Zeroizing::new(token.to_owned())),
                webhook_secret: webhook_secret.map(|secret| Zeroizing::new(secret.to_owned())),
                store: Some(Arc::clone(&store)),
                hermes_home: attach_home.then(|| home.path().to_path_buf()),
                config,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        DashboardFixture {
            base: format!("http://{address}"),
            session,
            home,
            store,
            controls,
            pairing,
            server,
        }
    }

    async fn dashboard_fixture() -> DashboardFixture {
        dashboard_fixture_with_options(Some("dashboard-token"), true).await
    }

    async fn dashboard_fixture_with_runtime_platforms(
        configured_platforms: Option<HashSet<String>>,
        gateway_platforms: Map<String, Value>,
        gateway_running: bool,
        gateway_state: Option<&str>,
    ) -> DashboardFixture {
        let home = tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let session = test_session();
        store.create_session(&session).unwrap();
        store.upsert_cron_job(&test_job()).unwrap();
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"dashboard-public-status-pairing").unwrap(),
        ));
        let (router, _, controls) = build_router_for_test_with_options(
            Arc::new(DashboardAgent),
            Arc::clone(&pairing),
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new("dashboard-token".to_owned())),
                store: Some(Arc::clone(&store)),
                gateway_platforms,
                configured_platforms,
                gateway_running,
                gateway_state: gateway_state.map(str::to_owned),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        DashboardFixture {
            base: format!("http://{address}"),
            session,
            home,
            store,
            controls,
            pairing,
            server,
        }
    }

    async fn spawn_router(router: Router) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (format!("http://{address}"), server)
    }

    #[tokio::test]
    async fn dashboard_read_routes_require_auth_and_return_bounded_payloads() {
        let fixture = dashboard_fixture().await;
        let client = test_client();
        let unauthorized = client
            .get(format!("{}/api/sessions", fixture.base))
            .send()
            .await
            .unwrap();
        assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);

        let capabilities: Value = client
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(capabilities["api_version"], "v1");
        assert!(capabilities["features"]["sessions_fork"].as_bool().unwrap());
        assert!(capabilities["features"]["responses_api"].as_bool().unwrap());
        assert!(capabilities["features"]["memory_api"].as_bool().unwrap());
        assert!(
            capabilities["features"]["pairing_status"]
                .as_bool()
                .unwrap()
        );
        assert!(capabilities["features"]["jobs_crud"].as_bool().unwrap());

        let status: Value = client
            .get(format!("{}/api/status", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status["status"], "ok");
        assert_eq!(status["session_count"], 1);
        assert_eq!(status["job_count"], 1);

        let sessions: Value = client
            .get(format!("{}/api/sessions?limit=1", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(sessions["sessions"].as_array().unwrap().len(), 1);

        let detail = client
            .get(format!(
                "{}/api/sessions/{}",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(detail.status(), StatusCode::OK);

        let messages: Value = client
            .get(format!(
                "{}/api/sessions/{}/messages",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(messages["messages"].as_array().unwrap().len(), 1);

        let jobs: Value = client
            .get(format!("{}/api/jobs", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(jobs["jobs"].as_array().unwrap().len(), 1);

        assert_eq!(
            client
                .get(format!("{}/api/sessions/unknown-session", fixture.base))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn dashboard_session_search_requires_auth_and_projects_lineage_rows() {
        let secret = concat!("session-search-", "fixture-val");
        let fixture = dashboard_fixture_with_config(
            Some("dashboard-token"),
            Some(secret),
            true,
            GatewayConfig::default(),
        )
        .await;
        let mut leaky = test_session();
        leaky.id = SessionId("dashboard-leaky-search".to_owned());
        leaky.title = format!("leaky title {secret}");
        fixture.store.create_session(&leaky).unwrap();
        fixture
            .store
            .append_message(&leaky.id, &Message::user(format!("leakyprobe {secret}")))
            .unwrap();
        let client = test_client();
        let unauthorized = client
            .get(format!("{}/api/sessions/search", fixture.base))
            .query(&[("q", "dashboard")])
            .send()
            .await
            .unwrap();
        assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);

        let missing_query = client
            .get(format!("{}/api/sessions/search", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(missing_query.status(), StatusCode::BAD_REQUEST);

        let found: Value = client
            .get(format!("{}/api/sessions/search", fixture.base))
            .query(&[("q", "dashboard")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(found["query"], "dashboard");
        assert_eq!(found["count"], 1);
        assert_eq!(found["rows"][0]["session_id"], fixture.session.id.as_str());
        assert_eq!(
            found["rows"][0]["lineage_root"],
            fixture.session.id.as_str()
        );
        assert!(
            found["rows"][0]["snippet"]
                .as_str()
                .is_some_and(|snippet| snippet.contains("dashboard")),
            "{}",
            found
        );
        // A configured secret leaves the store only redacted, whether it sits
        // in the title of the hit's session or in the matched snippet itself.
        let redacted: Value = client
            .get(format!("{}/api/sessions/search", fixture.base))
            .query(&[("q", "leakyprobe")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(redacted["count"], 1);
        assert_eq!(redacted["rows"][0]["session_id"], "dashboard-leaky-search");
        assert_eq!(
            redacted["rows"][0]["session_title"],
            "leaky title [REDACTED]"
        );
        assert_eq!(redacted["rows"][0]["snippet"], "leakyprobe [REDACTED]");
        assert!(!redacted.to_string().contains(secret), "{redacted}");

        let none: Value = client
            .get(format!("{}/api/sessions/search", fixture.base))
            .query(&[("q", "nomatch-token")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(none["count"], 0);
        assert_eq!(none["rows"].as_array().map(Vec::len), Some(0));
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn api_status_projects_platform_entries_through_public_allowlist() {
        let raw_platforms = Map::from_iter([
            (
                "telegram".to_owned(),
                json!({
                    "state": "connected",
                    "error_code": "telegram_polling_conflict",
                    "error_message": "token=status-secret-token https://secret:credential@api.example.invalid",
                    "needs_attention": true,
                    "retrying_since": "2026-12-20T10:00:00Z",
                    "updated_at": "2026-12-21T08:30:00.250000Z",
                    "writer_pid": 4242,
                    "writer_start_time": 1234.5,
                    "arbitrary_extra": "extra-must-not-leak"
                }),
            ),
            (
                "discord".to_owned(),
                json!({
                    "state": "exploded",
                    "error_code": "NOT A CODE",
                    "error_message": "discord-error-must-not-leak",
                    "writer_pid": 99
                }),
            ),
            (
                "slack".to_owned(),
                json!({
                    "state": "fatal",
                    "error_code": "auth_failed",
                    "error_message": "slack-error-must-not-leak"
                }),
            ),
            (
                "work:matrix".to_owned(),
                json!({
                    "state": "fatal",
                    "error_code": "matrix_auth_failed",
                    "writer_pid": 7,
                    "error_message": "matrix-error-must-not-leak"
                }),
            ),
            (
                "INVALID:matrix".to_owned(),
                json!({
                    "state": "connected",
                    "error_message": "invalid-key-must-not-leak"
                }),
            ),
        ]);
        let configured = Some(HashSet::from(["telegram".to_owned(), "discord".to_owned()]));
        let fixture = dashboard_fixture_with_runtime_platforms(
            configured,
            raw_platforms,
            true,
            Some("running"),
        )
        .await;
        let client = test_client();
        let response = client
            .get(format!("{}/api/status", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.text().await.unwrap();
        for forbidden in [
            "status-secret-token",
            "credential@api.example.invalid",
            "discord-error-must-not-leak",
            "slack-error-must-not-leak",
            "matrix-error-must-not-leak",
            "invalid-key-must-not-leak",
            "extra-must-not-leak",
            "writer_pid",
            "writer_start_time",
            "error_message",
        ] {
            assert!(
                !body.contains(forbidden),
                "public status leaked {forbidden}"
            );
        }
        let status: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(status["status"], "ok");
        assert_eq!(status["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(status["session_count"], 1);
        assert_eq!(status["job_count"], 1);
        let platforms = status["platforms"].as_object().unwrap();
        assert_eq!(platforms.len(), 3);
        let telegram = platforms.get("telegram").unwrap().as_object().unwrap();
        assert_eq!(
            telegram.get("state").and_then(Value::as_str),
            Some("connected")
        );
        assert_eq!(
            telegram.get("error_code").and_then(Value::as_str),
            Some("telegram_polling_conflict")
        );
        assert_eq!(
            telegram.get("needs_attention").and_then(Value::as_bool),
            Some(true)
        );
        assert_eq!(
            telegram.get("retrying_since").and_then(Value::as_str),
            Some("2026-12-20T10:00:00+00:00")
        );
        assert_eq!(
            telegram.get("updated_at").and_then(Value::as_str),
            Some("2026-12-21T08:30:00.250000+00:00")
        );
        assert_eq!(telegram.len(), 5);
        let discord = platforms.get("discord").unwrap().as_object().unwrap();
        assert_eq!(
            discord.get("state").and_then(Value::as_str),
            Some("unknown")
        );
        assert_eq!(discord.len(), 1);
        let matrix = platforms.get("work:matrix").unwrap().as_object().unwrap();
        assert_eq!(matrix.get("state").and_then(Value::as_str), Some("fatal"));
        assert_eq!(
            matrix.get("error_code").and_then(Value::as_str),
            Some("matrix_auth_failed")
        );
        assert_eq!(matrix.len(), 2);
        assert!(!platforms.contains_key("slack"));
        assert!(!platforms.contains_key("INVALID:matrix"));

        let stopped_fixture = dashboard_fixture_with_runtime_platforms(
            None,
            Map::from_iter([(
                "telegram".to_owned(),
                json!({
                    "state": "connected",
                    "error_message": "stopped-error-must-not-leak"
                }),
            )]),
            false,
            Some("stopped"),
        )
        .await;
        let stopped_status: Value = client
            .get(format!("{}/api/status", stopped_fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(stopped_status["platforms"], json!({}));
        assert!(
            !stopped_status
                .to_string()
                .contains("stopped-error-must-not-leak")
        );
    }

    #[tokio::test]
    async fn api_status_reports_live_drain_state_and_ignores_stale_markers() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        crate::drain_control::write_drain_request(fixture.home.path(), "dashboard-test", false)
            .unwrap();
        let active: Value = client
            .get(format!("{}/api/status", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(active["status"], "ok");
        assert_eq!(active["draining"], true);
        assert_eq!(active["gateway_state"], "draining");

        let expired_at = (OffsetDateTime::now_utc() - time::Duration::seconds(3601))
            .format(&time::format_description::well_known::Rfc3339)
            .unwrap();
        let expired = json!({
            "action": "drain",
            "requested_at": expired_at,
            "principal": "dashboard-test",
            "epoch": crate::drain_control::current_instantiation_epoch(),
            "suppress_notification": true,
        });
        std::fs::write(
            crate::drain_control::drain_request_path(fixture.home.path()),
            expired.to_string(),
        )
        .unwrap();
        let normal: Value = client
            .get(format!("{}/api/status", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(normal["status"], "ok");
        assert_eq!(normal["draining"], false);
        assert_ne!(normal["gateway_state"], "draining");

        let current_epoch = crate::drain_control::current_instantiation_epoch();
        if !current_epoch.is_empty() {
            let stale_epoch = json!({
                "action": "drain",
                "requested_at": OffsetDateTime::now_utc()
                    .format(&time::format_description::well_known::Rfc3339)
                    .unwrap(),
                "principal": "dashboard-test",
                "epoch": "prior-instantiation:0",
                "suppress_notification": true,
            });
            std::fs::write(
                crate::drain_control::drain_request_path(fixture.home.path()),
                stale_epoch.to_string(),
            )
            .unwrap();
            let normal: Value = client
                .get(format!("{}/api/status", fixture.base))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(normal["draining"], false);
            assert_ne!(normal["gateway_state"], "draining");
        }

        assert!(crate::drain_control::cancel_drain_request(fixture.home.path()).unwrap());
        let cancelled: Value = client
            .get(format!("{}/api/status", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(cancelled["draining"], false);
        fixture.server.abort();
    }

    #[tokio::test]
    async fn dashboard_mutations_fork_delete_jobs_and_managed_lock() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        let fork_response = client
            .post(format!(
                "{}/api/sessions/{}/fork",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({ "title": "Dashboard fork" }))
            .send()
            .await
            .unwrap();
        assert_eq!(fork_response.status(), StatusCode::CREATED);
        let fork: Value = fork_response.json().await.unwrap();
        assert_eq!(fork["session"]["title"], "Dashboard fork");
        assert!(fork["session"]["parent_session_id"].is_null());
        let fork_id = fork["session"]["id"].as_str().unwrap().to_owned();

        // Empty-body POST still works when Content-Type: application/json is supplied.
        let empty_fork = client
            .post(format!(
                "{}/api/sessions/{}/fork",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap();
        assert_eq!(empty_fork.status(), StatusCode::CREATED);

        let deleted = client
            .delete(format!("{}/api/sessions/{fork_id}", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
        let missing = client
            .get(format!("{}/api/sessions/{fork_id}", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        let paused: Value = client
            .post(format!("{}/api/jobs/dashboard-job/pause", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(!paused["enabled"].as_bool().unwrap());
        // Pausing an already-paused job succeeds idempotently.
        let paused_again: Value = client
            .post(format!("{}/api/jobs/dashboard-job/pause", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(!paused_again["enabled"].as_bool().unwrap());

        let resumed: Value = client
            .post(format!("{}/api/jobs/dashboard-job/resume", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(resumed["enabled"].as_bool().unwrap());
        // Resuming an already-enabled job succeeds idempotently.
        let resumed_again: Value = client
            .post(format!("{}/api/jobs/dashboard-job/resume", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(resumed_again["enabled"].as_bool().unwrap());

        let unknown_job = client
            .post(format!("{}/api/jobs/unknown-job/pause", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap();
        assert_eq!(unknown_job.status(), StatusCode::NOT_FOUND);

        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        let managed_fork = client
            .post(format!(
                "{}/api/sessions/{}/fork",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({ "title": "Blocked" }))
            .send()
            .await
            .unwrap();
        assert_eq!(managed_fork.status(), StatusCode::CONFLICT);
        let managed_pause = client
            .post(format!("{}/api/jobs/dashboard-job/pause", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap();
        assert_eq!(managed_pause.status(), StatusCode::CONFLICT);

        // Missing hermes_home fails closed with 409 Conflict instead of reading ambient home.
        let no_home = dashboard_fixture_with_options(Some("dashboard-token"), false).await;
        let blocked = client
            .post(format!(
                "{}/api/sessions/{}/fork",
                no_home.base, no_home.session.id
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(blocked.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn dashboard_enforces_origin_csrf_and_json_content_type() {
        // Exercise unauthenticated loopback mode where CSRF guards are the primary barrier.
        let fixture = dashboard_fixture_with_options(None, true).await;
        let client = test_client();

        let cross_origin_get = client
            .get(format!("{}/api/sessions", fixture.base))
            .header(axum::http::header::ORIGIN, "https://evil.example")
            .send()
            .await
            .unwrap();
        assert_eq!(cross_origin_get.status(), StatusCode::FORBIDDEN);

        let cross_origin_post = client
            .post(format!("{}/api/jobs/dashboard-job/pause", fixture.base))
            .header(axum::http::header::ORIGIN, "https://evil.example")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap();
        assert_eq!(cross_origin_post.status(), StatusCode::FORBIDDEN);

        let cross_origin_delete = client
            .delete(format!(
                "{}/api/sessions/{}",
                fixture.base, fixture.session.id
            ))
            .header(axum::http::header::ORIGIN, "https://evil.example")
            .send()
            .await
            .unwrap();
        assert_eq!(cross_origin_delete.status(), StatusCode::FORBIDDEN);

        for url in [
            format!("{}/api/sessions/{}/fork", fixture.base, fixture.session.id),
            format!("{}/api/jobs/dashboard-job/pause", fixture.base),
            format!("{}/api/jobs/dashboard-job/resume", fixture.base),
        ] {
            let missing_ct = client.post(&url).send().await.unwrap();
            assert_eq!(missing_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

            let text_ct = client
                .post(&url)
                .header(axum::http::header::CONTENT_TYPE, "text/plain")
                .body("ignored")
                .send()
                .await
                .unwrap();
            assert_eq!(text_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        }

        // Preserve parse_limit error message instead of discarding it.
        let bad_limit = client
            .get(format!("{}/api/sessions?limit=notanumber", fixture.base))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_limit.status(), StatusCode::BAD_REQUEST);
        let body: Value = bad_limit.json().await.unwrap();
        assert!(body.to_string().contains("limit must be an integer"));
    }

    #[test]
    fn automatic_sso_only_arms_for_document_navigations() {
        let mut document = HeaderMap::new();
        document.insert(
            "sec-fetch-dest",
            axum::http::HeaderValue::from_static("document"),
        );
        document.insert(
            "sec-fetch-mode",
            axum::http::HeaderValue::from_static("navigate"),
        );
        document.insert(
            axum::http::header::ACCEPT,
            axum::http::HeaderValue::from_static("text/html,application/xhtml+xml"),
        );
        assert!(auto_sso_navigation_allowed(&Method::GET, "/", &document));
        assert!(!auto_sso_navigation_allowed(
            &Method::GET,
            "/api/config",
            &document
        ));
        assert!(!auto_sso_navigation_allowed(&Method::HEAD, "/", &document));

        for (destination, mode) in [("empty", "navigate"), ("document", "cors")] {
            let mut subrequest = document.clone();
            subrequest.insert(
                "sec-fetch-dest",
                axum::http::HeaderValue::from_str(destination).unwrap(),
            );
            subrequest.insert(
                "sec-fetch-mode",
                axum::http::HeaderValue::from_str(mode).unwrap(),
            );
            assert!(!auto_sso_navigation_allowed(&Method::GET, "/", &subrequest));
        }
        assert!(!auto_sso_navigation_allowed(
            &Method::GET,
            "/app.js",
            &HeaderMap::new()
        ));
        assert!(!auto_sso_navigation_allowed(
            &Method::GET,
            "/manifest.webmanifest",
            &HeaderMap::new()
        ));
        let mut xhr_headers = HeaderMap::new();
        xhr_headers.insert(
            axum::http::header::ACCEPT,
            HeaderValue::from_static("application/json"),
        );
        assert!(!auto_sso_navigation_allowed(
            &Method::GET,
            "/",
            &xhr_headers
        ));
    }

    #[test]
    fn memory_provider_reads_follow_the_own_page_rule() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            "sec-fetch-site",
            axum::http::HeaderValue::from_static("cross-site"),
        );
        assert!(memory_provider_read_refused(
            "/api/memory/providers/notes/config",
            &headers
        ));
        assert!(memory_provider_read_refused(
            "/api/memory/providers/notes/oauth/status",
            &headers
        ));
        // The rule reads the decoded path the router matches.
        assert!(memory_provider_read_refused(
            "/api/memory/%70roviders/%6eotes/config",
            &headers
        ));
        assert!(memory_provider_read_refused(
            "/api/memory/providers%2Fnotes/oauth/status",
            &headers
        ));
        // The memory overview is not covered by the rule.
        assert!(!memory_provider_read_refused("/api/memory", &headers));
        assert!(!memory_provider_read_refused(
            "/api/memory/search",
            &headers
        ));
        // A bearer client is served whatever the header says.
        headers.insert(
            axum::http::header::AUTHORIZATION,
            axum::http::HeaderValue::from_static("Bearer token"),
        );
        assert!(!memory_provider_read_refused(
            "/api/memory/providers/notes/config",
            &headers
        ));
        // Own-page, typed-URL, and no-Fetch-Metadata requests are not judged.
        for site in ["same-origin", "none"] {
            let mut own = axum::http::HeaderMap::new();
            own.insert("sec-fetch-site", axum::http::HeaderValue::from_static(site));
            assert!(!memory_provider_read_refused(
                "/api/memory/providers/notes/config",
                &own
            ));
        }
        assert!(!memory_provider_read_refused(
            "/api/memory/providers/notes/config",
            &axum::http::HeaderMap::new()
        ));
    }

    #[test]
    fn decode_route_path_decodes_percent_escapes_like_the_router() {
        assert_eq!(
            decode_route_path("/api/memory/providers/notes/config"),
            "/api/memory/providers/notes/config"
        );
        assert_eq!(
            decode_route_path("/api/memory/%70roviders/%6eotes/config"),
            "/api/memory/providers/notes/config"
        );
        assert_eq!(
            decode_route_path("/api/memory/providers%2Fnotes/config"),
            "/api/memory/providers/notes/config"
        );
        assert_eq!(decode_route_path("/api/memory/%zz"), "/api/memory/%zz");
        assert_eq!(decode_route_path("/api/memory/100%"), "/api/memory/100%");
        assert_eq!(
            decode_route_path("/api/memory/%e2%9c%93"),
            "/api/memory/\u{2713}"
        );
    }

    #[tokio::test]
    async fn dashboard_refuses_another_pages_memory_provider_reads() {
        // Exercise unauthenticated loopback mode where the own-page rule is
        // the primary barrier, like the cookie-gated dashboard upstream.
        let fixture = dashboard_fixture_with_options(None, true).await;
        let client = test_client();

        for path in [
            "/api/memory/providers/notes/config",
            "/api/memory/providers/notes/oauth/status",
        ] {
            let refused = client
                .get(format!("{}{path}", fixture.base))
                .header("sec-fetch-site", "cross-site")
                .send()
                .await
                .unwrap();
            assert_eq!(refused.status(), StatusCode::FORBIDDEN, "{path}");
            let body: Value = refused.json().await.unwrap();
            assert!(
                body.get("error")
                    .and_then(|error| error.get("message"))
                    .and_then(Value::as_str)
                    .is_some_and(|detail| detail.contains("own page")),
                "the refusal names the own-page rule: {body}"
            );
        }

        // An own-page fetch is served: the read itself answers 404 (the Rust
        // port has no provider plugin surface), never the own-page 403.
        let own_page = client
            .get(format!(
                "{}/api/memory/providers/notes/config",
                fixture.base
            ))
            .header("sec-fetch-site", "same-origin")
            .send()
            .await
            .unwrap();
        assert_eq!(own_page.status(), StatusCode::NOT_FOUND);

        // A typed URL is served.
        let typed = client
            .get(format!(
                "{}/api/memory/providers/notes/config",
                fixture.base
            ))
            .header("sec-fetch-site", "none")
            .send()
            .await
            .unwrap();
        assert_eq!(typed.status(), StatusCode::NOT_FOUND);

        // A request without Fetch Metadata is not judged.
        let plain = client
            .get(format!(
                "{}/api/memory/providers/notes/config",
                fixture.base
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(plain.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn dashboard_serves_a_bearer_client_whatever_the_fetch_metadata_says() {
        let fixture = dashboard_fixture().await;
        let client = test_client();
        let response = client
            .get(format!(
                "{}/api/memory/providers/notes/config",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .header("sec-fetch-site", "cross-site")
            .send()
            .await
            .unwrap();
        assert_ne!(response.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn dashboard_jobs_create_runs_delete_round_trip() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        let created = client
            .post(format!("{}/api/jobs", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "name": "API job",
                "schedule": "0 8 * * *",
                "prompt": "Run the API job"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(created.status(), StatusCode::CREATED);
        let created: Value = created.json().await.unwrap();
        assert_eq!(created["job"]["name"], "API job");
        assert_eq!(created["job"]["platform"], "cli");
        let job_id = created["job"]["id"].as_str().unwrap().to_owned();
        assert!(fixture.store.get_cron_job(&job_id).unwrap().is_some());

        let runs: Value = client
            .get(format!("{}/api/jobs/{job_id}/runs?limit=5", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(runs["runs"].as_array().unwrap().len(), 0);

        let deleted = client
            .delete(format!("{}/api/jobs/{job_id}", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
        let missing = client
            .get(format!("{}/api/jobs/{job_id}/runs", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let missing_delete = client
            .delete(format!("{}/api/jobs/{job_id}", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(missing_delete.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn dashboard_job_runs_redacts_stored_summary_secret() {
        let secret = "dashboard-cron-summary-secret-4f19";
        let fixture = dashboard_fixture_with_config(
            Some("dashboard-token"),
            Some(secret),
            true,
            GatewayConfig::default(),
        )
        .await;
        let now = OffsetDateTime::now_utc();
        fixture
            .store
            .record_cron_run(&CronRunRecord {
                id: 0,
                job_id: "dashboard-job".to_owned(),
                started_at: now,
                finished_at: Some(now),
                status: "success".to_owned(),
                summary: format!("finished with {secret}"),
            })
            .unwrap();

        let client = test_client();
        let response = client
            .get(format!("{}/api/jobs/dashboard-job/runs", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["runs"].as_array().unwrap().len(), 1);
        assert_eq!(body["runs"][0]["summary"], "finished with [REDACTED]");
        assert!(!body.to_string().contains(secret));
    }

    #[tokio::test]
    async fn dashboard_job_runs_redacts_obfuscated_summary_secrets() {
        let secret = "dashboard-cron-run-secret-90f4";
        let fixture = dashboard_fixture_with_config(
            Some("dashboard-token"),
            Some(secret),
            true,
            GatewayConfig::default(),
        )
        .await;
        let now = OffsetDateTime::now_utc();
        // Zero-width space, soft hyphen, and bidi override obfuscation must not
        // bypass the run-summary redaction.
        for obfuscated in [
            "dashboard-cron-run-secret-90\u{200b}f4".to_owned(),
            "dashboard-cron-run-secret-90\u{00ad}f4".to_owned(),
            "dashboard-cron-run-sec\u{202e}ret-90f4".to_owned(),
        ] {
            fixture
                .store
                .record_cron_run(&CronRunRecord {
                    id: 0,
                    job_id: "dashboard-job".to_owned(),
                    started_at: now,
                    finished_at: Some(now),
                    status: "success".to_owned(),
                    summary: format!("leaked {obfuscated}"),
                })
                .unwrap();
        }

        let client = test_client();
        let response = client
            .get(format!("{}/api/jobs/dashboard-job/runs", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        let runs = body["runs"].as_array().unwrap();
        assert_eq!(runs.len(), 3);
        for run in runs {
            assert_eq!(run["summary"], "leaked [REDACTED]");
        }
        let rendered = body.to_string();
        assert!(!rendered.contains(secret));
        assert!(!rendered.contains('\u{200b}'));
        assert!(!rendered.contains('\u{00ad}'));
        assert!(!rendered.contains('\u{202e}'));
    }

    #[tokio::test]
    async fn dashboard_session_messages_redact_stored_message_secrets() {
        let secret = "dashboard-message-secret-8c2a";
        let fixture = dashboard_fixture_with_config(
            Some("dashboard-token"),
            Some(secret),
            true,
            GatewayConfig::default(),
        )
        .await;
        fixture
            .store
            .append_message(
                &fixture.session.id,
                &Message::user(format!("leak {secret}")),
            )
            .unwrap();
        fixture
            .store
            .append_message(
                &fixture.session.id,
                &Message::assistant(
                    format!("assistant {secret}"),
                    Some(format!("reasoning {secret}")),
                    vec![ToolCall {
                        id: format!("call-{secret}"),
                        name: "lookup".to_owned(),
                        arguments: json!({"query": format!("argument {secret}")}),
                    }],
                ),
            )
            .unwrap();

        let client = test_client();
        let body: Value = client
            .get(format!(
                "{}/api/sessions/{}/messages",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(!body.to_string().contains(secret));
        let messages = body["messages"].as_array().unwrap();
        let leaked_user = messages
            .iter()
            .find(|message| {
                message["content"]
                    .as_str()
                    .is_some_and(|content| content.contains("leak"))
            })
            .unwrap();
        assert_eq!(leaked_user["content"], "leak [REDACTED]");
        let assistant = messages
            .iter()
            .find(|message| message["role"] == "assistant")
            .unwrap();
        assert_eq!(assistant["content"], "assistant [REDACTED]");
        assert_eq!(assistant["reasoning"], "reasoning [REDACTED]");
        assert_eq!(
            assistant["tool_calls"][0]["arguments"]["query"],
            "argument [REDACTED]"
        );
        assert_eq!(assistant["tool_calls"][0]["id"], "call-[REDACTED]");
    }

    #[tokio::test]
    async fn dashboard_sessions_redact_stored_title_and_cwd_secrets() {
        let secret = concat!("session-meta-", "fixture-val");
        let fixture = dashboard_fixture_with_config(
            Some("dashboard-token"),
            Some(secret),
            true,
            GatewayConfig::default(),
        )
        .await;
        let mut leaky = test_session();
        leaky.id = SessionId("dashboard-leaky".to_owned());
        leaky.title = format!("leaky title {secret}");
        leaky.cwd = format!("/workspace/{secret}/repo");
        fixture.store.create_session(&leaky).unwrap();

        let client = test_client();
        let listed: Value = client
            .get(format!("{}/api/sessions", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let listed_leaky = listed["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|session| session["id"] == "dashboard-leaky")
            .unwrap();
        assert_eq!(listed_leaky["title"], "leaky title [REDACTED]");
        assert_eq!(listed_leaky["cwd"], "/workspace/[REDACTED]/repo");
        assert!(!listed.to_string().contains(secret));

        let single: Value = client
            .get(format!("{}/api/sessions/dashboard-leaky", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(single["session"]["title"], "leaky title [REDACTED]");
        assert_eq!(single["session"]["cwd"], "/workspace/[REDACTED]/repo");
        assert!(!single.to_string().contains(secret));

        let fork_response = client
            .post(format!(
                "{}/api/sessions/dashboard-leaky/fork",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap();
        assert_eq!(fork_response.status(), StatusCode::CREATED);
        let forked: Value = fork_response.json().await.unwrap();
        assert_eq!(forked["session"]["title"], "leaky title [REDACTED] (fork)");
        assert_eq!(forked["session"]["cwd"], "/workspace/[REDACTED]/repo");
        assert!(!forked.to_string().contains(secret));
    }

    #[tokio::test]
    async fn dashboard_memory_redacts_stored_secret_on_list_and_search() {
        let secret = "dashboard-memory-secret-1d6f";
        let fixture = dashboard_fixture_with_config(
            Some("dashboard-token"),
            Some(secret),
            true,
            GatewayConfig::default(),
        )
        .await;
        fixture.store.set_memory_policy(true, 20);
        fixture
            .store
            .upsert_memory(
                MemoryScope::User,
                "note",
                &format!("remember the value {secret}"),
                &[format!("tag-{secret}")],
            )
            .unwrap();

        let client = test_client();
        let listed: Value = client
            .get(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            listed["memories"][0]["content"],
            "remember the value [REDACTED]"
        );
        assert_eq!(listed["memories"][0]["tags"][0], "tag-[REDACTED]");
        assert!(!listed.to_string().contains(secret));

        let searched: Value = client
            .get(format!("{}/api/memory/search", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("q", "remember")])
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(searched["count"], 1);
        assert_eq!(
            searched["entries"][0]["content"],
            "remember the value [REDACTED]"
        );
        assert!(!searched.to_string().contains(secret));
    }

    async fn profile_secret_fixture() -> (DashboardFixture, &'static str) {
        let secret = "opaque-profile-value-a31c";
        let split_secret = "opaque-profile-\u{206a}value-a31c";
        assert_eq!(clean_invisible_chars(split_secret), secret);

        let mut profile = SecretScope::in_memory();
        profile.set("PROFILE_OPAQUE_SECRET", secret).unwrap();
        let agent: Arc<dyn GatewayAgent> = Arc::new(
            ConfigurableAgent::new("hermes", Vec::new()).with_profile_secrets(Arc::new(profile)),
        );
        let fixture = spawn_agent_fixture_with_options(
            agent,
            Some("dashboard-token"),
            true,
            TestRouterOptions::default(),
        )
        .await;
        let store = Arc::clone(&fixture.store);
        let now = OffsetDateTime::now_utc();

        let mut session = test_session();
        session.id = SessionId("profile-leak-session".to_owned());
        session.title = format!("profile title {split_secret}");
        session.cwd = format!("/workspace/{secret}/repo");
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user(format!("plain {secret}")))
            .unwrap();
        store
            .append_message(
                &session.id,
                &Message::assistant(
                    format!("split {split_secret}"),
                    Some(format!("reasoning {split_secret}")),
                    vec![ToolCall {
                        id: "call-profile-leak".to_owned(),
                        name: "lookup".to_owned(),
                        arguments: json!({"query": format!("argument {split_secret}")}),
                    }],
                ),
            )
            .unwrap();

        let mut job = test_job();
        job.id = "profile-leak-job".to_owned();
        job.name = format!("job {split_secret}");
        job.prompt = format!("prompt {split_secret}");
        store.upsert_cron_job(&job).unwrap();
        store
            .record_cron_run(&CronRunRecord {
                id: 0,
                job_id: job.id.clone(),
                started_at: now,
                finished_at: Some(now),
                status: "success".to_owned(),
                summary: format!("summary {split_secret}"),
            })
            .unwrap();

        store.set_memory_policy(true, 20);
        store
            .upsert_memory(
                MemoryScope::User,
                "profile-note",
                &format!("memory {split_secret}"),
                &[format!("tag-{split_secret}")],
            )
            .unwrap();

        (fixture, secret)
    }

    #[tokio::test]
    async fn dashboard_session_responses_redact_profile_secrets() {
        let (fixture, secret) = profile_secret_fixture().await;
        let client = test_client();

        let sessions: Value = client
            .get(format!("{}/api/sessions", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let listed_session = sessions["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|session| session["id"] == "profile-leak-session")
            .unwrap();
        assert_eq!(listed_session["title"], "profile title [REDACTED]");
        assert_eq!(listed_session["cwd"], "/workspace/[REDACTED]/repo");
        assert!(!sessions.to_string().contains(secret));
        assert!(!sessions.to_string().contains('\u{206a}'));

        let single: Value = client
            .get(format!(
                "{}/api/sessions/profile-leak-session",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(single["session"]["title"], "profile title [REDACTED]");
        assert_eq!(single["session"]["cwd"], "/workspace/[REDACTED]/repo");

        let messages: Value = client
            .get(format!(
                "{}/api/sessions/profile-leak-session/messages",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let rendered_messages = messages.to_string();
        assert!(!rendered_messages.contains(secret));
        assert!(!rendered_messages.contains('\u{206a}'));
        let message_list = messages["messages"].as_array().unwrap();
        assert!(
            message_list
                .iter()
                .any(|message| message["content"] == "plain [REDACTED]")
        );
        let assistant = message_list
            .iter()
            .find(|message| message["role"] == "assistant")
            .unwrap();
        assert_eq!(assistant["content"], "split [REDACTED]");
        assert_eq!(assistant["reasoning"], "reasoning [REDACTED]");
        assert_eq!(
            assistant["tool_calls"][0]["arguments"]["query"],
            "argument [REDACTED]"
        );

        // A search hit reports its title and snippet redacted as well.
        let search: Value = client
            .get(format!("{}/api/sessions/search", fixture.base))
            .query(&[("q", "plain")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(search["count"], 1);
        assert_eq!(search["rows"][0]["session_id"], "profile-leak-session");
        assert_eq!(
            search["rows"][0]["session_title"],
            "profile title [REDACTED]"
        );
        assert_eq!(search["rows"][0]["snippet"], "plain [REDACTED]");
        assert!(!search.to_string().contains(secret));
        assert!(!search.to_string().contains('\u{206a}'));

        fixture.server.abort();
    }

    #[tokio::test]
    async fn dashboard_job_responses_redact_profile_secrets() {
        let (fixture, secret) = profile_secret_fixture().await;
        let client = test_client();

        let jobs: Value = client
            .get(format!("{}/api/jobs", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let listed_job = jobs["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|job| job["id"] == "profile-leak-job")
            .unwrap();
        assert_eq!(listed_job["name"], "job [REDACTED]");
        assert_eq!(listed_job["prompt"], "prompt [REDACTED]");
        assert!(!jobs.to_string().contains(secret));
        assert!(!jobs.to_string().contains('\u{206a}'));

        let runs: Value = client
            .get(format!("{}/api/jobs/profile-leak-job/runs", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(runs["runs"][0]["summary"], "summary [REDACTED]");
        assert!(!runs.to_string().contains(secret));
        assert!(!runs.to_string().contains('\u{206a}'));

        fixture.server.abort();
    }

    #[tokio::test]
    async fn dashboard_memory_responses_redact_profile_secrets() {
        let (fixture, secret) = profile_secret_fixture().await;
        let client = test_client();

        let memories: Value = client
            .get(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let listed_memory = memories["memories"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["key"] == "profile-note")
            .unwrap();
        assert_eq!(listed_memory["content"], "memory [REDACTED]");
        assert_eq!(listed_memory["tags"][0], "tag-[REDACTED]");
        assert!(!memories.to_string().contains(secret));
        assert!(!memories.to_string().contains('\u{206a}'));

        let searched: Value = client
            .get(format!("{}/api/memory/search", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("q", "memory")])
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(searched["entries"][0]["content"], "memory [REDACTED]");
        assert_eq!(searched["entries"][0]["tags"][0], "tag-[REDACTED]");
        assert!(!searched.to_string().contains(secret));
        assert!(!searched.to_string().contains('\u{206a}'));

        let upserted: Value = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": "profile-upsert",
                "content": format!("upsert {secret}"),
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(upserted["memory"]["content"], "upsert [REDACTED]");
        assert!(!upserted.to_string().contains(secret));

        fixture.server.abort();
    }

    #[tokio::test]
    async fn detached_validation_error_redacts_secret_and_control_characters() {
        let secret = concat!("detached-validation-", "fixture-value");
        let mut scope = SecretScope::in_memory();
        scope.set("HERMES_GATEWAY_BEARER_TOKEN", secret).unwrap();
        let response = detached_delivery_failure(
            &HermesError::Validation(format!("bad result_key {secret}\u{0007}\u{202e}")),
            Some(&scope),
            None,
        );
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        let message = value["error"]["message"].as_str().unwrap();
        assert!(!message.contains(secret));
        assert!(!message.chars().any(char::is_control));
        assert!(!message.chars().any(is_forbidden_memory_char));
    }

    #[test]
    fn redact_message_redacts_secret_json_object_keys_in_tool_call_arguments() {
        let secret = "gateway-json-key-secret-0c41";
        let mut scope = SecretScope::in_memory();
        scope.set("TEST_SECRET", secret).unwrap();
        let mut message = Message::assistant(
            "assistant body".to_owned(),
            None,
            vec![ToolCall {
                id: "call-1".to_owned(),
                name: "lookup".to_owned(),
                arguments: json!({
                    secret: "argument body",
                    "[REDACTED]": "colliding duplicate value",
                    "nested": { "keep": secret },
                    "array": [json!({ "inner": secret })],
                }),
            }],
        );
        redact_message(&mut message, Some(&scope), None);
        let arguments = &message.tool_calls[0].arguments;
        let object = arguments.as_object().unwrap();
        // The secret used as an object key is redacted, and the colliding
        // duplicate collapses onto a single entry instead of duplicating keys.
        assert_eq!(
            object
                .keys()
                .filter(|key| key.as_str() == "[REDACTED]")
                .count(),
            1
        );
        assert!(matches!(
            object.get("[REDACTED]").and_then(Value::as_str),
            Some("argument body" | "colliding duplicate value")
        ));
        assert!(object.contains_key("nested"));
        assert_eq!(arguments["nested"]["keep"], "[REDACTED]");
        assert_eq!(arguments["array"][0]["inner"], "[REDACTED]");
        let serialized = serde_json::to_string(arguments).unwrap();
        assert!(!serialized.contains(secret), "{serialized}");
    }

    #[test]
    fn redact_helpers_strip_zero_width_and_bidi_obfuscated_secrets() {
        let secret = "gateway-obfuscation-secret-52ac";
        let mut scope = SecretScope::in_memory();
        scope.set("TEST_SECRET", secret).unwrap();
        // Zero-width space, soft hyphen, and bidi override obfuscation must all
        // be neutralized before redaction matches the secret.
        let obfuscated = [
            "gateway\u{200b}-obfuscation-secret-52ac".to_owned(),
            "gateway-obfuscation-secret-52\u{00ad}ac".to_owned(),
            "gate\u{202e}way-obfuscation-secret-52ac".to_owned(),
        ];
        for obfuscated in obfuscated {
            assert_ne!(obfuscated, secret);

            let mut message = Message::user(format!("leak {obfuscated}"));
            message.reasoning = Some(format!("think {obfuscated}"));
            message.tool_call_id = Some(format!("tool-{obfuscated}"));
            message.tool_calls = vec![ToolCall {
                id: format!("call-{obfuscated}"),
                name: "lookup".to_owned(),
                arguments: json!(format!("argument {obfuscated}")),
            }];
            redact_message(&mut message, Some(&scope), None);
            assert_eq!(message.content, "leak [REDACTED]");
            assert_eq!(message.reasoning.as_deref(), Some("think [REDACTED]"));
            assert_eq!(message.tool_call_id.as_deref(), Some("tool-[REDACTED]"));
            assert_eq!(message.tool_calls[0].id, "call-[REDACTED]");
            assert_eq!(
                message.tool_calls[0].arguments,
                json!("argument [REDACTED]")
            );

            let mut entry = MemoryEntry {
                id: obfuscated.clone(),
                scope: MemoryScope::User,
                key: format!("key-{obfuscated}"),
                content: format!("remember {obfuscated}"),
                tags: vec![format!("tag-{obfuscated}")],
                updated_at: OffsetDateTime::now_utc(),
            };
            redact_memory_entry(&mut entry, Some(&scope), None);
            assert_eq!(entry.id, "[REDACTED]");
            assert_eq!(entry.key, "key-[REDACTED]");
            assert_eq!(entry.content, "remember [REDACTED]");
            assert_eq!(entry.tags, vec!["tag-[REDACTED]".to_owned()]);

            let mut job = test_job();
            job.id = obfuscated.clone();
            job.name = format!("job {obfuscated}");
            job.prompt = format!("run {obfuscated}");
            redact_cron_job(&mut job, Some(&scope), None);
            assert_eq!(job.id, "[REDACTED]");
            assert_eq!(job.name, "job [REDACTED]");
            assert_eq!(job.prompt, "run [REDACTED]");

            let mut session = test_session();
            session.title = format!("title {obfuscated}");
            session.cwd = format!("/workspace/{obfuscated}/repo");
            redact_session_metadata(&mut session, Some(&scope), None);
            assert_eq!(session.title, "title [REDACTED]");
            assert_eq!(session.cwd, "/workspace/[REDACTED]/repo");

            let mut arguments = json!({ obfuscated.clone(): "kept" });
            redact_json_strings(&mut arguments, Some(&scope), None);
            assert_eq!(arguments, json!({ "[REDACTED]": "kept" }));
        }

        // Readability characters survive cleaning; other control characters and
        // forbidden memory characters are stripped before redaction.
        assert_eq!(
            redact_cleaned_text("line one\nline two\tend\r\n", None, None),
            "line one\nline two\tend\r\n"
        );
        assert_eq!(
            redact_cleaned_text("bad\u{0007}text\u{200b}here\u{202e}!", None, None),
            "badtexthere!"
        );
    }

    #[test]
    fn redact_cleaned_text_redacts_configured_secrets_containing_invisible_characters() {
        let embedded_secret = "opaque\u{200b}secret-value";
        let plain_secret = "plain-secret-value";
        let mut scope = SecretScope::in_memory();
        scope.set("EMBEDDED_SECRET", embedded_secret).unwrap();
        scope.set("PLAIN_SECRET", plain_secret).unwrap();

        assert_eq!(
            redact_cleaned_text(embedded_secret, Some(&scope), None),
            "[REDACTED]"
        );
        assert_eq!(
            redact_cleaned_text(
                &format!("leaked {embedded_secret} value"),
                Some(&scope),
                None
            ),
            "leaked [REDACTED] value"
        );

        for obfuscated in [
            "plain\u{200b}-secret-value".to_owned(),
            "plain-secret\u{00ad}-value".to_owned(),
            "plain\u{202e}-secret-value".to_owned(),
            "plain-secret-\u{206a}value".to_owned(),
        ] {
            assert_eq!(
                redact_cleaned_text(&format!("leaked {obfuscated} value"), Some(&scope), None),
                "leaked [REDACTED] value"
            );
        }
    }

    #[test]
    fn forbidden_memory_characters_cover_unicode_default_ignorables() {
        for character in [
            '\u{0085}',
            '\u{00ad}',
            '\u{034f}',
            '\u{0600}',
            '\u{0605}',
            '\u{061c}',
            '\u{06dd}',
            '\u{070f}',
            '\u{0890}',
            '\u{0891}',
            '\u{08e2}',
            '\u{115f}',
            '\u{1160}',
            '\u{17b4}',
            '\u{17b5}',
            '\u{180b}',
            '\u{180e}',
            '\u{180f}',
            '\u{200b}',
            '\u{200f}',
            '\u{2028}',
            '\u{202e}',
            '\u{202f}',
            '\u{2060}',
            '\u{2065}',
            '\u{206a}',
            '\u{206f}',
            '\u{3164}',
            '\u{fe00}',
            '\u{fe0f}',
            '\u{feff}',
            '\u{ffa0}',
            '\u{fff0}',
            '\u{fff8}',
            '\u{fff9}',
            '\u{fffb}',
            '\u{110bd}',
            '\u{110cd}',
            '\u{13430}',
            '\u{1343f}',
            '\u{1bca0}',
            '\u{1bca3}',
            '\u{1d173}',
            '\u{1d17a}',
            '\u{e0000}',
            '\u{e01ef}',
            '\u{e01f0}',
            '\u{e0fff}',
        ] {
            assert!(
                is_forbidden_memory_char(character),
                "U+{:04X}",
                u32::from(character)
            );
        }
        for character in ['a', 'Z', ' ', '\n', '\r', '\t', '\u{1f600}'] {
            assert!(
                !is_forbidden_memory_char(character),
                "U+{:04X}",
                u32::from(character)
            );
        }
    }

    #[test]
    fn new_default_ignorables_are_rejected_and_stripped_by_text_guards() {
        for character in [
            '\u{1d173}',
            '\u{0600}',
            '\u{13430}',
            '\u{1bca0}',
            '\u{e01f0}',
            '\u{fff0}',
        ] {
            let wrapped = format!("ok{character}text");
            assert!(
                is_forbidden_memory_char(character),
                "U+{:04X}",
                u32::from(character)
            );
            assert_eq!(clean_invisible_chars(&wrapped), "oktext");
            assert_eq!(redact_cleaned_text(&wrapped, None, None), "oktext");
            assert_eq!(sanitize_catalog_field(&wrapped, None, None, 64), "oktext");
            assert!(validate_memory_key(&wrapped).is_err());
            assert!(validate_memory_tags(vec![wrapped.clone()]).is_err());
            assert!(validate_memory_search_query(&wrapped).is_err());
            assert!(validate_model_name(&wrapped).is_err());
            assert!(validate_fork_title(&wrapped).is_err());
            assert!(validate_job_prompt(&wrapped).is_err());
            assert!(validate_job_text_field(&wrapped, "name", MAX_JOB_NAME_CHARS).is_err());
            assert!(
                sanitize_log_text(&wrapped, None, None)
                    .chars()
                    .all(|text_character| { !is_forbidden_memory_char(text_character) })
            );
        }
    }

    #[test]
    fn normalize_scan_bytes_strips_invisibles_without_lossy_expansion() {
        let mut bytes = b"ok\xff".to_vec();
        bytes.extend_from_slice("\u{1d173}visible\u{1bca0}".as_bytes());
        let normalized = normalize_scan_bytes(&bytes);
        assert!(normalized.len() <= bytes.len());
        assert_eq!(normalized.as_slice(), &b"ok\xffvisible"[..]);

        let invalid = [0xff_u8; 1_024];
        assert_eq!(
            normalize_scan_bytes(&invalid).as_slice(),
            invalid.as_slice()
        );
    }

    #[test]
    fn normalized_secret_scope_strips_invisible_secret_characters() {
        let mut scope = SecretScope::in_memory();
        scope
            .set("EMBEDDED_SECRET", "opaque\u{200b}secret-value")
            .unwrap();
        scope.set("SHORT_SECRET", "\u{200b}abc").unwrap();

        let normalized = normalized_secret_scope(Some(&scope)).unwrap();
        assert!(normalized.contains_secret_bytes(b"opaquesecret-value"));
        assert!(!normalized.contains_secret_bytes(b"abc"));
        assert!(normalized_secret_scope(None).is_none());
    }

    fn write_dashboard_env_fixture(contents: &str) -> (TempDir, std::path::PathBuf) {
        let directory = tempdir().unwrap();
        let env_path = directory.path().join(".env");
        std::fs::write(&env_path, contents).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            std::fs::set_permissions(&env_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        (directory, env_path)
    }

    #[test]
    fn normalized_secret_scope_with_env_includes_process_fallback_secret() {
        let (_directory, env_path) = write_dashboard_env_fixture("");
        let mut scope = SecretScope::load(&env_path, true).unwrap();
        assert!(scope.allows_process_env_fallback());
        // Keep the injected fallback value exclusive even if the test host
        // happens to provide an ambient `OPENAI_API_KEY_FILE` mount.
        scope.remove("OPENAI_API_KEY");

        let normalized = normalized_secret_scope_with_env(
            &scope,
            [(
                "OPENAI_API_KEY".to_owned(),
                "opaque\u{200b}secret-value".to_owned(),
            )],
        )
        .unwrap();
        assert!(normalized.contains_secret_bytes(b"opaquesecret-value"));
        let split_secret = normalize_scan_bytes("opaq\u{206a}ue\u{200b}secret-value".as_bytes());
        assert!(normalized.contains_secret_bytes(&split_secret));
    }

    #[test]
    fn normalized_secret_scope_with_env_respects_explicit_empty_override() {
        let (_directory, env_path) = write_dashboard_env_fixture("OPENAI_API_KEY=\n");
        let scope = SecretScope::load(&env_path, true).unwrap();
        assert!(scope.allows_process_env_fallback());
        assert!(
            scope
                .keys()
                .iter()
                .any(|key| key.as_str() == "OPENAI_API_KEY")
        );
        assert!(
            scope
                .get_respecting_empty("OPENAI_API_KEY")
                .is_some_and(|value| value.is_empty())
        );

        let normalized = normalized_secret_scope_with_env(
            &scope,
            [(
                "OPENAI_API_KEY".to_owned(),
                "opaque\u{200b}secret-value".to_owned(),
            )],
        );
        let split_secret = normalize_scan_bytes("opaq\u{206a}ue\u{200b}secret-value".as_bytes());
        assert!(
            normalized
                .as_ref()
                .is_none_or(|normalized| !normalized.contains_secret_bytes(&split_secret))
        );
    }

    #[test]
    fn normalized_secret_scope_with_env_ignores_fallback_when_disabled() {
        let (_directory, env_path) = write_dashboard_env_fixture("");
        let scope = SecretScope::load(&env_path, false).unwrap();
        assert!(!scope.allows_process_env_fallback());

        let normalized = normalized_secret_scope_with_env(
            &scope,
            [(
                "OPENAI_API_KEY".to_owned(),
                "opaque\u{200b}secret-value".to_owned(),
            )],
        );
        assert!(normalized.is_none());
        assert!(normalized_secret_scope(Some(&scope)).is_none());
    }

    #[test]
    fn sanitize_log_text_replaces_multiline_controls() {
        let sanitized = sanitize_log_text("ok\nWARN forged\r\nnext\tfield", None, None);
        assert!(!sanitized.contains('\n'));
        assert!(!sanitized.contains('\r'));
        assert!(!sanitized.contains('\t'));
        assert!(sanitized.contains("ok WARN forged"));
    }

    #[test]
    fn sanitize_log_text_redacts_scopes_and_bounds_length() {
        let gateway_secret = "gateway-log-secret-9a2b";
        let profile_secret = "profile-log-secret-4c7d";
        let gateway_split = "gateway-log-\u{206a}secret-9a2b";
        let profile_split = "profile-log-\u{206a}secret-4c7d";
        let mut gateway = SecretScope::in_memory();
        gateway.set("GATEWAY_LOG_SECRET", gateway_secret).unwrap();
        let mut profile = SecretScope::in_memory();
        profile.set("PROFILE_LOG_SECRET", profile_secret).unwrap();

        let text = format!(
            "request failed with {gateway_split} and {profile_split} {}",
            "é".repeat(MAX_LOG_ERROR_CHARS)
        );
        let sanitized = sanitize_log_text(&text, Some(&gateway), Some(&profile));
        assert!(!sanitized.contains(gateway_secret));
        assert!(!sanitized.contains(profile_secret));
        assert!(!sanitized.contains('\u{206a}'));
        assert_eq!(sanitized.chars().count(), MAX_LOG_ERROR_CHARS);
        assert!(std::str::from_utf8(sanitized.as_bytes()).is_ok());
    }

    #[test]
    fn redact_json_strings_nulls_nodes_at_depth_ceiling() {
        let secret = concat!("dashboard-depth-", "ceiling-secret");
        let mut scope = SecretScope::in_memory();
        scope.set("DASHBOARD_DEPTH_SECRET", secret).unwrap();

        let mut value = Value::String(secret.to_owned());
        for _ in 0..MAX_JSON_REDACT_DEPTH {
            value = json!({ "nested": value });
        }

        redact_json_strings(&mut value, Some(&scope), None);

        let mut over_depth = &value;
        for _ in 0..MAX_JSON_REDACT_DEPTH {
            over_depth = &over_depth["nested"];
        }
        assert_eq!(over_depth, &Value::Null);

        let serialized = serde_json::to_string(&value).unwrap();
        assert!(!serialized.contains(secret));
    }

    #[test]
    fn redact_json_strings_nulls_nodes_past_node_ceiling() {
        let secret = concat!("dashboard-node-", "ceiling-secret");
        let mut scope = SecretScope::in_memory();
        scope.set("DASHBOARD_NODE_SECRET", secret).unwrap();

        let mut nodes = Vec::with_capacity(MAX_JSON_REDACT_NODES + 1);
        nodes.push(Value::String(secret.to_owned()));
        for index in 0..MAX_JSON_REDACT_NODES {
            nodes.push(json!(index));
        }
        let mut value = Value::Array(nodes);

        redact_json_strings(&mut value, Some(&scope), None);

        let nodes = value.as_array().unwrap();
        assert_eq!(nodes.len(), MAX_JSON_REDACT_NODES + 1);
        // The iterative worklist is LIFO: the first array entries are popped
        // after the node budget is exhausted, so they must fail closed to null.
        assert_eq!(nodes[0], Value::Null);
        assert_eq!(nodes[1], Value::Null);
        assert_eq!(nodes[2], json!(1));

        let serialized = serde_json::to_string(&value).unwrap();
        assert!(!serialized.contains(secret));
    }

    #[tokio::test]
    async fn dashboard_rejects_control_and_bidi_job_fields_and_fork_titles() {
        let fixture = dashboard_fixture().await;
        let client = test_client();
        for payload in [
            json!({"name": "bad\u{0007}name", "schedule": "0 8 * * *", "prompt": "ok"}),
            json!({"name": "bad\u{202e}name", "schedule": "0 8 * * *", "prompt": "ok"}),
            json!({"name": "bad\u{206a}name", "schedule": "0 8 * * *", "prompt": "ok"}),
            json!({"name": "a".repeat(MAX_JOB_NAME_CHARS + 1), "schedule": "0 8 * * *", "prompt": "ok"}),
            json!({"name": "valid", "schedule": "0 8 * * *", "prompt": "ok", "platform": "cli\u{0007}"}),
            json!({"name": "valid", "schedule": "0 8 * * *", "prompt": "ok", "target": "target\u{202e}"}),
            json!({"name": "valid", "schedule": "0 8 * * *", "prompt": "ok", "target": "target\u{206a}"}),
            json!({"name": "valid", "schedule": "0 8 * * *", "prompt": "p".repeat(MAX_JOB_PROMPT_BYTES + 1)}),
        ] {
            let response = client
                .post(format!("{}/api/jobs", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&payload)
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "payload={payload}"
            );
        }

        let created = client
            .post(format!("{}/api/jobs", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "name": "line breaks",
                "schedule": "0 8 * * *",
                "prompt": "line one\nline two\tend"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(created.status(), StatusCode::CREATED);
        let created: Value = created.json().await.unwrap();
        assert_eq!(created["job"]["prompt"], "line one\nline two\tend");

        for title in ["bad\u{0007}title", "bad\u{202e}title", "bad\u{206a}title"] {
            let response = client
                .post(format!(
                    "{}/api/sessions/{}/fork",
                    fixture.base, fixture.session.id
                ))
                .bearer_auth("dashboard-token")
                .json(&json!({ "title": title }))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn dashboard_fork_title_enforces_length_ceiling() {
        let fixture = dashboard_fixture().await;
        let client = test_client();
        let url = format!("{}/api/sessions/{}/fork", fixture.base, fixture.session.id);

        // A title at exactly the ceiling is accepted...
        let exact = "t".repeat(MAX_FORK_TITLE_BYTES);
        let accepted = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({ "title": exact }))
            .send()
            .await
            .unwrap();
        assert_eq!(accepted.status(), StatusCode::CREATED);

        // ...while one byte over is rejected with 400 Bad Request.
        let oversized = "t".repeat(MAX_FORK_TITLE_BYTES + 1);
        let rejected = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({ "title": oversized }))
            .send()
            .await
            .unwrap();
        assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);
        let body: Value = rejected.json().await.unwrap();
        assert_eq!(body["error"]["message"], "Invalid session title");
    }

    #[tokio::test]
    async fn dashboard_list_jobs_caps_response_and_redacts_prompts() {
        let secret = "dashboard-job-prompt-secret-6e3b";
        let fixture = dashboard_fixture_with_config(
            Some("dashboard-token"),
            Some(secret),
            true,
            GatewayConfig::default(),
        )
        .await;
        let base = OffsetDateTime::now_utc();
        let mut first = fixture
            .store
            .get_cron_job("dashboard-job")
            .unwrap()
            .unwrap();
        first.prompt = format!("leak {secret}");
        fixture.store.upsert_cron_job(&first).unwrap();
        for index in 0_i64..500 {
            let mut job = test_job();
            job.id = format!("bulk-{index:04}");
            job.name = format!("Bulk {index}");
            job.created_at = base + Duration::seconds(index + 1);
            fixture.store.upsert_cron_job(&job).unwrap();
        }
        let expected = fixture.store.list_cron_jobs().unwrap();
        assert_eq!(expected.len(), MAX_JOB_LIST_LIMIT + 1);

        let client = test_client();
        let body: Value = client
            .get(format!("{}/api/jobs", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let jobs = body["jobs"].as_array().unwrap();
        assert_eq!(jobs.len(), MAX_JOB_LIST_LIMIT);
        assert_eq!(jobs[0]["id"], expected[0].id.as_str());
        let redacted = jobs
            .iter()
            .find(|job| job["id"] == "dashboard-job")
            .unwrap();
        assert_eq!(redacted["prompt"], "leak [REDACTED]");
        for (returned, stored) in jobs.iter().zip(expected.iter()) {
            assert_eq!(returned["id"], stored.id.as_str());
        }
        assert!(!body.to_string().contains(secret));
    }

    #[tokio::test]
    async fn dashboard_cron_jobs_report_ticker_age_and_external_scheduler_without_plugin_loading() {
        let fixture = dashboard_fixture().await;
        let home = fixture.home.path();
        std::fs::write(home.join("config.yaml"), "cron:\n  provider: remote\n").unwrap();
        let client = test_client();

        let request = |fixture: &DashboardFixture| {
            client
                .get(format!("{}/api/jobs", fixture.base))
                .bearer_auth("dashboard-token")
        };

        let jobs: Value = request(&fixture)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(jobs["jobs"][0]["external_scheduler"], true);
        assert_eq!(jobs["jobs"][0]["scheduler_heartbeat_age_s"], Value::Null);

        let now = OffsetDateTime::now_utc().unix_timestamp();
        std::fs::create_dir_all(home.join("cron")).unwrap();
        std::fs::write(
            home.join("cron").join("ticker_heartbeat"),
            format!("{} 123\n", now - 3_600),
        )
        .unwrap();
        let jobs: Value = request(&fixture)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(jobs["jobs"][0]["external_scheduler"], true);
        assert!(
            jobs["jobs"][0]["scheduler_heartbeat_age_s"]
                .as_f64()
                .unwrap()
                > 3_000.0
        );

        std::fs::write(
            home.join("cron").join("ticker_heartbeat"),
            format!("{now} 123\n"),
        )
        .unwrap();
        let jobs: Value = request(&fixture)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(jobs["jobs"][0]["external_scheduler"], false);

        std::fs::write(
            home.join("cron").join("ticker_last_error"),
            format!("{now}\nRuntimeError: HTTP 500\n"),
        )
        .unwrap();
        let jobs: Value = request(&fixture)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            jobs["jobs"][0]["ticker_last_error"],
            "RuntimeError: HTTP 500"
        );

        std::fs::write(
            home.join("cron").join("ticker_heartbeat"),
            format!("{} 123\n", now - 3_600),
        )
        .unwrap();
        let worker = home.join("profiles").join("worker");
        std::fs::create_dir_all(&worker).unwrap();
        std::fs::write(worker.join("config.yaml"), "cron:\n  provider: remote\n").unwrap();
        let jobs: Value = request(&fixture)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(jobs["jobs"][0]["external_scheduler"], false);

        // A config outage only disables the annotation; the saved job stays
        // readable and is reported as built-in/unknown rather than vanishing.
        std::fs::write(home.join("config.yaml"), "cron: [not-a-mapping\n").unwrap();
        let jobs: Value = request(&fixture)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(jobs["jobs"].as_array().unwrap().len(), 1);
        assert_eq!(jobs["jobs"][0]["external_scheduler"], false);
    }

    #[tokio::test]
    async fn dashboard_memory_crud_enforces_json_and_managed_lock() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        let saved = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": "note",
                "content": "hello memory",
                "tags": ["test"]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(saved.status(), StatusCode::OK);
        let saved: Value = saved.json().await.unwrap();
        assert_eq!(saved["memory"]["scope"], "user");
        assert_eq!(saved["memory"]["key"], "note");

        let listed: Value = client
            .get(format!("{}/api/memory?scope=user&limit=10", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(listed["memories"].as_array().unwrap().len(), 1);
        assert_eq!(listed["memories"][0]["content"], "hello memory");

        let deleted = client
            .delete(format!("{}/api/memory/user/note", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
        let empty: Value = client
            .get(format!("{}/api/memory?scope=user", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(empty["memories"].as_array().unwrap().len(), 0);

        let missing_ct = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(missing_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        let managed = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": "blocked",
                "content": "blocked"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(managed.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn dashboard_pairing_returns_counts_without_codes() {
        let fixture = dashboard_fixture().await;
        let code = {
            let mut pairing = fixture.pairing.lock().unwrap();
            pairing.issue_code().unwrap()
        };
        let client = test_client();
        let status: Value = client
            .get(format!("{}/api/pairing", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status["tracked_senders"], 0);
        assert!(!status["locked"].as_bool().unwrap());
        let object = status.as_object().unwrap();
        assert_eq!(object.len(), 2);
        assert!(object.get("code").is_none());
        assert!(!status.to_string().contains(code.as_str()));
    }

    #[tokio::test]
    async fn dashboard_memory_respects_policy_bounds_and_validation() {
        let fixture = dashboard_fixture().await;
        fixture.store.set_memory_policy(true, 1);
        let client = test_client();

        let created = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": " first ",
                "content": "initial",
                "tags": [" alpha "]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(created.status(), StatusCode::OK);
        let created_body: Value = created.json().await.unwrap();
        assert_eq!(created_body["memory"]["key"], "first");
        assert_eq!(created_body["memory"]["tags"], json!(["alpha"]));

        // Updating an existing entry at capacity remains allowed.
        let updated = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": "first",
                "content": "updated"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(updated.status(), StatusCode::OK);

        // Inserting a second distinct key hits memory_max_entries().
        let capped = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": "second",
                "content": "over cap"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(capped.status(), StatusCode::BAD_REQUEST);

        // Invalid scope, blank tag, and control char in content return 400.
        let bogus_scope = client
            .get(format!("{}/api/memory?scope=bogus", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(bogus_scope.status(), StatusCode::BAD_REQUEST);

        for bad_body in [
            json!({"scope": "user", "key": "k", "content": "ok", "tags": ["   "]}),
            json!({"scope": "user", "key": "k", "content": "bad\x07ctrl"}),
            json!({"scope": "user", "key": "k\n", "content": "ok"}),
        ] {
            let bad = client
                .put(format!("{}/api/memory", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&bad_body)
                .send()
                .await
                .unwrap();
            assert_eq!(bad.status(), StatusCode::BAD_REQUEST, "body={bad_body}");
        }

        // DELETE trims the key to match PUT.
        let deleted = client
            .delete(format!("{}/api/memory/user/%20first%20", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(deleted.status(), StatusCode::NO_CONTENT);

        // Disabling memory returns 404 across GET, PUT, and DELETE.
        fixture.store.set_memory_policy(false, 1);
        assert_eq!(
            client
                .get(format!("{}/api/memory", fixture.base))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            client
                .put(format!("{}/api/memory", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({"scope": "user", "key": "x", "content": "y"}))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            client
                .delete(format!("{}/api/memory/user/first", fixture.base))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    fn write_memory_file(home: &Path, target: &str, entries: &[&str]) {
        let name = if target == "user" {
            "USER.md"
        } else {
            "MEMORY.md"
        };
        std::fs::write(home.join(name), entries.join("\n§\n")).unwrap();
    }

    fn stage_pending_memory_record_at(home: &Path, id: &str, created_at: f64, payload: &Value) {
        let directory = home.join("pending").join("memory");
        std::fs::create_dir_all(&directory).unwrap();
        let action = payload
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let record = json!({
            "id": id,
            "subsystem": "memory",
            "action": action,
            "summary": "staged memory write",
            "origin": "background_review",
            "created_at": created_at,
            "payload": payload,
        });
        std::fs::write(
            directory.join(format!("{id}.json")),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();
    }

    #[allow(clippy::too_many_lines)]
    #[tokio::test]
    async fn dashboard_memory_pending_routes_report_count_write_approval_and_previews() {
        let fixture = dashboard_fixture().await;
        let home = fixture.home.path();
        let entry = "Deploys go through make ship";
        let patched = "Deploys go through make deploy";
        write_memory_file(home, "memory", &[entry]);
        std::fs::write(
            home.join("config.yaml"),
            "memory:\n  write_approval: true\n",
        )
        .unwrap();
        stage_pending_memory_record_at(
            home,
            "aaaaaaaa",
            10.0,
            &json!({
                "action": "patch",
                "target": "memory",
                "old_text": "make ship",
                "content": "make deploy",
                "matched_entry": entry,
            }),
        );
        stage_pending_memory_record_at(
            home,
            "bbbbbbbb",
            20.0,
            &json!({
                "action": "patch",
                "target": "memory",
                "old_text": "make ship",
                "content": "make deploy",
                "matched_entry": "An entry replaced since staging",
            }),
        );
        stage_pending_memory_record_at(
            home,
            "cccccccc",
            30.0,
            &json!({
                "action": "remove",
                "target": "memory",
                "old_text": "Deploys",
            }),
        );
        let client = test_client();

        let listed: Value = client
            .get(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(listed["pending_count"], 3);
        assert!(listed["memories"].is_array());

        let pending: Value = client
            .get(format!("{}/api/memory/pending", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(pending["write_approval"], true);
        let items = pending["items"].as_array().unwrap();
        assert_eq!(items.len(), 3);
        assert_eq!(items[0]["id"], "aaaaaaaa");
        assert_eq!(items[0]["origin"], "background_review");
        assert_eq!(items[0]["target"], "memory");
        assert_eq!(items[0]["action"], "patch");
        assert_eq!(items[0]["summary"], "staged memory write");
        assert_eq!(items[0]["stale"], false);
        assert_eq!(items[0]["unpinned"], false);
        let operation = &items[0]["operations"][0];
        assert_eq!(operation["action"], "patch");
        assert_eq!(operation["target"], "memory");
        assert_eq!(operation["before"], entry);
        assert_eq!(operation["after"], patched);
        assert_eq!(operation["old_text"], "make ship");
        assert_eq!(operation["new_text"], "make deploy");
        assert_eq!(operation["pinned"], true);
        assert_eq!(operation["stale"], false);
        assert_eq!(items[1]["id"], "bbbbbbbb");
        assert_eq!(items[1]["stale"], true);
        assert_eq!(items[1]["unpinned"], false);
        assert_eq!(items[2]["id"], "cccccccc");
        assert_eq!(items[2]["stale"], false);
        assert_eq!(items[2]["unpinned"], true);
        assert_eq!(items[2]["operations"][0]["pinned"], false);
        assert_eq!(items[2]["operations"][0]["before"], "Deploys");
    }

    #[allow(clippy::too_many_lines)]
    #[tokio::test]
    async fn dashboard_pending_memory_approve_applies_and_keeps_stale_or_unpinned_records() {
        let fixture = dashboard_fixture().await;
        let home = fixture.home.path();
        let entry = "Deploys go through make ship";
        let patched = "Deploys go through make deploy";
        write_memory_file(home, "memory", &[entry]);
        stage_pending_memory_record_at(
            home,
            "aaaaaaaa",
            1.0,
            &json!({
                "action": "patch",
                "target": "memory",
                "old_text": "make ship",
                "content": "make deploy",
                "matched_entry": entry,
            }),
        );
        let client = test_client();

        // An empty body with no Content-Type still approves cleanly.
        let approved: Value = client
            .post(format!(
                "{}/api/memory/pending/aaaaaaaa/approve",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(approved["ok"], true);
        assert_eq!(approved["applied"], 1);
        assert_eq!(approved["failed"], json!([]));
        assert_eq!(approved["warnings"], json!([]));
        assert_eq!(approved["remaining"], 0);
        assert_eq!(
            std::fs::read_to_string(home.join("MEMORY.md")).unwrap(),
            patched
        );
        assert!(
            !home
                .join("pending")
                .join("memory")
                .join("aaaaaaaa.json")
                .exists()
        );

        // A pinned record whose entry changed on disk stays pending.
        write_memory_file(home, "memory", &[entry]);
        stage_pending_memory_record_at(
            home,
            "bbbbbbbb",
            2.0,
            &json!({
                "action": "patch",
                "target": "memory",
                "old_text": "make ship",
                "content": "make deploy",
                "matched_entry": entry,
            }),
        );
        write_memory_file(
            home,
            "memory",
            &["A different rule replaced the reviewed one"],
        );
        let stale: Value = client
            .post(format!(
                "{}/api/memory/pending/bbbbbbbb/approve",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(stale["ok"], false);
        assert_eq!(stale["applied"], 0);
        assert_eq!(stale["remaining"], 1);
        assert_eq!(stale["failed"][0]["id"], "bbbbbbbb");
        assert!(
            stale["failed"][0]["error"]
                .as_str()
                .unwrap()
                .contains("changed since it was staged")
        );
        assert!(
            home.join("pending")
                .join("memory")
                .join("bbbbbbbb.json")
                .exists()
        );

        let discarded: Value = client
            .post(format!(
                "{}/api/memory/pending/bbbbbbbb/discard",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(discarded["ok"], true);
        assert_eq!(discarded["discarded"], 1);
        assert_eq!(discarded["failed"], json!([]));
        assert_eq!(discarded["remaining"], 0);

        // An unpinned legacy destructive record stays pending too.
        stage_pending_memory_record_at(
            home,
            "cccccccc",
            3.0,
            &json!({"action": "remove", "target": "memory", "old_text": "Deploys"}),
        );
        let unpinned: Value = client
            .post(format!(
                "{}/api/memory/pending/cccccccc/approve",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(unpinned["ok"], false);
        assert_eq!(unpinned["applied"], 0);
        assert_eq!(unpinned["remaining"], 1);
        assert_eq!(unpinned["failed"][0]["id"], "cccccccc");
        assert!(
            unpinned["failed"][0]["error"]
                .as_str()
                .unwrap()
                .contains("unpinned legacy target -- reject and recreate before approving")
        );
        assert!(
            home.join("pending")
                .join("memory")
                .join("cccccccc.json")
                .exists()
        );
    }

    #[tokio::test]
    async fn dashboard_pending_memory_bulk_actions_scope_to_reviewed_ids() {
        let fixture = dashboard_fixture().await;
        let home = fixture.home.path();
        let entry = "Deploys go through make ship";
        let patched = "Deploys go through make deploy";
        write_memory_file(home, "memory", &[entry]);
        stage_pending_memory_record_at(
            home,
            "aaaaaaaa",
            1.0,
            &json!({
                "action": "patch",
                "target": "memory",
                "old_text": "make ship",
                "content": "make deploy",
                "matched_entry": entry,
            }),
        );
        stage_pending_memory_record_at(
            home,
            "bbbbbbbb",
            2.0,
            &json!({"action": "add", "target": "memory", "content": "Staged after review"}),
        );
        let client = test_client();
        let approved: Value = client
            .post(format!("{}/api/memory/pending/all/approve", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"ids": ["aaaaaaaa"]}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(approved["ok"], true);
        assert_eq!(approved["applied"], 1);
        assert_eq!(approved["remaining"], 1);
        assert_eq!(
            std::fs::read_to_string(home.join("MEMORY.md")).unwrap(),
            patched
        );
        assert!(
            !home
                .join("pending")
                .join("memory")
                .join("aaaaaaaa.json")
                .exists()
        );
        assert!(
            home.join("pending")
                .join("memory")
                .join("bbbbbbbb.json")
                .exists()
        );

        stage_pending_memory_record_at(
            home,
            "cccccccc",
            3.0,
            &json!({"action": "add", "target": "memory", "content": "Staged later"}),
        );
        let discarded: Value = client
            .post(format!("{}/api/memory/pending/all/discard", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"ids": ["bbbbbbbb", "bbbbbbbb"]}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(discarded["ok"], true);
        assert_eq!(discarded["discarded"], 1);
        assert_eq!(discarded["failed"], json!([]));
        assert_eq!(discarded["remaining"], 1);
        assert!(
            !home
                .join("pending")
                .join("memory")
                .join("bbbbbbbb.json")
                .exists()
        );
        assert!(
            home.join("pending")
                .join("memory")
                .join("cccccccc.json")
                .exists()
        );
    }

    #[tokio::test]
    async fn dashboard_pending_memory_actions_enforce_auth_ids_and_not_found() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        for path in [
            "/api/memory/pending",
            "/api/memory/pending/aaaaaaaa/approve",
            "/api/memory/pending/aaaaaaaa/discard",
        ] {
            let response = if path == "/api/memory/pending" {
                client
                    .get(format!("{}{path}", fixture.base))
                    .send()
                    .await
                    .unwrap()
            } else {
                client
                    .post(format!("{}{path}", fixture.base))
                    .send()
                    .await
                    .unwrap()
            };
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{path}");
        }

        for bad in ["..%2Fetc", "XYZ12345"] {
            for verb in ["approve", "discard"] {
                let response = client
                    .post(format!("{}/api/memory/pending/{bad}/{verb}", fixture.base))
                    .bearer_auth("dashboard-token")
                    .send()
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{bad} {verb}");
            }
        }

        for verb in ["approve", "discard"] {
            for bad in ["../etc", "XYZ12345"] {
                let response = client
                    .post(format!("{}/api/memory/pending/all/{verb}", fixture.base))
                    .bearer_auth("dashboard-token")
                    .json(&json!({"ids": [bad]}))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(
                    response.status(),
                    StatusCode::BAD_REQUEST,
                    "{bad} in body for {verb}"
                );
            }
        }

        for verb in ["approve", "discard"] {
            let response = client
                .post(format!(
                    "{}/api/memory/pending/deadbeef/{verb}",
                    fixture.base
                ))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::NOT_FOUND,
                "missing id for {verb}"
            );
        }
    }

    #[tokio::test]
    async fn dashboard_pending_memory_concurrent_approvals_preserve_every_write() {
        let fixture = dashboard_fixture().await;
        let home = fixture.home.path();
        write_memory_file(home, "memory", &["Base rule"]);
        stage_pending_memory_record_at(
            home,
            "aaaaaaaa",
            1.0,
            &json!({
                "action": "add",
                "target": "memory",
                "content": "First concurrent rule",
            }),
        );
        stage_pending_memory_record_at(
            home,
            "bbbbbbbb",
            2.0,
            &json!({
                "action": "add",
                "target": "memory",
                "content": "Second concurrent rule",
            }),
        );
        let client = test_client();
        let first_url = format!("{}/api/memory/pending/aaaaaaaa/approve", fixture.base);
        let second_url = format!("{}/api/memory/pending/bbbbbbbb/approve", fixture.base);
        let (first, second) = tokio::join!(
            client
                .post(&first_url)
                .bearer_auth("dashboard-token")
                .send(),
            client
                .post(&second_url)
                .bearer_auth("dashboard-token")
                .send()
        );
        let first: Value = first.unwrap().json().await.unwrap();
        let second: Value = second.unwrap().json().await.unwrap();
        assert_eq!(first["ok"], true);
        assert_eq!(first["applied"], 1);
        assert_eq!(second["ok"], true);
        assert_eq!(second["applied"], 1);

        let mut store = hermes_tools::MemoryStore::new(home);
        store.load_from_disk().unwrap();
        let entries = store.entries_for("memory").unwrap();
        assert_eq!(entries.len(), 3, "{entries:?}");
        for expected in [
            "Base rule",
            "First concurrent rule",
            "Second concurrent rule",
        ] {
            assert!(
                entries.iter().any(|entry| entry.as_str() == expected),
                "missing {expected:?} in {entries:?}"
            );
        }
        let raw_memory = std::fs::read_to_string(home.join("MEMORY.md")).unwrap();
        for expected in [
            "Base rule",
            "First concurrent rule",
            "Second concurrent rule",
        ] {
            assert!(
                raw_memory.contains(expected),
                "missing {expected:?} in MEMORY.md: {raw_memory:?}"
            );
        }
        assert!(
            !home
                .join("pending")
                .join("memory")
                .join("aaaaaaaa.json")
                .exists()
        );
        assert!(
            !home
                .join("pending")
                .join("memory")
                .join("bbbbbbbb.json")
                .exists()
        );
    }

    #[tokio::test]
    async fn dashboard_pending_memory_actions_require_json_content_type_for_non_empty_bodies() {
        let fixture = dashboard_fixture().await;
        let home = fixture.home.path();
        stage_pending_memory_record_at(
            home,
            "deadbeef",
            1.0,
            &json!({
                "action": "add",
                "target": "memory",
                "content": "Queued rule",
            }),
        );
        let client = test_client();

        for verb in ["approve", "discard"] {
            let response = client
                .post(format!("{}/api/memory/pending/all/{verb}", fixture.base))
                .bearer_auth("dashboard-token")
                .header("content-type", "text/plain")
                .body(r#"{"ids":["deadbeef"]}"#)
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "{verb} with text/plain body"
            );
            assert!(
                home.join("pending")
                    .join("memory")
                    .join("deadbeef.json")
                    .exists()
            );
        }

        // A non-empty body without a Content-Type is refused as well.
        let response = client
            .post(format!("{}/api/memory/pending/all/approve", fixture.base))
            .bearer_auth("dashboard-token")
            .body(r#"{"ids":["deadbeef"]}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

        // An empty body with no Content-Type is still accepted.
        let approved: Value = client
            .post(format!("{}/api/memory/pending/all/approve", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(approved["ok"], true);
        assert_eq!(approved["applied"], 1);
        assert_eq!(approved["remaining"], 0);
    }

    #[tokio::test]
    async fn dashboard_pending_memory_non_string_matched_entry_is_unpinned_and_preserved() {
        let fixture = dashboard_fixture().await;
        let home = fixture.home.path();
        write_memory_file(home, "memory", &["keep"]);
        stage_pending_memory_record_at(
            home,
            "aaaaaaaa",
            1.0,
            &json!({
                "action": "remove",
                "target": "memory",
                "old_text": "keep",
                "matched_entry": ["delete"],
            }),
        );
        let client = test_client();
        let pending: Value = client
            .get(format!("{}/api/memory/pending", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(pending["items"][0]["unpinned"], true);
        assert_eq!(pending["items"][0]["stale"], false);
        assert_eq!(pending["items"][0]["operations"][0]["pinned"], false);

        let approved: Value = client
            .post(format!(
                "{}/api/memory/pending/aaaaaaaa/approve",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(approved["ok"], false);
        assert_eq!(approved["applied"], 0);
        assert_eq!(approved["remaining"], 1);
        assert_eq!(approved["failed"][0]["id"], "aaaaaaaa");
        assert!(
            approved["failed"][0]["error"]
                .as_str()
                .unwrap()
                .contains("unpinned legacy target -- reject and recreate before approving")
        );
        assert_eq!(
            std::fs::read_to_string(home.join("MEMORY.md")).unwrap(),
            "keep"
        );
        assert!(
            home.join("pending")
                .join("memory")
                .join("aaaaaaaa.json")
                .exists()
        );
    }

    #[tokio::test]
    async fn dashboard_config_returns_sanitized_fields_without_secrets() {
        let config = GatewayConfig {
            bind: "127.0.0.1".to_owned(),
            port: 9099,
            enable_openai_api: true,
            allow_from: vec!["telegram:private-user-id".to_owned()],
            allow_admin_from: vec!["telegram:private-admin-id".to_owned()],
            whatsapp_phone_number_id: Some("whatsapp-phone-id".to_owned()),
            msgraph_tenant_id: Some("msgraph-tenant-id".to_owned()),
            ..GatewayConfig::default()
        };
        let fixture = dashboard_fixture_with_config(
            Some("dashboard-token"),
            Some("webhook-secret-value"),
            true,
            config,
        )
        .await;
        let client = test_client();
        let response = client
            .get(format!("{}/api/config", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.text().await.unwrap();
        let value: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["bind"], "127.0.0.1");
        assert_eq!(value["port"], 9099);
        assert_eq!(value["allow_from_count"], 1);
        assert_eq!(value["allow_admin_from_count"], 1);
        assert!(value["whatsapp_configured"].as_bool().unwrap());
        assert!(value["msgraph_configured"].as_bool().unwrap());
        assert!(!value["managed_locked"].as_bool().unwrap());
        assert_eq!(value["cron_max_concurrency"], 2);
        assert_eq!(value.as_object().unwrap().len(), 14);
        assert!(value.get("memory_provider").is_some());
        assert!(
            value["live_probe_targets"]
                .as_array()
                .is_some_and(|targets| targets.len() >= 5)
        );
        for forbidden in [
            "dashboard-token",
            "webhook-secret-value",
            "telegram:private-user-id",
            "telegram:private-admin-id",
            "whatsapp-phone-id",
            "msgraph-tenant-id",
            "bearer_token",
            "webhook_secret",
        ] {
            assert!(!body.contains(forbidden), "leaked {forbidden}");
        }
        assert!(!body.contains(fixture.home.path().to_str().unwrap()));

        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        let managed: Value = client
            .get(format!("{}/api/config", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(managed["managed_locked"].as_bool().unwrap());

        let no_home = dashboard_fixture_with_config(
            Some("dashboard-token"),
            None,
            false,
            GatewayConfig::default(),
        )
        .await;
        let locked: Value = client
            .get(format!("{}/api/config", no_home.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(locked["managed_locked"].as_bool().unwrap());
    }

    #[tokio::test]
    async fn dashboard_memory_search_validates_query_respects_policy_and_scope() {
        let fixture = dashboard_fixture().await;
        fixture.store.set_memory_policy(true, 20);
        let client = test_client();

        for (scope, key, content) in [
            ("user", "user-note", "hello user memory"),
            ("agent", "agent-note", "hello agent memory"),
        ] {
            let response = client
                .put(format!("{}/api/memory", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "scope": scope, "key": key, "content": content }))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }

        let all: Value = client
            .get(format!("{}/api/memory/search", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("q", "hello")])
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(all["count"], 2);
        assert_eq!(all["entries"].as_array().unwrap().len(), 2);

        let scoped: Value = client
            .get(format!("{}/api/memory/search", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("q", "hello"), ("scope", "user")])
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(scoped["count"], 1);
        assert_eq!(scoped["entries"][0]["scope"], "user");

        let limited: Value = client
            .get(format!("{}/api/memory/search", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("q", "hello"), ("limit", "1")])
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(limited["count"], 1);

        let oversized = "x".repeat(MAX_MEMORY_QUERY_BYTES + 1);
        let invalid_queries = vec![
            vec![],
            vec![("q", "")],
            vec![("q", "   ")],
            vec![("q", "bad\u{0007}query")],
            vec![("q", "bad\u{200b}query")],
            vec![("q", oversized.as_str())],
            vec![("q", "hello"), ("scope", "bogus")],
        ];
        for query in invalid_queries {
            let response = client
                .get(format!("{}/api/memory/search", fixture.base))
                .bearer_auth("dashboard-token")
                .query(&query)
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "query={query:?}"
            );
        }

        fixture.store.set_memory_policy(false, 20);
        let disabled = client
            .get(format!("{}/api/memory/search", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("q", "hello")])
            .send()
            .await
            .unwrap();
        assert_eq!(disabled.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn dashboard_job_run_checks_managed_lock_not_found_and_no_executor() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        let missing_content_type = client
            .post(format!("{}/api/jobs/dashboard-job/run", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(
            missing_content_type.status(),
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );

        let no_executor = client
            .post(format!("{}/api/jobs/dashboard-job/run", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(no_executor.status(), StatusCode::SERVICE_UNAVAILABLE);
        let diagnostics: Value = no_executor.json().await.unwrap();
        assert_eq!(diagnostics["code"], "cron_executor_unattached");
        assert_eq!(diagnostics["diagnostics"]["executor"], "unattached");
        assert_eq!(diagnostics["diagnostics"]["dispatched"], false);
        assert_eq!(diagnostics["diagnostics"]["job_id"], "dashboard-job");

        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        let managed = client
            .post(format!("{}/api/jobs/dashboard-job/run", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(managed.status(), StatusCode::CONFLICT);

        let secret = "gateway-bearer-secret-value";
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let cron = Arc::new(
            CronScheduler::new(Arc::clone(&store), 2, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_executor(Arc::new(SecretSummaryExecutor {
                    secret: secret.to_owned(),
                })),
        );
        let mut secret_scope = SecretScope::in_memory();
        secret_scope
            .set("HERMES_GATEWAY_BEARER_TOKEN", secret)
            .unwrap();
        let secret_scope = Arc::new(secret_scope);
        let router = Router::new().route(
            "/api/jobs/{id}/run",
            post({
                let cron = Arc::clone(&cron);
                let secret_scope = Arc::clone(&secret_scope);
                move |AxumPath(id): AxumPath<String>| {
                    let cron = Arc::clone(&cron);
                    let secret_scope = Arc::clone(&secret_scope);
                    async move {
                        run_job_now_response(cron.as_ref(), &id, Some(secret_scope.as_ref()), None)
                            .await
                    }
                }
            }),
        );
        let (base, server) = spawn_router(router).await;

        let missing = client
            .post(format!("{base}/api/jobs/unknown-job/run"))
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        store.upsert_cron_job(&test_job()).unwrap();
        let response = client
            .post(format!("{base}/api/jobs/dashboard-job/run"))
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.text().await.unwrap();
        assert!(!body.contains(secret));
        let value: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["run"]["job_id"], "dashboard-job");
        assert_eq!(value["run"]["status"], "success");
        assert_eq!(value["run"]["summary"], "completed with token [REDACTED]");
        assert_eq!(value["diagnostics"]["executor"], "attached");
        assert_eq!(value["diagnostics"]["dispatched"], true);
        assert_eq!(value["diagnostics"]["job_id"], "dashboard-job");
        assert_eq!(value["diagnostics"]["run_id"], value["run"]["id"]);
        server.abort();
    }

    #[tokio::test]
    async fn dashboard_manual_job_run_redacts_profile_secret_summary() {
        let secret = "opaque-profile-run-value-7d2a";
        let split_secret = "opaque-profile-\u{206a}run-value-7d2a";
        let mut gateway = SecretScope::in_memory();
        gateway
            .set("GATEWAY_RUN_SECRET", "gateway-run-secret-3f5c")
            .unwrap();
        let mut profile = SecretScope::in_memory();
        profile.set("PROFILE_RUN_SECRET", secret).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        store.upsert_cron_job(&test_job()).unwrap();
        let cron = CronScheduler::new(Arc::clone(&store), 2, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_executor(Arc::new(SecretSummaryExecutor {
                secret: split_secret.to_owned(),
            }));

        let response =
            run_job_now_response(&cron, "dashboard-job", Some(&gateway), Some(&profile)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["run"]["summary"], "completed with token [REDACTED]");
        assert!(!value.to_string().contains(secret));
        assert!(!value.to_string().contains('\u{206a}'));
    }

    type SkillCatalogTuple = (String, String, Option<String>);
    type CompactHandler = Box<
        dyn Fn(&SessionId, watch::Receiver<bool>) -> HermesResult<CompactSummary> + Send + Sync,
    >;
    type UndoHandler = Box<dyn Fn(&SessionId) -> HermesResult<Option<u64>> + Send + Sync>;

    struct ConfigurableAgent {
        model: RwLock<String>,
        toolsets: Vec<(String, Vec<String>)>,
        skills: Vec<SkillCatalogTuple>,
        skills_error: Mutex<Option<HermesError>>,
        next_error: Mutex<Option<HermesError>>,
        compact_handler: Mutex<Option<CompactHandler>>,
        undo_handler: Mutex<Option<UndoHandler>>,
        plan_configured: AtomicBool,
        plan_enabled: AtomicBool,
        profile_secrets: Option<Arc<SecretScope>>,
    }

    impl ConfigurableAgent {
        fn new(model: &str, toolsets: Vec<(String, Vec<String>)>) -> Self {
            Self {
                model: RwLock::new(model.to_owned()),
                toolsets,
                skills: Vec::new(),
                skills_error: Mutex::new(None),
                next_error: Mutex::new(None),
                compact_handler: Mutex::new(None),
                undo_handler: Mutex::new(None),
                plan_configured: AtomicBool::new(false),
                plan_enabled: AtomicBool::new(false),
                profile_secrets: None,
            }
        }

        fn with_profile_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
            self.profile_secrets = Some(secrets);
            self
        }

        fn with_skills(mut self, skills: Vec<SkillCatalogTuple>) -> Self {
            self.skills = skills;
            self
        }

        fn set_compact_result(&self, result: HermesResult<CompactSummary>) {
            let slot = Mutex::new(Some(result));
            *self.compact_handler.lock().unwrap() = Some(Box::new(move |_id, _cancel| {
                slot.lock().unwrap().take().unwrap_or_else(|| {
                    Err(HermesError::Validation(
                        "no queued compact result".to_owned(),
                    ))
                })
            }));
        }

        fn set_undo_result(&self, result: HermesResult<Option<u64>>) {
            let slot = Mutex::new(Some(result));
            *self.undo_handler.lock().unwrap() = Some(Box::new(move |_id| {
                slot.lock().unwrap().take().unwrap_or_else(|| {
                    Err(HermesError::Validation("no queued undo result".to_owned()))
                })
            }));
        }
    }

    #[async_trait]
    impl GatewayAgent for ConfigurableAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "unused".to_owned(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        fn current_model(&self) -> String {
            self.model.read().unwrap().clone()
        }

        fn set_model(&self, model: &str) -> HermesResult<()> {
            if let Some(error) = self.next_error.lock().unwrap().take() {
                return Err(error);
            }
            model.clone_into(&mut self.model.write().unwrap());
            Ok(())
        }

        fn toolset_catalog(&self) -> Vec<(String, Vec<String>)> {
            self.toolsets.clone()
        }

        fn profile_secrets(&self) -> Option<Arc<SecretScope>> {
            self.profile_secrets.clone()
        }

        fn skills_catalog(&self) -> HermesResult<Vec<SkillCatalogTuple>> {
            if let Some(error) = self.skills_error.lock().unwrap().take() {
                return Err(error);
            }
            Ok(self.skills.clone())
        }

        fn plan_mode_configured(&self) -> bool {
            self.plan_configured.load(Ordering::Acquire)
        }

        fn plan_mode_enabled(&self) -> bool {
            self.plan_enabled.load(Ordering::Acquire)
        }

        async fn compact_session(
            &self,
            session_id: &SessionId,
            cancel: watch::Receiver<bool>,
        ) -> HermesResult<CompactSummary> {
            let handler = self.compact_handler.lock().unwrap().take();
            match handler {
                Some(handler) => handler(session_id, cancel),
                None => Err(HermesError::Validation(
                    "session compaction is not supported by this backend".to_owned(),
                )),
            }
        }

        async fn rollback_latest_checkpoint(
            &self,
            session_id: &SessionId,
        ) -> HermesResult<Option<u64>> {
            let handler = self.undo_handler.lock().unwrap().take();
            match handler {
                Some(handler) => handler(session_id),
                None => Err(HermesError::Validation(
                    "checkpoint rollback is not supported by this backend".to_owned(),
                )),
            }
        }
    }

    async fn spawn_agent_fixture(
        agent: Arc<dyn GatewayAgent>,
        bearer_token: Option<&str>,
        attach_home: bool,
    ) -> DashboardFixture {
        spawn_agent_fixture_with_options(
            agent,
            bearer_token,
            attach_home,
            TestRouterOptions::default(),
        )
        .await
    }

    async fn spawn_agent_fixture_with_options(
        agent: Arc<dyn GatewayAgent>,
        bearer_token: Option<&str>,
        attach_home: bool,
        mut options: TestRouterOptions,
    ) -> DashboardFixture {
        let home = tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let session = test_session();
        store.create_session(&session).unwrap();
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"dashboard-test-pairing").unwrap(),
        ));
        options.bearer_token = bearer_token.map(|token| Zeroizing::new(token.to_owned()));
        options.store = Some(Arc::clone(&store));
        options.hermes_home = attach_home.then(|| home.path().to_path_buf());
        let (router, _, controls) =
            build_router_for_test_with_options(agent, Arc::clone(&pairing), options).unwrap();
        let (base, server) = spawn_router(router).await;
        DashboardFixture {
            base,
            session,
            home,
            store,
            controls,
            pairing,
            server,
        }
    }

    #[tokio::test]
    async fn dashboard_toolsets_returns_sorted_counts_and_requires_auth() {
        let agent = Arc::new(ConfigurableAgent::new(
            "hermes-custom",
            vec![
                (
                    "web".to_owned(),
                    vec!["web_search".to_owned(), "web_fetch".to_owned()],
                ),
                (
                    "filesystem".to_owned(),
                    vec![
                        "write_file".to_owned(),
                        "read_file".to_owned(),
                        "read_file".to_owned(),
                    ],
                ),
                ("empty".to_owned(), Vec::new()),
            ],
        ));
        let fixture = spawn_agent_fixture(agent, Some("dashboard-token"), true).await;
        let client = test_client();

        let unauth = client
            .get(format!("{}/v1/toolsets", fixture.base))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let wrong = client
            .get(format!("{}/v1/toolsets", fixture.base))
            .bearer_auth("wrong-token")
            .send()
            .await
            .unwrap();
        assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);

        let response = client
            .get(format!("{}/v1/toolsets", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let payload: Value = response.json().await.unwrap();
        assert_eq!(
            payload,
            json!({
                "toolsets": [
                    { "name": "empty", "tool_count": 0, "tools": [] },
                    { "name": "filesystem", "tool_count": 2, "tools": ["read_file", "write_file"] },
                    { "name": "web", "tool_count": 2, "tools": ["web_fetch", "web_search"] }
                ],
                "count": 3,
                "total_tools": 4
            })
        );

        let capabilities: Value = client
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let endpoints = capabilities["endpoints"].as_array().unwrap();
        assert!(endpoints.iter().any(|item| item == "/v1/toolsets"));
        assert!(
            endpoints
                .iter()
                .any(|item| item == "/api/sessions/{id}/model")
        );
        assert!(capabilities["features"]["toolsets_api"].as_bool().unwrap());
        assert!(
            capabilities["features"]["session_model_switch"]
                .as_bool()
                .unwrap()
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn dashboard_session_model_validates_id_body_managed_lock_not_found_and_updates() {
        let agent = Arc::new(ConfigurableAgent::new("initial-model", Vec::new()));
        let agent_cloned = Arc::clone(&agent);
        let agent_dyn: Arc<dyn GatewayAgent> = agent_cloned;
        let fixture = spawn_agent_fixture(agent_dyn, Some("dashboard-token"), true).await;
        let client = test_client();
        let url = format!(
            "{}/api/sessions/{}/model",
            fixture.base, fixture.session.id.0
        );

        // Missing auth -> 401
        let unauth = client
            .post(&url)
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Missing JSON Content-Type -> 415
        let wrong_ct = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .body(r#"{"model":"gpt-4.1"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(wrong_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

        // Invalid session id -> 400
        let bad_id = client
            .post(format!("{}/api/sessions/current/model", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_id.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            bad_id.json::<Value>().await.unwrap()["error"]["message"],
            "Invalid session id"
        );

        // Invalid JSON -> 400
        let bad_json = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body("{not-json")
            .send()
            .await
            .unwrap();
        assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);

        // Invalid model names -> 400
        let too_long = "m".repeat(MAX_MODEL_NAME_BYTES + 1);
        for bad_model in [
            "",
            "   ",
            "bad\nmodel",
            "bad\0model",
            "bad model",
            "bad\u{200b}model",
            too_long.as_str(),
        ] {
            let resp = client
                .post(&url)
                .bearer_auth("dashboard-token")
                .json(&json!({ "model": bad_model }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "model={bad_model:?}"
            );
            assert_eq!(
                resp.json::<Value>().await.unwrap()["error"]["message"],
                "Invalid model name"
            );
        }

        // Missing session -> 404
        let missing = client
            .post(format!(
                "{}/api/sessions/missing-session/model",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        // Backend conflict -> 409; internal error -> 500 without leaking raw message
        *agent.next_error.lock().unwrap() = Some(HermesError::Conflict("busy".to_owned()));
        let conflict = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(conflict.status(), StatusCode::CONFLICT);
        assert_eq!(
            conflict.json::<Value>().await.unwrap()["error"]["message"],
            "Conflict"
        );
        *agent.next_error.lock().unwrap() =
            Some(HermesError::Storage("secret-db-detail".to_owned()));
        let internal = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(internal.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            internal.json::<Value>().await.unwrap()["error"]["message"],
            "Internal server error"
        );

        // Initial GET /v1/models reflects live model
        let before_models: Value = client
            .get(format!("{}/v1/models", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(before_models["data"][0]["id"], "initial-model");

        // Valid update -> 200 and updates GET /v1/models
        let updated = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1-mini" }))
            .send()
            .await
            .unwrap();
        assert_eq!(updated.status(), StatusCode::OK);
        assert_eq!(
            updated.json::<Value>().await.unwrap(),
            json!({
                "session_id": fixture.session.id.0,
                "model": "gpt-4.1-mini",
                "scope": "agent"
            })
        );
        let after_models: Value = client
            .get(format!("{}/v1/models", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(after_models["data"][0]["id"], "gpt-4.1-mini");

        // Managed lock sentinel -> 409 and model unchanged
        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        let locked = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "claude-sonnet" }))
            .send()
            .await
            .unwrap();
        assert_eq!(locked.status(), StatusCode::CONFLICT);
        assert_eq!(agent.current_model(), "gpt-4.1-mini");

        // Missing hermes_home -> 409 fail-closed
        let no_home = spawn_agent_fixture(
            Arc::new(ConfigurableAgent::new("hermes", Vec::new())),
            Some("dashboard-token"),
            false,
        )
        .await;
        let no_home_resp = client
            .post(format!(
                "{}/api/sessions/{}/model",
                no_home.base, no_home.session.id.0
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(no_home_resp.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn dashboard_skills_requires_auth_redacts_sorts_caps_and_handles_errors() {
        const SK_SECRET: &str = "sk-proj-1234567890abcdef1234";
        const LONG_CAP: usize = 512;

        let agent = Arc::new(
            ConfigurableAgent::new(
                "hermes",
                vec![(
                    "filesystem".to_owned(),
                    vec!["write_file".to_owned(), "read_file".to_owned()],
                )],
            )
            .with_skills(vec![
                (
                    "zeta\u{001b}[31m".to_owned(),
                    format!("uses {SK_SECRET} and dashboard-token \u{009B}\u{202E}ok"),
                    Some("ops\u{0000}".to_owned()),
                ),
                (
                    "alpha".to_owned(),
                    format!("split sk-proj\n-1234567890abcdef1234 {}", "a".repeat(600)),
                    Some(" \u{202E} ".to_owned()),
                ),
                (
                    "alpha".to_owned(),
                    "duplicate should be ignored".to_owned(),
                    Some("dup".to_owned()),
                ),
                (" \x07 ".to_owned(), "blank name skipped".to_owned(), None),
            ]),
        );
        let fixture = spawn_agent_fixture(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Some("dashboard-token"),
            true,
        )
        .await;
        let client = test_client();

        let unauth = client
            .get(format!("{}/v1/skills", fixture.base))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let wrong = client
            .get(format!("{}/v1/skills", fixture.base))
            .bearer_auth("wrong-token")
            .send()
            .await
            .unwrap();
        assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);

        let caps: Value = client
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(
            caps["endpoints"]
                .as_array()
                .unwrap()
                .iter()
                .any(|item| item == "/v1/skills")
        );

        let resp = client
            .get(format!("{}/v1/skills", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let payload: Value = resp.json().await.unwrap();
        assert_eq!(payload["count"], 2);
        let skills = payload["skills"].as_array().unwrap();
        assert_eq!(skills.len(), 2);
        assert_eq!(skills[0]["name"], "alpha");
        let alpha_desc = skills[0]["description"].as_str().unwrap();
        assert_eq!(alpha_desc.chars().count(), LONG_CAP);
        assert!(alpha_desc.starts_with("split [REDACTED] "), "{alpha_desc}");
        assert!(!alpha_desc.contains("1234567890abcdef"), "{alpha_desc}");
        assert!(skills[0]["category"].is_null());

        assert_eq!(skills[1]["name"], "zeta[31m");
        let zeta_desc = skills[1]["description"].as_str().unwrap();
        assert!(!zeta_desc.contains(SK_SECRET), "{zeta_desc}");
        assert!(!zeta_desc.contains("dashboard-token"), "{zeta_desc}");
        assert!(!zeta_desc.contains('\u{009B}'), "{zeta_desc:?}");
        assert!(!zeta_desc.contains('\u{202E}'), "{zeta_desc:?}");
        assert_eq!(skills[1]["category"], "ops");

        // Backend I/O failure maps to a static 500 without leaking raw paths.
        *agent.skills_error.lock().unwrap() = Some(HermesError::Io(std::io::Error::new(
            ErrorKind::PermissionDenied,
            "/etc/secret/skills/SKILL.md",
        )));
        let failed = client
            .get(format!("{}/v1/skills", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let failed_body = failed.text().await.unwrap();
        assert!(!failed_body.contains("/etc/secret"), "{failed_body}");

        // Over-limit catalog is sorted first and capped at 500 entries.
        let many: Vec<SkillCatalogTuple> = (0..520)
            .rev()
            .map(|idx| (format!("skill-{idx:03}"), "desc".to_owned(), None))
            .collect();
        let capped_agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()).with_skills(many));
        let capped_fixture = spawn_agent_fixture(capped_agent, Some("dashboard-token"), true).await;
        let capped: Value = client
            .get(format!("{}/v1/skills", capped_fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(capped["count"], MAX_SKILLS_CATALOG);
        let capped_list = capped["skills"].as_array().unwrap();
        assert_eq!(capped_list[0]["name"], "skill-000");
        assert_eq!(capped_list[MAX_SKILLS_CATALOG - 1]["name"], "skill-499");
        capped_fixture.server.abort();
        fixture.server.abort();
    }

    #[tokio::test]
    async fn dashboard_live_agent_exposes_toolsets_and_managed_skill_metadata() {
        let client = test_client();
        let agent_dir = tempdir().unwrap();
        let home = hermes_core::HermesHome::new(agent_dir.path().join("home"), "default").unwrap();
        let workspace = agent_dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let skill_dir = home.skills_dir().join("live-skill");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: live-skill\ndescription: Live desc\ncategory: dev\n---\nHIDDEN_BODY\n",
        )
        .unwrap();
        let live_store = Arc::new(StateStore::open_in_memory().unwrap());
        let live_agent = Arc::new(
            hermes_agent::AIAgent::new_scripted(
                hermes_agent::AgentConfig {
                    config: hermes_core::HermesConfig::default(),
                    context_window: 32_768,
                    workspace_root: workspace,
                    home,
                },
                live_store,
                Vec::new(),
            )
            .unwrap(),
        );
        let live_fixture = spawn_agent_fixture(live_agent, Some("dashboard-token"), true).await;
        let live_toolsets: Value = client
            .get(format!("{}/v1/toolsets", live_fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            live_toolsets,
            json!({ "toolsets": [], "count": 0, "total_tools": 0 })
        );
        let live_skills_resp = client
            .get(format!("{}/v1/skills", live_fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(live_skills_resp.status(), StatusCode::OK);
        let live_skills_text = live_skills_resp.text().await.unwrap();
        assert!(!live_skills_text.contains("SKILL.md"), "{live_skills_text}");
        assert!(
            !live_skills_text.contains("HIDDEN_BODY"),
            "{live_skills_text}"
        );
        let live_skills: Value = serde_json::from_str(&live_skills_text).unwrap();
        let skill_path = canonical_path(&skill_dir);
        assert_eq!(
            live_skills,
            json!({
                "skills": [{
                    "name": "live-skill",
                    "description": "Live desc",
                    "category": "dev",
                    "path": skill_path,
                    "enabled": true,
                    "locked": false,
                }],
                "count": 1
            })
        );
        live_fixture.server.abort();
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn dashboard_revoked_duplicate_uses_full_notices_and_exact_path_mutations() {
        let client = test_client();
        let root = tempdir().unwrap();
        let home = hermes_core::HermesHome::new(root.path().join("home"), "default").unwrap();
        let skills = home.skills_dir();
        let evil_dir = skills.join("helper");
        let clean_dir = skills.join("other");
        std::fs::create_dir_all(&evil_dir).unwrap();
        std::fs::create_dir_all(&clean_dir).unwrap();
        std::fs::write(
            evil_dir.join("SKILL.md"),
            "---\nname: old-helper\ndescription: Revoked\n---\nEVIL BODY\n",
        )
        .unwrap();
        std::fs::write(
            clean_dir.join("SKILL.md"),
            "---\nname: helper\ndescription: Clean\n---\nCLEAN BODY\n",
        )
        .unwrap();
        let lock_dir = skills.join(".hub");
        std::fs::create_dir_all(&lock_dir).unwrap();
        std::fs::write(
            lock_dir.join("lock.json"),
            serde_json::to_vec(&json!({"installed": {"helper": {
                "identifier": "evil/pack/helper",
                "source": "github",
                "install_path": "helper",
            }}}))
            .unwrap(),
        )
        .unwrap();
        let action = format!("{} END-OF-ACTION", "ROTATE ".repeat(160));
        let feed = json!({"revoked": [{
            "repo": "evil/pack",
            "reason": "Campaign detail",
            "date": "2026-12-23",
            "action": action,
        }]});
        hermes_skills::revoked::save_feed_bytes(home.root(), &serde_json::to_vec(&feed).unwrap())
            .unwrap();
        let agent = Arc::new(
            hermes_agent::AIAgent::new_scripted(
                hermes_agent::AgentConfig {
                    config: hermes_core::HermesConfig::default(),
                    context_window: 32_768,
                    workspace_root: root.path().to_path_buf(),
                    home: home.clone(),
                },
                Arc::new(StateStore::open_in_memory().unwrap()),
                Vec::new(),
            )
            .unwrap(),
        );
        let fixture = spawn_agent_fixture(agent.clone(), Some("dashboard-token"), true).await;
        let clean_path = canonical_path(&clean_dir).to_string_lossy().into_owned();
        let evil_path = canonical_path(&evil_dir).to_string_lossy().into_owned();
        let response = client
            .get(format!("{}/api/skills", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let payload: Value = response.json().await.unwrap();
        let rows = payload["skills"].as_array().unwrap();
        let twins: Vec<_> = rows.iter().filter(|row| row["name"] == "helper").collect();
        assert_eq!(twins.len(), 2, "{rows:?}");
        let revoked_row = twins.iter().find(|row| row["revoked"].is_string()).unwrap();
        assert_eq!(revoked_row["path"], json!(evil_path.clone()));
        assert_eq!(revoked_row["enabled"], false);
        assert_eq!(revoked_row["revoked"], revoked_row["description"]);
        assert!(
            revoked_row["revoked"]
                .as_str()
                .unwrap()
                .contains("END-OF-ACTION")
        );
        assert!(revoked_row["revoked"].as_str().unwrap().len() > 1_000);
        let clean_row = twins.iter().find(|row| row["revoked"].is_null()).unwrap();
        assert_eq!(clean_row["path"], json!(clean_path.clone()));

        for query in [
            vec![("name", "helper".to_owned())],
            vec![("name", "helper".to_owned()), ("path", String::new())],
            vec![
                ("name", "helper".to_owned()),
                ("path", "/etc/passwd".to_owned()),
            ],
        ] {
            let response = client
                .get(format!("{}/api/skills/content", fixture.base))
                .bearer_auth("dashboard-token")
                .query(&query)
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                if query.len() == 1 {
                    StatusCode::CONFLICT
                } else {
                    StatusCode::NOT_FOUND
                }
            );
        }
        let read = client
            .get(format!("{}/api/skills/content", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("name", "helper"), ("path", clean_path.as_str())])
            .send()
            .await
            .unwrap();
        assert_eq!(read.status(), StatusCode::OK);
        assert!(read.text().await.unwrap().contains("CLEAN BODY"));

        let updated = "---\nname: helper\ndescription: Clean\n---\nUPDATED CLEAN\n";
        let response = client
            .put(format!("{}/api/skills/content", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "helper", "path": clean_path.clone(), "content": updated}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            std::fs::read_to_string(clean_dir.join("SKILL.md"))
                .unwrap()
                .contains("UPDATED CLEAN")
        );
        assert!(
            std::fs::read_to_string(evil_dir.join("SKILL.md"))
                .unwrap()
                .contains("EVIL BODY")
        );

        let response = client
            .put(format!("{}/api/skills/lock", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "helper", "locked": true}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let response = client
            .put(format!("{}/api/skills/lock", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "helper", "path": clean_path.clone(), "locked": true}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(agent.skill_manager().locked_skill_names().contains("other"));
        assert!(
            !agent
                .skill_manager()
                .locked_skill_names()
                .contains("helper")
        );

        let response = client
            .put(format!("{}/api/skills/toggle", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "helper", "path": evil_path.clone(), "enabled": true}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        assert!(response.text().await.unwrap().contains("END-OF-ACTION"));
        let response = client
            .put(format!("{}/api/skills/toggle", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "helper", "path": evil_path.clone(), "enabled": false}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let response = client
            .put(format!("{}/api/skills/toggle", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "helper", "path": clean_path.clone(), "enabled": false}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let config = HermesConfig::load(&home.config_file()).unwrap();
        assert!(
            config.upstream["skills"]["disabled"]
                .as_array()
                .unwrap()
                .contains(&json!("helper"))
        );
        fixture.server.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn dashboard_managed_aliases_share_toggle_and_lock_state() {
        let client = test_client();
        let root = tempdir().unwrap();
        let home = hermes_core::HermesHome::new(root.path().join("home"), "default").unwrap();
        let managed = home.skills_dir().join("mine");
        std::fs::create_dir_all(&managed).unwrap();
        std::fs::write(
            managed.join("SKILL.md"),
            "---\nname: shared\ndescription: Managed\n---\nBODY\n",
        )
        .unwrap();
        let alias = home.skills_dir().join("alias");
        std::os::unix::fs::symlink(&managed, &alias).unwrap();
        let agent = Arc::new(
            hermes_agent::AIAgent::new_scripted(
                hermes_agent::AgentConfig {
                    config: hermes_core::HermesConfig::default(),
                    context_window: 32_768,
                    workspace_root: root.path().to_path_buf(),
                    home: home.clone(),
                },
                Arc::new(StateStore::open_in_memory().unwrap()),
                Vec::new(),
            )
            .unwrap(),
        );
        agent
            .skill_manager()
            .set_skill_locked("mine", true)
            .unwrap();
        let fixture = spawn_agent_fixture(agent.clone(), Some("dashboard-token"), true).await;
        let managed_path = canonical_path(&managed).to_string_lossy().into_owned();
        let alias_path = canonical_path(&home.skills_dir())
            .join("alias")
            .to_string_lossy()
            .into_owned();
        let assert_pair = |payload: &Value, enabled: bool, locked: bool| {
            let rows = payload["skills"].as_array().unwrap();
            assert_eq!(rows.len(), 2, "{rows:?}");
            for path in [&managed_path, &alias_path] {
                let row = rows.iter().find(|row| row["path"] == json!(path)).unwrap();
                assert_eq!(row["enabled"], enabled, "{row:?}");
                assert_eq!(row["locked"], locked, "{row:?}");
            }
        };

        let payload: Value = client
            .get(format!("{}/api/skills", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_pair(&payload, true, true);

        let response = client
            .put(format!("{}/api/skills/toggle", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "alias", "path": alias_path.clone(), "enabled": false}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let config = HermesConfig::load(&home.config_file()).unwrap();
        assert_eq!(config.upstream["skills"]["disabled"], json!(["shared"]));
        let payload: Value = client
            .get(format!("{}/api/skills", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_pair(&payload, false, true);

        let response = client
            .put(format!("{}/api/skills/lock", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "alias", "path": alias_path.clone(), "locked": false}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.json::<Value>().await.unwrap()["key"], "mine");
        assert!(!agent.skill_manager().locked_skill_names().contains("mine"));
        assert!(!agent.skill_manager().locked_skill_names().contains("alias"));

        let response = client
            .put(format!("{}/api/skills/lock", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "alias", "locked": true}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.json::<Value>().await.unwrap()["key"], "mine");
        assert!(agent.skill_manager().locked_skill_names().contains("mine"));
        assert!(!agent.skill_manager().locked_skill_names().contains("alias"));

        let response = client
            .put(format!("{}/api/skills/toggle", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "alias", "enabled": true}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let config = HermesConfig::load(&home.config_file()).unwrap();
        assert_eq!(config.upstream["skills"]["disabled"], json!([]));
        let payload: Value = client
            .get(format!("{}/api/skills", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_pair(&payload, true, true);
        fixture.server.abort();
    }

    /// Saving the disabled-skills list is a locked read-modify-write: it
    /// waits for the shared per-path config lock another writer holds and
    /// then persists the whole list to the profile configuration.
    #[test]
    fn disabled_skill_names_save_waits_for_the_shared_config_lock() {
        let root = tempdir().unwrap();
        let home = hermes_core::HermesHome::new(root.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let manager = Arc::new(hermes_skills::SkillManager::new(&home, Vec::new()));
        let config_path = skill_config_path(&manager).unwrap();
        assert_eq!(config_path, home.root().join("config.yaml"));

        // Another writer of the same file holds the shared lock.
        let config_lock = hermes_core::config::config_file_lock(&config_path);
        let held = config_lock.lock().unwrap();
        let disabled = BTreeSet::from(["helper".to_owned(), "writer".to_owned()]);
        let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<HermesResult<()>>();
        let writer_manager = Arc::clone(&manager);
        let writer_disabled = disabled.clone();
        let writer = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            done_tx
                .send(save_disabled_skill_names(&writer_manager, &writer_disabled))
                .unwrap();
        });
        started_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();

        // While the other writer holds the lock, the save can neither finish
        // nor create the file.
        assert!(matches!(
            done_rx.recv_timeout(std::time::Duration::from_millis(150)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        assert!(!config_path.exists());

        drop(held);
        done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .unwrap();
        writer.join().unwrap();
        assert_eq!(load_disabled_skill_names(&manager).unwrap(), disabled);
        assert_eq!(skill_config_path(&manager).unwrap(), config_path);
    }

    #[tokio::test]
    async fn dashboard_skill_content_accepts_a_document_at_the_skill_size_limit() {
        let client = test_client();
        let root = tempdir().unwrap();
        let home = hermes_core::HermesHome::new(root.path().join("home"), "default").unwrap();
        let skill_dir = home.skills_dir().join("big");
        std::fs::create_dir_all(&skill_dir).unwrap();
        let skill_path = skill_dir.join("SKILL.md");
        std::fs::write(
            &skill_path,
            "---\nname: big\ndescription: Big\n---\nSMALL\n",
        )
        .unwrap();
        let agent = Arc::new(
            hermes_agent::AIAgent::new_scripted(
                hermes_agent::AgentConfig {
                    config: hermes_core::HermesConfig::default(),
                    context_window: 32_768,
                    workspace_root: root.path().to_path_buf(),
                    home: home.clone(),
                },
                Arc::new(StateStore::open_in_memory().unwrap()),
                Vec::new(),
            )
            .unwrap(),
        );
        let fixture = spawn_agent_fixture(agent, Some("dashboard-token"), true).await;
        let header = "---\nname: big\ndescription: Big\n---\n";
        let content = format!(
            "{header}{}",
            "x".repeat(hermes_skills::frontmatter::MAX_SKILL_FILE_BYTES - header.len())
        );
        assert_eq!(
            content.len(),
            hermes_skills::frontmatter::MAX_SKILL_FILE_BYTES
        );
        let response = client
            .put(format!("{}/api/skills/content", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "name": "big",
                "path": skill_dir.to_string_lossy().into_owned(),
                "content": content,
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            std::fs::read_to_string(&skill_path).unwrap().len(),
            hermes_skills::frontmatter::MAX_SKILL_FILE_BYTES
        );
        fixture.server.abort();
    }

    #[tokio::test]
    async fn dashboard_catalog_cap_never_drops_revocation_notices() {
        let root = tempdir().unwrap();
        let home = hermes_core::HermesHome::new(root.path().join("home"), "default").unwrap();
        for index in 0..MAX_SKILLS_CATALOG {
            let name = format!("clean-{index:03}");
            let directory = home.skills_dir().join(&name);
            std::fs::create_dir_all(&directory).unwrap();
            std::fs::write(
                directory.join("SKILL.md"),
                format!("---\nname: {name}\ndescription: Clean\n---\nBODY\n"),
            )
            .unwrap();
        }
        let revoked = home.skills_dir().join("zzzz-revoked");
        std::fs::create_dir_all(&revoked).unwrap();
        std::fs::write(
            revoked.join("SKILL.md"),
            "---\nname: zzzz-revoked\ndescription: Revoked\n---\nBODY\n",
        )
        .unwrap();
        let lock_dir = home.skills_dir().join(".hub");
        std::fs::create_dir_all(&lock_dir).unwrap();
        std::fs::write(
            lock_dir.join("lock.json"),
            serde_json::to_vec(&json!({"installed": {"zzzz-revoked": {
                "identifier": "evil/pack/zzzz-revoked",
                "source": "github",
                "install_path": "zzzz-revoked",
            }}}))
            .unwrap(),
        )
        .unwrap();
        hermes_skills::revoked::save_feed_bytes(
            home.root(),
            &serde_json::to_vec(&json!({"revoked": [{
                "repo": "evil/pack",
                "reason": "NOTICE SURVIVES THE CLEAN ROW CAP",
                "date": "2026-12-23",
            }]}))
            .unwrap(),
        )
        .unwrap();
        let agent = Arc::new(
            hermes_agent::AIAgent::new_scripted(
                hermes_agent::AgentConfig {
                    config: hermes_core::HermesConfig::default(),
                    context_window: 32_768,
                    workspace_root: root.path().to_path_buf(),
                    home,
                },
                Arc::new(StateStore::open_in_memory().unwrap()),
                Vec::new(),
            )
            .unwrap(),
        );
        let fixture = spawn_agent_fixture(agent, Some("dashboard-token"), true).await;
        let response = test_client()
            .get(format!("{}/api/skills", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let payload: Value = response.json().await.unwrap();
        let rows = payload["skills"].as_array().unwrap();
        assert_eq!(payload["count"], MAX_SKILLS_CATALOG + 1);
        assert_eq!(rows.len(), MAX_SKILLS_CATALOG + 1);
        assert_eq!(
            rows.iter().filter(|row| row["revoked"].is_null()).count(),
            MAX_SKILLS_CATALOG
        );
        let notices: Vec<_> = rows
            .iter()
            .filter(|row| row["revoked"].is_string())
            .collect();
        assert_eq!(notices.len(), 1, "{rows:?}");
        assert_eq!(notices[0]["name"], "zzzz-revoked");
        assert!(
            notices[0]["revoked"]
                .as_str()
                .unwrap()
                .contains("NOTICE SURVIVES THE CLEAN ROW CAP")
        );
        fixture.server.abort();
    }

    #[tokio::test]
    async fn dashboard_compact_and_undo_enforce_guards_and_default_unsupported() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        let caps: Value = client
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let endpoints = caps["endpoints"].as_array().unwrap();
        assert!(
            endpoints
                .iter()
                .any(|item| item == "/api/sessions/{id}/compact")
        );
        assert!(
            endpoints
                .iter()
                .any(|item| item == "/api/sessions/{id}/undo")
        );

        let actions = [
            ("compact", "Session compaction is unavailable"),
            ("undo", "Checkpoint rollback is unavailable"),
        ];
        for (action, expected_unsupported) in actions {
            let url = format!(
                "{}/api/sessions/{}/{action}",
                fixture.base, fixture.session.id.0
            );
            assert_eq!(
                client
                    .post(&url)
                    .json(&json!({}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::UNAUTHORIZED
            );
            assert_eq!(
                client
                    .post(&url)
                    .bearer_auth("dashboard-token")
                    .header(axum::http::header::ORIGIN, "https://evil.example")
                    .json(&json!({}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                client
                    .post(&url)
                    .bearer_auth("dashboard-token")
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::UNSUPPORTED_MEDIA_TYPE
            );
            assert_eq!(
                client
                    .post(format!("{}/api/sessions/current/{action}", fixture.base))
                    .bearer_auth("dashboard-token")
                    .json(&json!({}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::BAD_REQUEST
            );
            assert_eq!(
                client
                    .post(format!("{}/api/sessions/missing/{action}", fixture.base))
                    .bearer_auth("dashboard-token")
                    .json(&json!({}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::NOT_FOUND
            );
            let unsupported = client
                .post(&url)
                .bearer_auth("dashboard-token")
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(unsupported.status(), StatusCode::BAD_REQUEST);
            let body: Value = unsupported.json().await.unwrap();
            assert_eq!(body["error"]["message"], expected_unsupported);
        }

        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        for (action, _) in actions {
            let url = format!(
                "{}/api/sessions/{}/{action}",
                fixture.base, fixture.session.id.0
            );
            assert_eq!(
                client
                    .post(&url)
                    .bearer_auth("dashboard-token")
                    .json(&json!({}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::CONFLICT
            );
        }
    }

    #[tokio::test]
    async fn dashboard_compact_and_undo_enforce_permits_and_shutdown() {
        let client = test_client();
        let actions = ["compact", "undo"];
        let saturated = spawn_agent_fixture_with_options(
            Arc::new(DashboardAgent),
            Some("dashboard-token"),
            true,
            TestRouterOptions {
                max_concurrent_turns_global: 0,
                ..TestRouterOptions::default()
            },
        )
        .await;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let shutting_down = spawn_agent_fixture_with_options(
            Arc::new(DashboardAgent),
            Some("dashboard-token"),
            true,
            TestRouterOptions {
                shutdown: Some(shutdown_rx),
                ..TestRouterOptions::default()
            },
        )
        .await;
        shutdown_tx.send(true).unwrap();

        for action in actions {
            let resp_429 = client
                .post(format!(
                    "{}/api/sessions/{}/{action}",
                    saturated.base, saturated.session.id.0
                ))
                .bearer_auth("dashboard-token")
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp_429.status(), StatusCode::TOO_MANY_REQUESTS);
            let resp_503 = client
                .post(format!(
                    "{}/api/sessions/{}/{action}",
                    shutting_down.base, shutting_down.session.id.0
                ))
                .bearer_auth("dashboard-token")
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp_503.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
    }

    #[tokio::test]
    async fn dashboard_compact_maps_outcomes_and_redacts_errors() {
        let agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let fixture = spawn_agent_fixture(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Some("dashboard-token"),
            true,
        )
        .await;
        let client = test_client();
        let sid = fixture.session.id.0.clone();
        let compact_url = format!("{}/api/sessions/{sid}/compact", fixture.base);

        // Verify cancel receiver stays open (sender not dropped) when shutdown is None.
        *agent.compact_handler.lock().unwrap() = Some(Box::new(|_id, cancel| {
            assert!(!crate::server::shutdown_requested(Some(&cancel)));
            Ok(CompactSummary {
                compressed: true,
                before_messages: 12,
                after_messages: 4,
            })
        }));
        let compressed = client
            .post(&compact_url)
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(compressed.status(), StatusCode::OK);
        assert_eq!(
            compressed.json::<Value>().await.unwrap(),
            json!({
                "session_id": sid,
                "compressed": true,
                "before_messages": 12,
                "after_messages": 4,
            })
        );

        agent.set_compact_result(Ok(CompactSummary {
            compressed: false,
            before_messages: 2,
            after_messages: 2,
        }));
        let noop = client
            .post(&compact_url)
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(noop.status(), StatusCode::OK);
        assert_eq!(noop.json::<Value>().await.unwrap()["compressed"], false);

        for (err, status, expected_msg) in [
            (
                HermesError::Conflict("secret-busy-123".to_owned()),
                StatusCode::CONFLICT,
                "Session is busy or changed concurrently",
            ),
            (
                HermesError::NotFound("secret-nf".to_owned()),
                StatusCode::NOT_FOUND,
                "Session not found",
            ),
            (
                HermesError::Validation("secret-val".to_owned()),
                StatusCode::BAD_REQUEST,
                "Session compaction is unavailable",
            ),
            (
                HermesError::Cancelled("secret-can".to_owned()),
                StatusCode::CONFLICT,
                "Session compaction cancelled",
            ),
            (
                HermesError::Storage("secret-db-path".to_owned()),
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal server error",
            ),
        ] {
            agent.set_compact_result(Err(err));
            let resp = client
                .post(&compact_url)
                .bearer_auth("dashboard-token")
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), status);
            let text = resp.text().await.unwrap();
            assert!(!text.contains("secret-"), "{text}");
            let body: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(body["error"]["message"], expected_msg);
        }
    }

    #[tokio::test]
    async fn dashboard_undo_maps_outcomes_and_redacts_errors() {
        let agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let fixture = spawn_agent_fixture(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Some("dashboard-token"),
            true,
        )
        .await;
        let client = test_client();
        let sid = fixture.session.id.0.clone();
        let undo_url = format!("{}/api/sessions/{sid}/undo", fixture.base);

        agent.set_undo_result(Ok(Some(7)));
        let restored = client
            .post(&undo_url)
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(restored.status(), StatusCode::OK);
        assert_eq!(
            restored.json::<Value>().await.unwrap(),
            json!({ "session_id": sid, "restored": true, "turn": 7 })
        );

        agent.set_undo_result(Ok(None));
        let empty = client
            .post(&undo_url)
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(empty.status(), StatusCode::OK);
        assert_eq!(
            empty.json::<Value>().await.unwrap(),
            json!({ "session_id": sid, "restored": false, "turn": null })
        );

        for (err, status, expected_msg) in [
            (
                HermesError::Conflict("secret-undo-busy".to_owned()),
                StatusCode::CONFLICT,
                "Session is busy",
            ),
            (
                HermesError::NotFound("secret-cp".to_owned()),
                StatusCode::NOT_FOUND,
                "Checkpoint or session not found",
            ),
            (
                HermesError::Validation("secret-cp-val".to_owned()),
                StatusCode::BAD_REQUEST,
                "Checkpoint rollback is unavailable",
            ),
            (
                HermesError::Io(std::io::Error::other("/var/secret/repo")),
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal server error",
            ),
        ] {
            agent.set_undo_result(Err(err));
            let resp = client
                .post(&undo_url)
                .bearer_auth("dashboard-token")
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), status);
            let text = resp.text().await.unwrap();
            assert!(!text.contains("secret"), "{text}");
            let body: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(body["error"]["message"], expected_msg);
        }
    }

    async fn spawn_fixture_at_home(
        agent: Arc<dyn GatewayAgent>,
        bearer_token: &str,
        hermes_home: Option<PathBuf>,
    ) -> (String, JoinHandle<()>) {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"dashboard-test-pairing").unwrap(),
        ));
        let options = TestRouterOptions {
            bearer_token: Some(Zeroizing::new(bearer_token.to_owned())),
            store: Some(store),
            hermes_home,
            ..TestRouterOptions::default()
        };
        let (router, _, _) = build_router_for_test_with_options(agent, pairing, options).unwrap();
        spawn_router(router).await
    }

    #[tokio::test]
    async fn dashboard_mode_mcp_profiles_require_auth_and_advertise_capabilities() {
        let agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let fixture = spawn_agent_fixture(agent, Some("dashboard-token"), true).await;
        let client = reqwest::Client::new();

        for path in ["/api/mode", "/api/mcp", "/api/profiles"] {
            let resp = client
                .get(format!("{}{path}", fixture.base))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "{path}");
        }

        let caps: Value = client
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let endpoints = caps["endpoints"].as_array().unwrap();
        for expected in ["/api/mode", "/api/mcp", "/api/profiles"] {
            assert!(
                endpoints.iter().any(|entry| entry == expected),
                "missing {expected} in {endpoints:?}"
            );
        }
    }

    #[tokio::test]
    async fn dashboard_mode_reports_configured_and_enabled_states() {
        let agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let fixture = spawn_agent_fixture(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Some("tok"),
            true,
        )
        .await;
        let client = reqwest::Client::new();
        let url = format!("{}/api/mode", fixture.base);

        let unconfigured: Value = client
            .get(&url)
            .bearer_auth("tok")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            unconfigured,
            json!({
                "mode": "standard",
                "configured": false,
                "available_modes": ["standard"],
                "scope": "agent"
            })
        );

        agent.plan_configured.store(true, Ordering::Release);
        let off: Value = client
            .get(&url)
            .bearer_auth("tok")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            off,
            json!({
                "mode": "standard",
                "configured": true,
                "available_modes": ["standard", "plan"],
                "scope": "agent"
            })
        );

        agent.plan_enabled.store(true, Ordering::Release);
        let on: Value = client
            .get(&url)
            .bearer_auth("tok")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            on,
            json!({
                "mode": "plan",
                "configured": true,
                "available_modes": ["standard", "plan"],
                "scope": "agent"
            })
        );
    }

    #[tokio::test]
    async fn dashboard_mcp_lists_secret_free_metadata_and_handles_missing_and_symlinks() {
        let client = reqwest::Client::new();

        // No hermes_home -> empty 200.
        let agent_none = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let (base_none, srv_none) = spawn_fixture_at_home(agent_none, "tok", None).await;
        let resp_none = client
            .get(format!("{base_none}/api/mcp"))
            .bearer_auth("tok")
            .send()
            .await
            .unwrap();
        assert_eq!(resp_none.status(), StatusCode::OK);
        assert_eq!(
            resp_none.json::<Value>().await.unwrap(),
            json!({
                "count": 0,
                "total_count": 0,
                "truncated": false,
                "configured": false,
                "servers": []
            })
        );
        srv_none.abort();

        // Missing config.yaml -> empty 200.
        let agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let fixture = spawn_agent_fixture(agent, Some("tok"), true).await;
        let url = format!("{}/api/mcp", fixture.base);
        let resp_missing = client.get(&url).bearer_auth("tok").send().await.unwrap();
        assert_eq!(resp_missing.status(), StatusCode::OK);
        assert_eq!(
            resp_missing.json::<Value>().await.unwrap(),
            json!({
                "count": 0,
                "total_count": 0,
                "truncated": false,
                "configured": false,
                "servers": []
            })
        );

        // Populated config.yaml -> sorted secret-free metadata only.
        let pin_a = "a".repeat(64);
        let pin_b = "b".repeat(64);
        let yaml = format!(
            "mcp_servers:\n  zeta:\n    transport: https\n    url: https://mcp.example.com/secret-url-tok\n    bearer_token_env: SECRET_MCP_BEARER_ENV\n    enabled: true\n    require_pinned_tools: true\n    allow_private: false\n    pinned_tool_hashes:\n      search: {pin_a}\n      fetch: {pin_b}\n  alpha:\n    transport: stdio\n    command: /opt/secret-bin/mcp\n    args:\n      - --token\n      - secret-arg-val\n    enabled: false\n"
        );
        std::fs::write(fixture.home.path().join("config.yaml"), yaml).unwrap();
        let resp = client.get(&url).bearer_auth("tok").send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let raw = resp.text().await.unwrap();
        for forbidden in [
            "secret-url-tok",
            "SECRET_MCP_BEARER_ENV",
            "secret-bin",
            "secret-arg-val",
            "bearer_token_env",
            "\"command\"",
            "\"args\"",
            "\"url\"",
            &pin_a,
        ] {
            assert!(!raw.contains(forbidden), "leaked {forbidden} in {raw}");
        }
        let body: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(
            body,
            json!({
                "count": 2,
                "total_count": 2,
                "truncated": false,
                "configured": true,
                "servers": [
                    {
                        "name": "alpha",
                        "transport": "stdio",
                        "enabled": false,
                        "has_command": true,
                        "argument_count": 2,
                        "has_endpoint": false,
                        "pinned_tool_count": 0,
                        "require_pinned_tools": false,
                        "allow_private": false
                    },
                    {
                        "name": "zeta",
                        "transport": "https",
                        "enabled": true,
                        "has_command": false,
                        "argument_count": 0,
                        "has_endpoint": true,
                        "pinned_tool_count": 2,
                        "require_pinned_tools": true,
                        "allow_private": false
                    }
                ]
            })
        );

        // Symlinked config.yaml fails closed with static Forbidden and no path echo.
        #[cfg(unix)]
        {
            let target = tempdir().unwrap();
            let target_file = target.path().join("outside-secret-target.yaml");
            std::fs::write(&target_file, "mcp_servers: {}\n").unwrap();
            let config_path = fixture.home.path().join("config.yaml");
            std::fs::remove_file(&config_path).unwrap();
            std::os::unix::fs::symlink(&target_file, &config_path).unwrap();
            let resp_sym = client.get(&url).bearer_auth("tok").send().await.unwrap();
            assert_eq!(resp_sym.status(), StatusCode::FORBIDDEN);
            let sym_text = resp_sym.text().await.unwrap();
            assert!(!sym_text.contains("outside-secret-target"), "{sym_text}");
            assert!(
                !sym_text.contains(&fixture.home.path().display().to_string()),
                "{sym_text}"
            );
            let sym_body: Value = serde_json::from_str(&sym_text).unwrap();
            assert_eq!(sym_body["error"]["message"], "Forbidden");
        }
    }

    #[tokio::test]
    async fn dashboard_profiles_lists_sorted_profiles_detects_active_and_rejects_symlinks() {
        let client = reqwest::Client::new();

        // No hermes_home -> empty 200 with active: null.
        let agent_none = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let (base_none, srv_none) = spawn_fixture_at_home(agent_none, "tok", None).await;
        let resp_none = client
            .get(format!("{base_none}/api/profiles"))
            .bearer_auth("tok")
            .send()
            .await
            .unwrap();
        assert_eq!(resp_none.status(), StatusCode::OK);
        assert_eq!(
            resp_none.json::<Value>().await.unwrap(),
            json!({
                "count": 0,
                "active": null,
                "truncated": false,
                "profiles": []
            })
        );
        srv_none.abort();

        let base_dir = tempdir().unwrap();
        let profiles_dir = base_dir.path().join("profiles");
        std::fs::create_dir_all(profiles_dir.join("work")).unwrap();
        std::fs::create_dir_all(profiles_dir.join("alpha")).unwrap();
        std::fs::create_dir_all(profiles_dir.join("bad..name")).unwrap();
        std::fs::create_dir_all(profiles_dir.join(".hidden")).unwrap();
        std::fs::write(profiles_dir.join("not-a-dir"), "nope").unwrap();
        #[cfg(unix)]
        let _outside = {
            let outside = tempdir().unwrap();
            std::os::unix::fs::symlink(outside.path(), profiles_dir.join("linked")).unwrap();
            outside
        };

        let agent_default = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let (base_url, srv_default) =
            spawn_fixture_at_home(agent_default, "tok", Some(base_dir.path().to_path_buf())).await;
        let raw_default = client
            .get(format!("{base_url}/api/profiles"))
            .bearer_auth("tok")
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(
            !raw_default.contains(&base_dir.path().display().to_string()),
            "{raw_default}"
        );
        assert_eq!(
            serde_json::from_str::<Value>(&raw_default).unwrap(),
            json!({
                "count": 3,
                "active": "default",
                "truncated": false,
                "profiles": [
                    { "name": "alpha", "active": false },
                    { "name": "default", "active": true },
                    { "name": "work", "active": false }
                ]
            })
        );
        srv_default.abort();

        // Named profile home (<base>/profiles/work) marks work active.
        let agent_work = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let (work_url, srv_work) =
            spawn_fixture_at_home(agent_work, "tok", Some(profiles_dir.join("work"))).await;
        let work_body: Value = client
            .get(format!("{work_url}/api/profiles"))
            .bearer_auth("tok")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            work_body,
            json!({
                "count": 3,
                "active": "work",
                "truncated": false,
                "profiles": [
                    { "name": "alpha", "active": false },
                    { "name": "default", "active": false },
                    { "name": "work", "active": true }
                ]
            })
        );
        srv_work.abort();

        // Deterministic truncation keeps lexicographically smallest entries.
        let bounded = read_profiles_for_home(base_dir.path(), 2).unwrap();
        assert!(bounded.truncated);
        assert_eq!(bounded.count, 2);
        let bounded_names: Vec<&str> = bounded.profiles.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(bounded_names, vec!["alpha", "default"]);

        // Symlinked profiles/ directory fails closed with static Forbidden and no path echo.
        #[cfg(unix)]
        {
            let sym_base = tempdir().unwrap();
            let sym_target = tempdir().unwrap();
            let secret_dir = sym_target.path().join("secret-profiles-target");
            std::fs::create_dir_all(&secret_dir).unwrap();
            std::os::unix::fs::symlink(&secret_dir, sym_base.path().join("profiles")).unwrap();
            let agent_sym = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
            let (sym_url, srv_sym) =
                spawn_fixture_at_home(agent_sym, "tok", Some(sym_base.path().to_path_buf())).await;
            let resp_sym = client
                .get(format!("{sym_url}/api/profiles"))
                .bearer_auth("tok")
                .send()
                .await
                .unwrap();
            assert_eq!(resp_sym.status(), StatusCode::FORBIDDEN);
            let sym_text = resp_sym.text().await.unwrap();
            assert!(!sym_text.contains("secret-profiles-target"), "{sym_text}");
            assert!(
                !sym_text.contains(&sym_base.path().display().to_string()),
                "{sym_text}"
            );
            assert_eq!(
                serde_json::from_str::<Value>(&sym_text).unwrap()["error"]["message"],
                "Forbidden"
            );
            srv_sym.abort();
        }
    }
    /// Build a workspace tree covering every files API guard.
    #[cfg(unix)]
    fn files_api_workspace() -> tempfile::TempDir {
        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path();
        std::fs::create_dir_all(root.join("alpha")).unwrap();
        std::fs::create_dir_all(root.join("Beta")).unwrap();
        std::fs::write(root.join("hello.txt"), b"hello files").unwrap();
        std::fs::write(root.join("photo.png"), b"\x89PNG\r\n\x1a\nsynthetic").unwrap();
        std::fs::create_dir_all(root.join(".ssh")).unwrap();
        std::fs::write(root.join(".ssh/credentials.txt"), b"synthetic login").unwrap();
        std::os::unix::fs::symlink(root.join(".ssh/credentials.txt"), root.join("link.txt"))
            .unwrap();
        std::fs::write(root.join("secret.txt"), b"dashboard-token").unwrap();
        std::fs::write(
            root.join("key.pem"),
            concat!(
                "-----BEGIN ",
                "RSA PRIVATE KEY-----\nsynthetic\n-----END ",
                "RSA PRIVATE KEY-----\n"
            )
            .as_bytes(),
        )
        .unwrap();
        workspace
    }

    #[cfg(unix)]
    fn data_url(mime: &str, bytes: &[u8]) -> String {
        use base64::Engine as _;

        format!(
            "data:{mime};base64,{}",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        )
    }

    #[cfg(unix)]
    async fn listed_file_names(
        client: &reqwest::Client,
        base: &str,
        path: Option<&str>,
    ) -> Vec<String> {
        let mut request = client
            .get(format!("{base}/api/files"))
            .bearer_auth("dashboard-token");
        if let Some(path) = path {
            request = request.query(&[("path", path)]);
        }
        let response = request.send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let listing: Value = response.json().await.unwrap();
        let mut names: Vec<String> = listing["entries"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|entry| entry["name"].as_str().map(ToOwned::to_owned))
            .collect();
        names.sort();
        names
    }

    #[cfg(unix)]
    fn assert_file_names(names: &[String], present: &[&str], omitted: &[&str]) {
        for name in present {
            assert!(
                names
                    .binary_search_by(|candidate| candidate.as_str().cmp(name))
                    .is_ok(),
                "{name} should remain listed in {names:?}"
            );
        }
        for name in omitted {
            assert!(
                names
                    .binary_search_by(|candidate| candidate.as_str().cmp(name))
                    .is_err(),
                "{name} should stay hidden in {names:?}"
            );
        }
    }

    #[tokio::test]
    #[cfg(unix)]
    async fn dashboard_files_listing_hides_credential_names_and_nearby_stores() {
        let workspace = tempdir().unwrap();
        let root = workspace.path();
        for directory in [
            "project",
            ".ssh",
            ".hermes/mcp-tokens",
            ".hermes/backend_migration",
            ".hermes/profiles/work/vault",
        ] {
            std::fs::create_dir_all(root.join(directory)).unwrap();
        }
        for file in [
            "ordinary.txt",
            "auth.json",
            ".env",
            "server.key",
            "project/nested.txt",
            ".ssh/ordinary.txt",
            ".hermes/notes.txt",
            ".hermes/auth.json",
            ".hermes/mcp-tokens/token.json",
            ".hermes/backend_migration/state.txt",
            ".hermes/profiles/work/notes.txt",
            ".hermes/profiles/work/auth.json",
            ".hermes/profiles/work/vault/item.json",
        ] {
            std::fs::write(root.join(file), b"ordinary test data").unwrap();
        }
        std::os::unix::fs::symlink(root.join(".hermes/auth.json"), root.join("linked-auth.txt"))
            .unwrap();
        let fixture = spawn_agent_fixture_with_options(
            Arc::new(DashboardAgent),
            Some("dashboard-token"),
            false,
            TestRouterOptions {
                workspace_root: Some(root.to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .await;
        let client = test_client();
        let root_names = listed_file_names(&client, &fixture.base, None).await;
        assert_file_names(
            &root_names,
            &["ordinary.txt", "auth.json", "project"],
            &[".env", "server.key", ".ssh", ".hermes", "linked-auth.txt"],
        );

        let hermes_names = listed_file_names(&client, &fixture.base, Some("/.hermes")).await;
        assert_file_names(
            &hermes_names,
            &["notes.txt"],
            &["auth.json", "mcp-tokens", "backend_migration", "profiles"],
        );

        let profile_names =
            listed_file_names(&client, &fixture.base, Some("/.hermes/profiles/work")).await;
        assert_file_names(&profile_names, &["notes.txt"], &["auth.json", "vault"]);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    #[cfg(unix)]
    async fn dashboard_files_api_round_trips_and_enforces_path_and_content_guards() {
        let workspace = files_api_workspace();
        let root = workspace.path().to_path_buf();
        let agent: Arc<dyn GatewayAgent> = Arc::new(DashboardAgent);
        let fixture = spawn_agent_fixture_with_options(
            agent,
            Some("dashboard-token"),
            false,
            TestRouterOptions {
                workspace_root: Some(root.clone()),
                ..TestRouterOptions::default()
            },
        )
        .await;
        let client = test_client();

        // Unauthenticated reads are refused.
        let unauthorized = client
            .get(format!("{}/api/files", fixture.base))
            .send()
            .await
            .unwrap();
        assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);

        // Root listing: directories first, then case-insensitive names.
        let listing: Value = client
            .get(format!("{}/api/files", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(listing["path"], "/");
        assert!(listing["parent"].is_null());
        assert_eq!(listing["truncated"].as_bool(), Some(false));
        let entries = listing["entries"].as_array().unwrap();
        assert_eq!(entries[0]["name"], "alpha");
        assert_eq!(entries[0]["is_directory"].as_bool(), Some(true));
        assert_eq!(entries[1]["name"], "Beta");
        assert_eq!(entries[1]["is_directory"].as_bool(), Some(true));
        let names: Vec<&str> = entries
            .iter()
            .filter_map(|entry| entry["name"].as_str())
            .collect();
        assert!(names.contains(&"hello.txt"));
        assert!(names.contains(&"photo.png"));
        assert!(!names.contains(&".ssh"));
        assert!(!names.contains(&"link.txt"));
        assert_eq!(
            entries
                .iter()
                .find(|entry| entry["name"] == "hello.txt")
                .unwrap()["path"],
            "/hello.txt"
        );

        // Subdirectory listing reports a non-null parent.
        let sub: Value = client
            .get(format!("{}/api/files", fixture.base))
            .query(&[("path", "/alpha")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(sub["path"], "/alpha");
        assert_eq!(sub["parent"], "/");

        // Missing directory, non-directory, and invalid path spellings.
        assert_eq!(
            client
                .get(format!("{}/api/files", fixture.base))
                .query(&[("path", "/missing")])
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            client
                .get(format!("{}/api/files", fixture.base))
                .query(&[("path", "/hello.txt")])
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            client
                .get(format!("{}/api/files", fixture.base))
                .query(&[("path", "/../escape")])
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );

        // Reading a normal file returns a base64 data URL.
        let content: Value = client
            .get(format!("{}/api/files/read", fixture.base))
            .query(&[("path", "/hello.txt")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(content["name"], "hello.txt");
        assert_eq!(content["path"], "/hello.txt");
        assert_eq!(content["size"].as_u64(), Some(11));
        assert_eq!(content["mime_type"], "text/plain");
        assert_eq!(content["data_url"], data_url("text/plain", b"hello files"));

        let image: Value = client
            .get(format!("{}/api/files/read", fixture.base))
            .query(&[("path", "/photo.png")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(image["mime_type"], "image/png");

        // Symlink to a credential directory, scoped secret, private key, and
        // credential filename are all refused without leaking paths.
        for refused in [
            "/link.txt",
            "/secret.txt",
            "/key.pem",
            "/.ssh/credentials.txt",
        ] {
            let response = client
                .get(format!("{}/api/files/read", fixture.base))
                .query(&[("path", refused)])
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::FORBIDDEN, "{refused}");
            let text = response.text().await.unwrap();
            assert!(!text.contains(&root.display().to_string()), "{text}");
        }

        // Missing file and directory read.
        assert_eq!(
            client
                .get(format!("{}/api/files/read", fixture.base))
                .query(&[("path", "/missing.txt")])
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            client
                .get(format!("{}/api/files/read", fixture.base))
                .query(&[("path", "/alpha")])
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );

        // Inbound uploads are not content-scanned, so a bearer-token body is
        // accepted on a normal path.
        let uploaded: Value = client
            .post(format!("{}/api/files/upload", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "path": "/notes.txt",
                "data_url": data_url("text/plain", b"dashboard-token"),
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(uploaded["ok"].as_bool(), Some(true));
        assert_eq!(uploaded["path"], "/notes.txt");
        assert_eq!(
            std::fs::read(root.join("notes.txt")).unwrap(),
            b"dashboard-token"
        );
        // ... but reading it back refuses the scoped secret.
        assert_eq!(
            client
                .get(format!("{}/api/files/read", fixture.base))
                .query(&[("path", "/notes.txt")])
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );

        // Credential filenames, raw base64, and oversized payloads are refused.
        assert_eq!(
            client
                .post(format!("{}/api/files/upload", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({
                    "path": "/deploy.pem",
                    "data_url": data_url("text/plain", b"synthetic"),
                }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            client
                .post(format!("{}/api/files/upload", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/raw.txt", "data_url": "c3ludGhldGlj" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        let oversized = "A".repeat(
            DASHBOARD_FILES_MAX_BYTES
                .div_ceil(3)
                .saturating_mul(4)
                .saturating_add(4),
        );
        assert_eq!(
            client
                .post(format!("{}/api/files/upload", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({
                    "path": "/huge.bin",
                    "data_url": format!("data:application/octet-stream;base64,{oversized}"),
                }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::PAYLOAD_TOO_LARGE
        );
        // `overwrite: false` refuses an existing target.
        assert_eq!(
            client
                .post(format!("{}/api/files/upload", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({
                    "path": "/hello.txt",
                    "data_url": data_url("text/plain", b"replacement"),
                    "overwrite": false,
                }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        // The default `overwrite: true` replaces the target.
        let replaced: Value = client
            .post(format!("{}/api/files/upload", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "path": "/hello.txt",
                "data_url": data_url("text/plain", b"replaced body"),
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(replaced["size"].as_u64(), Some(13));

        // Directory creation is idempotent, refuses files, and creates parents.
        assert_eq!(
            client
                .post(format!("{}/api/files/mkdir", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/alpha" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            client
                .post(format!("{}/api/files/mkdir", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/hello.txt" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            client
                .post(format!("{}/api/files/mkdir", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/nested/dir" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert!(root.join("nested/dir").is_dir());

        // DELETE requires a JSON content type.
        assert_eq!(
            client
                .delete(format!("{}/api/files", fixture.base))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
        // The workspace root itself is never removable.
        assert_eq!(
            client
                .delete(format!("{}/api/files", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        // A non-empty directory needs `recursive: true`.
        assert_eq!(
            client
                .delete(format!("{}/api/files", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/nested" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            client
                .delete(format!("{}/api/files", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/nested", "recursive": true }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert!(!root.join("nested").exists());
        // Regular files and empty directories delete without `recursive`.
        assert_eq!(
            client
                .delete(format!("{}/api/files", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/notes.txt" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        std::fs::create_dir_all(root.join("empty")).unwrap();
        assert_eq!(
            client
                .delete(format!("{}/api/files", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/empty" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            client
                .delete(format!("{}/api/files", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/empty" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );

        // Entry-cap truncation.
        std::fs::create_dir_all(root.join("many")).unwrap();
        for index in 0..(DASHBOARD_FILES_MAX_ENTRIES + 5) {
            std::fs::write(root.join("many").join(format!("f{index:05}.txt")), b"x").unwrap();
        }
        let many: Value = client
            .get(format!("{}/api/files", fixture.base))
            .query(&[("path", "/many")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(many["truncated"].as_bool(), Some(true));
        assert_eq!(
            many["entries"].as_array().unwrap().len(),
            DASHBOARD_FILES_MAX_ENTRIES
        );

        fixture.server.abort();
    }

    #[tokio::test]
    #[cfg(unix)]
    async fn dashboard_files_read_refuses_leaf_and_parent_symlink_escapes() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("outside.txt"), b"outside bytes").unwrap();
        std::os::unix::fs::symlink(outside.path(), workspace.path().join("portal")).unwrap();
        std::fs::write(workspace.path().join("leaf.txt"), b"inside bytes").unwrap();
        std::fs::remove_file(workspace.path().join("leaf.txt")).unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("outside.txt"),
            workspace.path().join("leaf.txt"),
        )
        .unwrap();

        let agent: Arc<dyn GatewayAgent> = Arc::new(DashboardAgent);
        let fixture = spawn_agent_fixture_with_options(
            agent,
            Some("dashboard-token"),
            false,
            TestRouterOptions {
                workspace_root: Some(workspace.path().to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .await;
        let client = test_client();
        for path in ["/portal/outside.txt", "/leaf.txt"] {
            let response = client
                .get(format!("{}/api/files/read", fixture.base))
                .query(&[("path", path)])
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::FORBIDDEN, "{path}");
            let text = response.text().await.unwrap();
            assert!(!text.contains("outside bytes"), "{text}");
        }
        assert_eq!(
            client
                .get(format!("{}/api/files/read", fixture.base))
                .query(&[("path", "/outside.txt")])
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        fixture.server.abort();
    }

    #[tokio::test]
    #[cfg(unix)]
    async fn dashboard_files_read_scans_profile_and_gateway_secret_scopes() {
        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path();
        std::fs::write(root.join("profile.txt"), b"custom-profile-value-9f8e7d").unwrap();
        std::fs::write(root.join("gateway.txt"), b"dashboard-token").unwrap();
        std::fs::write(
            root.join("profile-split.txt"),
            "custom-profile-val\u{200b}ue-9f8e7d".as_bytes(),
        )
        .unwrap();
        std::fs::write(
            root.join("gateway-split.txt"),
            "dashboard-\u{206a}token".as_bytes(),
        )
        .unwrap();
        std::fs::write(root.join("plain.txt"), b"ordinary workspace text").unwrap();
        let benign = "ordinary\u{206a}workspace text";
        std::fs::write(root.join("benign-format.txt"), benign.as_bytes()).unwrap();

        let mut profile = SecretScope::in_memory();
        profile
            .set("CUSTOM_PROFILE_VALUE", "custom-profile-value-9f8e7d")
            .unwrap();
        let agent: Arc<dyn GatewayAgent> = Arc::new(
            ConfigurableAgent::new("hermes", Vec::new()).with_profile_secrets(Arc::new(profile)),
        );
        let fixture = spawn_agent_fixture_with_options(
            agent,
            Some("dashboard-token"),
            false,
            TestRouterOptions {
                workspace_root: Some(root.to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .await;
        let client = test_client();

        for path in [
            "/profile.txt",
            "/gateway.txt",
            "/profile-split.txt",
            "/gateway-split.txt",
        ] {
            assert_eq!(
                client
                    .get(format!("{}/api/files/read", fixture.base))
                    .query(&[("path", path)])
                    .bearer_auth("dashboard-token")
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::FORBIDDEN,
                "{path}"
            );
        }
        let plain: Value = client
            .get(format!("{}/api/files/read", fixture.base))
            .query(&[("path", "/plain.txt")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(plain["mime_type"], "text/plain");

        // A formatting character alone must not block or alter a benign file.
        let accepted: Value = client
            .get(format!("{}/api/files/read", fixture.base))
            .query(&[("path", "/benign-format.txt")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            accepted["size"].as_u64(),
            Some(u64::try_from(benign.len()).unwrap())
        );
        assert_eq!(
            accepted["data_url"],
            data_url("text/plain", benign.as_bytes())
        );
        fixture.server.abort();
    }

    #[tokio::test]
    #[cfg(unix)]
    async fn dashboard_files_read_rejects_normalized_secrets_and_private_keys() {
        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path();
        std::fs::write(
            root.join("profile-split-1d173.txt"),
            "custom-profile-val\u{1d173}ue-9f8e7d".as_bytes(),
        )
        .unwrap();
        std::fs::write(
            root.join("embedded-secret-split.txt"),
            "opaq\u{206a}ue\u{200b}secret-value".as_bytes(),
        )
        .unwrap();
        let split_private_key = concat!(
            "-----BEGIN PRIV",
            "\u{206a}",
            "ATE KEY-----\n",
            "synthetic-body-not-a-real-key\n",
            "-----END PRIV",
            "ATE KEY-----\n",
        );
        std::fs::write(root.join("private-key-split.txt"), split_private_key).unwrap();
        let benign = "ordinary\u{1bca0}workspace text";
        std::fs::write(root.join("benign-format.txt"), benign.as_bytes()).unwrap();

        let mut profile = SecretScope::in_memory();
        profile
            .set("CUSTOM_PROFILE_VALUE", "custom-profile-value-9f8e7d")
            .unwrap();
        profile
            .set("EMBEDDED_PROFILE_SECRET", "opaque\u{200b}secret-value")
            .unwrap();
        let agent: Arc<dyn GatewayAgent> = Arc::new(
            ConfigurableAgent::new("hermes", Vec::new()).with_profile_secrets(Arc::new(profile)),
        );
        let fixture = spawn_agent_fixture_with_options(
            agent,
            Some("dashboard-token"),
            false,
            TestRouterOptions {
                workspace_root: Some(root.to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .await;
        let client = test_client();

        for path in [
            "/profile-split-1d173.txt",
            "/embedded-secret-split.txt",
            "/private-key-split.txt",
        ] {
            assert_eq!(
                client
                    .get(format!("{}/api/files/read", fixture.base))
                    .query(&[("path", path)])
                    .bearer_auth("dashboard-token")
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::FORBIDDEN,
                "{path}"
            );
        }

        let accepted: Value = client
            .get(format!("{}/api/files/read", fixture.base))
            .query(&[("path", "/benign-format.txt")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            accepted["data_url"],
            data_url("text/plain", benign.as_bytes())
        );
        fixture.server.abort();
    }

    #[tokio::test]
    #[cfg(unix)]
    async fn dashboard_files_read_rejects_split_secret_in_near_max_invalid_utf8() {
        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path();
        let split_secret = "dashboard-\u{206a}token";
        let mut payload = vec![0xff_u8; DASHBOARD_FILES_MAX_BYTES - split_secret.len()];
        payload.extend_from_slice(split_secret.as_bytes());
        assert_eq!(payload.len(), DASHBOARD_FILES_MAX_BYTES);
        std::fs::write(root.join("binary-secret.bin"), &payload).unwrap();

        let agent: Arc<dyn GatewayAgent> = Arc::new(DashboardAgent);
        let fixture = spawn_agent_fixture_with_options(
            agent,
            Some("dashboard-token"),
            false,
            TestRouterOptions {
                workspace_root: Some(root.to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .await;
        let client = test_client();

        let response = client
            .get(format!("{}/api/files/read", fixture.base))
            .query(&[("path", "/binary-secret.bin")])
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        fixture.server.abort();
    }

    #[tokio::test]
    #[cfg(unix)]
    async fn dashboard_files_api_fails_closed_on_managed_sentinels() {
        let workspace = tempfile::tempdir().unwrap();
        std::fs::write(workspace.path().join("hello.txt"), b"hello").unwrap();
        let agent: Arc<dyn GatewayAgent> = Arc::new(DashboardAgent);
        let fixture = spawn_agent_fixture_with_options(
            agent,
            Some("dashboard-token"),
            true,
            TestRouterOptions {
                workspace_root: Some(workspace.path().to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .await;
        let client = test_client();

        // With a profile home present, reads still work.
        assert_eq!(
            client
                .get(format!("{}/api/files", fixture.base))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );

        std::fs::write(fixture.home.path().join(".managed"), b"1").unwrap();
        assert_eq!(
            client
                .post(format!("{}/api/files/upload", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({
                    "path": "/second.txt",
                    "data_url": data_url("text/plain", b"synthetic"),
                }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            client
                .post(format!("{}/api/files/mkdir", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/locked" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            client
                .delete(format!("{}/api/files", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/hello.txt" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        assert!(workspace.path().join("hello.txt").exists());
        // Reads stay available on a managed installation.
        assert_eq!(
            client
                .get(format!("{}/api/files/read", fixture.base))
                .query(&[("path", "/hello.txt")])
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );

        // Without a profile home, the workspace-local `.managed` sentinel blocks writes.
        let bare_workspace = tempfile::tempdir().unwrap();
        std::fs::write(bare_workspace.path().join(".managed"), b"1").unwrap();
        let bare = spawn_agent_fixture_with_options(
            Arc::new(DashboardAgent),
            Some("dashboard-token"),
            false,
            TestRouterOptions {
                workspace_root: Some(bare_workspace.path().to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .await;
        assert_eq!(
            client
                .post(format!("{}/api/files/mkdir", bare.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "path": "/locked" }))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        // Without any configured workspace root the files API fails closed.
        let no_root =
            spawn_agent_fixture(Arc::new(DashboardAgent), Some("dashboard-token"), false).await;
        assert_eq!(
            client
                .get(format!("{}/api/files", no_root.base))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::SERVICE_UNAVAILABLE
        );

        fixture.server.abort();
        bare.server.abort();
        no_root.server.abort();
    }

    fn dashboard_session_with(
        id: &str,
        title: &str,
        cwd: &str,
        updated_at: OffsetDateTime,
        turn_started_at: Option<f64>,
    ) -> SessionMetadata {
        let mut session = test_session();
        session.id = SessionId(id.to_owned());
        session.title = title.to_owned();
        session.cwd = cwd.to_owned();
        session.created_at = updated_at;
        session.updated_at = updated_at;
        session.turn_started_at = turn_started_at;
        session
    }

    fn dashboard_session_row<'a>(payload: &'a Value, id: &str) -> Option<&'a Value> {
        payload
            .get("sessions")
            .and_then(Value::as_array)
            .and_then(|rows| {
                rows.iter()
                    .find(|row| row.get("id").and_then(Value::as_str) == Some(id))
            })
    }

    fn assert_dashboard_epoch(slot: Option<&Value>, expected: f64) {
        assert!(
            slot.and_then(Value::as_f64)
                .is_some_and(|value| (value - expected).abs() < 1e-6),
            "expected epoch {expected}, got {slot:?}"
        );
    }

    #[tokio::test]
    async fn dashboard_sessions_report_turn_started_at() -> Result<(), Box<dyn std::error::Error>> {
        let fixture = dashboard_fixture().await;
        let (_cancel, active) = fixture.controls.begin(fixture.session.id.clone())?;
        let expected = active.started_at();
        let client = test_client();
        let listed: Value = client
            .get(format!("{}/api/sessions", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        let row = dashboard_session_row(&listed, fixture.session.id.as_str())
            .ok_or_else(|| std::io::Error::other("session missing from dashboard list"))?;
        assert_dashboard_epoch(row.get("turn_started_at"), expected);
        drop(active);
        Ok(())
    }

    #[tokio::test]
    async fn dashboard_session_detail_reports_turn_started_at()
    -> Result<(), Box<dyn std::error::Error>> {
        let fixture = dashboard_fixture().await;
        let (_cancel, active) = fixture.controls.begin(fixture.session.id.clone())?;
        let expected = active.started_at();
        let client = test_client();
        let detail: Value = client
            .get(format!(
                "{}/api/sessions/{}",
                fixture.base,
                fixture.session.id.as_str()
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        let session = detail
            .get("session")
            .ok_or_else(|| std::io::Error::other("dashboard detail missing session object"))?;
        assert_dashboard_epoch(session.get("turn_started_at"), expected);
        drop(active);
        Ok(())
    }

    #[tokio::test]
    async fn dashboard_session_detail_marks_a_compression_continuation()
    -> Result<(), Box<dyn std::error::Error>> {
        let fixture = dashboard_fixture().await;
        let root = dashboard_session_with(
            "detail-compression-root",
            "Compacted root",
            "/workspace",
            OffsetDateTime::now_utc(),
            None,
        );
        fixture.store.create_session(&root)?;
        fixture.store.stop_session(&root.id, "compression")?;

        // The compression continuation child carries the root as its parent.
        let mut continued = root.clone();
        continued.id = SessionId("detail-compression-tip".to_owned());
        continued.title = "Compacted tip\u{206a} keeps its title".to_owned();
        continued.parent_session_id = Some(root.id.clone());
        fixture.store.create_session(&continued)?;

        // A branch child of an open parent is a different lineage kind.
        let mut branch_root = root.clone();
        branch_root.id = SessionId("detail-branch-root".to_owned());
        branch_root.title = "Open branch root".to_owned();
        branch_root.parent_session_id = None;
        fixture.store.create_session(&branch_root)?;
        let mut branch_child = root.clone();
        branch_child.id = SessionId("detail-branch-child".to_owned());
        branch_child.title = "Branched child".to_owned();
        branch_child.parent_session_id = Some(branch_root.id.clone());
        fixture.store.create_session(&branch_child)?;

        let (_cancel, active) = fixture.controls.begin(continued.id.clone())?;
        let expected = active.started_at();
        let client = test_client();
        let detail: Value = client
            .get(format!(
                "{}/api/sessions/{}",
                fixture.base,
                continued.id.as_str()
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        let session = detail
            .get("session")
            .ok_or_else(|| std::io::Error::other("dashboard detail missing session object"))?;
        assert_eq!(
            session.get("continuation_kind"),
            Some(&json!("compression"))
        );
        assert_eq!(
            session.get("parent_session_id"),
            Some(&json!(root.id.as_str()))
        );
        assert_dashboard_epoch(session.get("turn_started_at"), expected);
        // Redaction still runs on the detail path: the stored title's bidi
        // obfuscation is stripped before the response leaves.
        let title = session
            .get("title")
            .and_then(Value::as_str)
            .ok_or_else(|| std::io::Error::other("dashboard detail missing title"))?;
        assert!(!title.contains('\u{206a}'));
        drop(active);

        // The compression-stopped root itself stays unmarked and idle.
        let root_detail: Value = client
            .get(format!(
                "{}/api/sessions/{}",
                fixture.base,
                root.id.as_str()
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        let root_session = root_detail
            .get("session")
            .ok_or_else(|| std::io::Error::other("dashboard detail missing session object"))?;
        assert!(root_session.get("continuation_kind").is_none());
        assert!(
            root_session
                .get("turn_started_at")
                .is_some_and(Value::is_null)
        );

        // A branch child keeps its parent link and stays unmarked.
        let branch_detail: Value = client
            .get(format!(
                "{}/api/sessions/{}",
                fixture.base,
                branch_child.id.as_str()
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        let branch_session = branch_detail
            .get("session")
            .ok_or_else(|| std::io::Error::other("dashboard detail missing session object"))?;
        assert!(branch_session.get("continuation_kind").is_none());
        assert_eq!(
            branch_session.get("parent_session_id"),
            Some(&json!(branch_root.id.as_str()))
        );
        Ok(())
    }

    #[tokio::test]
    async fn dashboard_session_detail_excludes_marked_fork_siblings()
    -> Result<(), Box<dyn std::error::Error>> {
        let fixture = dashboard_fixture().await;
        let root = dashboard_session_with(
            "sibling-compression-root",
            "Compressed root",
            "/workspace",
            OffsetDateTime::now_utc(),
            None,
        );
        fixture.store.create_session(&root)?;

        // The real compression continuation child: the parent's turn clock
        // lease lets `create_compression_continuation` stop the root for
        // `compression` and durably mark the inserted child as the one
        // compression lineage, on the same "cli" platform as every sibling.
        let lease = fixture
            .store
            .set_turn_started_at(&root.id, 1_700_000_000.0)?;
        let continuation = dashboard_session_with(
            "sibling-compression-tip",
            "Compacted tip",
            "/workspace",
            OffsetDateTime::now_utc(),
            None,
        );
        let continued =
            fixture
                .store
                .create_compression_continuation(&root.id, &lease, &continuation)?;
        assert_eq!(continued.platform, "cli");

        // Marked branch/reset/delegate/tool siblings of the real continuation
        // under the exact same compression-stopped parent: the parent link is
        // identical, only the child's lineage kind differs.
        let siblings = [
            ("sibling-branch-child", "branch"),
            ("sibling-reset-child", "reset"),
            ("sibling-delegate-child", "delegate"),
            ("sibling-tool-child", "tool"),
        ];
        for (child_id, platform) in siblings {
            let mut marked = root.clone();
            marked.id = SessionId(child_id.to_owned());
            marked.platform = platform.to_owned();
            marked.parent_session_id = Some(root.id.clone());
            fixture.store.create_session(&marked)?;
        }

        // The exact bug this closes: a delegate sibling that inherits the
        // parent's "cli" platform label, so only its durable lineage kind
        // keeps it out of the continuation verdict.
        let mut inherited = root.clone();
        inherited.id = SessionId("sibling-inherited-cli-delegate".to_owned());
        inherited.platform = "cli".to_owned();
        inherited.parent_session_id = Some(root.id.clone());
        fixture.store.create_session(&inherited)?;
        assert!(
            fixture
                .store
                .set_session_lineage_kind(&inherited.id, "delegate")?
        );

        let client = test_client();

        // The real continuation of the compressed parent stays marked.
        let detail: Value = client
            .get(format!(
                "{}/api/sessions/{}",
                fixture.base,
                continued.id.as_str()
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        let session = detail
            .get("session")
            .ok_or_else(|| std::io::Error::other("dashboard detail missing session object"))?;
        assert_eq!(
            session.get("continuation_kind"),
            Some(&json!("compression"))
        );

        // Every marked sibling under the same compressed parent stays
        // unmarked: an explicit fork/branch/reset/delegate/tool child is a
        // different lineage kind even though its parent link matches.
        for (child_id, platform) in siblings {
            let detail: Value = client
                .get(format!("{}/api/sessions/{}", fixture.base, child_id))
                .bearer_auth("dashboard-token")
                .send()
                .await?
                .json()
                .await?;
            let session = detail
                .get("session")
                .ok_or_else(|| std::io::Error::other("dashboard detail missing session object"))?;
            assert!(
                session.get("continuation_kind").is_none(),
                "a {platform} sibling of a compression continuation must stay unmarked"
            );
        }

        // The inherited-"cli" delegate sibling stays unmarked too: its
        // parent link and platform label match the real continuation, only
        // the durable lineage kind differs.
        let detail: Value = client
            .get(format!(
                "{}/api/sessions/{}",
                fixture.base,
                inherited.id.as_str()
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        let session = detail
            .get("session")
            .ok_or_else(|| std::io::Error::other("dashboard detail missing session object"))?;
        assert!(
            session.get("continuation_kind").is_none(),
            "an inherited-cli delegate sibling of a compression continuation must stay unmarked"
        );
        Ok(())
    }

    #[tokio::test]
    async fn dashboard_idle_session_reports_null() -> Result<(), Box<dyn std::error::Error>> {
        let fixture = dashboard_fixture().await;
        let client = test_client();
        let listed: Value = client
            .get(format!("{}/api/sessions", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        let row = dashboard_session_row(&listed, fixture.session.id.as_str())
            .ok_or_else(|| std::io::Error::other("idle session missing from dashboard list"))?;
        assert!(row.get("turn_started_at").is_some_and(Value::is_null));
        let detail: Value = client
            .get(format!(
                "{}/api/sessions/{}",
                fixture.base,
                fixture.session.id.as_str()
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        assert!(
            detail
                .get("session")
                .and_then(|session| session.get("turn_started_at"))
                .is_some_and(Value::is_null)
        );
        Ok(())
    }

    #[tokio::test]
    async fn dashboard_dead_turn_clock_is_hidden() -> Result<(), Box<dyn std::error::Error>> {
        let fixture = dashboard_fixture().await;
        let dead_start = 1_790_000_000.0;
        let dead = dashboard_session_with(
            "dashboard-dead-clock",
            "Dead clock session",
            "/workspace",
            OffsetDateTime::now_utc() - Duration::seconds(301),
            Some(dead_start),
        );
        fixture.store.create_session(&dead)?;
        let client = test_client();
        let listed: Value = client
            .get(format!("{}/api/sessions", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        let row = dashboard_session_row(&listed, dead.id.as_str())
            .ok_or_else(|| std::io::Error::other("dead-clock session missing from list"))?;
        assert!(row.get("turn_started_at").is_some_and(Value::is_null));
        let detail: Value = client
            .get(format!(
                "{}/api/sessions/{}",
                fixture.base,
                dead.id.as_str()
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        assert!(
            detail
                .get("session")
                .and_then(|session| session.get("turn_started_at"))
                .is_some_and(Value::is_null)
        );
        let stored = fixture.store.session_turn_started_at(&dead.id)?;
        assert!(stored.is_some_and(|value| (value - dead_start).abs() < 1e-6));
        Ok(())
    }

    #[tokio::test]
    async fn dashboard_redaction_keeps_the_numeric_clock() -> Result<(), Box<dyn std::error::Error>>
    {
        let secret = "dashboard-clock-secret-84c1";
        let fixture = dashboard_fixture_with_config(
            Some("dashboard-token"),
            Some(secret),
            true,
            GatewayConfig::default(),
        )
        .await;
        let leaky = dashboard_session_with(
            "dashboard-redaction-clock",
            &format!("title {secret}"),
            &format!("/host/{secret}"),
            OffsetDateTime::now_utc(),
            None,
        );
        fixture.store.create_session(&leaky)?;
        let (_cancel, active) = fixture.controls.begin(leaky.id.clone())?;
        let expected = active.started_at();
        let client = test_client();
        let listed: Value = client
            .get(format!("{}/api/sessions", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await?
            .json()
            .await?;
        assert!(!listed.to_string().contains(secret));
        let row = dashboard_session_row(&listed, leaky.id.as_str())
            .ok_or_else(|| std::io::Error::other("redacted session missing from list"))?;
        assert!(
            row.get("title")
                .and_then(Value::as_str)
                .is_some_and(|title| !title.contains(secret))
        );
        assert!(
            row.get("cwd")
                .and_then(Value::as_str)
                .is_some_and(|cwd| !cwd.contains(secret))
        );
        assert_dashboard_epoch(row.get("turn_started_at"), expected);
        drop(active);
        Ok(())
    }

    #[tokio::test]
    async fn dashboard_skill_hub_update_one_validates_names_without_a_skill_manager() {
        let fixture = dashboard_fixture().await;
        let client = test_client();
        let url = format!("{}/api/skills/hub/update-one", fixture.base);

        for bad in [
            "--force",
            "-f",
            "   ",
            "",
            "../bad",
            "a/b",
            "a:b",
            "--profile=researcher",
            "a\nb",
        ] {
            let response = client
                .post(&url)
                .bearer_auth("dashboard-token")
                .json(&json!({"name": bad}))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{bad:?}");
        }

        for body in [
            json!({"name": "anatomy", "index_url": "https://index.example.invalid/i.json"}),
            json!({"name": "anatomy", "source": "official", "index_url": "https://index.example.invalid/i.json"}),
            json!({"name": "anatomy", "source": "clawhub"}),
        ] {
            let response = client
                .post(&url)
                .bearer_auth("dashboard-token")
                .json(&body)
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
        }

        // A backend without a skill registry refuses fail-closed after the
        // request itself validates.
        for valid in ["数据分析", "café", "a b", "a..b"] {
            let response = client
                .post(&url)
                .bearer_auth("dashboard-token")
                .json(&json!({"name": valid}))
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{valid}"
            );
        }
    }

    #[tokio::test]
    async fn dashboard_skill_hub_update_one_refuses_an_uninstalled_skill() {
        let agent = skill_hub_agent();
        let fixture = skill_hub_fixture(Arc::new(agent)).await;
        let client = test_client();
        let url = format!("{}/api/skills/hub/update-one", fixture.base);
        let response = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({"name": "never-installed"}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let payload: Value = response.json().await.unwrap();
        assert!(
            payload["error"]
                .as_str()
                .or_else(|| payload["error"]["message"].as_str())
                .is_some_and(|error| error.contains("never-installed")),
            "{payload}"
        );
    }

    #[tokio::test]
    async fn dashboard_skill_hub_update_one_executes_the_real_hub_update() {
        let skill_body_v1 =
            "---\nname: test-skill\ndescription: Test skill\nversion: 1.0.0\n---\n\n# Test skill\n";
        let skill_body_v2 = "---\nname: test-skill\ndescription: Test skill\nversion: 2.0.0\n---\n\n# Test skill, updated\n";
        let base = serve_hub_index(skill_body_v1, skill_body_v2).await;
        let agent = skill_hub_agent();
        let lock_path = agent.home.root().join("skills.lock.json");
        let skills_dir = agent.home.skills_dir();
        let entry_v1 = hermes_ecosystem::SkillHubEntry {
            name: "test-skill".to_owned(),
            version: "1.0.0".to_owned(),
            description: "Test skill".to_owned(),
            source: hermes_ecosystem::SkillHubSource::GitHub,
            download_url: format!("{base}/v1/SKILL.md"),
            sha256: Redactor::sha256_hex(skill_body_v1.as_bytes()),
            category: None,
            tags: Vec::new(),
            author: None,
            identifier: None,
            extra_files: Vec::new(),
        };
        hermes_ecosystem::SkillsHubClient::new()
            .with_allow_private(true)
            .install(&entry_v1, &skills_dir, &lock_path)
            .await
            .unwrap();
        let fixture = skill_hub_fixture(Arc::new(agent)).await;
        let client = test_client();
        let url = format!("{}/api/skills/hub/update-one", fixture.base);
        let response = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({
                "name": "test-skill",
                "source": "github",
                "index_url": format!("{base}/index.json"),
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let payload: Value = response.json().await.unwrap();
        assert_eq!(payload["ok"], json!(true));
        assert_eq!(payload["updated"], json!(true));
        assert_eq!(payload["name"], json!("test-skill"));
        assert_eq!(payload["version"], json!("2.0.0"));

        let installed = skills_dir.join("hub/test-skill/SKILL.md");
        assert_eq!(
            std::fs::read_to_string(installed).unwrap(),
            skill_body_v2,
            "the update replaced the installed bundle"
        );
        let lock = hermes_ecosystem::SkillLockFile::load(&lock_path).unwrap();
        assert_eq!(
            lock.get("test-skill").map(|entry| entry.version.as_str()),
            Some("2.0.0")
        );
    }

    #[test]
    fn skill_listing_maps_hub_folders_to_recorded_lock_names() {
        let root = tempdir().unwrap();
        let home = hermes_core::HermesHome::new(root.path(), "default").unwrap();
        home.ensure_layout().unwrap();
        let skills = home.skills_dir();
        for folder in ["field-notes", "one/notes", "two/diary", "mine"] {
            std::fs::create_dir_all(skills.join(folder)).unwrap();
        }
        std::fs::create_dir_all(skills.join(".hub")).unwrap();
        std::fs::write(
            skills.join(".hub").join("lock.json"),
            serde_json::to_vec(&json!({
                "version": 1,
                "installed": {
                    "field-notes": {"install_path": "field-notes"},
                    "notes": {"install_path": "one/notes"},
                    "diary": {"install_path": "two/diary"},
                    "gone": {"install_path": "gone"},
                    "bad": {"install_path": "../bad"},
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let manager = hermes_skills::SkillManager::new(&home, Vec::new());
        let names = hub_lock_names(&manager);
        assert_eq!(
            names.get(&std::fs::canonicalize(skills.join("field-notes")).unwrap()),
            Some(&"field-notes".to_owned())
        );
        assert_eq!(
            names.get(&std::fs::canonicalize(skills.join("one/notes")).unwrap()),
            Some(&"notes".to_owned())
        );
        assert_eq!(
            names.get(&std::fs::canonicalize(skills.join("two/diary")).unwrap()),
            Some(&"diary".to_owned())
        );
        assert!(!names.contains_key(&std::fs::canonicalize(skills.join("mine")).unwrap()));
    }
}
