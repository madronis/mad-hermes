//! Bounded upstream WebSocket JSON-RPC methods with strict ownership and redaction.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_core::{
    DEFAULT_PROFILE, HermesConfig, HermesError, HermesHome, I18nCatalog, Role, SessionId,
    SessionMetadata, TokenUsage, normalize_language, validate_profile_name,
};
use hermes_security::Redactor;
use hermes_storage::{CronJobRecord, DelegationSelectors};
use serde_json::{Map, Value, json};

use crate::server::{
    RuntimeState, SESSION_HISTORY_MAX_BYTES, WsConnectionState, ensure_ws_request_ownership,
    ensure_ws_session_access, normalize_session_turn_started_at, now_epoch_seconds,
    redact_json_value_with_secrets, run_blocking_storage, sanitize_hermes_error_message,
    ws_rpc_error, ws_rpc_result,
};

pub(crate) const INVALID_PARAMS: i64 = -32602;
pub(crate) const INTERNAL_ERROR: i64 = -32603;
pub(crate) const METHOD_NOT_FOUND: i64 = -32601;
pub(crate) const NOT_FOUND: i64 = -32004;
const MAX_CATALOG_ENTRIES: usize = 512;
const MAX_MCP_ENTRIES: usize = 256;
const MAX_PROFILE_ENTRIES: usize = 1_000;
const MAX_PREFIX_BYTES: usize = 1_024;
/// Maximum number of client capabilities one connection may advertise.
pub(crate) const MAX_CLIENT_CAPABILITIES: usize = 64;
/// Maximum byte length of one advertised client capability.
pub(crate) const MAX_CLIENT_CAPABILITY_BYTES: usize = 64;
const MAX_EVENT_LIMIT: usize = 200;
const MAX_STATS_MESSAGES: usize = 1_000;
const MAX_EVENT_BYTES: usize = 256 * 1024;
const AGGREGATE_PAGE_SIZE: usize = 250;
const MAX_AGGREGATE_SESSIONS: usize = 1_000;
const MAX_AGGREGATE_SCAN_ROWS: usize = MAX_AGGREGATE_SESSIONS * 4;
const MAX_JOB_ID_BYTES: usize = 256;
const MAX_I18N_ENTRIES: usize = 500;
const VALUE_PICK_FENCE_ATTEMPTS: usize = 3;

/// Identity of one model or reasoning-effort pick on a connection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValuePick {
    id: u64,
    session_id: String,
    setting: String,
}

/// Tracks overlapping value picks without allowing an older completion to
/// delete or overwrite a newer pick's pending state.
#[derive(Debug, Default)]
pub struct PreparedMutations {
    next_id: u64,
    pending: BTreeMap<(String, String), u64>,
    latest: BTreeMap<(String, String), u64>,
}

impl PreparedMutations {
    /// Register a `model` or `reasoning` value pick and return its identity.
    /// Other settings return `None` and are never fence-retried by this type.
    pub fn begin_value_pick(&mut self, session_id: &str, setting: &str) -> Option<ValuePick> {
        if !matches!(setting, "model" | "reasoning") {
            return None;
        }
        self.next_id = self.next_id.wrapping_add(1);
        let id = self.next_id;
        let key = (session_id.to_owned(), setting.to_owned());
        self.pending.insert(key.clone(), id);
        self.latest.insert(key, id);
        Some(ValuePick {
            id,
            session_id: session_id.to_owned(),
            setting: setting.to_owned(),
        })
    }

    /// Forget a completed pending entry only if no overlapping operation has
    /// replaced it. Model and effort slots are independent.
    pub fn forget_if_current(&mut self, pick: &ValuePick) -> bool {
        let key = (pick.session_id.clone(), pick.setting.clone());
        if self.pending.get(&key) != Some(&pick.id) {
            return false;
        }
        self.pending.remove(&key);
        self.latest.remove(&key);
        true
    }

    /// Whether a refused pick should retry after re-reading fresh session
    /// fences. A newer user pick wins; a retry never lands over it.
    #[must_use]
    pub fn should_retry_at_fresh_fence(
        &self,
        pick: &ValuePick,
        error: &str,
        attempt: usize,
    ) -> bool {
        attempt < VALUE_PICK_FENCE_ATTEMPTS
            && matches!(error, "revision_conflict" | "stale_generation")
            && self
                .latest
                .get(&(pick.session_id.clone(), pick.setting.clone()))
                == Some(&pick.id)
    }
}

/// Refusal for a session-YOLO disable while the gateway launched with
/// process-wide YOLO approvals.
const YOLO_DISABLE_REFUSED_WHILE_BYPASSED: &str = "Cannot disable session YOLO while the gateway is running in process-wide YOLO mode; restart without YOLO to enforce approvals.";

/// Refusal for an approval-mode write the running gateway cannot apply.
const LIVE_APPROVAL_MODE_REFUSAL: &str = "Live approval mode cannot be changed while the gateway is running; update config.yaml and restart to apply.";

const LEGACY_READ_METHODS: &[&str] = &[
    "approval.pending",
    "cron.list",
    "health",
    "session.active_list",
    "session.history",
    "session.list",
    "session.most_recent",
    "session.status",
];
const LEGACY_WRITE_METHODS: &[&str] = &[
    "approval.respond",
    "auth",
    "detached.deliver",
    "prompt.submit",
    "session.close",
    "session.create",
    "session.delete",
    "session.interrupt",
    "session.steer",
    "session.title",
    "turn.cancel",
    "turn.send",
    "turn.steer",
];
const READ_METHODS: &[&str] = &[
    "agents.list",
    "clarify.activity",
    "client.capabilities",
    "commands.catalog",
    "complete.path",
    "complete.slash",
    "config.get",
    "config.show",
    "delegation.status",
    "gateway.capabilities",
    "i18n.catalog",
    "i18n.languages",
    "insights.get",
    "mcp.catalog",
    "mcp.servers.list",
    "mcp.servers.status",
    "model.options",
    "ping",
    "plugins.list",
    "process.list",
    "profiles.describe",
    "profiles.list",
    "rollback.diff",
    "rollback.file_history",
    "rollback.list",
    "rollback.session_diff",
    "room.list",
    "session.context_breakdown",
    "session.control.read",
    "session.events.since",
    "session.events.stats",
    "session.info",
    "session.usage",
    "setup.runtime_check",
    "setup.status",
    "subagent.list",
    "subagent.roster",
    "subagent.tail",
    "tools.list",
    "tools.show",
    "toolsets.list",
    "usage.bars",
    "verification.status",
];
const WRITE_METHODS: &[&str] = &[
    "config.set",
    "cron.manage",
    "mcp.servers.add",
    "mcp.servers.remove",
    "mcp.servers.set_api_key",
    "mcp.servers.test",
    "process.kill",
    "process.stop",
    "rollback.file_restore",
    "rollback.restore",
    "room.create",
    "room.delete",
    "room.join",
    "room.leave",
    "session.resume",
    "skills.manage",
    "skills.reload",
    "subagent.interrupt",
    "subagent.steer",
];
/// Surfaces the live dispatcher never exposes, declared by the change-watch
/// contract the WebSocket surface serves.
const EXCLUDED_SURFACES: &[&str] = crate::change_watch_contract::EXCLUDED_WS_SURFACES;
const SUPPORTED_CLIENT_CAPABILITIES: &[&str] = &[
    "canonical_session_authority",
    "client_capabilities",
    "commands_catalog",
    crate::session_cron_fork::FOLLOW_CRON_REPLY_FORK_CAPABILITY,
    "i18n_catalog",
    "session_events",
    "session_ownership",
];
const SUPPORTED_LOCALES: &[&str] = &[
    "af", "ar", "de", "en", "es", "fr", "ga", "hu", "it", "ja", "ko", "pt", "ru", "tr", "uk", "zh",
    "zh-hant",
];

pub(crate) type RpcResult = Result<Value, (i64, String)>;

pub(crate) fn is_ws_rpc_read_method(method: &str) -> bool {
    READ_METHODS.contains(&method)
}

pub(crate) fn is_ws_rpc_write_method(method: &str) -> bool {
    WRITE_METHODS.contains(&method)
}

pub(crate) fn is_async_ws_rpc_read_method(method: &str) -> bool {
    matches!(
        method,
        "rollback.list" | "rollback.diff" | "rollback.file_history" | "rollback.session_diff"
    )
}

fn supported_methods() -> Vec<&'static str> {
    LEGACY_READ_METHODS
        .iter()
        .chain(LEGACY_WRITE_METHODS)
        .chain(READ_METHODS)
        .chain(WRITE_METHODS)
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn response_id(value: &Value) -> Value {
    value.get("id").cloned().unwrap_or(Value::Null)
}

pub(crate) fn redacted_text(state: &RuntimeState, text: &str) -> String {
    let redacted = Redactor::redact_text(text, state.secrets());
    if let Some(scope) = state.agent.profile_secrets() {
        Redactor::redact_text(&redacted, Some(scope.as_ref()))
    } else {
        redacted
    }
}

fn redacted_result(state: &RuntimeState, value: Value) -> Value {
    let redacted = redact_json_value_with_secrets(value, state.secrets());
    if let Some(scope) = state.agent.profile_secrets() {
        redact_json_value_with_secrets(redacted, Some(scope.as_ref()))
    } else {
        redacted
    }
}

fn finish_response(state: &RuntimeState, id: Value, result: RpcResult) -> Value {
    match result {
        Ok(value) => ws_rpc_result(id, redacted_result(state, value)),
        Err((code, message)) => {
            let message = redacted_text(state, &message);
            ws_rpc_error(id, code, &message, None, state.secrets())
        }
    }
}

/// A bounded read's refusal: a plain `(code, message)` pair, or a
/// session-command refusal that also carries structured `data` naming where
/// the refused command runs.
#[derive(Debug)]
pub(crate) enum ReadFault {
    /// A `(code, message)` refusal without structured data.
    Plain((i64, String)),
    /// A session-command refusal whose `data` names the owning chat.
    Command(crate::session_commands::CommandRefusal),
}

impl From<(i64, String)> for ReadFault {
    fn from(error: (i64, String)) -> Self {
        Self::Plain(error)
    }
}

/// Wrap a read result or refusal in the JSON-RPC envelope, redacting either.
pub(crate) fn finish_read(
    state: &RuntimeState,
    id: Value,
    result: Result<Value, ReadFault>,
) -> Value {
    match result {
        Ok(value) => finish_response(state, id, Ok(value)),
        Err(ReadFault::Plain(error)) => finish_response(state, id, Err(error)),
        Err(ReadFault::Command(refusal)) => {
            let (code, message, data) = refusal.rpc_error();
            ws_rpc_error(id, code, message, Some(data), state.secrets())
        }
    }
}

/// The stored read a viewer's session RPC stands for.
fn viewer_read_command(method: &str) -> Option<crate::session_commands::ViewerRead> {
    use crate::session_commands::ViewerRead;

    match method {
        "session.usage" => Some(ViewerRead::Usage),
        "session.context_breakdown" => Some(ViewerRead::Context),
        "session.control.read" => Some(ViewerRead::Status),
        _ => None,
    }
}

/// Admit a viewer's stored read against the session's trusted source.
fn admit_viewer_read(
    state: &RuntimeState,
    conn_id: u64,
    requested: &SessionId,
    read: crate::session_commands::ViewerRead,
) -> Result<(), ReadFault> {
    let (session_id, _) = crate::server::ws_read_resolved_session(state, conn_id, requested)?;
    let metadata = stored_session_snapshot(state, &session_id)?;
    let exact_local = state.local_sessions.contains(&session_id);
    let command = crate::session_commands::SessionCommand::viewer_read(read);
    crate::session_commands::admit_session_command(exact_local, &metadata.platform, &command)
        .map(|_| ())
        .map_err(ReadFault::Command)
}

pub(crate) fn internal_error(error: &HermesError) -> (i64, String) {
    match error {
        HermesError::Validation(_) | HermesError::Protocol(_) => {
            (INVALID_PARAMS, "Invalid request".to_owned())
        }
        HermesError::NotFound(_) => (NOT_FOUND, "Not found".to_owned()),
        HermesError::Security(_) => (-32001, "Forbidden".to_owned()),
        _ => (INTERNAL_ERROR, sanitize_hermes_error_message(error)),
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> (i64, String) {
    (INVALID_PARAMS, message.into())
}

fn params_object(params: &Value) -> Result<&Map<String, Value>, (i64, String)> {
    params
        .as_object()
        .ok_or_else(|| invalid("params must be an object"))
}

pub(crate) fn bounded_string<'a>(
    params: &'a Map<String, Value>,
    key: &str,
    maximum: usize,
) -> Result<Option<&'a str>, (i64, String)> {
    let Some(value) = params.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(raw) = value.as_str() else {
        return Err(invalid(format!("{key} must be a string")));
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || raw.len() > maximum || raw.chars().any(char::is_control) {
        return Err(invalid(format!(
            "{key} must be non-empty, at most {maximum} bytes, and contain no control characters"
        )));
    }
    Ok(Some(trimmed))
}

fn bounded_limit(
    params: &Map<String, Value>,
    default: usize,
    maximum: usize,
) -> Result<usize, (i64, String)> {
    let Some(raw) = params.get("limit") else {
        return Ok(default);
    };
    let Some(limit) = raw.as_u64() else {
        return Err(invalid("limit must be a positive integer"));
    };
    if limit == 0 {
        return Err(invalid("limit must be a positive integer"));
    }
    Ok(usize::try_from(limit).unwrap_or(maximum).min(maximum))
}

fn bounded_offset(params: &Map<String, Value>) -> Result<usize, (i64, String)> {
    let Some(raw) = params.get("offset") else {
        return Ok(0);
    };
    if raw.is_null() {
        return Ok(0);
    }
    let Some(offset) = raw.as_u64() else {
        return Err(invalid("offset must be a non-negative integer"));
    };
    if offset > 100_000 {
        return Err(invalid("offset must be at most 100000"));
    }
    usize::try_from(offset).map_err(|_| invalid("offset is too large"))
}

fn requested_session(
    params: &Map<String, Value>,
    required: bool,
) -> Result<Option<SessionId>, (i64, String)> {
    let snake = params.get("session_id");
    let camel = params.get("sessionId");
    if snake.is_some() && camel.is_some() && snake != camel {
        return Err(invalid("session_id and sessionId must match"));
    }
    let raw = snake.or(camel);
    let Some(raw) = raw else {
        return if required {
            Err(invalid("session_id is required"))
        } else {
            Ok(None)
        };
    };
    let Some(id) = raw.as_str() else {
        return Err(invalid("session_id must be a string"));
    };
    if !crate::server::valid_session_id(id) {
        return Err(invalid("session_id is invalid"));
    }
    Ok(Some(SessionId(id.to_owned())))
}

pub(crate) fn required_session(params: &Map<String, Value>) -> Result<SessionId, (i64, String)> {
    requested_session(params, true)?.ok_or_else(|| invalid("session_id is required"))
}

fn visible_session(state: &RuntimeState, conn_id: u64, session_id: &str) -> bool {
    crate::server::ensure_ws_session_access(state, conn_id, session_id).is_ok()
}

/// Read one session on the exact writer connection.
///
/// Write paths and work a request starts but does not await use this reader;
/// it serializes with token accounting and therefore observes every committed
/// update.
pub(crate) fn stored_session(
    state: &RuntimeState,
    session_id: &SessionId,
) -> Result<SessionMetadata, (i64, String)> {
    state
        .store
        .get_session(session_id)
        .map_err(|error| internal_error(&error))?
        .ok_or_else(|| (NOT_FOUND, "Session not found".to_owned()))
}

/// The logical owner of a local session segment ref, or the id unchanged.
///
/// A stored-read selector (transcript/history/info/usage/context breakdown)
/// handed a physical segment id resolves the conversation's logical owner
/// first - the mapping `session.resume` applies - so the read lands on the
/// owner's rows instead of restoring the segment. The copied-owner-id refusal
/// is surfaced as a named `NOT_FOUND` error, never an internal one.
pub(crate) fn resolved_session_owner(
    state: &RuntimeState,
    session_id: &SessionId,
) -> Result<SessionId, (i64, String)> {
    match state.store.local_segment_owner(session_id) {
        Ok(owner) => Ok(owner),
        Err(HermesError::NotFound(_)) => Err((NOT_FOUND, SEGMENT_REFUSED.to_owned())),
        Err(error) => Err(internal_error(&error)),
    }
}

/// Named refusal for a segment whose claimed owner id no lineage owns.
const SEGMENT_REFUSED: &str = "Session not found";

/// Read one session for a reply to a waiting client.
///
/// Takes SQLite's last committed snapshot without waiting for an in-flight
/// token-accounting write, so a busy chat cannot delay the reply.
pub(crate) fn stored_session_snapshot(
    state: &RuntimeState,
    session_id: &SessionId,
) -> Result<SessionMetadata, (i64, String)> {
    state
        .store
        .get_session_snapshot(session_id)
        .map_err(|error| internal_error(&error))?
        .ok_or_else(|| (NOT_FOUND, "Session not found".to_owned()))
}

fn active_profile(state: &RuntimeState) -> String {
    state.agent.hermes_home().map_or_else(
        || DEFAULT_PROFILE.to_owned(),
        |home| home.profile().to_owned(),
    )
}

fn profile_home(state: &RuntimeState) -> Option<(PathBuf, String)> {
    if let Some(home) = state.agent.hermes_home() {
        let profile = home.profile().to_owned();
        if profile == DEFAULT_PROFILE {
            return Some((home.root().to_path_buf(), profile));
        }
        let profiles = home.root().parent()?;
        if profiles.file_name().and_then(|name| name.to_str()) == Some("profiles") {
            return Some((profiles.parent()?.to_path_buf(), profile));
        }
    }
    state
        .hermes_home
        .clone()
        .map(|root| (root, DEFAULT_PROFILE.to_owned()))
}

fn runtime_config_summary(state: &RuntimeState) -> Value {
    let active_model = state.agent.current_model();
    let config = state.agent.hermes_config();
    let default_model = config.map_or_else(|| active_model.clone(), |cfg| cfg.model.clone());
    let provider = config.map_or("unknown", |cfg| cfg.provider.as_str());
    let language = config.map_or("en", |cfg| cfg.display.language.as_str());
    let mcp_server_count = config.map_or(0, |cfg| cfg.mcp_servers.len());
    let fallbacks = config.map_or_else(Vec::new, |cfg| {
        cfg.fallbacks
            .iter()
            .filter_map(|fallback| {
                fallback.model.as_ref().map(|model| {
                    json!({
                        "provider": fallback.provider,
                        "model": model,
                    })
                })
            })
            .collect::<Vec<_>>()
    });
    let mut available = BTreeSet::new();
    available.insert(active_model.clone());
    available.insert(default_model.clone());
    for fallback in &fallbacks {
        if let Some(model) = fallback.get("model").and_then(Value::as_str) {
            available.insert(model.to_owned());
        }
    }
    let profile_configured = profile_home(state).is_some();
    let active = active_profile(state);
    json!({
        "model": active_model,
        "default_model": default_model,
        "provider": provider,
        "active_profile": active,
        "profile_configured": profile_configured,
        "language": language,
        "available_models": available.into_iter().collect::<Vec<_>>(),
        "fallbacks": fallbacks,
        "mcp_server_count": mcp_server_count,
        "gateway": {
            "bind": state.config.bind,
            "port": state.config.port,
            "enable_openai_api": state.config.enable_openai_api,
            "allow_from_count": state.config.allow_from.len(),
            "allow_admin_from_count": state.config.allow_admin_from.len(),
            "whatsapp_configured": state.config.whatsapp_phone_number_id.is_some(),
            "msgraph_configured": state.config.msgraph_tenant_id.is_some(),
            "strict_session_create": state.strict_session_create,
        },
        "runtime": {
            "memory_enabled": state.store.memory_enabled(),
            "memory_max_entries": state.store.memory_max_entries(),
            "cron_max_concurrency": state.cron.max_concurrency(),
            "cron_job_timeout_secs": state.cron.job_timeout().as_secs(),
        },
        "profile_root_configured": profile_configured,
        "zero_telemetry": true,
    })
}

fn config_summary(config: &HermesConfig) -> Value {
    let fallbacks: Vec<Value> = config
        .fallbacks
        .iter()
        .filter_map(|fallback| {
            fallback.model.as_ref().map(|model| {
                json!({
                    "provider": fallback.provider,
                    "model": model,
                })
            })
        })
        .collect();
    json!({
        "provider": config.provider,
        "model": config.model,
        "api_mode": config.api_mode,
        "personality": config.personality,
        "language": config.display.language,
        "fallbacks": fallbacks,
        "toolsets": {
            "enabled": config.toolsets.enabled,
            "disabled": config.toolsets.disabled,
        },
        "mcp_server_count": config.mcp_servers.len(),
        "mcp_servers": mcp_server_values(config, None, false),
        "gateway": {
            "bind": config.gateway.bind,
            "port": config.gateway.port,
            "enable_openai_api": config.gateway.enable_openai_api,
            "allow_from_count": config.gateway.allow_from.len(),
            "allow_admin_from_count": config.gateway.allow_admin_from.len(),
            "whatsapp_configured": config.gateway.whatsapp_phone_number_id.is_some(),
            "msgraph_configured": config.gateway.msgraph_tenant_id.is_some(),
        },
    })
}

fn mcp_server_values(config: &HermesConfig, only: Option<&str>, status: bool) -> Vec<Value> {
    config
        .mcp_servers
        .iter()
        .filter(|(name, _)| only.is_none_or(|only| name.as_str() == only))
        .take(MAX_MCP_ENTRIES)
        .map(|(name, server)| {
            let mut value = json!({
                "name": name,
                "transport": server.transport,
                "enabled": server.enabled,
                "configured": true,
                "status": if server.enabled { "enabled" } else { "disabled" },
                "has_command": server.command.is_some(),
                "argument_count": server.args.len(),
                "has_endpoint": server.url.is_some(),
                "has_credential": server.bearer_token_env.is_some(),
                "pinned_tool_count": server.pinned_tool_hashes.len(),
                "require_pinned_tools": server.require_pinned_tools,
                "allow_private": server.allow_private,
                "allowed_tool_count": server.allowed_tools.len(),
            });
            if status {
                value["health"] = Value::String("not_probed".to_owned());
            }
            value
        })
        .collect()
}

fn runtime_status(state: &RuntimeState) -> (bool, Result<usize, HermesError>, String) {
    let store_ready = state.store.check_ready().is_ok();
    let cron_jobs = state.cron.list_jobs().map(|jobs| jobs.len());
    let model = state.agent.current_model();
    (store_ready, cron_jobs, model)
}

fn readiness_result(state: &RuntimeState, kind: &str) -> Value {
    let (store_ready, cron_jobs, model) = runtime_status(state);
    let model_ready = !model.trim().is_empty();
    let cron_ready = cron_jobs.is_ok();
    let ready = store_ready && cron_ready && model_ready;
    let cron_value = cron_jobs.map_or(Value::Null, |count| json!(count));
    let common = json!({
        "ready": ready,
        "store_ready": store_ready,
        "cron_ready": cron_ready,
        "cron_jobs": cron_value,
        "model": model,
        "strict_session_create": state.strict_session_create,
        "zero_telemetry": true,
    });
    match kind {
        "setup.status" => json!({
            "ready": ready,
            "reason": if ready { "ready" } else { "runtime_not_ready" },
            "provider_configured": model_ready,
            "store_ready": store_ready,
            "cron_ready": cron_ready,
            "cron_jobs": cron_value,
            "model": model,
            "strict_session_create": state.strict_session_create,
            "zero_telemetry": true,
        }),
        "setup.runtime_check" => json!({
            "status": if ready { "ready" } else { "not_ready" },
            "checks": {
                "store": store_ready,
                "cron": cron_ready,
                "model": model_ready,
            },
            "details": common,
        }),
        _ => json!({
            "verified": ready,
            "status": if ready { "verified" } else { "not_ready" },
            "runtime": common,
            "zero_telemetry": true,
        }),
    }
}

fn client_capabilities(params: &Map<String, Value>) -> RpcResult {
    let Some(raw) = params.get("capabilities") else {
        return Ok(json!({
            "acknowledged": [],
            "requested": [],
            "supported": SUPPORTED_CLIENT_CAPABILITIES,
        }));
    };
    if raw.is_null() {
        return Ok(json!({
            "acknowledged": [],
            "requested": [],
            "supported": SUPPORTED_CLIENT_CAPABILITIES,
        }));
    }
    let Some(items) = raw.as_array() else {
        return Err(invalid("capabilities must be an array"));
    };
    if items.len() > MAX_CLIENT_CAPABILITIES {
        return Err(invalid("too many client capabilities"));
    }
    let mut requested = BTreeSet::new();
    for item in items {
        let Some(capability) = item.as_str() else {
            return Err(invalid("capabilities entries must be strings"));
        };
        let capability = capability.trim();
        if capability.is_empty()
            || capability.len() > MAX_CLIENT_CAPABILITY_BYTES
            || capability.chars().any(char::is_control)
        {
            return Err(invalid("invalid client capability"));
        }
        requested.insert(capability.to_owned());
    }
    let acknowledged: Vec<&str> = requested
        .iter()
        .map(String::as_str)
        .filter(|capability| SUPPORTED_CLIENT_CAPABILITIES.contains(capability))
        .collect();
    Ok(json!({
        "acknowledged": acknowledged,
        "requested": requested,
        "supported": SUPPORTED_CLIENT_CAPABILITIES,
    }))
}

fn capabilities(state: &RuntimeState) -> Value {
    let change_watch = crate::change_watch_contract::PLUGINS_CHANGED_COST;
    json!({
        "methods": supported_methods(),
        "read_methods": LEGACY_READ_METHODS.iter().chain(READ_METHODS).copied().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>(),
        "write_methods": LEGACY_WRITE_METHODS.iter().chain(WRITE_METHODS).copied().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>(),
        "strict_session_create": state.strict_session_create,
        "version": crate::CRATE_VERSION,
        "protocol": crate::PROTOCOL_VERSION,
        "zero_telemetry": true,
        "excluded_surfaces": EXCLUDED_SURFACES,
        "change_watch": {
            // The dispatcher serves no plugin pages (`plugins.list` answers
            // `supported: false`), so the reserved change signal is declared
            // with its cost and never broadcast.
            "served": false,
            "signals": [{
                "signal": crate::change_watch_contract::PLUGINS_CHANGED,
                "interval_ms": change_watch.interval_ms,
                "idle_backoff_max_ms": change_watch.idle_backoff_max_ms,
            }],
        },
        "exclusions": [
            {"surface": "shared_metrics.*", "reason": "zero telemetry"},
            {"surface": "billing.*", "reason": "hosted billing is not exposed"},
            {"surface": "free_tier.*", "reason": "hosted free-tier portal is not exposed"},
            {"surface": "diagnostics.share_nous", "reason": "diagnostic sharing is disabled"},
            {"surface": "subscription.*", "reason": "hosted subscriptions are not exposed"},
            {"surface": "shell.exec", "reason": "raw shell execution is not exposed over WS RPC"},
            {"surface": "cli.exec", "reason": "raw CLI execution is not exposed over WS RPC"},
            {"surface": "mcp.servers.oauth.*", "reason": "interactive browser OAuth loopback flow is not exposed over headless WS RPC"},
        ],
    })
}

pub(crate) fn toolset_values(state: &RuntimeState) -> Vec<Value> {
    state
        .agent
        .toolset_catalog()
        .into_iter()
        .take(MAX_CATALOG_ENTRIES)
        .map(|(toolset, tools)| {
            let tools = tools
                .into_iter()
                .take(MAX_CATALOG_ENTRIES)
                .collect::<Vec<_>>();
            json!({
                "name": toolset,
                "tool_count": tools.len(),
                "tools": tools,
            })
        })
        .collect()
}

type SkillEntry = (String, String, Option<String>);

fn skill_values(state: &RuntimeState) -> Result<Vec<SkillEntry>, (i64, String)> {
    let values = state
        .agent
        .skills_catalog()
        .map_err(|error| internal_error(&error))?;
    Ok(values.into_iter().take(MAX_CATALOG_ENTRIES).collect())
}

fn command_values(state: &RuntimeState) -> Result<Vec<Value>, (i64, String)> {
    let builtins = [
        ("/stop", "Stop the active turn"),
        ("/cancel", "Cancel the active turn"),
        ("/approve", "Answer a pending tool approval"),
        ("/deny", "Deny a pending tool approval"),
        ("/reject", "Reject a pending tool approval"),
        ("/approvals", "Inspect or configure approval behavior"),
        ("/pair", "Pair a messaging-platform sender"),
    ];
    let mut commands: Vec<Value> = builtins
        .into_iter()
        .map(|(name, description)| {
            json!({
                "name": name,
                "usage": name,
                "description": description,
                "kind": "gateway",
                "subcommands": if name == "/approve" || name == "/deny" || name == "/reject" {
                    json!(["once", "session", "always"])
                } else {
                    json!([])
                },
            })
        })
        .collect();
    for (name, description, _) in skill_values(state)? {
        if name.is_empty()
            || name.len() > 128
            || name
                .chars()
                .any(|character| character.is_control() || character.is_whitespace())
        {
            continue;
        }
        let command = format!("/{}", name.replace('_', "-"));
        commands.push(json!({
            "name": command,
            "usage": format!("/{} [prompt]", name.replace('_', "-")),
            "description": description.chars().take(200).collect::<String>(),
            "kind": "skill",
            "subcommands": [],
        }));
    }
    commands.sort_by(|left, right| {
        left.get("name")
            .and_then(Value::as_str)
            .cmp(&right.get("name").and_then(Value::as_str))
    });
    commands.dedup_by(|left, right| left.get("name") == right.get("name"));
    commands.truncate(MAX_CATALOG_ENTRIES);
    Ok(commands)
}

fn commands_catalog(state: &RuntimeState) -> RpcResult {
    let commands = command_values(state)?;
    let pairs: Vec<Value> = commands
        .iter()
        .filter_map(|command| Some(json!([command.get("usage")?, command.get("description")?])))
        .collect();
    let canon: Map<String, Value> = commands
        .iter()
        .filter_map(|command| {
            let name = command.get("name")?.as_str()?;
            Some((name.to_owned(), Value::String(name.to_owned())))
        })
        .collect();
    let skill_count = commands
        .iter()
        .filter(|command| command.get("kind").and_then(Value::as_str) == Some("skill"))
        .count();
    let count = commands.len();
    Ok(json!({
        "commands": commands,
        "count": count,
        "pairs": pairs,
        "categories": [{"name": "Gateway and skills", "pairs": pairs}],
        "canon": canon,
        "skill_count": skill_count,
    }))
}

fn complete_slash(state: &RuntimeState, params: &Map<String, Value>) -> RpcResult {
    let text = bounded_string(params, "text", MAX_PREFIX_BYTES)?
        .ok_or_else(|| invalid("text is required"))?;
    if text.contains(['\n', '\r']) {
        return Err(invalid("text must be one line"));
    }
    let Some(line) = text.strip_prefix('/') else {
        return Ok(json!({"items": [], "replace_from": 0}));
    };
    let (word, argument) = line
        .split_once(char::is_whitespace)
        .map_or((line, None), |(word, rest)| (word, Some(rest.trim_start())));
    let needle = argument.unwrap_or(word).to_ascii_lowercase();
    let commands = command_values(state)?;
    let mut items = Vec::new();
    for command in commands {
        let Some(name) = command.get("name").and_then(Value::as_str) else {
            continue;
        };
        if argument.is_none() {
            if name
                .strip_prefix('/')
                .unwrap_or(name)
                .to_ascii_lowercase()
                .starts_with(&needle)
            {
                items.push(json!({
                    "text": name,
                    "display": name,
                    "meta": command.get("description"),
                }));
            }
        } else if name.trim_start_matches('/').eq_ignore_ascii_case(word) {
            for subcommand in command
                .get("subcommands")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter(|subcommand| subcommand.starts_with(&needle))
            {
                items.push(json!({"text": subcommand, "display": subcommand, "meta": ""}));
            }
        }
    }
    items.sort_by(|left, right| {
        left.get("text")
            .and_then(Value::as_str)
            .cmp(&right.get("text").and_then(Value::as_str))
    });
    items.dedup_by(|left, right| left.get("text") == right.get("text"));
    items.truncate(64);
    let replace_from = argument.map_or(1, |argument| {
        text.encode_utf16().count() - argument.encode_utf16().count()
    });
    Ok(json!({"items": items, "replace_from": replace_from}))
}

fn normalized_locale(requested: &str) -> Result<String, (i64, String)> {
    if !requested
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(invalid("locale contains invalid characters"));
    }
    let primary = requested.split(['-', '_']).next().unwrap_or(requested);
    let normalized = normalize_language(requested);
    if !(2..=8).contains(&primary.len())
        || !primary.bytes().all(|byte| byte.is_ascii_alphabetic())
        || !SUPPORTED_LOCALES.contains(&normalized.as_str())
    {
        return Err(invalid("locale is not supported"));
    }
    Ok(normalized)
}

fn i18n_catalog(state: &RuntimeState, params: &Map<String, Value>) -> RpcResult {
    let requested = bounded_string(params, "locale", 32)?.unwrap_or("en");
    let normalized = normalized_locale(requested)?;
    let namespace = bounded_string(params, "namespace", 64)?;
    let limit = bounded_limit(params, 100, MAX_I18N_ENTRIES)?;
    let Some((base, active)) = profile_home(state) else {
        return Err((NOT_FOUND, "No profile home is configured".to_owned()));
    };
    let home = HermesHome::new(base, active).map_err(|error| internal_error(&error))?;
    let bundled = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales");
    let catalog = I18nCatalog::load(&home, Some(&bundled), &normalized)
        .map_err(|error| internal_error(&error))?;
    let language = catalog.language().to_owned();
    let prefix = namespace.map(|namespace| format!("{namespace}."));
    let matched = catalog
        .entries()
        .iter()
        .filter(|(key, _)| {
            prefix
                .as_deref()
                .is_none_or(|prefix| key.starts_with(prefix))
        })
        .take(limit.saturating_add(1))
        .collect::<Vec<_>>();
    let truncated = matched.len() > limit;
    let strings: Map<String, Value> = matched
        .into_iter()
        .take(limit)
        .map(|(key, value)| (key.clone(), Value::String(value.clone())))
        .collect();
    let count = strings.len();
    Ok(json!({
        "locale": language,
        "requested_locale": requested,
        "fallback": language != normalized,
        "available_locales": SUPPORTED_LOCALES,
        "namespace": namespace,
        "strings": strings,
        "count": count,
        "truncated": truncated,
    }))
}

fn profiles_list(state: &RuntimeState) -> RpcResult {
    let Some((base, active)) = profile_home(state) else {
        return Ok(json!({
            "profiles": [],
            "active": null,
            "count": 0,
            "truncated": false,
        }));
    };
    let mut names = BTreeSet::new();
    names.insert(DEFAULT_PROFILE.to_owned());
    names.insert(active.clone());
    let profiles_dir = base.join("profiles");
    match std::fs::read_dir(&profiles_dir) {
        Ok(entries) => {
            for entry in entries.take(MAX_PROFILE_ENTRIES) {
                let Ok(entry) = entry else {
                    continue;
                };
                let Ok(metadata) = std::fs::symlink_metadata(entry.path()) else {
                    continue;
                };
                if !metadata.is_dir() || metadata.file_type().is_symlink() {
                    continue;
                }
                let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                    continue;
                };
                if validate_profile_name(&name).is_ok() {
                    names.insert(name);
                }
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(internal_error(&HermesError::Io(error))),
    }
    let truncated = names.len() > MAX_PROFILE_ENTRIES;
    let profiles: Vec<Value> = names
        .into_iter()
        .take(MAX_PROFILE_ENTRIES)
        .map(|name| {
            json!({
                "name": name,
                "active": name == active,
            })
        })
        .collect();
    let count = profiles.len();
    Ok(json!({
        "profiles": profiles,
        "count": count,
        "active": active,
        "truncated": truncated,
    }))
}

fn profile_describe(state: &RuntimeState, params: &Map<String, Value>) -> RpcResult {
    let name = bounded_string(params, "profile", 64)?
        .or(bounded_string(params, "name", 64)?)
        .map_or_else(|| active_profile(state), str::to_owned);
    validate_profile_name(&name).map_err(|_| invalid("profile name is invalid"))?;
    let Some((base, active)) = profile_home(state) else {
        return Err((NOT_FOUND, "Profile not found".to_owned()));
    };
    let available: BTreeSet<String> = profiles_list(state)?
        .get("profiles")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|profile| profile.get("name")?.as_str().map(str::to_owned))
        .collect();
    if !available.contains(&name) {
        return Err((NOT_FOUND, "Profile not found".to_owned()));
    }
    let config = if name == active {
        state.agent.hermes_config().cloned().unwrap_or_default()
    } else {
        let root = if name == DEFAULT_PROFILE {
            base.clone()
        } else {
            base.join("profiles").join(&name)
        };
        match std::fs::symlink_metadata(&root) {
            Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {}
            Ok(_) => return Err(invalid("profile home must be a real directory")),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(internal_error(&HermesError::Io(error))),
        }
        let config_path = root.join("config.yaml");
        match std::fs::symlink_metadata(&config_path) {
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
                return Err(invalid("profile config is not a regular file"));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(internal_error(&HermesError::Io(error))),
        }
        HermesConfig::load(&config_path).map_err(|error| internal_error(&error))?
    };
    Ok(json!({
        "name": name,
        "active": name == active,
        "config": config_summary(&config),
        "redacted": true,
    }))
}

fn tools_list(state: &RuntimeState) -> Vec<Value> {
    let toolsets: BTreeMap<String, String> = state
        .agent
        .toolset_catalog()
        .into_iter()
        .flat_map(|(toolset, tools)| {
            tools
                .into_iter()
                .map(move |tool| (tool, toolset.clone()))
                .collect::<Vec<_>>()
        })
        .collect();
    let mut definitions = state.agent.tool_definitions();
    definitions.sort_by(|left, right| left.0.cmp(&right.0));
    definitions
        .into_iter()
        .take(MAX_CATALOG_ENTRIES)
        .map(|(name, description, _)| {
            json!({
                "name": name,
                "description": description.chars().take(512).collect::<String>(),
                "toolset": toolsets.get(&name),
            })
        })
        .collect()
}

fn delegation_values(
    state: &RuntimeState,
    conn_id: u64,
    requested: Option<&SessionId>,
) -> Vec<Value> {
    let Some(snapshot) = state.agent.delegation_status_snapshot() else {
        return Vec::new();
    };
    let mut rows: Vec<Value> = snapshot
        .get("delegations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|delegation| {
            let parent = delegation
                .get("parent_session_id")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let child = delegation
                .get("child_session_id")
                .and_then(Value::as_str)
                .unwrap_or_default();
            requested
                .is_none_or(|requested| parent == requested.as_str() || child == requested.as_str())
                && visible_session(state, conn_id, parent)
                && visible_session(state, conn_id, child)
        })
        .take(MAX_CATALOG_ENTRIES)
        .map(normalize_live_delegation)
        .collect();
    sort_subagent_rows(&mut rows);
    rows
}

fn delegation_status(row: &Value) -> String {
    row.get("status")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|status| !status.is_empty())
        .map_or_else(
            || {
                if row
                    .get("cancelled")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    "interrupted".to_owned()
                } else {
                    "running".to_owned()
                }
            },
            str::to_ascii_lowercase,
        )
}

fn is_queued_status(status: &str) -> bool {
    matches!(status, "queued" | "waiting" | "spawn_requested")
}

fn normalize_live_delegation(delegation: &Value) -> Value {
    let Some(object) = delegation.as_object() else {
        return delegation.clone();
    };
    let status = delegation_status(delegation);
    let mut row = Value::Object(object.clone());
    row["status"] = Value::String(status.clone());
    row["started_at"] = if is_queued_status(&status) {
        Value::Null
    } else {
        delegation
            .get("started_at")
            .filter(|value| value.as_f64().is_some_and(f64::is_finite))
            .cloned()
            .unwrap_or(Value::Null)
    };
    row["api_calls"] = delegation
        .get("api_calls")
        .filter(|value| value.is_number())
        .cloned()
        .unwrap_or(Value::Null);
    row["task_index"] = delegation
        .get("task_index")
        .and_then(Value::as_u64)
        .map_or(Value::Null, |index| json!(index));
    let label = delegation
        .get("label")
        .and_then(Value::as_str)
        .filter(|label| !label.trim().is_empty())
        .or_else(|| delegation.get("goal").and_then(Value::as_str))
        .or_else(|| delegation.get("child_session_id").and_then(Value::as_str));
    if let Some(label) = label {
        row["label"] = Value::String(label.to_owned());
    }
    if row.get("reason").is_none_or(Value::is_null) {
        let reason = delegation
            .get("refusal")
            .or_else(|| delegation.get("reason"))
            .or_else(|| delegation.get("error"))
            .filter(|value| !value.is_null())
            .map(|value| {
                value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_owned)
            });
        if let Some(reason) = reason.filter(|reason| !reason.trim().is_empty()) {
            row["reason"] = Value::String(reason);
        }
    }
    row
}

fn subagent_sort_rank(row: &Value) -> u8 {
    match delegation_status(row).as_str() {
        "running" => 0,
        "queued" | "waiting" | "spawn_requested" => 2,
        _ => 1,
    }
}

fn started_at_seconds(row: &Value) -> f64 {
    row.get("started_at")
        .and_then(Value::as_f64)
        .filter(|started| started.is_finite())
        .unwrap_or(f64::MAX)
}

fn task_index_value(row: &Value) -> usize {
    row.get("task_index")
        .and_then(Value::as_u64)
        .and_then(|index| usize::try_from(index).ok())
        .unwrap_or(usize::MAX)
}

fn count_status(rows: &[Value], status: &str) -> usize {
    rows.iter()
        .filter(|row| delegation_status(row) == status)
        .count()
}

fn count_queued(rows: &[Value]) -> usize {
    rows.iter()
        .filter(|row| is_queued_status(&delegation_status(row)))
        .count()
}

fn count_never_started(rows: &[Value]) -> usize {
    rows.iter()
        .filter(|row| {
            matches!(
                delegation_status(row).as_str(),
                "cancelled" | "interrupted" | "never_started" | "refused"
            )
        })
        .count()
}

fn session_started_at(started: time::OffsetDateTime) -> f64 {
    time::Duration::seconds(started.unix_timestamp()).as_seconds_f64()
        + f64::from(started.nanosecond()) / 1_000_000_000.0
}

fn sort_subagent_rows(rows: &mut [Value]) {
    rows.sort_by(|left, right| {
        subagent_sort_rank(left)
            .cmp(&subagent_sort_rank(right))
            .then_with(|| started_at_seconds(left).total_cmp(&started_at_seconds(right)))
            .then_with(|| task_index_value(left).cmp(&task_index_value(right)))
            .then_with(|| {
                left.get("child_session_id")
                    .and_then(Value::as_str)
                    .cmp(&right.get("child_session_id").and_then(Value::as_str))
            })
    });
}

fn durable_subagents(state: &RuntimeState, conn_id: u64, parent: &SessionId) -> RpcResult {
    // A roster reply answers a waiting client: one stored row per child must
    // not queue behind token accounting.
    let children = state
        .store
        .list_child_sessions_snapshot(parent)
        .map_err(|error| internal_error(&error))?;
    let roster: Vec<Value> = children
        .into_iter()
        .filter(|child| visible_session(state, conn_id, child.id.as_str()))
        .take(MAX_CATALOG_ENTRIES)
        .map(|child| {
            json!({
                "generation": null,
                "parent_session_id": parent,
                "child_session_id": child.id,
                "cancelled": null,
                "live": false,
                "status": "stored",
                "started_at": session_started_at(child.created_at),
                "task_index": null,
                "api_calls": null,
                "metadata": {
                    "title": child.title,
                    "platform": child.platform,
                    "provider": child.provider,
                    "model": child.model,
                    "usage": child.usage,
                    "message_count": child.message_count,
                    "created_at": child.created_at,
                    "updated_at": child.updated_at,
                },
            })
        })
        .collect();
    Ok(json!(roster))
}

fn subagent_roster_rows(
    state: &RuntimeState,
    conn_id: u64,
    requested: Option<&SessionId>,
) -> Result<Vec<Value>, (i64, String)> {
    let mut roster = delegation_values(state, conn_id, requested);
    for delegation in &mut roster {
        delegation["live"] = Value::Bool(true);
    }
    if let Some(parent) = requested {
        let durable = durable_subagents(state, conn_id, parent)?;
        for child in durable.as_array().into_iter().flatten() {
            let duplicate = roster
                .iter()
                .any(|live| live.get("child_session_id") == child.get("child_session_id"));
            if !duplicate {
                roster.push(child.clone());
            }
        }
    }
    sort_subagent_rows(&mut roster);
    roster.truncate(MAX_CATALOG_ENTRIES);
    Ok(roster)
}

fn subagent_roster(state: &RuntimeState, conn_id: u64, requested: Option<&SessionId>) -> RpcResult {
    let roster = subagent_roster_rows(state, conn_id, requested)?;
    let count = roster.len();
    Ok(json!({
        "supported": state.agent.delegation_status_snapshot().is_some(),
        "count": count,
        "subagents": roster,
    }))
}

/// The durable finished-delegation payload of one conversation: failed tasks
/// newest first and settled outcomes oldest first, read across the stored ids
/// the conversation ran under (its compression lineage), so calls dispatched
/// before a rotating compression still settle after a reload.
///
/// A store error degrades to no rows, and a session the connection cannot
/// see reads nothing.
fn finished_delegation_values(
    state: &RuntimeState,
    conn_id: u64,
    parent: &SessionId,
) -> (Vec<Value>, Vec<Value>) {
    if !visible_session(state, conn_id, parent.as_str()) {
        return (Vec::new(), Vec::new());
    }
    let mut selectors = DelegationSelectors::for_parent(parent.as_str());
    if let Ok(lineage) = state.store.session_compression_lineage(parent.as_str()) {
        selectors = selectors.with_lineage(lineage);
    }
    match state
        .store
        .delegation_outcomes_for_session(&selectors, None)
    {
        Ok(page) => {
            let failed = json!(page.failed).as_array().cloned().unwrap_or_default();
            let outcomes = json!(page.outcomes).as_array().cloned().unwrap_or_default();
            (failed, outcomes)
        }
        Err(error) => {
            tracing::debug!(%error, "subagent.list: finished-delegation read failed");
            (Vec::new(), Vec::new())
        }
    }
}

fn subagent_list_result(
    state: &RuntimeState,
    conn_id: u64,
    requested: Option<&SessionId>,
) -> RpcResult {
    let roster = subagent_roster_rows(state, conn_id, requested)?;
    let (delegations, outcomes) = requested.map_or_else(
        || (Vec::new(), Vec::new()),
        |parent| finished_delegation_values(state, conn_id, parent),
    );
    let count = roster.len();
    Ok(json!({
        "supported": state.agent.delegation_status_snapshot().is_some(),
        "count": count,
        "subagents": roster,
        "delegations": delegations,
        "outcomes": outcomes,
    }))
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

/// Load a bounded display-history page for a read RPC answering a waiting
/// client.
///
/// The reply renders the display projection, so identities taken back by
/// `/retry` or a rewind keep hiding their live copies and producer bookkeeping
/// rows never take a display slot.
fn message_page(
    state: &RuntimeState,
    session_id: &SessionId,
    after_seq: Option<i64>,
    offset: usize,
    limit: usize,
    maximum_bytes: usize,
) -> Result<hermes_storage::MessagePage, (i64, String)> {
    state
        .store
        .load_display_history_page_bounded_snapshot(
            session_id,
            after_seq,
            offset,
            limit,
            maximum_bytes,
        )
        .map_err(|error| internal_error(&error))
}

fn session_usage(state: &RuntimeState, session_id: &SessionId) -> RpcResult {
    let metadata = stored_session_snapshot(state, session_id)?;
    let total = metadata.usage.total();
    let (enabled_toolsets, delivery_adapters) = crate::session_commands::session_info_values(state);
    Ok(json!({
        "enabled_toolsets": enabled_toolsets,
        "delivery_adapters": delivery_adapters,
        "session_id": session_id,
        "model": metadata.model,
        "message_count": metadata.message_count,
        "usage": metadata.usage,
        "input_tokens": metadata.usage.input_tokens,
        "output_tokens": metadata.usage.output_tokens,
        "cache_read_tokens": metadata.usage.cache_read_tokens,
        "cache_write_tokens": metadata.usage.cache_write_tokens,
        "reasoning_tokens": metadata.usage.reasoning_tokens,
        "total_tokens": total,
        "created_at": metadata.created_at,
        "updated_at": metadata.updated_at,
    }))
}

fn session_info(state: &RuntimeState, session_id: &SessionId) -> RpcResult {
    let metadata = stored_session_snapshot(state, session_id)?;
    let (enabled_toolsets, delivery_adapters) = crate::session_commands::session_info_values(state);
    Ok(json!({
        "enabled_toolsets": enabled_toolsets,
        "delivery_adapters": delivery_adapters,
        "session_id": session_id,
        "metadata": metadata,
    }))
}

fn session_context_breakdown(state: &RuntimeState, session_id: &SessionId) -> RpcResult {
    let metadata = stored_session_snapshot(state, session_id)?;
    // The route record the last finished turn persisted names the endpoint and
    // context window this chat actually resolved, including a custom or local
    // endpoint's saved window.
    let stored_route = state
        .store
        .session_metadata_value(session_id)
        .map_err(|error| internal_error(&error))?;
    let context_max = crate::model_route::session_context_max(
        state.agent.hermes_home(),
        state.agent.hermes_config(),
        &metadata,
        stored_route.as_ref(),
    );
    let page = message_page(
        state,
        session_id,
        None,
        0,
        MAX_STATS_MESSAGES,
        SESSION_HISTORY_MAX_BYTES,
    )?;
    let mut categories: BTreeMap<&str, (usize, usize, usize, usize)> = BTreeMap::new();
    let mut tool_calls = 0_usize;
    let mut images = 0_usize;
    for message in &page.messages {
        let entry = categories.entry(role_name(message.role)).or_default();
        entry.0 = entry.0.saturating_add(1);
        entry.1 = entry.1.saturating_add(message.content.len());
        entry.2 = entry
            .2
            .saturating_add(message.reasoning.as_ref().map_or(0, String::len));
        entry.3 = entry.3.saturating_add(message.tool_calls.len());
        tool_calls = tool_calls.saturating_add(message.tool_calls.len());
        images = images.saturating_add(message.images.len());
    }
    let categories: Vec<Value> = categories
        .into_iter()
        .map(|(role, (messages, content_bytes, reasoning_bytes, calls))| {
            json!({
                "role": role,
                "messages": messages,
                "content_bytes": content_bytes,
                "reasoning_bytes": reasoning_bytes,
                "tool_calls": calls,
                "estimated_tokens": content_bytes.saturating_add(reasoning_bytes).saturating_add(3) / 4,
            })
        })
        .collect();
    let content_bytes: usize = page
        .messages
        .iter()
        .fold(0_usize, |acc, m| acc.saturating_add(m.content.len()));
    Ok(json!({
        "session_id": session_id,
        "stored_message_count": metadata.message_count,
        "scanned_message_count": page.messages.len(),
        "truncated": page.has_more || metadata.message_count > page.messages.len(),
        "scope": "oldest bounded transcript page",
        "content_bytes": content_bytes,
        "estimated_tokens": content_bytes.saturating_add(3) / 4,
        "tool_calls": tool_calls,
        "images": images,
        "categories": categories,
        "context_max": context_max,
        "next_after_seq": page.next_after_seq,
    }))
}

fn session_events_since(
    state: &RuntimeState,
    session_id: &SessionId,
    params: &Map<String, Value>,
) -> RpcResult {
    stored_session_snapshot(state, session_id)?;
    // `after_seq`, `since`, and `last_seen` name the same cursor: the replay
    // request the open-socket catch-up builds uses `last_seen`.
    let after_seq = match params
        .get("after_seq")
        .or_else(|| params.get("since"))
        .or_else(|| params.get("last_seen"))
    {
        None | Some(Value::Null) => None,
        Some(value) => {
            let after = value
                .as_i64()
                .filter(|after| hermes_storage::is_valid_display_cursor(*after))
                .ok_or_else(|| {
                    invalid("after_seq must be a non-negative sequence or a valid display cursor")
                })?;
            Some(after)
        }
    };
    let offset = bounded_offset(params)?;
    let limit = bounded_limit(params, 100, MAX_EVENT_LIMIT)?;
    let mut open_requests = state
        .approval_broker
        .as_ref()
        .map_or_else(Vec::new, |broker| {
            broker.pending_summary(|session| session == session_id.as_str())
        });
    open_requests.extend(
        state
            .server_requests
            .open_requests_for_session(session_id.as_str()),
    );
    let requested_epoch = match params.get("replay_epoch") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_str()
                .ok_or_else(|| invalid("replay_epoch must be a string"))?,
        ),
    };
    // Only an explicit `live-` epoch selects the live ring: an epoch-less
    // `after_seq` read always walks the durable transcript, so a replaying
    // client never adopts live-ring cursors by accident.
    let live_requested = requested_epoch.is_some_and(|epoch| epoch.starts_with("live-"));
    if live_requested {
        let ring_page = state
            .event_ring
            .events_since(session_id.as_str(), after_seq);
        let epoch_mismatch =
            requested_epoch.is_some_and(|requested| requested != ring_page.replay_epoch);
        let gap = ring_page.truncated || ring_page.latest_seq.is_none() || epoch_mismatch;
        let mut events = Vec::new();
        let mut bytes = 0_usize;
        if !gap {
            for recorded in &ring_page.events {
                let event = json!({
                    "type": recorded.event_type.clone(),
                    "seq": recorded.seq,
                    "replay_epoch": recorded.replay_epoch.clone(),
                    "payload": recorded.payload.clone(),
                });
                let event_bytes = event.to_string().len();
                if events.len() >= limit
                    || (!events.is_empty() && bytes.saturating_add(event_bytes) > MAX_EVENT_BYTES)
                {
                    break;
                }
                bytes = bytes.saturating_add(event_bytes);
                events.push(event);
            }
        }
        let count = events.len();
        let next_after_seq = events
            .last()
            .and_then(|event| event.get("seq").and_then(Value::as_i64))
            .or(after_seq);
        let has_more = !gap
            && ring_page
                .events
                .get(count)
                .is_some_and(|event| after_seq.is_none_or(|after| event.seq > after));
        return Ok(json!({
            "session_id": session_id,
            "events": events,
            "count": count,
            "has_more": has_more,
            "next_after_seq": next_after_seq,
            "after_seq": after_seq,
            "last_seen": after_seq,
            "offset": offset,
            "limit": limit,
            "max_bytes": MAX_EVENT_BYTES,
            "latest_seq": ring_page.latest_seq,
            "replay_epoch": ring_page.replay_epoch,
            "open_requests": open_requests,
            "source": "event_ring",
            "truncated": gap,
            "gap": gap,
            "live_catch_up": {
                "max_reads": crate::live_catch_up::LIVE_CATCH_UP_READS,
                "replay_gap_event": crate::live_catch_up::REPLAY_GAP_EVENT_TYPE,
            },
        }));
    }
    // Transcript cursors never select the live ring's sequence namespace.
    let replay_epoch = format!("e-{session_id}");
    let page = message_page(state, session_id, after_seq, offset, limit, MAX_EVENT_BYTES)?;
    let count = page.messages.len();
    // The owner's latest sequence and replay epoch let the client's catch-up
    // state adopt the stream without guessing, and the still-open approvals
    // and questions ride the answer so a reconnecting viewer is re-asked
    // exactly once.
    let latest_seq = (!page.has_more).then_some(page.next_after_seq);
    Ok(json!({
        "session_id": session_id,
        "events": page.messages,
        "count": count,
        "has_more": page.has_more,
        "next_after_seq": page.next_after_seq,
        "after_seq": after_seq,
        "last_seen": after_seq,
        "offset": offset,
        "limit": limit,
        "max_bytes": MAX_EVENT_BYTES,
        "latest_seq": latest_seq,
        "replay_epoch": replay_epoch,
        "open_requests": open_requests,
        "source": "transcript",
        "truncated": false,
        "live_catch_up": {
            "max_reads": crate::live_catch_up::LIVE_CATCH_UP_READS,
            "replay_gap_event": crate::live_catch_up::REPLAY_GAP_EVENT_TYPE,
        },
    }))
}

fn session_events_stats(state: &RuntimeState, session_id: &SessionId) -> RpcResult {
    let metadata = stored_session_snapshot(state, session_id)?;
    let page = message_page(
        state,
        session_id,
        None,
        0,
        MAX_STATS_MESSAGES,
        SESSION_HISTORY_MAX_BYTES,
    )?;
    let mut roles = BTreeMap::new();
    let mut content_bytes = 0_usize;
    let mut tool_calls = 0_usize;
    let mut first_created_at = None;
    let mut last_created_at = None;
    for message in &page.messages {
        *roles.entry(role_name(message.role)).or_insert(0_usize) += 1;
        content_bytes = content_bytes.saturating_add(message.content.len());
        tool_calls = tool_calls.saturating_add(message.tool_calls.len());
        if first_created_at.is_none() {
            first_created_at = Some(message.created_at);
        }
        last_created_at = Some(message.created_at);
    }
    Ok(json!({
        "session_id": session_id,
        "stored_events": metadata.message_count,
        "scanned_events": page.messages.len(),
        "truncated": page.has_more || metadata.message_count > page.messages.len(),
        "scope": "oldest bounded transcript page",
        "roles": roles,
        "content_bytes": content_bytes,
        "estimated_tokens": content_bytes.saturating_add(3) / 4,
        "tool_calls": tool_calls,
        "first_created_at": first_created_at,
        "last_created_at": last_created_at,
        "next_after_seq": page.next_after_seq,
    }))
}

#[derive(Default)]
struct UsageTotals {
    sessions: usize,
    messages: usize,
    usage: TokenUsage,
}

impl UsageTotals {
    fn add(&mut self, session: &SessionMetadata) {
        self.sessions = self.sessions.saturating_add(1);
        self.messages = self.messages.saturating_add(session.message_count);
        self.usage.add_assign(session.usage);
    }

    fn to_json(&self) -> Value {
        json!({
            "sessions": self.sessions,
            "messages": self.messages,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cache_read_tokens": self.usage.cache_read_tokens,
            "cache_write_tokens": self.usage.cache_write_tokens,
            "reasoning_tokens": self.usage.reasoning_tokens,
            "total_tokens": self.usage.total(),
        })
    }
}

fn collect_visible_sessions<T, E>(
    mut list_page: impl FnMut(usize, usize) -> Result<Vec<T>, E>,
    mut visible: impl FnMut(&T) -> bool,
) -> Result<(Vec<T>, bool), E> {
    let mut sessions = Vec::new();
    let mut offset = 0_usize;
    while offset < MAX_AGGREGATE_SCAN_ROWS {
        let limit = AGGREGATE_PAGE_SIZE.min(MAX_AGGREGATE_SCAN_ROWS - offset);
        let page = list_page(limit, offset)?;
        let page_len = page.len();
        for session in page {
            if !visible(&session) {
                continue;
            }
            if sessions.len() == MAX_AGGREGATE_SESSIONS {
                return Ok((sessions, true));
            }
            sessions.push(session);
        }
        offset = offset.saturating_add(page_len);
        if page_len < limit {
            return Ok((sessions, false));
        }
    }
    let truncated = !list_page(1, offset)?.is_empty();
    Ok((sessions, truncated))
}

fn aggregate_sessions(
    state: &RuntimeState,
    conn_id: u64,
) -> Result<(Vec<SessionMetadata>, bool), (i64, String)> {
    let (mut sessions, truncated) = collect_visible_sessions(
        |limit, offset| {
            // Usage totals answer a waiting client; take the committed
            // snapshot instead of queueing each page behind the writer.
            state
                .store
                .list_sessions_snapshot(limit, offset)
                .map_err(|error| internal_error(&error))
        },
        |session| visible_session(state, conn_id, session.id.as_str()),
    )?;
    let now = now_epoch_seconds();
    for session in &mut sessions {
        normalize_session_turn_started_at(state, session, now);
    }
    Ok((sessions, truncated))
}

fn usage_bars(state: &RuntimeState, conn_id: u64, params: &Map<String, Value>) -> RpcResult {
    let group = bounded_string(params, "group", 16)?.unwrap_or("platform");
    if !matches!(group, "platform" | "model") {
        return Err(invalid("group must be platform or model"));
    }
    let (sessions, truncated) = aggregate_sessions(state, conn_id)?;
    let scanned = sessions.len();
    let mut groups: BTreeMap<String, UsageTotals> = BTreeMap::new();
    for session in &sessions {
        let label = if group == "model" {
            &session.model
        } else {
            &session.platform
        };
        groups.entry(label.clone()).or_default().add(session);
    }
    let mut bars: Vec<(String, UsageTotals)> = groups.into_iter().collect();
    bars.sort_by(|left, right| {
        right
            .1
            .usage
            .total()
            .cmp(&left.1.usage.total())
            .then_with(|| left.0.cmp(&right.0))
    });
    let bars: Vec<Value> = bars
        .into_iter()
        .map(|(label, totals)| {
            let mut value = totals.to_json();
            value["label"] = Value::String(label);
            value
        })
        .collect();
    Ok(json!({
        "group": group,
        "bars": bars,
        "scanned_sessions": scanned,
        "truncated": truncated,
        "scope": "visible root sessions",
    }))
}

#[allow(clippy::cast_precision_loss)]
fn ratio(num: u64, denom: usize) -> f64 {
    if denom == 0 {
        0.0
    } else {
        num as f64 / denom as f64
    }
}

fn insights(state: &RuntimeState, conn_id: u64) -> RpcResult {
    let (sessions, truncated) = aggregate_sessions(state, conn_id)?;
    let scanned = sessions.len();
    let mut totals = UsageTotals::default();
    let mut platforms = BTreeSet::new();
    let mut models = BTreeSet::new();
    for session in &sessions {
        totals.add(session);
        platforms.insert(session.platform.clone());
        models.insert(session.model.clone());
    }
    let average_messages = ratio(totals.messages as u64, totals.sessions);
    let average_tokens = ratio(totals.usage.total(), totals.sessions);
    let active_delegations = delegation_values(state, conn_id, None).len();
    Ok(json!({
        "totals": totals.to_json(),
        "average_messages_per_session": average_messages,
        "average_tokens_per_session": average_tokens,
        "platforms": platforms,
        "models": models,
        "active_delegations": active_delegations,
        "most_recent_session": sessions.first(),
        "scanned_sessions": scanned,
        "truncated": truncated,
        "scope": "visible root sessions",
    }))
}

fn skill_json(values: &[(String, String, Option<String>)]) -> Vec<Value> {
    values
        .iter()
        .map(|(name, description, category)| {
            json!({
                "name": name,
                "description": description,
                "category": category,
            })
        })
        .collect()
}

async fn reload_skills(state: &Arc<RuntimeState>) -> RpcResult {
    let agent = Arc::clone(&state.agent);
    let count = run_blocking_storage(&state.storage_permits, move || agent.reload_skills())
        .await
        .map_err(|error| internal_error(&error))?;
    Ok(json!({"reloaded": true, "count": count}))
}

async fn skills_manage(
    state: &Arc<RuntimeState>,
    params: &Map<String, Value>,
    reload_only: bool,
) -> RpcResult {
    if reload_only {
        if params.contains_key("action") && bounded_string(params, "action", 16)? != Some("reload")
        {
            return Err(invalid("skills.reload only accepts action reload"));
        }
        return reload_skills(state).await;
    }
    let action = bounded_string(params, "action", 16)?.unwrap_or("list");
    match action {
        "list" => {
            let skills = skill_values(state)?;
            let count = skills.len();
            Ok(json!({"skills": skill_json(&skills), "count": count, "action": "list"}))
        }
        "view" => {
            let name = bounded_string(params, "name", 128)?
                .or(bounded_string(params, "skill", 128)?)
                .ok_or_else(|| invalid("skills.manage view requires name"))?;
            let skills = skill_values(state)?;
            let found = skills.iter().find(|(skill, _, _)| skill == name);
            Ok(json!({
                "action": "view",
                "name": name,
                "found": found.is_some(),
                "skill": found.map(|skill| skill_json(std::slice::from_ref(skill)).into_iter().next()),
            }))
        }
        "reload" => reload_skills(state).await,
        _ => Err(invalid("skills action must be list, view, or reload")),
    }
}

/// Reopen a chat for a waiting client without queuing behind token accounting.
///
/// Rust has no request-scoped answering mark to leak into detached work: only
/// this explicit snapshot read skips the writer, while work the resume starts
/// uses the exact [`hermes_storage::StateStore::get_session`] reader and
/// therefore observes every committed token.
async fn resume_session(
    state: &Arc<RuntimeState>,
    connection: &mut WsConnectionState,
    session_id: SessionId,
) -> RpcResult {
    // A hosted-room member or a cron job runs on a local session whose row
    // keeps that label; the row's local owner chat id decides, so a resume by
    // a compression/reset segment opens the logical owner (same
    // conversation, same owner checks) instead of the physical segment.
    let requested_session = session_id;
    let session_id = {
        let store = Arc::clone(&state.store);
        let lookup = requested_session.clone();
        let owner = run_blocking_storage(&state.storage_permits, move || {
            store.local_segment_owner_snapshot(&lookup)
        })
        .await;
        match owner {
            Ok(owner) => owner,
            // A copied local owner id no lineage owns is a named refusal.
            Err(HermesError::NotFound(_)) => return Err((NOT_FOUND, SEGMENT_REFUSED.to_owned())),
            Err(error) => return Err(internal_error(&error)),
        }
    };
    if session_id != requested_session {
        hermes_cron::shared_routine_offer_ledger()
            .rekey(requested_session.as_str(), session_id.as_str());
    }
    let store = Arc::clone(&state.store);
    let lookup = session_id.clone();
    let mut metadata = run_blocking_storage(&state.storage_permits, move || {
        store.get_session_snapshot(&lookup)
    })
    .await
    .map_err(|error| internal_error(&error))?
    .ok_or_else(|| (NOT_FOUND, "Session not found".to_owned()))?;
    let turn_started_at =
        normalize_session_turn_started_at(state, &mut metadata, now_epoch_seconds());
    // A local-surface row a viewer opens is this runtime's own local session
    // again. The common write gate has already refused messaging-owned rows.
    if crate::session_commands::classify_session_source(false, &metadata.platform)
        == crate::session_commands::SessionSourceClass::Local
    {
        let source = crate::session_commands::SessionSource::local_route(&session_id);
        let _ = state.local_sessions.register_source(&source);
    }
    let newly_claimed = connection.claim(&session_id)?;
    // The resumed tab anchors on the logical owner conversation: the
    // notification router records the key the tab left behind, and a tab
    // nobody registered yet opens as live on the owner key.
    let notifications = state.notifications();
    let owner = session_id.as_str();
    let segment = requested_session.as_str();
    let adopted = owner != segment && notifications.adopt_continuation_key(segment, owner);
    if !adopted
        && notifications.session(owner).is_none()
        && notifications.session(segment).is_none()
    {
        notifications.open_session(crate::session_notifications::LiveSession::new(
            owner.to_owned(),
            crate::session_notifications::GATEWAY_STORE_PROFILE,
            owner,
        ));
    }
    Ok(json!({
        "session_id": session_id,
        "resumed": true,
        "claimed": newly_claimed,
        "owned_by_connection": true,
        "turn_started_at": turn_started_at,
        "metadata": metadata,
    }))
}

fn catalog_page<T>(values: Vec<T>, offset: usize, limit: usize) -> (Vec<T>, usize, bool) {
    let total_count = values.len();
    let page: Vec<_> = values.into_iter().skip(offset).take(limit).collect();
    let truncated = offset.saturating_add(page.len()) < total_count;
    (page, total_count, truncated)
}

fn cron_job_session_target(job: &CronJobRecord) -> Option<&str> {
    job.target
        .as_deref()
        .filter(|target| crate::server::valid_session_id(target))
}

fn filter_cron_jobs_with_access(
    jobs: Vec<CronJobRecord>,
    mut may_access: impl FnMut(&str) -> bool,
) -> Vec<CronJobRecord> {
    jobs.into_iter()
        .filter(|job| cron_job_session_target(job).is_none_or(&mut may_access))
        .collect()
}

/// Applies the WebSocket connection's session-ownership filter to cron jobs.
///
/// Jobs without a session target are shared surfaces and stay visible; jobs
/// targeting a session are visible only to the connection that owns it.
pub(crate) fn filter_cron_jobs_for_connection(
    state: &RuntimeState,
    conn_id: u64,
    jobs: Vec<CronJobRecord>,
) -> Vec<CronJobRecord> {
    filter_cron_jobs_with_access(jobs, |target| {
        ensure_ws_session_access(state, conn_id, target).is_ok()
    })
}

async fn cron_manage(
    state: &Arc<RuntimeState>,
    params: &Map<String, Value>,
    conn_id: u64,
) -> RpcResult {
    cron_manage_with_access(state, params, |target| {
        ensure_ws_session_access(state, conn_id, target).is_ok()
    })
    .await
}

async fn cron_manage_with_access(
    state: &Arc<RuntimeState>,
    params: &Map<String, Value>,
    mut may_access: impl FnMut(&str) -> bool,
) -> RpcResult {
    let action = bounded_string(params, "action", 16)?.unwrap_or("list");
    if !matches!(action, "list" | "pause" | "resume" | "delete") {
        return Err(invalid(
            "cron action must be list, pause, resume, or delete",
        ));
    }
    if action == "list" {
        let limit = bounded_limit(params, MAX_CATALOG_ENTRIES, MAX_CATALOG_ENTRIES)?;
        let offset = bounded_offset(params)?;
        let cron = Arc::clone(&state.cron);
        let jobs = run_blocking_storage(&state.storage_permits, move || cron.list_jobs())
            .await
            .map_err(|error| internal_error(&error))?;
        let jobs = filter_cron_jobs_with_access(jobs, &mut may_access);
        let (page, total_count, truncated) = catalog_page(jobs, offset, limit);
        let count = page.len();
        return Ok(json!({
            "action": "list",
            "jobs": page,
            "count": count,
            "total_count": total_count,
            "truncated": truncated,
        }));
    }
    let job_id = bounded_string(params, "job_id", MAX_JOB_ID_BYTES)?
        .or(bounded_string(params, "id", MAX_JOB_ID_BYTES)?)
        .ok_or_else(|| invalid("cron.manage requires job_id"))?
        .to_owned();
    let stored_job = {
        let store = Arc::clone(&state.store);
        let lookup = job_id.clone();
        run_blocking_storage(&state.storage_permits, move || store.get_cron_job(&lookup))
            .await
            .map_err(|error| internal_error(&error))?
    };
    if let Some(job) = stored_job.as_ref()
        && let Some(target) = cron_job_session_target(job)
        && !may_access(target)
    {
        return Err((NOT_FOUND, "Cron job not found".to_owned()));
    }
    let cron = Arc::clone(&state.cron);
    let operation = job_id.clone();
    if action == "delete" {
        let deleted =
            run_blocking_storage(&state.storage_permits, move || cron.delete_job(&operation))
                .await
                .map_err(|error| match error {
                    HermesError::NotFound(_) => (NOT_FOUND, "Cron job not found".to_owned()),
                    other => internal_error(&other),
                })?;
        return Ok(json!({
            "action": action,
            "job_id": job_id,
            "deleted": deleted,
        }));
    }
    let enabled = action == "resume";
    let updated = run_blocking_storage(&state.storage_permits, move || {
        cron.set_enabled(&operation, enabled)
    })
    .await
    .map_err(|error| match error {
        HermesError::NotFound(_) => (NOT_FOUND, "Cron job not found".to_owned()),
        other => internal_error(&other),
    })?;
    Ok(json!({
        "action": action,
        "job": updated,
        "enabled": enabled,
    }))
}

/// The `agents.list` roster: the root agent plus every live delegated child,
/// each child carrying its dispatch index, status, start time, real API-call
/// count, and any refusal or never-started reason.
fn agents_list_result(state: &RuntimeState, conn_id: u64) -> Value {
    let delegates = delegation_values(state, conn_id, None);
    let running = count_status(&delegates, "running");
    let queued = count_queued(&delegates);
    let never_started = count_never_started(&delegates);
    let mut agents = vec![json!({
        "id": "hermes",
        "kind": "root",
        "active": true,
        "model": state.agent.current_model(),
        "api_calls": null,
    })];
    agents.extend(delegates.iter().map(|delegate| {
        json!({
            "id": delegate.get("child_session_id"),
            "kind": "subagent",
            "active": !delegate.get("cancelled").and_then(Value::as_bool).unwrap_or(false),
            "parent": delegate.get("parent_session_id"),
            "status": delegate.get("status"),
            "task_index": delegate.get("task_index"),
            "started_at": delegate.get("started_at"),
            "api_calls": delegate.get("api_calls"),
            "seconds_since_activity": delegate.get("seconds_since_activity"),
            "current_tool": delegate.get("current_tool"),
            "last_tool": delegate.get("last_tool"),
            "reason": delegate.get("reason"),
        })
    }));
    let count = agents.len();
    json!({
        "agents": agents,
        "count": count,
        "running": running,
        "queued": queued,
        "never_started": never_started,
    })
}

fn requested_bool(value: Option<&Value>) -> Result<Option<bool>, (i64, String)> {
    match value {
        None => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(Value::String(value)) => match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" | "enable" | "enabled" => Ok(Some(true)),
            "0" | "false" | "off" | "no" | "disable" | "disabled" => Ok(Some(false)),
            _ => Err(invalid("yolo value must be a boolean")),
        },
        _ => Err(invalid("yolo value must be a boolean")),
    }
}

const REASONING_EFFORTS: &[&str] = &[
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "ultra",
    "persistent",
    "false",
    "disabled",
    "max",
];

fn value_pick_error(error: &HermesError) -> (i64, String) {
    match error {
        HermesError::Validation(_) => invalid(sanitize_hermes_error_message(error)),
        HermesError::Conflict(_) => (-32009, "stale_generation".to_owned()),
        _ => internal_error(error),
    }
}

async fn config_value_pick(
    state: &Arc<RuntimeState>,
    object: &Map<String, Value>,
    prepared: &mut PreparedMutations,
    setting: &str,
) -> RpcResult {
    let session_id = required_session(object)?;
    let value = bounded_string(object, "value", 256)?
        .ok_or_else(|| invalid("value is required"))?
        .trim()
        .to_owned();
    if value.is_empty() {
        return Err(invalid("value must not be empty"));
    }
    if setting == "model" {
        crate::server::validate_model_name(&value)
            .map_err(|message| (-32602, message.to_owned()))?;
    } else {
        let effort = value.to_ascii_lowercase();
        if !REASONING_EFFORTS.contains(&effort.as_str()) {
            return Err(invalid("unknown reasoning effort"));
        }
    }
    let value = if setting == "reasoning" {
        value.to_ascii_lowercase()
    } else {
        value
    };
    let pick = prepared
        .begin_value_pick(session_id.as_str(), setting)
        .ok_or_else(|| invalid("unsupported value pick"))?;
    let result = async {
        for attempt in 1..=VALUE_PICK_FENCE_ATTEMPTS {
            let store = Arc::clone(&state.store);
            let lookup = session_id.clone();
            let fence = run_blocking_storage(&state.storage_permits, move || {
                store
                    .get_session_snapshot(&lookup)?
                    .map(|session| session.updated_at)
                    .ok_or_else(|| HermesError::NotFound("Session not found".to_owned()))
            })
            .await;
            if let Err(error) = fence {
                return Err(if matches!(error, HermesError::NotFound(_)) {
                    (NOT_FOUND, "Session not found".to_owned())
                } else {
                    internal_error(&error)
                });
            }

            let attempted = if setting == "model" {
                state.agent.set_model(&value).map(|()| "agent")
            } else if state.set_session_reasoning(&session_id, &value) {
                Ok("session")
            } else {
                Err(HermesError::Conflict(
                    "Too many session reasoning overrides".to_owned(),
                ))
            };
            match attempted {
                Ok(scope) => {
                    return Ok(json!({
                        "key": setting,
                        "value": value,
                        "scope": scope,
                        "session_id": session_id,
                    }));
                }
                Err(error) => {
                    let (code, message) = value_pick_error(&error);
                    if prepared.should_retry_at_fresh_fence(&pick, &message, attempt) {
                        continue;
                    }
                    return Err((code, message));
                }
            }
        }
        Err((-32009, "Session mutation retry budget exhausted".to_owned()))
    }
    .await;
    let current = prepared.forget_if_current(&pick);
    if !current && result.is_ok() {
        return Err((-32009, "Session mutation superseded".to_owned()));
    }
    result
}

async fn config_set_with_prepared(
    state: &Arc<RuntimeState>,
    object: &Map<String, Value>,
    prepared: &mut PreparedMutations,
) -> RpcResult {
    let key = bounded_string(object, "key", 128)?.ok_or_else(|| invalid("key is required"))?;
    match key.to_ascii_lowercase().as_str() {
        "yolo" => {
            let session_id = required_session(object)?;
            let requested = requested_bool(object.get("value"))?;
            if requested != Some(true) && state.agent.approval_bypass_live() {
                // A process-wide YOLO launch owns every chat's approval
                // policy: the runtime bypasses prompts before this broker is
                // reached, so a per-session disable would make `config.get`
                // claim approvals that are never enforced.
                return Err((-32001, YOLO_DISABLE_REFUSED_WHILE_BYPASSED.to_owned()));
            }
            let store = Arc::clone(&state.store);
            let lookup = session_id.clone();
            let exists = run_blocking_storage(&state.storage_permits, move || {
                store
                    .get_session_snapshot(&lookup)
                    .map(|session| session.is_some())
            })
            .await
            .map_err(|error| internal_error(&error))?;
            if !exists {
                return Err((NOT_FOUND, "Session not found".to_owned()));
            }
            let enabled = state
                .next_session_yolo(&session_id, requested)
                .ok_or_else(|| (-32029, "Too many session YOLO overrides".to_owned()))?;
            let sessions = [(session_id.as_str(), session_id.as_str())];
            if !crate::session_runtime_state::sessions_to_repaint(&sessions, session_id.as_str())
                .is_empty()
            {
                let _ = state.refresh_session_watch(DEFAULT_PROFILE);
            }
            Ok(json!({"key": "yolo", "value": if enabled { "1" } else { "0" }, "scope": "session"}))
        }
        "approvals.mode" | "approval_mode" => {
            let requested = bounded_string(object, "value", 32)?
                .ok_or_else(|| invalid("approval mode value is required"))?
                .trim()
                .to_ascii_lowercase();
            let mode = match requested.as_str() {
                "manual" => hermes_core::ApprovalMode::Safe,
                "smart" => hermes_core::ApprovalMode::Smart,
                "off" => hermes_core::ApprovalMode::Yolo,
                _ => {
                    let refusal = crate::session_runtime_state::approval_mode_write_refusal(
                        &requested, false,
                    );
                    return Err(invalid(refusal.reason()));
                }
            };
            let home = state.write_guard_home();
            let managed = run_blocking_storage(&state.storage_permits, move || {
                Ok(crate::session_runtime_state::approval_mode_managed(
                    home.as_deref(),
                ))
            })
            .await
            .map_err(|error| internal_error(&error))?;
            if managed {
                let refusal =
                    crate::session_runtime_state::approval_mode_write_refusal(&requested, true);
                return Err((-32001, refusal.reason().to_owned()));
            }
            // `/approvals` already refuses to switch the running profile's
            // mode, and a `config.yaml` edit applies only on restart, so a
            // divergent write here would claim a change the runtime never
            // enforces. Only the live mode itself is accepted, and the file
            // is left untouched.
            if state.live_approval_mode() != mode {
                return Err((-32001, LIVE_APPROVAL_MODE_REFUSAL.to_owned()));
            }
            Ok(json!({"key": "approvals.mode", "value": requested}))
        }
        "model" | "reasoning" => config_value_pick(state, object, prepared, key).await,
        _ => Err(invalid(
            "config.set supports yolo, approvals.mode, model, and reasoning",
        )),
    }
}

#[cfg(test)]
async fn config_set(state: &Arc<RuntimeState>, object: &Map<String, Value>) -> RpcResult {
    let mut prepared = PreparedMutations::default();
    config_set_with_prepared(state, object, &mut prepared).await
}

fn dispatch_ws_rpc_read_core(
    method: &str,
    object: &Map<String, Value>,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> RpcResult {
    match method {
        "ping" => Ok(json!({"ok": true, "pong": true})),
        "gateway.capabilities" => Ok(capabilities(state)),
        "client.capabilities" => client_capabilities(object),
        "setup.status" | "setup.runtime_check" | "verification.status" => {
            Ok(readiness_result(state, method))
        }
        "config.show" => Ok(runtime_config_summary(state)),
        "config.get" => {
            let key =
                bounded_string(object, "key", 128)?.ok_or_else(|| invalid("key is required"))?;
            let lowered = key.to_ascii_lowercase();
            if [
                "key",
                "token",
                "secret",
                "password",
                "credential",
                "bearer",
                "cookie",
            ]
            .iter()
            .any(|needle| lowered.contains(needle))
            {
                return Err(invalid("secret-like config keys are not available"));
            }
            if lowered == "yolo" {
                let session_id = required_session(object)?;
                let enabled = state.effective_session_yolo(&session_id);
                return Ok(
                    json!({"key": "yolo", "value": if enabled { "1" } else { "0" }, "scope": "session"}),
                );
            }
            if lowered == "reasoning" {
                let session_id = required_session(object)?;
                let value = state.session_reasoning(&session_id).or_else(|| {
                    state
                        .agent
                        .hermes_config()
                        .and_then(|config| config.reasoning_effort.clone())
                });
                return Ok(json!({
                    "key": "reasoning",
                    "value": value,
                    "scope": "session",
                    "session_id": session_id,
                }));
            }
            if matches!(lowered.as_str(), "approvals.mode" | "approval_mode") {
                let mode = if let Some(home) = state.write_guard_home() {
                    HermesConfig::load(&home.join("config.yaml"))
                        .map_err(|error| internal_error(&error))?
                        .approval
                        .mode
                } else {
                    state
                        .agent
                        .hermes_config()
                        .map_or(hermes_core::ApprovalMode::Ask, |config| {
                            config.approval.mode
                        })
                };
                return Ok(crate::session_runtime_state::approval_mode_config_payload(
                    crate::session_runtime_state::approval_mode_value(mode),
                    crate::session_runtime_state::approval_mode_managed(
                        state.write_guard_home().as_deref(),
                    ),
                ));
            }
            let summary = runtime_config_summary(state);
            let pointer = format!("/{}", key.split('.').collect::<Vec<_>>().join("/"));
            let value = summary
                .pointer(&pointer)
                .cloned()
                .ok_or_else(|| invalid("config key is not in the redacted allowlist"))?;
            Ok(json!({"key": key, "value": value, "redacted": true}))
        }
        "clarify.activity" => {
            let session_id = required_session(object)?;
            let request_id = bounded_string(object, "request_id", 256)?
                .ok_or_else(|| invalid("request_id is required"))?;
            let renewed = state.server_requests.renew(request_id, session_id.as_str());
            Ok(json!({
                "status": if renewed { "ok" } else { "expired" },
            }))
        }
        "model.options" => {
            let summary = runtime_config_summary(state);
            Ok(json!({
                "current": summary.get("model"),
                "active": summary.get("model"),
                "available": summary.get("available_models"),
                "fallbacks": summary.get("fallbacks"),
            }))
        }
        "commands.catalog" => commands_catalog(state),
        "complete.slash" => complete_slash(state, object),
        "i18n.languages" => Ok(json!({
            "languages": SUPPORTED_LOCALES,
            "current": state.agent.hermes_config().map_or("en", |config| config.display.language.as_str()),
        })),
        "i18n.catalog" => i18n_catalog(state, object),
        "agents.list" => Ok(agents_list_result(state, conn_id)),
        "tools.list" => {
            let tools = tools_list(state);
            let count = tools.len();
            Ok(json!({"tools": tools, "count": count}))
        }
        "tools.show" => {
            let name = bounded_string(object, "name", 128)?
                .or(bounded_string(object, "tool", 128)?)
                .ok_or_else(|| invalid("tools.show requires name"))?;
            let tool = tools_list(state)
                .into_iter()
                .find(|tool| tool.get("name").and_then(Value::as_str) == Some(name));
            let definition = state
                .agent
                .tool_definitions()
                .into_iter()
                .find(|(tool, _, _)| tool == name);
            Ok(json!({
                "name": name,
                "found": tool.is_some(),
                "tool": tool,
                "parameters": definition.map(|(_, _, parameters)| parameters),
            }))
        }
        "toolsets.list" => {
            let toolsets = toolset_values(state);
            let count = toolsets.len();
            Ok(json!({"toolsets": toolsets, "count": count}))
        }
        _ => dispatch_ws_rpc_read_sessions(method, object, state, conn_id),
    }
}

/// The `delegation.status` snapshot: live delegations with per-child status,
/// start times, dispatch indexes, and running/queued/never-started counts.
fn delegation_status_result(
    state: &RuntimeState,
    conn_id: u64,
    requested: Option<&SessionId>,
) -> Value {
    let delegations = delegation_values(state, conn_id, requested);
    let snapshot = state.agent.delegation_status_snapshot();
    json!({
        "supported": snapshot.is_some(),
        "active": delegations.len(),
        "running": count_status(&delegations, "running"),
        "queued": count_queued(&delegations),
        "never_started": count_never_started(&delegations),
        "max_concurrent_global": snapshot.as_ref().and_then(|value| value.get("max_concurrent_global")),
        "max_concurrent_per_parent": snapshot.as_ref().and_then(|value| value.get("max_concurrent_per_parent")),
        "delegations": delegations,
    })
}

fn dispatch_ws_rpc_read_sessions(
    method: &str,
    object: &Map<String, Value>,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> RpcResult {
    match method {
        "plugins.list" => Ok(json!({
            "supported": false,
            "configured": false,
            "plugins": [],
            "count": 0,
        })),
        "mcp.servers.list" | "mcp.servers.status" => {
            let only = bounded_string(object, "name", 128)?;
            let config = crate::ws_rpc_ops::config_for_read(state)?;
            if let Some(name) = only
                && !config.mcp_servers.contains_key(name)
            {
                return Err((NOT_FOUND, "MCP server not found".to_owned()));
            }
            let servers = mcp_server_values(&config, only, method == "mcp.servers.status");
            let count = servers.len();
            let total_count = only.map_or(config.mcp_servers.len(), |_| count);
            Ok(json!({
                "servers": servers,
                "count": count,
                "total_count": total_count,
                "truncated": total_count > count,
                "configured": state.agent.hermes_config().is_some(),
                "redacted": true,
            }))
        }
        "profiles.list" => profiles_list(state),
        "profiles.describe" => profile_describe(state, object),
        "process.list" => {
            let requested = requested_session(object, false)?;
            let mut processes: Vec<Value> = state
                .agent
                .process_status_snapshots()
                .into_iter()
                .filter(|process| {
                    let session = process
                        .get("session_id")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    requested
                        .as_ref()
                        .is_none_or(|requested| session == requested.as_str())
                        && visible_session(state, conn_id, session)
                })
                .take(MAX_CATALOG_ENTRIES.saturating_add(1))
                .collect();
            let truncated = processes.len() > MAX_CATALOG_ENTRIES;
            processes.truncate(MAX_CATALOG_ENTRIES);
            let count = processes.len();
            Ok(json!({"processes": processes, "count": count, "truncated": truncated}))
        }
        "delegation.status" => {
            let requested = requested_session(object, false)?;
            Ok(delegation_status_result(state, conn_id, requested.as_ref()))
        }
        "subagent.list" | "subagent.roster" => {
            let requested = requested_session(object, false)?;
            if method == "subagent.list" {
                subagent_list_result(state, conn_id, requested.as_ref())
            } else {
                subagent_roster(state, conn_id, requested.as_ref())
            }
        }
        "session.usage" => {
            let requested = required_session(object)?;
            let (session_id, _) =
                crate::server::ws_read_resolved_session(state, conn_id, &requested)?;
            session_usage(state, &session_id)
        }
        "session.info" => {
            let requested = required_session(object)?;
            let (session_id, _) =
                crate::server::ws_read_resolved_session(state, conn_id, &requested)?;
            session_info(state, &session_id)
        }
        "session.context_breakdown" => {
            let requested = required_session(object)?;
            let (session_id, _) =
                crate::server::ws_read_resolved_session(state, conn_id, &requested)?;
            session_context_breakdown(state, &session_id)
        }
        // A live viewer holds the session's live id; a physical segment id is
        // a stored-read selector (transcript/history/info/usage/context
        // breakdown), never a connection. No local owner mapping here: the
        // replay state is keyed by the id the caller holds.
        "session.events.since" => {
            let requested = required_session(object)?;
            let (session_id, _) =
                crate::server::ws_read_resolved_session(state, conn_id, &requested)?;
            session_events_since(state, &session_id, object)
        }
        "session.events.stats" => {
            let requested = required_session(object)?;
            let (session_id, _) =
                crate::server::ws_read_resolved_session(state, conn_id, &requested)?;
            session_events_stats(state, &session_id)
        }
        "session.control.read" => {
            let requested = required_session(object)?;
            let (session_id, _) =
                crate::server::ws_read_resolved_session(state, conn_id, &requested)?;
            stored_session_snapshot(state, &session_id)?;
            let (active, cancellation_requested, shutting_down) =
                state.controls.ws_control_status(&session_id);
            Ok(json!({
                "session_id": session_id,
                "active_turn": active,
                "active": active,
                "cancellation_requested": cancellation_requested,
                "can_cancel": active && !cancellation_requested && !shutting_down,
                "shutting_down": shutting_down,
            }))
        }
        "usage.bars" => usage_bars(state, conn_id, object),
        "insights.get" => insights(state, conn_id),
        "room.list" => crate::rooms::room_list(state, conn_id),
        _ => crate::ws_rpc_ops::dispatch_read(method, object, state, conn_id)
            .unwrap_or(Ok(Value::Null)),
    }
}

pub(crate) fn handle_ws_rpc_read(
    value: &Value,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<Value> {
    let method = value.get("method")?.as_str()?;
    if !is_ws_rpc_read_method(method) {
        return None;
    }
    if crate::change_watch_contract::is_excluded_ws_surface(method) {
        return Some(ws_rpc_error(
            response_id(value),
            METHOD_NOT_FOUND,
            "Surface is not exposed over WS RPC",
            None,
            state.secrets(),
        ));
    }
    let id = response_id(value);
    let empty_params = json!({});
    let params = value.get("params").unwrap_or(&empty_params);
    let result = (|| {
        ensure_ws_request_ownership(method, params, state, conn_id)?;
        let object = params_object(params)?;
        // A viewer's read of a session is admitted against the session's source
        // before it runs, so a refusal carries the structured detail naming
        // where the command runs.
        if let Some(command) = viewer_read_command(method) {
            let requested = required_session(object)?;
            admit_viewer_read(state, conn_id, &requested, command)?;
        }
        dispatch_ws_rpc_read_core(method, object, state, conn_id).map_err(ReadFault::Plain)
    })();
    Some(finish_read(state, id, result))
}

pub(crate) async fn handle_ws_rpc_read_async(
    value: &Value,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<Value> {
    let method = value.get("method")?.as_str()?;
    if !is_async_ws_rpc_read_method(method) {
        return None;
    }
    let id = response_id(value);
    let empty_params = json!({});
    let params = value.get("params").unwrap_or(&empty_params);
    if let Err(refusal) = crate::session_commands::admit_ws_request(method, params, state) {
        return Some(ws_rpc_error(
            id,
            refusal.code,
            &refusal.message,
            refusal.data,
            state.secrets(),
        ));
    }
    let result = async {
        ensure_ws_request_ownership(method, params, state, conn_id)?;
        let object = params_object(params)?;
        crate::ws_rpc_ops::dispatch_async_read(method, object, state, conn_id)
            .await
            .unwrap_or_else(|| {
                Err((
                    INTERNAL_ERROR,
                    "asynchronous read method is unavailable".to_owned(),
                ))
            })
    }
    .await;
    Some(finish_response(state, id, result))
}

pub(crate) async fn handle_ws_rpc_write(
    value: &Value,
    state: &Arc<RuntimeState>,
    connection: &mut WsConnectionState,
) -> Option<Value> {
    let method = value.get("method")?.as_str()?;
    if !is_ws_rpc_write_method(method) {
        return None;
    }
    if crate::change_watch_contract::is_excluded_ws_surface(method) {
        return Some(ws_rpc_error(
            response_id(value),
            METHOD_NOT_FOUND,
            "Surface is not exposed over WS RPC",
            None,
            state.secrets(),
        ));
    }
    let id = response_id(value);
    if let Err(refusal) = state.check_ws_write_allowed(method) {
        return Some(ws_rpc_error(
            id,
            refusal.ws_code(),
            refusal.ws_reason(),
            Some(serde_json::json!({ "reason": refusal.ws_reason() })),
            state.secrets(),
        ));
    }
    let empty_params = json!({});
    let params = value.get("params").unwrap_or(&empty_params);
    let result = async {
        ensure_ws_request_ownership(method, params, state, connection.conn_id)?;
        let object = params_object(params)?;
        match method {
            "config.set" => {
                config_set_with_prepared(state, object, &mut connection.prepared_mutations).await
            }
            "skills.manage" => skills_manage(state, object, false).await,
            "skills.reload" => skills_manage(state, object, true).await,
            "session.resume" => resume_session(state, connection, required_session(object)?).await,
            "cron.manage" => cron_manage(state, object, connection.conn_id).await,
            "room.create" | "room.join" | "room.leave" | "room.delete" => {
                crate::rooms::handle_room_write(method, state, connection.conn_id, object).await
            }
            _ => crate::ws_rpc_ops::dispatch_write(method, object, state, connection.conn_id)
                .await
                .unwrap_or_else(|| Err((METHOD_NOT_FOUND, "Method not found".to_owned()))),
        }
    }
    .await;
    Some(finish_response(state, id, result))
}

/// Whether a replay refusal reason proves the canonical owner no longer has
/// the session: its runtime is gone (`not_found`), or the local receipt it
/// restores from is absent (`receipt_missing`).
///
/// Re-export of [`hermes_storage::local_chat_delete_lineage::is_replay_session_gone`].
/// A cursor retired for one of these is never re-asked; the retryable
/// `storage_unavailable` keeps it.
pub fn is_replay_session_gone_reason(reason: &str) -> bool {
    hermes_storage::local_chat_delete_lineage::is_replay_session_gone(reason)
}

/// Resolve the GC scratch path for a task, keeping cleanup strictly inside
/// `scratch_root`.
///
/// Returns `None` when the task id does not name a directory on this board
/// (empty, `.`/`..`, a separator, or embedded `..`), when the recorded path
/// escapes the root, or when the resolved path is the root itself (which holds
/// every task's scratch dir).
#[must_use]
pub fn validate_kanban_gc_scratch_path(
    scratch_root: &Path,
    recorded_path: Option<&Path>,
    task_id: &str,
) -> Option<PathBuf> {
    if task_id.is_empty()
        || task_id == "."
        || task_id == ".."
        || task_id.contains("..")
        || task_id.contains(['/', '\\'])
    {
        return None;
    }
    let path = match recorded_path {
        Some(path) => path.to_path_buf(),
        None => scratch_root.join(task_id),
    };
    let stripped = path.strip_prefix(scratch_root).ok()?;
    if stripped.as_os_str().is_empty() {
        return None;
    }
    if stripped
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return None;
    }
    Some(path)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use hermes_security::PairingGate;
    use time::OffsetDateTime;
    use tokio::sync::watch;

    use crate::server::{
        EventSender, GatewayAgent, TestRouterOptions, TurnOutput,
        build_runtime_for_test_with_options,
    };

    use super::*;

    type TestResult<T> = Result<T, (i64, String)>;

    struct CronTestAgent;

    #[async_trait::async_trait]
    impl GatewayAgent for CronTestAgent {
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

    fn cron_test_state() -> TestResult<Arc<RuntimeState>> {
        let pairing = PairingGate::new(b"cron-ownership-test".to_vec())
            .map_err(|error| internal_error(&error))?;
        build_runtime_for_test_with_options(
            Arc::new(CronTestAgent),
            Arc::new(Mutex::new(pairing)),
            TestRouterOptions::default(),
        )
        .map_err(|error| internal_error(&error))
    }

    fn test_cron_job(id: &str, target: Option<&str>, prompt: &str, enabled: bool) -> CronJobRecord {
        CronJobRecord {
            id: id.to_owned(),
            name: format!("job-{id}"),
            schedule: "0 * * * *".to_owned(),
            prompt: prompt.to_owned(),
            platform: "test".to_owned(),
            target: target.map(str::to_owned),
            enabled,
            next_run_at: enabled.then(OffsetDateTime::now_utc),
            last_run_at: None,
            last_status: None,
            created_at: OffsetDateTime::now_utc(),
        }
    }

    fn cron_action_params(action: &str, job_id: &str) -> Map<String, Value> {
        let mut params = Map::new();
        params.insert("action".to_owned(), json!(action));
        params.insert("job_id".to_owned(), json!(job_id));
        params
    }

    fn collect_test_sessions(
        rows: &[usize],
        visible: impl FnMut(&usize) -> bool,
    ) -> TestResult<(Vec<usize>, bool)> {
        collect_visible_sessions(
            |limit, offset| {
                Ok::<Vec<usize>, (i64, String)>(
                    rows.iter().skip(offset).take(limit).copied().collect(),
                )
            },
            visible,
        )
    }

    #[test]
    fn cron_catalog_pages_are_bounded_and_report_total_count() -> TestResult<()> {
        let jobs: Vec<usize> = (0..10).collect();
        let (page, total_count, truncated) = catalog_page(jobs.clone(), 3, 4);
        assert_eq!(page, vec![3, 4, 5, 6]);
        assert_eq!(page.len(), 4);
        assert_eq!(total_count, 10);
        assert!(truncated);

        let (last_page, _, truncated) = catalog_page(jobs.clone(), 8, MAX_CATALOG_ENTRIES);
        assert_eq!(last_page, vec![8, 9]);
        assert!(!truncated);

        let (empty_page, _, truncated) = catalog_page(jobs, 100_000, MAX_CATALOG_ENTRIES);
        assert_eq!(empty_page, Vec::<usize>::new());
        assert!(!truncated);

        let mut params = Map::new();
        params.insert("limit".to_owned(), json!(MAX_CATALOG_ENTRIES * 2));
        params.insert("offset".to_owned(), json!(7));
        assert_eq!(
            bounded_limit(&params, MAX_CATALOG_ENTRIES, MAX_CATALOG_ENTRIES)?,
            MAX_CATALOG_ENTRIES
        );
        assert_eq!(bounded_offset(&params)?, 7);
        params.insert("limit".to_owned(), json!(0));
        assert!(matches!(
            bounded_limit(&params, MAX_CATALOG_ENTRIES, MAX_CATALOG_ENTRIES),
            Err((INVALID_PARAMS, _))
        ));
        Ok(())
    }

    #[test]
    fn a_single_oversized_live_event_is_admitted_and_advances_the_cursor() -> TestResult<()> {
        const SESSION: &str = "oversized-live-event-session";
        let state = cron_test_state()?;
        state
            .store
            .create_session(&SessionMetadata {
                id: SessionId(SESSION.to_owned()),
                title: "oversized".to_owned(),
                platform: "fixture".to_owned(),
                provider: "fixture".to_owned(),
                model: "fixture".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: OffsetDateTime::UNIX_EPOCH,
                updated_at: OffsetDateTime::UNIX_EPOCH,
                turn_started_at: None,
            })
            .map_err(|error| internal_error(&error))?;
        let payload = "x".repeat(MAX_EVENT_BYTES + 1);
        let (seq, epoch) =
            state
                .event_ring
                .record(SESSION, "message.delta", json!({"text": payload}));
        let mut params = Map::new();
        params.insert("after_seq".to_owned(), json!(0));
        params.insert("replay_epoch".to_owned(), json!(epoch));
        let answer = session_events_since(&state, &SessionId(SESSION.to_owned()), &params)?;
        // The oversized event still rides an empty page: the byte bound only
        // stops events after the first, so the reader advances its cursor
        // instead of stalling on an unsendable `has_more: true` page.
        assert_eq!(answer.get("count").and_then(Value::as_u64), Some(1));
        assert_eq!(answer.get("has_more").and_then(Value::as_bool), Some(false));
        assert_eq!(
            answer.get("next_after_seq").and_then(Value::as_i64),
            Some(seq)
        );
        assert_eq!(
            answer.get("truncated").and_then(Value::as_bool),
            Some(false)
        );
        Ok(())
    }

    #[tokio::test]
    async fn cron_catalog_hides_other_connections_session_jobs() -> TestResult<()> {
        const SESSION_A: &str = "session-a";
        const SESSION_PROMPT: &str = "session-a private prompt";

        let state = cron_test_state()?;
        let store = Arc::clone(&state.store);
        store
            .upsert_cron_job(&test_cron_job(
                "session-job",
                Some(SESSION_A),
                SESSION_PROMPT,
                true,
            ))
            .map_err(|error| internal_error(&error))?;
        store
            .upsert_cron_job(&test_cron_job("global-job", None, "global prompt", true))
            .map_err(|error| internal_error(&error))?;
        store
            .upsert_cron_job(&test_cron_job(
                "platform-job",
                Some("telegram:12345"),
                "platform prompt",
                true,
            ))
            .map_err(|error| internal_error(&error))?;

        let mut params = Map::new();
        params.insert("action".to_owned(), json!("list"));

        let other = cron_manage_with_access(&state, &params, |_| false).await?;
        assert_eq!(other.get("count").and_then(Value::as_u64), Some(2));
        assert_eq!(other.get("total_count").and_then(Value::as_u64), Some(2));
        let serialized = other.to_string();
        assert!(!serialized.contains("session-job"));
        assert!(!serialized.contains(SESSION_A));
        assert!(!serialized.contains(SESSION_PROMPT));
        assert!(serialized.contains("global-job"));
        assert!(serialized.contains("platform-job"));

        let owner = cron_manage_with_access(&state, &params, |target| target == SESSION_A).await?;
        assert_eq!(owner.get("count").and_then(Value::as_u64), Some(3));
        assert_eq!(owner.get("total_count").and_then(Value::as_u64), Some(3));
        assert!(owner.to_string().contains(SESSION_PROMPT));
        Ok(())
    }

    #[tokio::test]
    async fn cron_mutations_require_ownership_of_the_target_session() -> TestResult<()> {
        const SESSION_A: &str = "session-a";
        const JOB_ID: &str = "session-job";

        let state = cron_test_state()?;
        let store = Arc::clone(&state.store);
        store
            .upsert_cron_job(&test_cron_job(
                JOB_ID,
                Some(SESSION_A),
                "owner prompt",
                true,
            ))
            .map_err(|error| internal_error(&error))?;
        let initial = store
            .get_cron_job(JOB_ID)
            .map_err(|error| internal_error(&error))?;
        assert!(initial.is_some());

        let pause = cron_action_params("pause", JOB_ID);
        let denied = cron_manage_with_access(&state, &pause, |_| false).await;
        assert!(matches!(denied, Err((NOT_FOUND, _))));
        assert_eq!(
            store
                .get_cron_job(JOB_ID)
                .map_err(|error| internal_error(&error))?,
            initial
        );

        let owned_pause =
            cron_manage_with_access(&state, &pause, |target| target == SESSION_A).await?;
        assert_eq!(
            owned_pause.get("enabled").and_then(Value::as_bool),
            Some(false)
        );
        let paused = store
            .get_cron_job(JOB_ID)
            .map_err(|error| internal_error(&error))?;
        assert!(paused.as_ref().is_some_and(|job| !job.enabled));

        let resume = cron_action_params("resume", JOB_ID);
        let denied = cron_manage_with_access(&state, &resume, |_| false).await;
        assert!(matches!(denied, Err((NOT_FOUND, _))));
        assert_eq!(
            store
                .get_cron_job(JOB_ID)
                .map_err(|error| internal_error(&error))?,
            paused
        );

        let delete = cron_action_params("delete", JOB_ID);
        let denied = cron_manage_with_access(&state, &delete, |_| false).await;
        assert!(matches!(denied, Err((NOT_FOUND, _))));
        assert_eq!(
            store
                .get_cron_job(JOB_ID)
                .map_err(|error| internal_error(&error))?,
            paused
        );

        let owned_resume =
            cron_manage_with_access(&state, &resume, |target| target == SESSION_A).await?;
        assert_eq!(
            owned_resume.get("enabled").and_then(Value::as_bool),
            Some(true)
        );
        let owned_delete =
            cron_manage_with_access(&state, &delete, |target| target == SESSION_A).await?;
        assert_eq!(
            owned_delete.get("deleted").and_then(Value::as_bool),
            Some(true)
        );
        assert!(
            store
                .get_cron_job(JOB_ID)
                .map_err(|error| internal_error(&error))?
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn aggregate_scans_beyond_hidden_newer_rows() -> TestResult<()> {
        let rows: Vec<usize> = (0..MAX_AGGREGATE_SESSIONS + 2).collect();
        let (sessions, truncated) =
            collect_test_sessions(&rows, |row| *row == MAX_AGGREGATE_SESSIONS + 1)?;
        assert_eq!(sessions, vec![MAX_AGGREGATE_SESSIONS + 1]);
        assert!(!truncated);
        Ok(())
    }

    #[test]
    fn aggregate_distinguishes_exact_visible_limit_from_overflow() -> TestResult<()> {
        let rows: Vec<usize> = (0..MAX_AGGREGATE_SESSIONS).collect();
        let (sessions, truncated) = collect_test_sessions(&rows, |_| true)?;
        assert_eq!(sessions.len(), MAX_AGGREGATE_SESSIONS);
        assert!(!truncated);

        let rows: Vec<usize> = (0..=MAX_AGGREGATE_SESSIONS).collect();
        let (sessions, truncated) =
            collect_test_sessions(&rows, |row| *row < MAX_AGGREGATE_SESSIONS)?;
        assert_eq!(sessions.len(), MAX_AGGREGATE_SESSIONS);
        assert!(!truncated);

        let (sessions, truncated) = collect_test_sessions(&rows, |_| true)?;
        assert_eq!(sessions.len(), MAX_AGGREGATE_SESSIONS);
        assert!(truncated);
        Ok(())
    }

    #[test]
    fn aggregate_reports_only_unscanned_rows_at_the_scan_ceiling() -> TestResult<()> {
        let rows = vec![0; MAX_AGGREGATE_SCAN_ROWS];
        let (sessions, truncated) = collect_test_sessions(&rows, |_| false)?;
        assert_eq!(sessions, Vec::<usize>::new());
        assert!(!truncated);

        let rows = vec![0; MAX_AGGREGATE_SCAN_ROWS + 1];
        let (sessions, truncated) = collect_test_sessions(&rows, |_| false)?;
        assert_eq!(sessions, Vec::<usize>::new());
        assert!(truncated);
        Ok(())
    }

    #[test]
    fn queued_delegations_have_no_start_time_and_keep_their_api_calls() {
        let queued = normalize_live_delegation(&json!({
            "child_session_id": "child-q",
            "goal": "same goal",
            "status": "queued",
            "started_at": 42.0,
            "task_index": 1,
            "api_calls": 3,
        }));
        assert_eq!(queued["started_at"], Value::Null);
        assert_eq!(queued["task_index"], json!(1));
        assert_eq!(queued["api_calls"], json!(3));
        assert_eq!(queued["label"], json!("same goal"));

        let running = normalize_live_delegation(&json!({
            "child_session_id": "child-r",
            "goal": "same goal",
            "status": "running",
            "started_at": 41.5,
            "task_index": 0,
            "api_calls": 7,
        }));
        assert_eq!(running["started_at"], json!(41.5));
        assert_eq!(running["api_calls"], json!(7));
    }

    #[test]
    fn roster_sort_places_running_children_before_queued_ones() {
        let mut rows = vec![
            normalize_live_delegation(&json!({
                "child_session_id": "child-q",
                "status": "queued",
                "started_at": 1.0,
                "task_index": 1,
            })),
            normalize_live_delegation(&json!({
                "child_session_id": "child-r2",
                "status": "running",
                "started_at": 9.0,
                "task_index": 2,
            })),
            normalize_live_delegation(&json!({
                "child_session_id": "child-r1",
                "status": "running",
                "started_at": 3.0,
                "task_index": 0,
            })),
        ];
        sort_subagent_rows(&mut rows);
        let ids: Vec<&str> = rows
            .iter()
            .filter_map(|row| row.get("child_session_id").and_then(Value::as_str))
            .collect();
        assert_eq!(ids, vec!["child-r1", "child-r2", "child-q"]);
        assert_eq!(count_status(&rows, "running"), 2);
        assert_eq!(count_queued(&rows), 1);
    }

    struct SnapshotAgent {
        snapshot: Value,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for SnapshotAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> Result<TurnOutput, HermesError> {
            Err(HermesError::Validation(
                "snapshot test agent does not execute turns".to_owned(),
            ))
        }

        fn delegation_status_snapshot(&self) -> Option<Value> {
            Some(self.snapshot.clone())
        }
    }

    fn seed_snapshot_session(
        store: &hermes_storage::StateStore,
        id: &str,
        parent: Option<&str>,
    ) -> TestResult<()> {
        store
            .create_session(&SessionMetadata {
                id: SessionId(id.to_owned()),
                title: format!("snapshot {id}"),
                platform: "fixture".to_owned(),
                provider: "fixture".to_owned(),
                model: "fixture".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: OffsetDateTime::UNIX_EPOCH,
                updated_at: OffsetDateTime::UNIX_EPOCH,
                turn_started_at: None,
            })
            .map_err(|error| internal_error(&error))
    }

    #[tokio::test]
    async fn subagent_list_returns_outcomes_and_queued_rows_without_a_start_time() -> TestResult<()>
    {
        use hermes_storage::{DelegationCompletion, DelegationDispatch};

        let store =
            Arc::new(hermes_storage::StateStore::open_in_memory().map_err(|e| internal_error(&e))?);
        seed_snapshot_session(&store, "root", None)?;
        seed_snapshot_session(&store, "child-q", Some("root"))?;
        seed_snapshot_session(&store, "child-r", Some("root"))?;
        // The finished read uses the real clock, so the seeded completion must
        // land inside the durable failure window.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| (-32603, e.to_string()))?
            .as_secs_f64();
        store
            .record_delegation_dispatch(&DelegationDispatch {
                delegation_id: "call-1".to_owned(),
                parent_session_id: Some("root".to_owned()),
                dispatched_at: now - 100.0,
                task: json!({
                    "goals": ["same goal", "same goal"],
                    "is_batch": true,
                    "task_indexes": [0, 1],
                    "call_task_indexes": [0, 1],
                    "task_keys": {"0": "alpha", "1": "beta"},
                }),
                ..DelegationDispatch::default()
            })
            .map_err(|e| internal_error(&e))?;
        store
            .record_delegation_completion(&DelegationCompletion::new(
                "call-1",
                "completed",
                now - 50.0,
                json!({"delegation_id": "call-1"}),
                json!({
                    "results": [
                        {"task_index": 0, "status": "completed"},
                        {"task_index": 1, "status": "error", "error": "boom"}
                    ]
                }),
            ))
            .map_err(|e| internal_error(&e))?;
        let snapshot = json!({
            "delegations": [
                {
                    "generation": 2,
                    "parent_session_id": "root",
                    "child_session_id": "child-q",
                    "cancelled": false,
                    "status": "queued",
                    "started_at": 42.0,
                    "task_index": 1,
                    "api_calls": 3
                },
                {
                    "generation": 1,
                    "parent_session_id": "root",
                    "child_session_id": "child-r",
                    "cancelled": false,
                    "status": "running",
                    "started_at": 41.0,
                    "task_index": 0,
                    "api_calls": 7
                }
            ]
        });
        let pairing =
            PairingGate::new(b"subagent-list-test".to_vec()).map_err(|e| internal_error(&e))?;
        let runtime = build_runtime_for_test_with_options(
            Arc::new(SnapshotAgent { snapshot }),
            Arc::new(Mutex::new(pairing)),
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                ..TestRouterOptions::default()
            },
        )
        .map_err(|e| internal_error(&e))?;
        let parent = SessionId("root".to_owned());
        let result = subagent_list_result(&runtime, 1, Some(&parent))?;
        let rows = result["subagents"]
            .as_array()
            .ok_or_else(|| (-32603, "expected subagents array".to_owned()))?;
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["child_session_id"], json!("child-r"));
        assert_eq!(rows[0]["api_calls"], json!(7));
        assert_eq!(rows[1]["child_session_id"], json!("child-q"));
        assert_eq!(rows[1]["started_at"], Value::Null);
        let outcomes = result["outcomes"]
            .as_array()
            .ok_or_else(|| (-32603, "expected outcomes array".to_owned()))?;
        assert_eq!(outcomes.len(), 2);
        assert_eq!(result["outcomes"][0]["task_index"], json!(0));
        assert_eq!(result["delegations"][0]["task_index"], json!(1));
        assert_eq!(result["delegations"][0]["error"], json!("boom"));

        let selectors = DelegationSelectors::for_parent("root");
        assert_eq!(
            store
                .delegation_outcomes_for_session(&selectors, Some(now + 10.0))
                .map_err(|e| internal_error(&e))?
                .outcomes
                .len(),
            2
        );
        Ok(())
    }

    /// A row an older release stored unredacted: its failed-task error still
    /// carries a secret the child leaked. Storage keeps the row as it is, so
    /// the read returns the stored text, but the response-redaction boundary
    /// scrubs the secret before `subagent.list` leaves the gateway, while the
    /// status, goal, and task index stay intact.
    #[tokio::test]
    async fn subagent_list_scrubs_legacy_stored_failed_errors_at_the_response_boundary()
    -> TestResult<()> {
        use hermes_storage::{DelegationCompletion, DelegationDispatch};
        use zeroize::Zeroizing;

        const SENTINEL: &str = "legacy-leaked-sentinel-7d41f9";
        let store =
            Arc::new(hermes_storage::StateStore::open_in_memory().map_err(|e| internal_error(&e))?);
        seed_snapshot_session(&store, "root", None)?;
        // The finished read uses the real clock, so the seeded completion must
        // land inside the durable failure window.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| (-32603, e.to_string()))?
            .as_secs_f64();
        store
            .record_delegation_dispatch(&DelegationDispatch {
                delegation_id: "call-legacy".to_owned(),
                parent_session_id: Some("root".to_owned()),
                dispatched_at: now - 100.0,
                task: json!({
                    "goals": ["scrub goal"],
                    "is_batch": true,
                    "task_indexes": [0],
                    "call_task_indexes": [0],
                }),
                ..DelegationDispatch::default()
            })
            .map_err(|e| internal_error(&e))?;
        // Legacy storage: the result was written without redaction, so the
        // stored error still carries the leaked secret.
        store
            .record_delegation_completion(&DelegationCompletion::new(
                "call-legacy",
                "error",
                now - 50.0,
                json!({"delegation_id": "call-legacy", "status": "error"}),
                json!({"results": [{
                    "task_index": 0,
                    "status": "error",
                    "summary": "partial work",
                    "error": format!("child leaked {SENTINEL} into the failure")
                }]}),
            ))
            .map_err(|e| internal_error(&e))?;
        let pairing = PairingGate::new(b"subagent-redaction-test".to_vec())
            .map_err(|e| internal_error(&e))?;
        let runtime = build_runtime_for_test_with_options(
            Arc::new(SnapshotAgent {
                snapshot: json!({"delegations": []}),
            }),
            Arc::new(Mutex::new(pairing)),
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                // The gateway's credential scope holds the sentinel, so the
                // response boundary knows to scrub it.
                bearer_token: Some(Zeroizing::new(SENTINEL.to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .map_err(|e| internal_error(&e))?;
        let mut params = Map::new();
        params.insert("session_id".to_owned(), json!("root"));
        let raw = dispatch_ws_rpc_read_core("subagent.list", &params, &runtime, 1)?;
        let delegations = raw["delegations"]
            .as_array()
            .ok_or_else(|| (-32603, "expected delegations array".to_owned()))?;
        assert_eq!(delegations.len(), 1);
        // Storage keeps the row as it was stored, secret included.
        assert!(
            delegations[0]["error"]
                .as_str()
                .is_some_and(|error| error.contains(SENTINEL))
        );

        // The response-redaction boundary scrubs the legacy secret on the way
        // out, while status, goal, and index stay intact.
        let response = finish_response(&runtime, json!(1), Ok(raw));
        let scrubbed = response["result"]["delegations"]
            .as_array()
            .ok_or_else(|| (-32603, "expected scrubbed delegations".to_owned()))?;
        assert_eq!(scrubbed.len(), 1);
        let error = scrubbed[0]["error"]
            .as_str()
            .ok_or_else(|| (-32603, "expected a failed-task error".to_owned()))?;
        assert!(
            !error.contains(SENTINEL),
            "the legacy secret must not leave the gateway"
        );
        assert!(error.contains("[REDACTED]"));
        assert_eq!(scrubbed[0]["status"], json!("error"));
        assert_eq!(scrubbed[0]["goal"], json!("scrub goal"));
        assert_eq!(scrubbed[0]["task_index"], json!(0));
        assert_eq!(scrubbed[0]["delegation_id"], json!("call-legacy"));
        Ok(())
    }

    #[tokio::test]
    async fn clarify_activity_renews_a_live_rpc_request_and_expires_after_close() -> TestResult<()>
    {
        let runtime = cron_test_state()?;
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let authority = Arc::clone(&runtime.server_requests);
        let waiter = tokio::spawn(async move {
            authority
                .ask_viewer_result(
                    "root",
                    "clarify",
                    Some(vec!["q0".to_owned()]),
                    1,
                    Some(Duration::from_secs(3600)),
                    cancel_rx,
                )
                .await
        });
        let mut opened = None;
        for _ in 0..100 {
            opened = runtime
                .server_requests
                .open_request_ids()
                .into_iter()
                .next();
            if opened.is_some() {
                break;
            }
            tokio::task::yield_now().await;
        }
        let request_id =
            opened.ok_or_else(|| (-32603, "the clarify request did not open".to_owned()))?;
        let activity = |session_id: &str| {
            let mut params = Map::new();
            params.insert("session_id".to_owned(), json!(session_id));
            params.insert("request_id".to_owned(), json!(request_id));
            dispatch_ws_rpc_read_core("clarify.activity", &params, &runtime, 1)
        };
        assert_eq!(activity("root")?["status"], "ok");
        assert_eq!(activity("other")?["status"], "expired");
        assert_eq!(
            runtime
                .server_requests
                .lock_answer(&request_id, "q0", json!("answer")),
            Some(0)
        );
        let (_result, outcome) = tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .map_err(|error| (-32603, error.to_string()))?
            .map_err(|error| (-32603, error.to_string()))?;
        assert_eq!(outcome, crate::server::RequestOutcome::Answered);
        assert_eq!(activity("root")?["status"], "expired");
        Ok(())
    }

    #[test]
    fn locale_validation_preserves_regional_forms_and_rejects_unsafe_or_unknown_values() {
        for (requested, normalized) in [
            ("en", "en"),
            ("en-US", "en"),
            ("fr", "fr"),
            ("fr_FR", "fr"),
            ("zh-Hans", "zh"),
            ("zh-Hant-TW", "zh-hant"),
        ] {
            assert_eq!(
                normalized_locale(requested).as_deref(),
                Ok(normalized),
                "locale {requested}"
            );
        }
        for requested in [
            "../../etc/passwd",
            "en.yaml",
            "en/US",
            "日本語",
            "unknown",
            "123",
            "-",
            "_",
        ] {
            assert!(
                matches!(normalized_locale(requested), Err((INVALID_PARAMS, _))),
                "locale {requested}"
            );
        }
    }

    #[test]
    fn session_info_is_an_owner_concurrent_read_method() {
        assert!(is_ws_rpc_read_method("session.info"));
        assert!(!is_ws_rpc_write_method("session.info"));
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn overlapping_model_and_effort_picks_keep_their_own_pending_and_retry_fences() {
        let mut prepared = PreparedMutations::default();
        let model = prepared.begin_value_pick("session-1", "model").unwrap();
        let effort = prepared.begin_value_pick("session-1", "reasoning").unwrap();
        assert!(prepared.forget_if_current(&model));
        assert!(prepared.should_retry_at_fresh_fence(&effort, "revision_conflict", 1));
        assert!(!prepared.should_retry_at_fresh_fence(
            &effort,
            "stale_generation",
            VALUE_PICK_FENCE_ATTEMPTS
        ));

        let older = prepared.begin_value_pick("session-1", "model").unwrap();
        let newer = prepared.begin_value_pick("session-1", "model").unwrap();
        assert!(!prepared.forget_if_current(&older));
        assert!(prepared.forget_if_current(&newer));
        assert!(!prepared.should_retry_at_fresh_fence(&older, "stale_generation", 1));
        assert!(prepared.begin_value_pick("session-1", "rename").is_none());
        assert_eq!(prepared.latest.len(), 1);
        assert_eq!(prepared.pending.len(), 1);
        assert!(prepared.forget_if_current(&effort));
        assert!(prepared.latest.is_empty());
        assert!(prepared.pending.is_empty());
    }

    #[test]
    fn replay_gone_reasons_are_terminal_and_storage_unavailable_is_retryable() {
        assert!(is_replay_session_gone_reason("not_found"));
        assert!(is_replay_session_gone_reason("receipt_missing"));
        assert!(!is_replay_session_gone_reason("storage_unavailable"));
        assert!(!is_replay_session_gone_reason("session_busy"));
        assert!(!is_replay_session_gone_reason(""));
    }

    #[test]
    fn kanban_gc_scratch_path_stays_strictly_inside_the_root() {
        let root = Path::new("/tmp/scratch");
        assert_eq!(
            validate_kanban_gc_scratch_path(root, None, "task-1"),
            Some(PathBuf::from("/tmp/scratch/task-1"))
        );
        assert_eq!(
            validate_kanban_gc_scratch_path(
                root,
                Some(Path::new("/tmp/scratch/recorded")),
                "task-1"
            ),
            Some(PathBuf::from("/tmp/scratch/recorded"))
        );
        for task_id in ["", ".", "..", "a/b", "a\\b", "../escape", "a..b"] {
            assert_eq!(
                validate_kanban_gc_scratch_path(root, None, task_id),
                None,
                "task id {task_id:?}"
            );
        }
        assert_eq!(
            validate_kanban_gc_scratch_path(root, Some(Path::new("/tmp/scratch")), "task-1"),
            None,
            "the root itself holds every task's scratch dir"
        );
        assert_eq!(
            validate_kanban_gc_scratch_path(root, Some(Path::new("/tmp/escape")), "task-1"),
            None,
            "a recorded path outside the root"
        );
        assert_eq!(
            validate_kanban_gc_scratch_path(
                root,
                Some(Path::new("/tmp/scratch/../escape")),
                "task-1"
            ),
            None,
            "a recorded path that traverses"
        );
    }

    /// A gateway agent whose live approval policy the `config.set` tests pin.
    struct ApprovalPolicyTestAgent {
        config: HermesConfig,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for ApprovalPolicyTestAgent {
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

        fn approval_bypass_live(&self) -> bool {
            self.config.approval.mode == hermes_core::ApprovalMode::Yolo
        }

        fn hermes_config(&self) -> Option<&HermesConfig> {
            Some(&self.config)
        }
    }

    fn approval_policy_test_state(
        mode: hermes_core::ApprovalMode,
        broker: Option<Arc<crate::server::GatewayApprovalBroker>>,
    ) -> TestResult<(Arc<RuntimeState>, tempfile::TempDir)> {
        let directory =
            tempfile::tempdir().map_err(|error| internal_error(&HermesError::Io(error)))?;
        let home = directory.path().join("home");
        std::fs::create_dir_all(&home).map_err(|error| internal_error(&HermesError::Io(error)))?;
        let mut config = HermesConfig::default();
        config.approval.mode = mode;
        config
            .save_atomic(&home.join("config.yaml"))
            .map_err(|error| internal_error(&error))?;
        let pairing = PairingGate::new(b"approval-policy-test".to_vec())
            .map_err(|error| internal_error(&error))?;
        let state = build_runtime_for_test_with_options(
            Arc::new(ApprovalPolicyTestAgent { config }),
            Arc::new(Mutex::new(pairing)),
            TestRouterOptions {
                approval_broker: broker,
                hermes_home: Some(home),
                ..TestRouterOptions::default()
            },
        )
        .map_err(|error| internal_error(&error))?;
        Ok((state, directory))
    }

    fn config_set_params(key: &str, value: Value) -> Map<String, Value> {
        let mut params = Map::new();
        params.insert("key".to_owned(), json!(key));
        params.insert("value".to_owned(), value);
        params
    }

    #[tokio::test]
    async fn config_set_approval_mode_refuses_a_live_divergent_change_fail_closed() -> TestResult<()>
    {
        let (state, _home) = approval_policy_test_state(hermes_core::ApprovalMode::Safe, None)?;
        let config_path = state
            .write_guard_home()
            .ok_or_else(|| {
                internal_error(&HermesError::Validation(
                    "test runtime has no profile home".to_owned(),
                ))
            })?
            .join("config.yaml");
        let before =
            std::fs::read(&config_path).map_err(|error| internal_error(&HermesError::Io(error)))?;

        let refused = config_set(
            &state,
            &config_set_params("approvals.mode", json!("  OFF  ")),
        )
        .await;
        assert_eq!(
            refused,
            Err((-32001, LIVE_APPROVAL_MODE_REFUSAL.to_owned()))
        );
        let after =
            std::fs::read(&config_path).map_err(|error| internal_error(&HermesError::Io(error)))?;
        assert_eq!(after, before, "a refused write must not touch config.yaml");
        Ok(())
    }

    #[tokio::test]
    async fn config_set_approval_mode_accepts_only_the_live_mode_idempotently() -> TestResult<()> {
        let (state, _home) = approval_policy_test_state(hermes_core::ApprovalMode::Smart, None)?;
        let config_path = state
            .write_guard_home()
            .ok_or_else(|| {
                internal_error(&HermesError::Validation(
                    "test runtime has no profile home".to_owned(),
                ))
            })?
            .join("config.yaml");
        let before =
            std::fs::read(&config_path).map_err(|error| internal_error(&HermesError::Io(error)))?;

        let set = config_set(&state, &config_set_params("approval_mode", json!("smart"))).await?;
        assert_eq!(set["value"], "smart");
        let after =
            std::fs::read(&config_path).map_err(|error| internal_error(&HermesError::Io(error)))?;
        assert_eq!(after, before);
        Ok(())
    }

    #[tokio::test]
    async fn config_set_yolo_refuses_disabling_a_process_wide_yolo_gateway() -> TestResult<()> {
        let (state, _home) = approval_policy_test_state(hermes_core::ApprovalMode::Yolo, None)?;
        let mut params = config_set_params("yolo", json!(false));
        params.insert("session_id".to_owned(), json!("parity-yolo"));
        let refused = config_set(&state, &params).await;
        assert_eq!(
            refused,
            Err((-32001, YOLO_DISABLE_REFUSED_WHILE_BYPASSED.to_owned()))
        );

        // An omitted value is a toggle: the live state is `true`, so the
        // toggle would disable YOLO just like the explicit `false` above.
        params.remove("value");
        let toggled = config_set(&state, &params).await;
        assert_eq!(
            toggled,
            Err((-32001, YOLO_DISABLE_REFUSED_WHILE_BYPASSED.to_owned()))
        );

        let mut shown = Map::new();
        shown.insert("key".to_owned(), json!("yolo"));
        shown.insert("session_id".to_owned(), json!("parity-yolo"));
        let config = dispatch_ws_rpc_read_core("config.get", &shown, &state, 1)?;
        assert_eq!(config["value"], "1");
        Ok(())
    }

    #[tokio::test]
    async fn config_set_yolo_drives_the_live_approval_broker() -> TestResult<()> {
        use hermes_agent::{ApprovalHandler, ApprovalRequest};
        use hermes_security::RiskLevel;

        let broker = Arc::new(crate::server::GatewayApprovalBroker::with_timeout(
            Duration::from_millis(50),
        ));
        let (state, _home) =
            approval_policy_test_state(hermes_core::ApprovalMode::Safe, Some(Arc::clone(&broker)))?;
        let session_id = SessionId("parity-yolo".to_owned());
        state
            .store
            .create_session(&SessionMetadata {
                id: session_id.clone(),
                title: "Session YOLO".to_owned(),
                platform: "test".to_owned(),
                provider: "test".to_owned(),
                model: "test-model".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: OffsetDateTime::UNIX_EPOCH,
                updated_at: OffsetDateTime::UNIX_EPOCH,
                turn_started_at: None,
            })
            .map_err(|error| internal_error(&error))?;

        let approval_request = || {
            ApprovalRequest::new(
                session_id.clone(),
                "terminal".to_owned(),
                json!({"command": "ls"}),
                "test prompt".to_owned(),
                RiskLevel::Low,
            )
        };

        let mut params = config_set_params("yolo", json!(true));
        params.insert("session_id".to_owned(), json!("parity-yolo"));
        let enabled = config_set(&state, &params).await?;
        assert_eq!(enabled["value"], "1");
        assert!(state.effective_session_yolo(&session_id));
        let approved = broker
            .request_approval(approval_request())
            .await
            .map_err(|error| internal_error(&error))?;
        assert_eq!(approved, hermes_core::ApprovalChoice::ApproveOnce);

        params.insert("value".to_owned(), json!(false));
        let disabled = config_set(&state, &params).await?;
        assert_eq!(disabled["value"], "0");
        assert!(!state.effective_session_yolo(&session_id));
        let parked = broker
            .request_approval(approval_request())
            .await
            .map_err(|error| internal_error(&error))?;
        assert_eq!(parked, hermes_core::ApprovalChoice::Deny);
        Ok(())
    }
}
