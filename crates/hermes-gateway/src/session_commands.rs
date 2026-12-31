//! Source-aware admission for gateway session commands and viewer reads.
//!
//! A WebSocket connection's exact local registration is authoritative before
//! any stored platform label is inspected. Other sessions keep read-only
//! access, while commands that execute in the owning chat receive a
//! structured refusal that never includes caller-supplied arguments.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use hermes_core::{DEFAULT_PROFILE, HermesConfig, HermesHome, HermesResult, SessionId};
use hermes_skills::{SkillManager, SkillSource};
use serde_json::{Map, Value, json};

use crate::server::RuntimeState;

const LOCAL_GATEWAY_PLATFORMS: &[&str] = &["ws"];
const NON_CHAT_PLATFORMS: &[&str] = &["a2a", "api", "api_server", "cron", "openai"];
const MAX_SLASH_COMMAND_BYTES: usize = 8 * 1024;
const MAX_SKILL_NAME_BYTES: usize = 128;

/// Maximum number of exact local routes retained by one gateway runtime.
pub const DEFAULT_LOCAL_ROUTE_CAPACITY: usize = 4_096;

/// One exact session identity registered by this runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSource {
    session_id: SessionId,
}

impl SessionSource {
    /// Construct the local route identity for `session_id`.
    #[must_use]
    pub fn local_route(session_id: &SessionId) -> Self {
        Self {
            session_id: session_id.clone(),
        }
    }
}

/// Bounded registry of session identities created by this runtime.
#[derive(Debug)]
pub struct LocalSessionRegistry {
    routes: std::sync::Mutex<BTreeSet<String>>,
    capacity: usize,
}

impl Default for LocalSessionRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalSessionRegistry {
    /// Construct an empty registry with the default route bound.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_LOCAL_ROUTE_CAPACITY)
    }

    /// Construct an empty registry with an explicit route bound.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            routes: std::sync::Mutex::new(BTreeSet::new()),
            capacity,
        }
    }

    /// Register an exact local identity, failing closed at capacity.
    pub fn register_source(&self, source: &SessionSource) -> bool {
        let mut routes = self
            .routes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if routes.contains(source.session_id.as_str()) {
            return true;
        }
        if routes.len() >= self.capacity {
            return false;
        }
        routes.insert(source.session_id.as_str().to_owned())
    }

    /// Remove an exact local identity when its session is deleted.
    pub fn forget(&self, source: &SessionSource) {
        self.routes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(source.session_id.as_str());
    }

    /// Whether this exact identity was registered by the runtime.
    #[must_use]
    pub fn contains(&self, session_id: &SessionId) -> bool {
        self.routes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(session_id.as_str())
    }
}

/// Read-only commands that a viewer may execute against a stored session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewerRead {
    /// Session metadata and live status.
    Status,
    /// Stored context accounting.
    Context,
    /// Stored token usage.
    Usage,
    /// Available viewer commands.
    Help,
    /// Gateway crate version.
    Version,
    /// Active profile identity.
    Whoami,
    /// Active profile identity.
    Profile,
    /// Profile and chat-workspace skill names.
    Skills,
    /// The session's persisted `/model` route status.
    Model,
}

impl ViewerRead {
    /// Stable command name for this read.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Status => "status",
            Self::Context => "context",
            Self::Usage => "usage",
            Self::Help => "help",
            Self::Version => "version",
            Self::Whoami => "whoami",
            Self::Profile => "profile",
            Self::Skills => "skills",
            Self::Model => "model",
        }
    }
}

/// The execution behavior of one parsed session command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandKind {
    /// A read that can run entirely against the stored session.
    ViewerRead(ViewerRead),
    /// A workspace diff that only the owning local runtime may read.
    WorkspaceDiff,
    /// A mutation or live conversation control.
    Control,
    /// A skill whose interactive turn belongs to the owning chat.
    InteractiveSkill,
}

/// One normalized command with caller arguments removed from its label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionCommand {
    kind: CommandKind,
    label: String,
}

impl SessionCommand {
    /// Construct a read-only viewer command.
    #[must_use]
    pub fn viewer_read(read: ViewerRead) -> Self {
        Self {
            kind: CommandKind::ViewerRead(read),
            label: format!("/{}", read.name()),
        }
    }

    /// Construct an RPC control command under its public method name.
    #[must_use]
    pub fn control(label: impl Into<String>) -> Self {
        Self {
            kind: CommandKind::Control,
            label: label.into(),
        }
    }

    /// Construct the nonlocal-unreadable workspace diff command.
    #[must_use]
    pub fn workspace_diff() -> Self {
        Self {
            kind: CommandKind::WorkspaceDiff,
            label: "/diff".to_owned(),
        }
    }

    /// The classified behavior of this command.
    #[must_use]
    pub const fn kind(&self) -> CommandKind {
        self.kind
    }

    /// The normalized command label, without any user arguments.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }
}

/// Trusted source classification for a stored session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionSourceClass {
    /// This runtime's exact local session, or a local gateway route.
    Local,
    /// A messaging chat that owns and executes this session.
    MessagingOwned,
    /// A nonlocal route without messaging-chat ingress.
    NonLocal,
}

/// The admission outcome for a session command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionAdmission {
    /// Execute through the ordinary local production path.
    Local,
    /// Serve a viewer read without claiming or touching the stored session.
    ViewerRead,
}

/// A structured nonlocal-command refusal suitable for JSON-RPC error data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandRefusal {
    /// Stable wire reason, normally `unsupported_command`.
    pub reason: String,
    /// Request field that determined the refusal.
    pub field: String,
    /// Redacted explanation naming only the owning surface.
    pub detail: String,
    /// Owning messaging app token for chat controls, omitted for non-chat
    /// sessions (api, cron, ...).
    pub platform: Option<String>,
}

impl std::fmt::Display for CommandRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for CommandRefusal {}

impl CommandRefusal {
    /// Serialize this refusal into the upstream JSON-RPC data shape.
    #[must_use]
    pub fn data(&self) -> Value {
        let mut data = Map::new();
        data.insert("reason".to_owned(), Value::String(self.reason.clone()));
        data.insert("field".to_owned(), Value::String(self.field.clone()));
        data.insert("detail".to_owned(), Value::String(self.detail.clone()));
        if let Some(platform) = self
            .platform
            .as_deref()
            .map(str::trim)
            .filter(|platform| !platform.is_empty())
        {
            data.insert("platform".to_owned(), Value::String(platform.to_owned()));
        }
        Value::Object(data)
    }

    /// Convert this refusal to JSON-RPC code, message, and structured data.
    #[must_use]
    pub fn rpc_error(&self) -> (i64, &str, Value) {
        (-32601, self.reason.as_str(), self.data())
    }

    fn unsupported(platform: &str, label: &str) -> Self {
        // The owning app token is normalized so a stored label's casing
        // (`Telegram`) never leaks into the wire refusal's platform key or
        // its detail line.
        let platform = normalized_platform_label(platform)
            .trim()
            .to_ascii_lowercase();
        let where_owned = if is_messaging_platform(&platform) {
            format!("the {platform} chat that owns this session")
        } else if platform.is_empty() {
            "the session that owns this conversation".to_owned()
        } else {
            format!("the {platform} session")
        };
        let platform =
            (is_messaging_platform(&platform) && !platform.is_empty()).then_some(platform);
        Self {
            reason: "unsupported_command".to_owned(),
            field: "session_source".to_owned(),
            detail: format!("{label} runs in {where_owned}, not from this viewer"),
            platform,
        }
    }

    fn unknown_command() -> Self {
        Self {
            reason: "unsupported_command".to_owned(),
            field: "command".to_owned(),
            detail: "This command is not available from this viewer".to_owned(),
            platform: None,
        }
    }
}

/// A production dispatch refusal carrying optional structured JSON-RPC data.
#[derive(Debug)]
pub(crate) struct RpcRefusal {
    pub(crate) code: i64,
    pub(crate) message: String,
    pub(crate) data: Option<Value>,
}

impl RpcRefusal {
    pub(crate) fn ordinary(code: i64, message: String) -> Self {
        Self {
            code,
            message,
            data: None,
        }
    }

    pub(crate) fn unsupported() -> Self {
        let refusal = CommandRefusal::unknown_command();
        Self {
            code: -32601,
            message: refusal.reason.clone(),
            data: Some(refusal.data()),
        }
    }
}

impl From<CommandRefusal> for RpcRefusal {
    fn from(refusal: CommandRefusal) -> Self {
        Self {
            code: -32601,
            message: refusal.reason.clone(),
            data: Some(refusal.data()),
        }
    }
}

/// Whether a stored platform label denotes a messaging-owned chat route.
#[must_use]
pub fn is_messaging_platform(platform: &str) -> bool {
    !hermes_storage::LOCAL_SESSION_SOURCES.contains(&platform)
        && !LOCAL_GATEWAY_PLATFORMS.contains(&platform)
        && !NON_CHAT_PLATFORMS.contains(&platform)
}

fn normalized_platform_label(platform: &str) -> &str {
    let platform = platform.trim();
    if platform.len() <= 64
        && platform
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        platform
    } else {
        ""
    }
}

/// Classify a source only after checking the exact local registration bit.
#[must_use]
pub fn classify_session_source(
    exact_local_registration: bool,
    stored_platform: &str,
) -> SessionSourceClass {
    if exact_local_registration {
        return SessionSourceClass::Local;
    }
    let platform = stored_platform.trim();
    if hermes_storage::LOCAL_SESSION_SOURCES.contains(&platform)
        || LOCAL_GATEWAY_PLATFORMS.contains(&platform)
    {
        SessionSourceClass::Local
    } else if is_messaging_platform(platform) {
        SessionSourceClass::MessagingOwned
    } else {
        SessionSourceClass::NonLocal
    }
}

/// Admit a command from its exact local registration and trusted stored source.
///
/// Viewer reads never claim, reset, rename, or update the stored row. All
/// controls, workspace diffs, and interactive skills on nonlocal sources are
/// refused with a normalized label that excludes caller arguments.
pub fn admit_session_command(
    exact_local_registration: bool,
    stored_platform: &str,
    command: &SessionCommand,
) -> Result<SessionAdmission, CommandRefusal> {
    if classify_session_source(exact_local_registration, stored_platform)
        == SessionSourceClass::Local
    {
        return Ok(SessionAdmission::Local);
    }
    if matches!(command.kind, CommandKind::ViewerRead(_)) {
        return Ok(SessionAdmission::ViewerRead);
    }
    Err(CommandRefusal::unsupported(stored_platform, &command.label))
}

/// Parse a bounded slash command, retaining only a registered write verb.
///
/// `/usage reset` remains recognizable as a write even though bare `/usage`
/// is a read. Arbitrary text after a write verb is deliberately discarded.
pub fn parse_slash_command(input: &str) -> Result<SessionCommand, String> {
    if input.is_empty() || input.len() > MAX_SLASH_COMMAND_BYTES {
        return Err("command must be non-empty and at most 8192 bytes".to_owned());
    }
    if input.chars().any(char::is_control) {
        return Err("command must not contain control characters".to_owned());
    }
    let input = input.trim();
    let body = input
        .strip_prefix('/')
        .ok_or_else(|| "command must start with /".to_owned())?;
    let (name, arguments) = body
        .split_once(char::is_whitespace)
        .map_or((body, ""), |(name, rest)| (name, rest.trim_start()));
    let canonical = name.to_ascii_lowercase();
    let read = match canonical.as_str() {
        "status" => Some(ViewerRead::Status),
        "context" => Some(ViewerRead::Context),
        "usage" if arguments.is_empty() => Some(ViewerRead::Usage),
        "help" => Some(ViewerRead::Help),
        "version" => Some(ViewerRead::Version),
        "whoami" => Some(ViewerRead::Whoami),
        "profile" => Some(ViewerRead::Profile),
        "skills" if skills_command_is_read(arguments) => Some(ViewerRead::Skills),
        "model" if arguments.is_empty() => Some(ViewerRead::Model),
        _ => None,
    };
    if let Some(read) = read {
        return Ok(SessionCommand {
            kind: CommandKind::ViewerRead(read),
            label: format!("/{canonical}"),
        });
    }
    if canonical == "diff" {
        return Ok(SessionCommand::workspace_diff());
    }
    let first_argument = arguments
        .split_once(char::is_whitespace)
        .map_or(arguments, |(first, _)| first)
        .to_ascii_lowercase();
    if canonical == "usage" && first_argument == "reset" {
        return Ok(SessionCommand::control("/usage reset"));
    }
    if canonical == "skills" || is_registered_control(&canonical) {
        return Ok(SessionCommand::control(format!("/{canonical}")));
    }
    if valid_skill_name(&canonical) {
        return Ok(SessionCommand {
            kind: CommandKind::InteractiveSkill,
            label: format!("/{canonical}"),
        });
    }
    Err("command name is invalid".to_owned())
}

fn skills_command_is_read(arguments: &str) -> bool {
    if arguments.is_empty() {
        return true;
    }
    let (verb, rest) = arguments
        .split_once(char::is_whitespace)
        .map_or((arguments, ""), |(verb, rest)| (verb, rest.trim()));
    match verb.to_ascii_lowercase().as_str() {
        "list" => rest.is_empty(),
        "show" | "inspect" => !rest.is_empty(),
        _ => false,
    }
}

fn is_registered_control(name: &str) -> bool {
    matches!(
        name,
        "branch"
            | "compress"
            | "goal"
            | "heartbeat"
            | "kanban"
            | "loop"
            | "model"
            | "new"
            | "queue"
            | "reset"
            | "resume"
            | "retry"
            | "steer"
            | "stop"
            | "title"
            | "undo"
    )
}

fn valid_skill_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_SKILL_NAME_BYTES
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn rpc_requires_owning_runtime(method: &str) -> bool {
    matches!(
        method,
        "approval.respond"
            | "config.set"
            | "detached.deliver"
            | "process.kill"
            | "process.stop"
            | "prompt.cancel"
            | "prompt.submit"
            | "rollback.file_restore"
            | "rollback.restore"
            | "rollback.session_diff"
            | "session.close"
            | "session.create"
            | "session.delete"
            | "session.interrupt"
            | "session.mutate"
            | "session.resume"
            | "session.steer"
            | "session.title"
            | "session.turn.subscribe"
            | "subagent.interrupt"
            | "subagent.steer"
            | "turn.cancel"
            | "turn.send"
            | "turn.steer"
            | "turn.subscribe"
    )
}

fn optional_requested_session(params: &Value) -> Option<SessionId> {
    let object = params.as_object()?;
    let raw = object
        .get("session_id")
        .or_else(|| object.get("sessionId"))?;
    let id = raw.as_str()?;
    crate::server::valid_session_id(id).then(|| SessionId(id.to_owned()))
}

fn stored_route(
    state: &RuntimeState,
    session_id: &SessionId,
) -> Result<Option<hermes_core::SessionMetadata>, (i64, String)> {
    state
        .store
        .get_session_snapshot(session_id)
        .map_err(|error| crate::ws_rpc::internal_error(&error))
}

/// Refuse nonlocal writes before the WebSocket connection can claim the row.
pub(crate) fn admit_ws_request(
    method: &str,
    params: &Value,
    state: &RuntimeState,
) -> Result<(), RpcRefusal> {
    if !rpc_requires_owning_runtime(method) {
        return Ok(());
    }
    let Some(session_id) = optional_requested_session(params) else {
        return Ok(());
    };
    let route_id = match state.store.local_segment_owner_snapshot(&session_id) {
        Ok(owner) => owner,
        Err(hermes_core::HermesError::NotFound(_)) => {
            return Err(RpcRefusal::ordinary(
                crate::ws_rpc::NOT_FOUND,
                "Session not found".to_owned(),
            ));
        }
        Err(error) => {
            let (code, message) = crate::ws_rpc::internal_error(&error);
            return Err(RpcRefusal::ordinary(code, message));
        }
    };
    let exact_local = state.local_sessions.contains(&route_id);
    let Some(metadata) = stored_route(state, &route_id)
        .map_err(|(code, message)| RpcRefusal::ordinary(code, message))?
    else {
        return Ok(());
    };
    if crate::session_cron_fork::is_scheduled_job_session(&metadata.platform)
        && matches!(
            method,
            "prompt.submit"
                | "session.resume"
                | "session.interrupt"
                | "turn.cancel"
                | "prompt.cancel"
        )
    {
        // A scheduled job chat's reply is either forked or refused by the
        // prompt.submit handler, which knows the submitting client and the
        // job transcript. Resume opens the job chat for viewing, and Stop
        // must be admissible while a fork copies or opens the new chat.
        return Ok(());
    }
    let is_local_class =
        classify_session_source(exact_local, &metadata.platform) == SessionSourceClass::Local;
    let local_lineage = is_local_class
        || state
            .store
            .get_session_origin(&route_id)
            .map_err(|error| crate::ws_rpc::internal_error(&error))
            .map_err(|(code, message)| RpcRefusal::ordinary(code, message))?
            .and_then(|origin| origin.chat_id)
            .is_some_and(|chat_id| {
                chat_id
                    .trim()
                    .starts_with(hermes_storage::LOCAL_OWNER_PREFIX)
            });
    if local_lineage {
        let source = SessionSource::local_route(&route_id);
        let _ = state.local_sessions.register_source(&source);
    }
    let command = match method {
        "rollback.session_diff" => SessionCommand::workspace_diff(),
        "session.title" => SessionCommand::control("/title"),
        "session.steer" | "turn.steer" => SessionCommand::control("/steer"),
        "session.resume" => SessionCommand::control("/resume"),
        "session.close" | "session.interrupt" | "turn.cancel" => SessionCommand::control("/stop"),
        "session.mutate" => SessionCommand::control("/compress"),
        _ => SessionCommand::control(method),
    };
    admit_session_command(local_lineage, &metadata.platform, &command)
        .map(|_| ())
        .map_err(RpcRefusal::from)
}

/// Return the active profile's enabled toolset names in deterministic order.
#[must_use]
pub fn enabled_toolsets(config: &HermesConfig) -> Vec<String> {
    config
        .toolsets
        .enabled
        .iter()
        .filter(|name| config.toolsets.is_enabled(name))
        .map(|name| name.trim().to_owned())
        .filter(|name| !name.is_empty())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Resolve delivery adapter labels without crossing profile boundaries.
///
/// Unqualified labels belong only to the default profile, or an empty profile
/// selector. Qualified labels are returned in their original
/// `<profile>:<platform>` form only when their profile exactly matches
/// `profile`.
#[must_use]
pub fn delivery_adapters_for_profile<'a>(
    profile: &str,
    labels: impl IntoIterator<Item = &'a str>,
) -> Vec<String> {
    delivery_adapters_for_active_profile(profile, DEFAULT_PROFILE, labels)
}

fn delivery_adapters_for_active_profile<'a>(
    profile: &str,
    active_profile: &str,
    labels: impl IntoIterator<Item = &'a str>,
) -> Vec<String> {
    labels
        .into_iter()
        .filter(|label| match label.split_once(':') {
            Some((owner, platform)) => owner == profile && !platform.is_empty(),
            None => profile.is_empty() || profile == active_profile,
        })
        .map(str::to_owned)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

pub(crate) fn active_profile(state: &RuntimeState) -> String {
    state.agent.hermes_home().map_or_else(
        || DEFAULT_PROFILE.to_owned(),
        |home| home.profile().to_owned(),
    )
}

pub(crate) fn session_info_values(state: &RuntimeState) -> (Vec<String>, Vec<String>) {
    let config = state.agent.hermes_config();
    let toolsets = config.map_or_else(Vec::new, enabled_toolsets);
    let profile = active_profile(state);
    let labels = state
        .gateway_platforms
        .keys()
        .map(String::as_str)
        .chain(
            state
                .configured_platforms
                .iter()
                .flat_map(|platforms| platforms.iter().map(String::as_str)),
        )
        .collect::<Vec<_>>();
    let adapters = delivery_adapters_for_active_profile(&profile, &profile, labels);
    (toolsets, adapters)
}

fn project_skills_root(workspace: &Path) -> PathBuf {
    workspace.join(".hermes").join("skills")
}

/// Discover profile and project skill names in the messaging chat workspace.
///
/// The complete filesystem scan runs on Tokio's blocking pool. Both the
/// profile scope and project root live on that same worker for the full scan.
pub async fn chat_workspace_skills(
    home: HermesHome,
    workspace: PathBuf,
) -> HermesResult<Vec<String>> {
    tokio::task::spawn_blocking(move || {
        let manager = SkillManager::new(
            &home,
            vec![(SkillSource::Project, project_skills_root(&workspace))],
        );
        let mut records = manager.filter_revoked(manager.discover()?);
        records.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(records
            .into_iter()
            .map(|record| record.name)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect())
    })
    .await
    .map_err(|error| {
        hermes_core::HermesError::Protocol(format!("workspace skill scan failed: {error}"))
    })?
}

/// Whether a normalized slash name resolves in the chat's own workspace.
pub async fn chat_workspace_skill_exists(
    home: HermesHome,
    workspace: PathBuf,
    name: &str,
) -> HermesResult<bool> {
    let alternate = name.replace('-', "_");
    let names = chat_workspace_skills(home, workspace).await?;
    Ok(names
        .iter()
        .any(|skill| skill == name || skill == &alternate))
}

pub(crate) fn slash_params_error(message: String) -> RpcRefusal {
    RpcRefusal::ordinary(-32602, message)
}

/// The read-only `/model` status of one stored session.
///
/// Bare `/model` is a viewer read: it rehydrates the session's persisted
/// route pick (the record the last finished turn wrote) so the status names
/// the model and endpoint the next reply actually runs on, and resolves the
/// current custom endpoint's own key by origin from the profile config. No
/// write is attempted and no previous route's key ever travels to a different
/// address.
pub(crate) fn model_route_status(
    store: &hermes_storage::StateStore,
    session_id: &SessionId,
    args: &str,
    config: Option<&HermesConfig>,
    raw_config: Option<&Value>,
) -> Result<Value, RpcRefusal> {
    let request = crate::model_route::parse_model_switch_args(args);
    if !request.errors.is_empty() {
        return Err(slash_params_error(request.errors.join("; ")));
    }
    if !request.is_listing() {
        return Err(slash_params_error(
            "/model without arguments is the only viewer read; pass a model on the submit path"
                .to_owned(),
        ));
    }
    let metadata = store
        .get_session(session_id)
        .ok()
        .flatten()
        .ok_or_else(|| RpcRefusal::ordinary(-32004, "Session not found".to_owned()))?;
    // The raw profile config names the provider entries an endpoint key can
    // resolve from; the typed config is the fallback shape when no raw YAML
    // is attached.
    let typed_json;
    let profile_config = if let Some(raw) = raw_config {
        Some(raw)
    } else {
        typed_json = config.and_then(|config| serde_json::to_value(config).ok());
        typed_json.as_ref()
    };
    let ran = store
        .session_metadata_value(session_id)
        .ok()
        .flatten()
        .and_then(|route| {
            route
                .get(crate::model_route::CONTEXT_ROUTE_MODEL_CONFIG_KEY)
                .cloned()
        });
    let env = crate::model_route::process_env_map();
    let configured_route = |provider: &str| {
        let base_url = profile_config.map_or_else(String::new, |config| {
            crate::model_route::configured_url(config, provider, None, &env)
        });
        (!base_url.is_empty()).then(|| crate::model_route::ConfiguredRoute {
            provider: provider.to_owned(),
            model: String::new(),
            base_url,
        })
    };
    let provider_is_gone = |provider: &str, base_url: Option<&str>| {
        crate::model_route::is_custom_endpoint(provider)
            && profile_config.is_some_and(|config| {
                crate::model_route::configured_endpoint_runtime(
                    Some(config),
                    provider,
                    base_url.unwrap_or_default(),
                )
                .is_none()
                    && crate::model_route::configured_url(config, provider, None, &env).is_empty()
            })
    };
    let is_foreign_provider_endpoint = |provider: &str, base_url: &str| {
        crate::model_route::is_custom_endpoint(provider)
            && profile_config.is_some_and(|config| {
                let configured = crate::model_route::configured_url(config, provider, None, &env);
                !configured.is_empty()
                    && !crate::model_route::same_base_url_origin(base_url, &configured)
            })
    };
    let resolvers = crate::model_route::ModelPickResolvers {
        provider_is_gone: &provider_is_gone,
        configured_route: &configured_route,
        is_foreign_provider_endpoint: &is_foreign_provider_endpoint,
    };
    let pick = crate::model_route::chosen_model_pick(ran.as_ref(), &resolvers);
    // The model the next reply runs on: a rehydrated pick when the session
    // carries one, else the session's current model.
    let active_model = if pick.model.is_empty() {
        metadata.model.clone()
    } else {
        pick.model.clone()
    };
    let provider = if pick.provider.is_empty() {
        metadata.provider.clone()
    } else {
        pick.provider.clone()
    };
    let base_url = if pick.base_url.is_empty() {
        profile_config.map_or_else(String::new, |raw| {
            crate::model_route::configured_url(raw, &provider, None, &env)
        })
    } else {
        pick.base_url.clone()
    };
    // The endpoint key is resolved for the address the next reply runs on,
    // from the profile config entry that names that provider or serves that
    // origin. A different origin never lends its key.
    let context = crate::model_route::ModelSwitchContext {
        current_provider: provider.clone(),
        current_model: active_model.clone(),
        current_base_url: base_url.clone(),
        current_api_key: String::new(),
        under_pick: (
            pick.provider.clone(),
            pick.model.clone(),
            pick.base_url.clone(),
        ),
    }
    .with_endpoint_key(
        &|candidate_provider, _candidate_model, candidate_base_url| {
            crate::model_route::configured_endpoint_runtime(
                profile_config,
                candidate_provider,
                candidate_base_url,
            )
        },
    );
    // The saved window rides the persisted route when the turn recorded one;
    // a route without a window reports none rather than a guess.
    let context_max = ran
        .as_ref()
        .and_then(|route| route.get("context_length").and_then(Value::as_u64))
        .unwrap_or(0);
    Ok(json!({
        "session_id": session_id.as_str(),
        "model": active_model,
        "provider": context.current_provider,
        "base_url": context.current_base_url,
        "endpoint_key_resolved": !context.current_api_key.is_empty(),
        "pick": {
            "model": pick.model,
            "provider": pick.provider,
            "base_url": pick.base_url,
        },
        "context_max": context_max,
    }))
}

pub(crate) fn bounded_slash_command(object: &Map<String, Value>) -> Result<&str, RpcRefusal> {
    let Some(value) = object.get("command") else {
        return Err(slash_params_error("slash.exec requires command".to_owned()));
    };
    let Some(command) = value.as_str() else {
        return Err(slash_params_error(
            "slash.exec command must be a string".to_owned(),
        ));
    };
    if command.trim().is_empty() || command.len() > MAX_SLASH_COMMAND_BYTES {
        return Err(slash_params_error(
            "slash.exec command must be non-empty and at most 8192 bytes".to_owned(),
        ));
    }
    Ok(command.trim())
}

/// The arguments a submitted slash command carries after its name.
///
/// `/model glm-5` names `glm-5`; bare `/model` names nothing. The command
/// name itself is never included, so a viewer read can classify the same
/// submission the dispatcher admitted.
#[must_use]
pub fn slash_command_arguments(input: &str) -> &str {
    input
        .strip_prefix('/')
        .and_then(|body| body.split_once(char::is_whitespace))
        .map_or("", |(_, rest)| rest.trim())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn messaging_control_refusals_carry_the_owning_platform_but_non_chat_ones_do_not() {
        let command = SessionCommand::control("/goal");
        let refusal = admit_session_command(false, "Telegram", &command).unwrap_err();
        let data = refusal.data();
        assert_eq!(data["reason"], "unsupported_command");
        assert_eq!(data["field"], "session_source");
        assert_eq!(data["platform"], "telegram");
        assert_eq!(
            data["detail"],
            "/goal runs in the telegram chat that owns this session, not from this viewer"
        );
        assert_eq!(
            data.as_object().map(serde_json::Map::len),
            Some(4),
            "only the owning app token is added"
        );

        let refusal = admit_session_command(false, "api", &command).unwrap_err();
        let data = refusal.data();
        assert_eq!(
            data["detail"],
            "/goal runs in the api session, not from this viewer"
        );
        assert!(data.get("platform").is_none());

        let read = SessionCommand::viewer_read(ViewerRead::Status);
        assert_eq!(
            admit_session_command(false, "telegram", &read).unwrap(),
            SessionAdmission::ViewerRead
        );
    }

    #[test]
    fn model_route_status_rehydrates_the_persisted_pick_read_only() {
        let store = hermes_storage::StateStore::open_in_memory().unwrap();
        let session = SessionId("telegram--1001".to_owned());
        let now = time::OffsetDateTime::now_utc();
        store
            .create_session(&hermes_core::SessionMetadata {
                id: session.clone(),
                title: "Chat".to_owned(),
                platform: "telegram".to_owned(),
                provider: "test".to_owned(),
                model: "test".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: hermes_core::TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
                turn_started_at: None,
            })
            .unwrap();
        // A `/model` with a target is a submit, never a viewer read.
        for args in ["glm-5", "--session glm-5"] {
            let error = model_route_status(&store, &session, args, None, None).unwrap_err();
            assert_eq!(error.code, -32602, "{args}");
        }
        // Bare `/model` rehydrates the persisted route pick.
        store
            .set_session_metadata_value(
                &session,
                &serde_json::json!({
                    "_context_route": {
                        "model": "glm-5",
                        "provider": "openrouter",
                        "base_url": "https://openrouter.ai/api/v1",
                        "context_length": 128_000
                    }
                }),
            )
            .unwrap();
        let status = model_route_status(&store, &session, "", None, None).unwrap();
        assert_eq!(status["pick"]["model"], "glm-5");
        assert_eq!(status["pick"]["provider"], "openrouter");
        assert_eq!(status["pick"]["base_url"], "https://openrouter.ai/api/v1");
        assert_eq!(status["context_max"], 128_000);
        assert_eq!(status["model"], "glm-5");
        // An unknown session refuses as not found.
        let error =
            model_route_status(&store, &SessionId("telegram--2".to_owned()), "", None, None)
                .unwrap_err();
        assert_eq!(error.code, -32004);
    }

    #[test]
    fn model_route_status_resolves_the_matching_endpoints_own_key() {
        let store = hermes_storage::StateStore::open_in_memory().unwrap();
        let session = SessionId("telegram--2002".to_owned());
        let now = time::OffsetDateTime::now_utc();
        store
            .create_session(&hermes_core::SessionMetadata {
                id: session.clone(),
                title: "Chat".to_owned(),
                platform: "telegram".to_owned(),
                provider: "custom:alpha".to_owned(),
                model: "alpha-one".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: hermes_core::TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
                turn_started_at: None,
            })
            .unwrap();
        store
            .set_session_metadata_value(
                &session,
                &serde_json::json!({
                    "_context_route": {
                        "model": "alpha-one",
                        "provider": "custom:alpha",
                        "base_url": "http://127.0.0.1:9001/v1"
                    }
                }),
            )
            .unwrap();
        let config = serde_json::json!({
            "providers": {
                "custom:alpha": {
                    "base_url": "http://127.0.0.1:9001/v1",
                    "api_key": "KEY_ALPHA"
                },
                "custom:beta": {
                    "base_url": "http://127.0.0.1:9002/v1",
                    "api_key": "KEY_BETA"
                }
            }
        });
        // The endpoint the pick names resolves its own key.
        let status = model_route_status(&store, &session, "", None, Some(&config)).unwrap();
        assert_eq!(status["base_url"], "http://127.0.0.1:9001/v1");
        assert_eq!(status["endpoint_key_resolved"], true);
        // A different origin never lends its key: without any matching entry
        // the status still reads, but no key was resolved.
        let keyless = serde_json::json!({
            "providers": {
                "custom:beta": {
                    "base_url": "http://127.0.0.1:9002/v1",
                    "api_key": "KEY_BETA"
                }
            }
        });
        let status = model_route_status(&store, &session, "", None, Some(&keyless)).unwrap();
        assert_eq!(status["endpoint_key_resolved"], false);
    }

    #[test]
    fn typed_config_upstream_resolves_a_saved_custom_route() {
        let store = hermes_storage::StateStore::open_in_memory().unwrap();
        let session = SessionId("typed-route".to_owned());
        let now = time::OffsetDateTime::now_utc();
        store
            .create_session(&hermes_core::SessionMetadata {
                id: session.clone(),
                title: "Chat".to_owned(),
                platform: "telegram".to_owned(),
                provider: "custom:typed".to_owned(),
                model: "typed-model".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: hermes_core::TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
                turn_started_at: None,
            })
            .unwrap();
        store
            .set_session_metadata_value(
                &session,
                &serde_json::json!({
                    "_context_route": {
                        "model": "typed-model",
                        "provider": "custom:typed",
                        "base_url": ""
                    }
                }),
            )
            .unwrap();
        let mut config = HermesConfig::default();
        config.upstream.insert(
            "providers".to_owned(),
            serde_json::json!({
                "custom:typed": {
                    "base_url": "https://typed.example/v1",
                    "api_key": "TYPED_KEY"
                }
            }),
        );
        let status = model_route_status(&store, &session, "", Some(&config), None).unwrap();
        assert_eq!(status["pick"]["base_url"], "https://typed.example/v1");
        assert_eq!(status["base_url"], "https://typed.example/v1");
        assert_eq!(status["endpoint_key_resolved"], true);
    }

    #[test]
    fn slash_arguments_follow_the_command_name() {
        assert_eq!(slash_command_arguments("/model"), "");
        assert_eq!(slash_command_arguments("/model glm-5"), "glm-5");
        assert_eq!(slash_command_arguments("/model  glm-5  "), "glm-5");
        assert_eq!(slash_command_arguments("plain text"), "");
        assert_eq!(slash_command_arguments("/usage reset"), "reset");
    }

    #[test]
    fn bare_model_is_a_viewer_read_and_a_targeted_model_is_a_control() {
        let bare = parse_slash_command("/model").unwrap();
        assert_eq!(
            bare.kind(),
            CommandKind::ViewerRead(ViewerRead::Model),
            "bare /model is the read-only route status"
        );
        assert_eq!(bare.label(), "/model");
        // A model target is a switch: the owning chat's submit path runs it.
        let targeted = parse_slash_command("/model glm-5").unwrap();
        assert_eq!(targeted.kind(), CommandKind::Control);
        assert_eq!(targeted.label(), "/model");
        // The reset flag is a control too.
        assert_eq!(
            parse_slash_command("/model --reset").unwrap().kind(),
            CommandKind::Control
        );
        // A viewer read is admissible from a nonlocal source.
        assert_eq!(
            admit_session_command(false, "telegram", &bare).unwrap(),
            SessionAdmission::ViewerRead
        );
    }
}
