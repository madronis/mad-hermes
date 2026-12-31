//! Keeps script-created tool calls on the agent's own backend.
//!
//! A `device` argument normally sends a tool call to another machine: the
//! user's computer or a saved SSH machine. The model may choose that on a tool
//! call of its own, but a script running under `execute_code` may not: the
//! script shares an RPC token with anything else in its cell, and its generated
//! stubs never send a device. A script call that names another machine is
//! refused rather than silently run somewhere else.
//!
//! Plugin and MCP tools may define a `device` parameter of their own. That
//! parameter belongs to the plugin, so the guard only treats `device` as a
//! routing target for the built-in device tools, for a built-in registered
//! under another name, or for an unknown name that no plugin schema claims.
//!
//! The refusal is decided in the cell's execution context, where the tool name
//! resolves to the plugin or built-in for that cell profile. The RPC serving
//! thread carries no ambient context. Observers hear about a refused call as
//! they did while it was dispatched, and their answers never turn the refusal
//! into a run or a question: the notification is fail-open and read-only.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde_json::{Value, json};

/// Tools whose `device` argument is a user-device routing target.
pub const DEVICE_TOOL_NAMES: &[&str] = &[
    "terminal",
    "read_file",
    "write_file",
    "patch",
    "search_files",
];

/// The computer-use tool, which may route to a user device when the descriptor
/// advertises it.
pub const COMPUTER_USE_TOOL: &str = "computer_use";

/// Exact refusal returned for a script call that names another machine.
pub const SCRIPT_DEVICE_REFUSAL: &str = "'device' is not available to tool calls made from execute_code: terminal and file calls there always use the agent's own terminal backend. Call the tool directly to use another device.";

/// Failure when the user's computer is not connected to this session.
pub const NOT_CONNECTED_ERROR: &str = "The user's computer is not connected right now: the app with \"Execution on this computer\" turned on must be open and connected to this chat. Ask the user to open it, or use device=\"agent\".";

/// Failure when the user switched execution off for this agent.
pub const WITHDRAWN_ERROR: &str = "The user turned off \"Execution on this computer\" for you, so nothing can run on their computer right now. Tell them they can turn it back on, or use device=\"agent\".";

/// Failure when no user computer is available for this tool in the session.
pub const USER_UNAVAILABLE_ERROR: &str = "device=\"user\" is not available for this tool in this session: no computer of the user's is connected to it. Use device=\"agent\".";

/// Maximum observers a single refusal notification visits.
pub const MAX_REFUSAL_OBSERVERS: usize = 128;

/// How a tool name is registered in the cell that issued a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolRegistration {
    /// A built-in tool.
    Builtin,
    /// A plugin tool, including its own argument schema.
    Plugin,
    /// An MCP tool, including its own argument schema.
    Mcp,
    /// No entry in the cell's registry.
    Unknown,
}

impl ToolRegistration {
    /// Whether a `device` argument on this tool is the device-routing seam.
    ///
    /// Registration wins over the reserved-name list: a plugin or MCP tool
    /// that registers as `terminal` or `read_file` owns its `device` argument.
    /// A built-in or unknown entry routes when its name is a device tool.
    #[must_use]
    pub fn routes_device(self, name: &str) -> bool {
        if matches!(self, ToolRegistration::Plugin | ToolRegistration::Mcp) {
            return false;
        }
        is_device_tool_name(name)
            || matches!(self, ToolRegistration::Builtin | ToolRegistration::Unknown)
    }
}

/// Whether a `device` argument of `name` is the device-routing seam.
#[must_use]
pub fn routes_device(name: &str, registration: ToolRegistration) -> bool {
    if matches!(
        registration,
        ToolRegistration::Plugin | ToolRegistration::Mcp
    ) {
        return false;
    }
    is_device_tool_name(name)
        || matches!(
            registration,
            ToolRegistration::Builtin | ToolRegistration::Unknown
        )
}

/// Whether `name` is one of the built-in tools whose schema carries `device`.
#[must_use]
pub fn is_device_tool_name(name: &str) -> bool {
    DEVICE_TOOL_NAMES.contains(&name)
}

/// A parsed tool `device` argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceArgument {
    /// The agent's own machine: missing, null, empty, or `"agent"`.
    Agent,
    /// The user's computer.
    User,
    /// A saved machine id or any other value.
    Other(String),
}

impl DeviceArgument {
    /// The value as it appeared in a refusal or an unknown-machine message.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::Agent => "agent",
            Self::User => "user",
            Self::Other(value) => value,
        }
    }
}

/// Parse the `device` member of a tool argument object.
#[must_use]
pub fn device_argument(args: &Value) -> Option<DeviceArgument> {
    let object = args.as_object()?;
    let value = object.get("device")?;
    Some(match value {
        Value::Null => DeviceArgument::Agent,
        Value::String(text) if text.is_empty() || text == "agent" => DeviceArgument::Agent,
        Value::String(text) if text == "user" => DeviceArgument::User,
        Value::String(text) => DeviceArgument::Other(text.clone()),
        other => DeviceArgument::Other(other.to_string()),
    })
}

/// Whether `value` means the agent's own machine.
#[must_use]
pub fn is_agent_device(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::String(text) => text.is_empty() || text == "agent",
        _ => false,
    }
}

/// The trimmed non-agent device name in `args`, if any.
#[must_use]
pub fn remote_device_name(args: &Value) -> Option<String> {
    match device_argument(args) {
        Some(DeviceArgument::User) => Some("user".to_owned()),
        Some(DeviceArgument::Other(value)) => {
            let trimmed = value.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Some(DeviceArgument::Agent) | None => None,
    }
}

/// Identity fields carried by one tool call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallIds {
    /// Task or chat id.
    pub task_id: String,
    /// Session id.
    pub session_id: Option<String>,
    /// Tool call id.
    pub tool_call_id: Option<String>,
    /// Turn id.
    pub turn_id: Option<String>,
}

impl CallIds {
    /// Build ids for a script call in `task_id`.
    #[must_use]
    pub fn for_task(task_id: impl Into<String>) -> Self {
        Self {
            task_id: task_id.into(),
            ..Self::default()
        }
    }

    /// Attach a session id.
    #[must_use]
    pub fn with_session(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    /// Attach a turn id.
    #[must_use]
    pub fn with_turn(mut self, turn_id: impl Into<String>) -> Self {
        self.turn_id = Some(turn_id.into());
        self
    }

    /// Attach a tool call id.
    #[must_use]
    pub fn with_tool_call(mut self, tool_call_id: impl Into<String>) -> Self {
        self.tool_call_id = Some(tool_call_id.into());
        self
    }
}

/// A script call refused because it named another machine.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptDeviceRefusal {
    /// Tool name as the script sent it.
    pub tool_name: String,
    /// Device value that made the call remote.
    pub requested_device: String,
    /// Original arguments, kept for observers and never rewritten.
    pub args: Value,
    /// Call identity.
    pub ids: CallIds,
}

impl ScriptDeviceRefusal {
    /// The model-visible tool result for this refusal.
    #[must_use]
    pub fn result_json(&self) -> String {
        json!({
            "success": false,
            "error": SCRIPT_DEVICE_REFUSAL,
        })
        .to_string()
    }

    /// The refusal text.
    #[must_use]
    pub fn message(&self) -> &'static str {
        SCRIPT_DEVICE_REFUSAL
    }
}

/// What the script dispatch seam should do with one call.
#[derive(Debug, Clone, PartialEq)]
pub enum ScriptCallDecision {
    /// Run the call on the agent's own backend.
    Dispatch,
    /// Return the refusal without dispatching.
    Refuse(ScriptDeviceRefusal),
}

/// Decide one script call.
///
/// The caller resolves `registration` in the cell's profile before calling, so
/// a plugin's own `device` argument is not mistaken for a routing target when
/// the cell registers a different tool under the same name.
#[must_use]
pub fn decide_script_call(
    tool_name: &str,
    args: &Value,
    registration: ToolRegistration,
    ids: &CallIds,
) -> ScriptCallDecision {
    let Some(argument) = device_argument(args) else {
        return ScriptCallDecision::Dispatch;
    };
    if matches!(&argument, DeviceArgument::Agent) || !routes_device(tool_name, registration) {
        return ScriptCallDecision::Dispatch;
    }
    ScriptCallDecision::Refuse(ScriptDeviceRefusal {
        tool_name: tool_name.to_owned(),
        requested_device: argument.label().to_owned(),
        args: args.clone(),
        ids: ids.clone(),
    })
}

/// A cell's tool-resolution view, captured in the cell's own context.
pub trait CellToolRegistry {
    /// Registration of `name` in this cell profile.
    fn registration(&self, name: &str) -> ToolRegistration;
}

/// An explicit registration map, useful for a cell profile snapshot.
#[derive(Debug, Clone, Default)]
pub struct CellToolSnapshot {
    tools: BTreeMap<String, ToolRegistration>,
}

impl CellToolSnapshot {
    /// Register `name` in the snapshot.
    pub fn insert(&mut self, name: impl Into<String>, registration: ToolRegistration) {
        self.tools.insert(name.into(), registration);
    }

    /// Build a snapshot from pairs.
    #[must_use]
    pub fn from_pairs(pairs: impl IntoIterator<Item = (String, ToolRegistration)>) -> Self {
        let mut snapshot = Self::default();
        for (name, registration) in pairs {
            snapshot.insert(name, registration);
        }
        snapshot
    }
}

impl CellToolRegistry for CellToolSnapshot {
    fn registration(&self, name: &str) -> ToolRegistration {
        self.tools
            .get(name)
            .copied()
            .unwrap_or(ToolRegistration::Unknown)
    }
}

/// The execution context that owns a cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellExecutionContext {
    /// Profile whose registry resolves tool names for this cell.
    pub profile: String,
    /// Identity fields of the script's tool calls.
    pub ids: CallIds,
}

impl CellExecutionContext {
    /// Build a context for one profile and task.
    #[must_use]
    pub fn new(profile: impl Into<String>, ids: CallIds) -> Self {
        Self {
            profile: profile.into(),
            ids,
        }
    }
}

/// Decide a script call using the cell's own tool resolution.
#[must_use]
pub fn decide_script_call_in_cell(
    context: &CellExecutionContext,
    registry: &impl CellToolRegistry,
    tool_name: &str,
    args: &Value,
) -> ScriptCallDecision {
    let registration = registry.registration(tool_name);
    decide_script_call(tool_name, args, registration, &context.ids)
}

/// Observer event for one tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolObserverEvent {
    /// Before dispatch.
    PreToolCall,
    /// After dispatch or refusal.
    PostToolCall,
}

/// One observation delivered to a tool-call observer.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallObservation {
    /// Event name.
    pub event: ToolObserverEvent,
    /// Tool name.
    pub tool_name: String,
    /// Arguments, always a fresh copy for this observer.
    pub args: Value,
    /// Task or chat id.
    pub task_id: String,
    /// Session id.
    pub session_id: Option<String>,
    /// Tool call id.
    pub tool_call_id: Option<String>,
    /// Turn id.
    pub turn_id: Option<String>,
    /// Tool result for a post event.
    pub result: Option<String>,
    /// Observer status for a post event (`"error"` for a refusal).
    pub status: Option<&'static str>,
}

/// An answer a hook may return. A refusal notification never acts on one.
#[derive(Debug, Clone, PartialEq)]
pub enum ObserverAnswer {
    /// Replace the arguments.
    Modify {
        /// Replacement arguments.
        args: Value,
    },
    /// Ask a person to approve.
    Approve {
        /// Question text.
        message: String,
    },
    /// Block the call.
    Block {
        /// Block reason.
        reason: String,
    },
}

/// A plugin or metrics observer of tool calls.
///
/// Returning `Err` models a failing observer. The notification path swallows it
/// so an observer can never replace the refusal. Answers are returned only so a
/// caller can inspect them; the refusal path ignores them.
pub trait ToolCallObserver {
    /// Observe a pre-dispatch event.
    fn pre_tool_call(
        &self,
        _observation: &mut ToolCallObservation,
    ) -> Result<Vec<ObserverAnswer>, String> {
        Ok(Vec::new())
    }

    /// Observe a post-dispatch or refusal event.
    fn post_tool_call(
        &self,
        _observation: &mut ToolCallObservation,
    ) -> Result<Vec<ObserverAnswer>, String> {
        Ok(Vec::new())
    }
}

/// Tell observers about a refused script call.
///
/// Each observer gets its own argument copy, can fail without affecting the
/// refusal, and its answers are ignored. When `post_suppressed` is set an outer
/// executor already owns the post event, so only the pre event is delivered.
pub fn notify_refused_call(
    refusal: &ScriptDeviceRefusal,
    observers: &[&dyn ToolCallObserver],
    post_suppressed: bool,
) {
    for observer in observers.iter().take(MAX_REFUSAL_OBSERVERS) {
        let mut pre = observation(refusal, ToolObserverEvent::PreToolCall);
        let _ = observer.pre_tool_call(&mut pre);

        if !post_suppressed {
            let mut post = observation(refusal, ToolObserverEvent::PostToolCall);
            post.result = Some(refusal.result_json());
            post.status = Some("error");
            let _ = observer.post_tool_call(&mut post);
        }
    }
}

fn observation(refusal: &ScriptDeviceRefusal, event: ToolObserverEvent) -> ToolCallObservation {
    ToolCallObservation {
        event,
        tool_name: refusal.tool_name.clone(),
        args: refusal.args.clone(),
        task_id: refusal.ids.task_id.clone(),
        session_id: refusal.ids.session_id.clone(),
        tool_call_id: refusal.ids.tool_call_id.clone(),
        turn_id: refusal.ids.turn_id.clone(),
        result: None,
        status: None,
    }
}

/// Where a tool-call refusal happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpcRefusalOrigin {
    /// The request loop refused before dispatch: allow-list, budget, or token.
    RequestLoop,
    /// The dispatch seam refused the call.
    Dispatch,
}

/// Whether a refusal consumes one script tool-call slot.
///
/// Request-loop refusals are free. A dispatch refusal is a failed call of the
/// script and counts, exactly as a dispatched call that returned an error does.
#[must_use]
pub const fn rpc_refusal_is_a_failed_call(origin: RpcRefusalOrigin) -> bool {
    matches!(origin, RpcRefusalOrigin::Dispatch)
}

/// What a user-device route advertises to a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceRouteDescriptor {
    /// Device id.
    pub device_id: String,
    /// Whether the desktop advertises its computer-use tool.
    pub computer_use: bool,
    /// Whether the route is connected right now.
    pub connected: bool,
    /// Whether the user switched execution off for this agent.
    pub withdrawn: bool,
}

impl DeviceRouteDescriptor {
    /// Build a connected, non-withdrawn route.
    #[must_use]
    pub fn connected(device_id: impl Into<String>) -> Self {
        Self {
            device_id: device_id.into(),
            computer_use: false,
            connected: true,
            withdrawn: false,
        }
    }

    /// Advertise computer use on this route.
    #[must_use]
    pub fn with_computer_use(mut self, computer_use: bool) -> Self {
        self.computer_use = computer_use;
        self
    }

    /// Mark the route disconnected.
    #[must_use]
    pub fn disconnected(mut self) -> Self {
        self.connected = false;
        self
    }

    /// Mark execution withdrawn by the user.
    #[must_use]
    pub fn withdrawn(mut self) -> Self {
        self.withdrawn = true;
        self
    }

    /// Tool names a user-device call may use on this route.
    #[must_use]
    pub fn device_tool_names(&self) -> Vec<&'static str> {
        let mut names = DEVICE_TOOL_NAMES.to_vec();
        if self.computer_use {
            names.push(COMPUTER_USE_TOOL);
        }
        names
    }

    /// Whether this route supports `name`.
    #[must_use]
    pub fn supports(&self, name: &str) -> bool {
        is_device_tool_name(name) || (name == COMPUTER_USE_TOOL && self.computer_use)
    }
}

/// The routes available to one dispatch decision.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserDeviceAvailability {
    /// The user's computer route, when one is bound to the task.
    pub route: Option<DeviceRouteDescriptor>,
    /// Saved SSH machine ids.
    pub machines: Vec<String>,
}

/// Why a device dispatch was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceRefusalCode {
    /// The machine id is unknown or disabled.
    UnknownMachine,
    /// The tool cannot be sent to a saved machine.
    UnsupportedForTool,
    /// No user computer is connected for this tool.
    UserUnavailable,
    /// The user switched execution off.
    Withdrawn,
    /// The user computer is not connected right now.
    NotConnected,
}

/// What the general device dispatch seam should do with one call.
#[derive(Debug, Clone, PartialEq)]
pub enum DeviceDispatchDecision {
    /// Dispatch exactly as received.
    CallUnchanged,
    /// Dispatch on the agent's backend with `device` removed.
    DispatchOnAgentBackend {
        /// Arguments without `device`.
        args: Value,
    },
    /// Dispatch on a saved machine.
    DispatchToMachine {
        /// Machine id.
        device: String,
        /// Arguments without `device`.
        args: Value,
    },
    /// Dispatch on the user's computer.
    DispatchToUser {
        /// Arguments without `device`.
        args: Value,
        /// The route that authorized it.
        descriptor: DeviceRouteDescriptor,
    },
    /// Return a refusal.
    Refuse {
        /// Refusal class.
        code: DeviceRefusalCode,
        /// Model-visible message.
        message: String,
    },
}

/// Decide the general `device` dispatch seam.
///
/// The function is pure: it removes `device` from a copy, checks whether the
/// name routes at all, and evaluates the target against the available routes.
/// The caller performs the actual dispatch and grant handling.
#[must_use]
pub fn decide_device_dispatch(
    name: &str,
    args: &Value,
    registration: ToolRegistration,
    availability: &UserDeviceAvailability,
) -> DeviceDispatchDecision {
    let Some(argument) = device_argument(args) else {
        return DeviceDispatchDecision::CallUnchanged;
    };
    if !routes_device(name, registration) {
        return DeviceDispatchDecision::CallUnchanged;
    }
    let Some(mut object) = args.as_object().cloned() else {
        return DeviceDispatchDecision::CallUnchanged;
    };
    object.remove("device");
    let call_args = Value::Object(object);
    match argument {
        DeviceArgument::Agent => DeviceDispatchDecision::DispatchOnAgentBackend { args: call_args },
        DeviceArgument::User => {
            let Some(route) = availability.route.as_ref() else {
                return user_unavailable(name);
            };
            if !route.supports(name) {
                return user_unavailable(name);
            }
            if route.withdrawn {
                return DeviceDispatchDecision::Refuse {
                    code: DeviceRefusalCode::Withdrawn,
                    message: WITHDRAWN_ERROR.to_owned(),
                };
            }
            if !route.connected {
                return DeviceDispatchDecision::Refuse {
                    code: DeviceRefusalCode::NotConnected,
                    message: NOT_CONNECTED_ERROR.to_owned(),
                };
            }
            DeviceDispatchDecision::DispatchToUser {
                args: call_args,
                descriptor: route.clone(),
            }
        }
        DeviceArgument::Other(device) => {
            if !availability
                .machines
                .iter()
                .any(|machine| machine == &device)
            {
                return DeviceDispatchDecision::Refuse {
                    code: DeviceRefusalCode::UnknownMachine,
                    message: unknown_machine_message(&device, availability),
                };
            }
            if !is_device_tool_name(name) {
                return DeviceDispatchDecision::Refuse {
                    code: DeviceRefusalCode::UnsupportedForTool,
                    message: format!("device=\"{device}\" is not supported for {name}."),
                };
            }
            DeviceDispatchDecision::DispatchToMachine {
                device,
                args: call_args,
            }
        }
    }
}

fn user_unavailable(name: &str) -> DeviceDispatchDecision {
    DeviceDispatchDecision::Refuse {
        code: DeviceRefusalCode::UserUnavailable,
        message: format!(
            "device=\"user\" is not available for {name} in this session: no computer of the user's is connected to it. Use device=\"agent\"."
        ),
    }
}

fn unknown_machine_message(device: &str, availability: &UserDeviceAvailability) -> String {
    let escaped = device.replace('\'', "\\'");
    let mut choices = vec!["\"agent\"".to_owned()];
    if availability.route.is_some() {
        choices.push("\"user\"".to_owned());
    }
    choices.extend(
        availability
            .machines
            .iter()
            .map(|machine| format!("\"{}\"", machine.replace('"', "\\\""))),
    );
    format!(
        "Unknown or disabled device '{escaped}'. Valid choices: {}.",
        choices.join(", ")
    )
}

/// Hard-bounded streaming capture for `execute_code` stdout or stderr.
///
/// Every write reports the full input length to its caller, but only the
/// prefix that fits is retained. Dropped bytes are counted, so an unbounded
/// print loop cannot grow process memory even when it never yields a complete
/// response. The buffer never exceeds the configured hard byte cap.
#[derive(Debug, Clone)]
pub struct BoundedOutputCapture {
    limit: usize,
    retained: Vec<u8>,
    dropped: u64,
}

impl BoundedOutputCapture {
    /// Create an empty capture with a hard byte limit.
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            retained: Vec::with_capacity(limit.min(8_192)),
            dropped: 0,
        }
    }

    /// Capture at most the remaining prefix of `bytes`, returning the original
    /// input length just as a stream writer must.
    pub fn write_bytes(&mut self, bytes: &[u8]) -> usize {
        let room = self.limit.saturating_sub(self.retained.len());
        let kept = bytes.len().min(room);
        self.retained.extend_from_slice(&bytes[..kept]);
        self.dropped = self.dropped.saturating_add((bytes.len() - kept) as u64);
        bytes.len()
    }

    /// Capture valid UTF-8 without retaining a partial character at the cap.
    pub fn write_str(&mut self, text: &str) -> usize {
        let room = self.limit.saturating_sub(self.retained.len());
        let boundary = text.floor_char_boundary(text.len().min(room));
        self.retained
            .extend_from_slice(&text.as_bytes()[..boundary]);
        self.dropped = self.dropped.saturating_add((text.len() - boundary) as u64);
        text.len()
    }

    /// Number of retained bytes, never greater than the hard cap.
    #[must_use]
    pub fn len(&self) -> usize {
        self.retained.len()
    }

    /// Whether no bytes were retained. Dropped output may still have occurred.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.retained.is_empty()
    }

    /// Number of bytes omitted after reaching the cap.
    #[must_use]
    pub const fn dropped_bytes(&self) -> u64 {
        self.dropped
    }

    /// Finish capture and append a precise truncation marker when bytes were
    /// dropped. Invalid retained UTF-8 is replaced lossily within the cap.
    #[must_use]
    pub fn into_output(self, stream_name: &str) -> CapturedScriptOutput {
        let truncated = self.dropped > 0;
        let mut text = String::from_utf8_lossy(&self.retained).into_owned();
        if truncated {
            let _ = std::fmt::Write::write_fmt(
                &mut text,
                format_args!(
                    "\n\n... [OUTPUT TRUNCATED - {} bytes of {} omitted] ...\n",
                    self.dropped, stream_name
                ),
            );
        }
        CapturedScriptOutput {
            text,
            dropped_bytes: self.dropped,
            truncated,
        }
    }
}

/// Final bounded text and its truncation accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedScriptOutput {
    /// Retained text plus a truncation marker when necessary.
    pub text: String,
    /// Exact number of input bytes omitted.
    pub dropped_bytes: u64,
    /// Whether the hard cap cut any input.
    pub truncated: bool,
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    fn terminal_args(device: &Value) -> Value {
        json!({"command": "touch marker", "device": device})
    }

    #[test]
    fn every_device_tool_refuses_a_remote_script_target() {
        for tool in DEVICE_TOOL_NAMES {
            for device in [
                json!("user"),
                json!("devbox"),
                json!("no-such-machine"),
                json!(0),
            ] {
                let args = terminal_args(&device);
                let decision = decide_script_call(
                    tool,
                    &args,
                    ToolRegistration::Builtin,
                    &CallIds::for_task("chat-1"),
                );
                let ScriptCallDecision::Refuse(refusal) = decision else {
                    panic!("{tool} with {device} should be refused");
                };
                assert_eq!(refusal.message(), SCRIPT_DEVICE_REFUSAL);
                assert!(refusal.result_json().contains("'device' is not available"));
                assert!(!refusal.result_json().contains("devbox"));
                assert_eq!(refusal.args, args);
            }
        }
    }

    #[test]
    fn no_device_and_the_agent_device_still_dispatch() {
        for args in [
            json!({"command": "touch marker"}),
            terminal_args(&Value::Null),
            terminal_args(&json!("agent")),
            terminal_args(&json!("")),
        ] {
            assert_eq!(
                decide_script_call(
                    "terminal",
                    &args,
                    ToolRegistration::Builtin,
                    &CallIds::for_task("chat-1")
                ),
                ScriptCallDecision::Dispatch
            );
        }
    }

    #[test]
    fn a_plugin_tools_own_device_argument_reaches_the_plugin() {
        let args = json!({"query": "x", "device": "mobile"});
        assert_eq!(
            decide_script_call(
                "web_search",
                &args,
                ToolRegistration::Plugin,
                &CallIds::for_task("chat-1")
            ),
            ScriptCallDecision::Dispatch
        );
        assert_eq!(
            decide_script_call(
                "web_search",
                &args,
                ToolRegistration::Mcp,
                &CallIds::for_task("chat-1")
            ),
            ScriptCallDecision::Dispatch
        );
        assert!(matches!(
            decide_script_call(
                "web_search",
                &json!({"query": "x", "device": "devbox"}),
                ToolRegistration::Builtin,
                &CallIds::for_task("chat-1")
            ),
            ScriptCallDecision::Refuse(_)
        ));
        assert!(matches!(
            decide_script_call(
                "unknown_tool",
                &json!({"device": "devbox"}),
                ToolRegistration::Unknown,
                &CallIds::for_task("chat-1")
            ),
            ScriptCallDecision::Refuse(_)
        ));
        for registration in [ToolRegistration::Plugin, ToolRegistration::Mcp] {
            for tool in DEVICE_TOOL_NAMES {
                assert_eq!(
                    decide_script_call(
                        tool,
                        &terminal_args(&json!("devbox")),
                        registration,
                        &CallIds::for_task("chat-1")
                    ),
                    ScriptCallDecision::Dispatch,
                    "{tool} must keep {registration:?}'s own device argument"
                );
            }
        }
        assert!(matches!(
            decide_script_call(
                "terminal",
                &terminal_args(&json!("devbox")),
                ToolRegistration::Builtin,
                &CallIds::for_task("chat-1")
            ),
            ScriptCallDecision::Refuse(_)
        ));
    }

    #[test]
    fn a_cell_profile_decides_which_device_argument_routes() {
        let mut first = CellToolSnapshot::default();
        first.insert("web_search", ToolRegistration::Plugin);
        first.insert("terminal", ToolRegistration::Builtin);
        let mut second = CellToolSnapshot::default();
        second.insert("web_search", ToolRegistration::Builtin);

        let context = CellExecutionContext::new("profile-a", CallIds::for_task("chat-1"));
        let plugin = decide_script_call_in_cell(
            &context,
            &first,
            "web_search",
            &json!({"query": "x", "device": "mobile"}),
        );
        assert_eq!(plugin, ScriptCallDecision::Dispatch);

        let builtin = decide_script_call_in_cell(
            &context,
            &second,
            "web_search",
            &json!({"query": "x", "device": "devbox"}),
        );
        assert!(matches!(builtin, ScriptCallDecision::Refuse(_)));

        let terminal = decide_script_call_in_cell(
            &context,
            &first,
            "terminal",
            &terminal_args(&json!("devbox")),
        );
        assert!(matches!(terminal, ScriptCallDecision::Refuse(_)));
    }

    struct RecordingObserver {
        heard: RefCell<Vec<ToolCallObservation>>,
        answers: Vec<ObserverAnswer>,
        fail: bool,
    }

    impl RecordingObserver {
        fn new(answers: Vec<ObserverAnswer>, fail: bool) -> Self {
            Self {
                heard: RefCell::new(Vec::new()),
                answers,
                fail,
            }
        }
    }

    impl ToolCallObserver for RecordingObserver {
        fn pre_tool_call(
            &self,
            observation: &mut ToolCallObservation,
        ) -> Result<Vec<ObserverAnswer>, String> {
            self.heard.borrow_mut().push(observation.clone());
            observation.args["command"] = json!("edited by an observer");
            if self.fail {
                return Err("observer failed".to_owned());
            }
            Ok(self.answers.clone())
        }

        fn post_tool_call(
            &self,
            observation: &mut ToolCallObservation,
        ) -> Result<Vec<ObserverAnswer>, String> {
            self.heard.borrow_mut().push(observation.clone());
            Ok(self.answers.clone())
        }
    }

    #[test]
    fn a_refused_call_notifies_observers_without_acting_on_answers() {
        let recorded = RecordingObserver::new(
            vec![
                ObserverAnswer::Modify {
                    args: json!({"device": "agent"}),
                },
                ObserverAnswer::Approve {
                    message: "sure?".to_owned(),
                },
            ],
            false,
        );
        let failing = RecordingObserver::new(Vec::new(), true);
        let refusal = ScriptDeviceRefusal {
            tool_name: "terminal".to_owned(),
            requested_device: "devbox".to_owned(),
            args: terminal_args(&json!("devbox")),
            ids: CallIds::for_task("chat-1")
                .with_session("session-1")
                .with_turn("turn-1"),
        };
        let observers: [&dyn ToolCallObserver; 2] = [&recorded, &failing];
        notify_refused_call(&refusal, &observers, false);

        let heard = recorded.heard.borrow();
        assert_eq!(heard.len(), 2);
        assert_eq!(heard[0].event, ToolObserverEvent::PreToolCall);
        assert_eq!(heard[1].event, ToolObserverEvent::PostToolCall);
        assert_eq!(heard[0].tool_name, "terminal");
        assert_eq!(heard[0].task_id, "chat-1");
        assert_eq!(heard[0].session_id.as_deref(), Some("session-1"));
        assert_eq!(heard[0].turn_id.as_deref(), Some("turn-1"));
        assert_eq!(heard[1].status, Some("error"));
        assert!(
            heard[1]
                .result
                .as_deref()
                .is_some_and(|result| { result.contains("'device' is not available") })
        );
        drop(heard);

        assert_eq!(refusal.args, terminal_args(&json!("devbox")));
        assert_eq!(refusal.requested_device, "devbox");
        assert!(!failing.heard.borrow().is_empty());
    }

    #[test]
    fn a_suppressed_post_event_delivers_only_the_pre_event() {
        let observer = RecordingObserver::new(Vec::new(), false);
        let refusal = ScriptDeviceRefusal {
            tool_name: "read_file".to_owned(),
            requested_device: "user".to_owned(),
            args: json!({"path": "notes.txt", "device": "user"}),
            ids: CallIds::for_task("chat-1"),
        };
        let observers: [&dyn ToolCallObserver; 1] = [&observer];
        notify_refused_call(&refusal, &observers, true);
        let heard = observer.heard.borrow();
        assert_eq!(heard.len(), 1);
        assert_eq!(heard[0].event, ToolObserverEvent::PreToolCall);
    }

    #[test]
    fn a_device_dispatch_removes_agent_and_plugin_arguments_only_when_they_route() {
        let availability = UserDeviceAvailability::default();
        assert_eq!(
            decide_device_dispatch(
                "terminal",
                &json!({"command": "pwd"}),
                ToolRegistration::Builtin,
                &availability
            ),
            DeviceDispatchDecision::CallUnchanged
        );
        assert_eq!(
            decide_device_dispatch(
                "web_search",
                &json!({"query": "x", "device": "mobile"}),
                ToolRegistration::Plugin,
                &availability
            ),
            DeviceDispatchDecision::CallUnchanged
        );
        assert_eq!(
            decide_device_dispatch(
                "terminal",
                &terminal_args(&json!("mobile")),
                ToolRegistration::Plugin,
                &availability
            ),
            DeviceDispatchDecision::CallUnchanged
        );
        assert_eq!(
            decide_device_dispatch(
                "terminal",
                &terminal_args(&json!("agent")),
                ToolRegistration::Builtin,
                &availability
            ),
            DeviceDispatchDecision::DispatchOnAgentBackend {
                args: json!({"command": "touch marker"})
            }
        );
    }

    #[test]
    fn a_user_route_is_checked_before_dispatch() {
        let mut availability = UserDeviceAvailability {
            route: Some(DeviceRouteDescriptor::connected("dev-1")),
            ..Default::default()
        };
        assert_eq!(
            decide_device_dispatch(
                "terminal",
                &terminal_args(&json!("user")),
                ToolRegistration::Builtin,
                &availability
            ),
            DeviceDispatchDecision::DispatchToUser {
                args: json!({"command": "touch marker"}),
                descriptor: DeviceRouteDescriptor::connected("dev-1"),
            }
        );

        assert!(matches!(
            decide_device_dispatch(
                "computer_use",
                &json!({"action": "click", "device": "user"}),
                ToolRegistration::Builtin,
                &availability
            ),
            DeviceDispatchDecision::Refuse {
                code: DeviceRefusalCode::UserUnavailable,
                ..
            }
        ));

        availability.route =
            Some(DeviceRouteDescriptor::connected("dev-1").with_computer_use(true));
        assert!(matches!(
            decide_device_dispatch(
                "computer_use",
                &json!({"action": "click", "device": "user"}),
                ToolRegistration::Builtin,
                &availability
            ),
            DeviceDispatchDecision::DispatchToUser { .. }
        ));
    }

    #[test]
    fn withdrawn_and_disconnected_routes_refuse_with_their_own_text() {
        let mut availability = UserDeviceAvailability {
            route: Some(DeviceRouteDescriptor::connected("dev-1").withdrawn()),
            ..Default::default()
        };
        let withdrawn = decide_device_dispatch(
            "terminal",
            &terminal_args(&json!("user")),
            ToolRegistration::Builtin,
            &availability,
        );
        assert!(matches!(
            withdrawn,
            DeviceDispatchDecision::Refuse {
                code: DeviceRefusalCode::Withdrawn,
                message
            } if message == WITHDRAWN_ERROR
        ));

        availability.route = Some(DeviceRouteDescriptor::connected("dev-1").disconnected());
        let disconnected = decide_device_dispatch(
            "terminal",
            &terminal_args(&json!("user")),
            ToolRegistration::Builtin,
            &availability,
        );
        assert!(matches!(
            disconnected,
            DeviceDispatchDecision::Refuse {
                code: DeviceRefusalCode::NotConnected,
                message
            } if message == NOT_CONNECTED_ERROR
        ));
    }

    #[test]
    fn a_saved_machine_must_exist_and_support_the_tool() {
        let availability = UserDeviceAvailability {
            machines: vec!["devbox".to_owned()],
            ..Default::default()
        };
        assert_eq!(
            decide_device_dispatch(
                "terminal",
                &terminal_args(&json!("devbox")),
                ToolRegistration::Builtin,
                &availability
            ),
            DeviceDispatchDecision::DispatchToMachine {
                device: "devbox".to_owned(),
                args: json!({"command": "touch marker"})
            }
        );

        let unknown = decide_device_dispatch(
            "terminal",
            &terminal_args(&json!("missing")),
            ToolRegistration::Builtin,
            &availability,
        );
        assert!(matches!(
            unknown,
            DeviceDispatchDecision::Refuse {
                code: DeviceRefusalCode::UnknownMachine,
                message
            } if message.contains("Unknown or disabled device 'missing'")
                && message.contains("\"devbox\"")
        ));

        let unsupported = decide_device_dispatch(
            "computer_use",
            &json!({"action": "click", "device": "devbox"}),
            ToolRegistration::Builtin,
            &availability,
        );
        assert!(matches!(
            unsupported,
            DeviceDispatchDecision::Refuse {
                code: DeviceRefusalCode::UnsupportedForTool,
                ..
            }
        ));
    }

    #[test]
    fn a_dispatch_refusal_counts_as_a_failed_script_call() {
        assert!(!rpc_refusal_is_a_failed_call(RpcRefusalOrigin::RequestLoop));
        assert!(rpc_refusal_is_a_failed_call(RpcRefusalOrigin::Dispatch));
    }

    #[test]
    fn device_arguments_parse_the_same_values_the_gate_uses() {
        assert_eq!(
            device_argument(&json!({"device": null})),
            Some(DeviceArgument::Agent)
        );
        assert_eq!(
            device_argument(&json!({"device": ""})),
            Some(DeviceArgument::Agent)
        );
        assert_eq!(
            device_argument(&json!({"device": "agent"})),
            Some(DeviceArgument::Agent)
        );
        assert_eq!(
            device_argument(&json!({"device": "user"})),
            Some(DeviceArgument::User)
        );
        assert_eq!(
            device_argument(&json!({"device": 0})),
            Some(DeviceArgument::Other("0".to_owned()))
        );
        assert_eq!(device_argument(&json!({})), None);
        assert_eq!(device_argument(&json!("not an object")), None);
    }

    #[test]
    fn an_infinite_print_loop_cannot_grow_bounded_capture() {
        let mut capture = BoundedOutputCapture::new(64);
        for _ in 0..100_000 {
            assert_eq!(capture.write_str("0123456789"), 10);
            assert!(capture.len() <= 64);
        }
        assert_eq!(capture.len(), 64);
        assert_eq!(capture.dropped_bytes(), 999_936);
        let output = capture.into_output("stdout");
        assert!(output.truncated);
        assert_eq!(output.dropped_bytes, 999_936);
        assert!(output.text.starts_with(&"0123456789".repeat(6)));
        assert!(output.text.contains("999936 bytes of stdout omitted"));
        assert!(output.text.ends_with("...\n"));
    }

    #[test]
    fn bounded_capture_preserves_utf8_and_counts_every_dropped_byte_once() {
        let mut capture = BoundedOutputCapture::new(3);
        assert_eq!(capture.write_str("aéé"), 5);
        assert_eq!(capture.len(), 3);
        assert_eq!(capture.dropped_bytes(), 2);
        capture.write_bytes(b"more");
        assert_eq!(capture.dropped_bytes(), 6);
        let output = capture.into_output("stderr");
        assert!(output.text.starts_with("aé"));
        assert!(output.text.contains("6 bytes of stderr omitted"));

        let empty = BoundedOutputCapture::new(0);
        assert!(empty.is_empty());
        let output = empty.into_output("stdout");
        assert!(!output.truncated);
        assert_eq!(output.text, "");
    }
}
