//! Hosted plugin objects across reloads, call-scoped plugin approvals, human-typed
//! turn provenance, and exact-head Kanban PR acceptance.
//!
//! A hosted object keeps the services of the load that made it until the last
//! caller lets go. A reload retires that load but does not disable the object;
//! a disabled plugin loses every hosted object except a sandbox that may still
//! run a command and a chat transport that is about to disconnect. Approval
//! grants are canonical per plugin and rule, and every question is bound to the
//! one tool call that asked it. Kanban acceptance selects only the newest run of
//! each workflow and trigger, and a failed gate job in a cancelled suite waits
//! for its replacement instead of reporting a failure that never ran.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use sha2::{Digest, Sha256};

/// Prefix of a grant issued by a plugin's own `request_approval`.
pub const PLUGIN_APPROVAL_GRANT_PREFIX: &str = "plugin_approval";
/// Prefix of a grant issued by a plugin `pre_tool_call` rule.
pub const PRE_TOOL_CALL_GRANT_PREFIX: &str = "plugin_rule";
/// The client name the interactive CLI announces.
pub const CLI_CLIENT_NAME: &str = "hermes-cli";
/// The client kind the interactive CLI announces.
pub const CLI_CLIENT_KIND: &str = "cli";
/// Maximum characters accepted in an announced client name.
pub const MAX_CLIENT_NAME_CHARS: usize = 64;
/// Maximum characters accepted in an announced client kind.
pub const MAX_CLIENT_KIND_CHARS: usize = 32;
/// Maximum characters accepted in an announced client version.
pub const MAX_CLIENT_VERSION_CHARS: usize = 64;

// ---------------------------------------------------------------------------
// Hosted plugin objects and loads
// ---------------------------------------------------------------------------

/// Identity of one load of one plugin.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PluginLoadKey {
    /// Canonical plugin key.
    pub plugin: String,
    /// Monotonic load number assigned by the host.
    pub load: u64,
}

impl PluginLoadKey {
    /// Build a load identity.
    #[must_use]
    pub fn new(plugin: impl Into<String>, load: u64) -> Self {
        Self {
            plugin: plugin.into(),
            load,
        }
    }
}

/// Hosted object identity assigned by the plugin host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostedObjectId(pub u64);

impl HostedObjectId {
    /// The raw host reference number.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The provider contract a hosted object implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HostedObjectKind {
    /// A terminal sandbox provider.
    Sandbox,
    /// A connected chat platform transport or adapter.
    PlatformTransport,
    /// A context engine.
    ContextEngine,
    /// A memory provider.
    MemoryProvider,
    /// An `@reference` provider. It does not outlive an unload.
    ReferenceProvider,
    /// A secret source. It does not outlive an unload.
    SecretSource,
    /// Any other hosted provider object.
    Other,
}

impl HostedObjectKind {
    /// Whether Hermes may still use this object after its plugin unloads.
    ///
    /// Reference providers and secret sources are dropped at unload: a table
    /// that kept them would go on answering references for a disabled plugin.
    #[must_use]
    pub const fn outlives_unload(self) -> bool {
        matches!(
            self,
            Self::Sandbox | Self::PlatformTransport | Self::ContextEngine | Self::MemoryProvider
        )
    }

    /// Whether this object may stay callable after its plugin is disabled.
    ///
    /// Only a sandbox whose command may still run and a transport that is
    /// about to disconnect are kept. Everything else stops answering at once.
    #[must_use]
    pub const fn survives_disabled(self) -> bool {
        matches!(self, Self::Sandbox | Self::PlatformTransport)
    }

    /// Stable identifier used in receipts and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sandbox => "sandbox",
            Self::PlatformTransport => "platform_transport",
            Self::ContextEngine => "context_engine",
            Self::MemoryProvider => "memory_provider",
            Self::ReferenceProvider => "reference_provider",
            Self::SecretSource => "secret_source",
            Self::Other => "object",
        }
    }
}

/// Why a hosted object could not be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostedObjectError {
    /// Hermes let go of the object, or its load ended.
    Released,
    /// The plugin is disabled or removed and this object may not answer.
    PluginDisabled,
    /// The plugin host process is gone.
    HostUnavailable,
}

impl fmt::Display for HostedObjectError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Released => formatter.write_str(
                "plugin host object was released: its plugin was disabled, removed or replaced",
            ),
            Self::PluginDisabled => {
                formatter.write_str("the plugin behind this object is disabled")
            }
            Self::HostUnavailable => formatter.write_str("the plugin host is not running"),
        }
    }
}

impl Error for HostedObjectError {}

/// Receipt from unloading one plugin load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnloadReceipt {
    /// Whether an object Hermes still holds keeps the unloaded load's services.
    pub held: bool,
}

/// Receipt from disabling a plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisableReceipt {
    /// Whether objects may retain the unloaded load's services for a while.
    pub held: bool,
    /// Number of hosted objects dropped immediately.
    pub dropped_objects: usize,
}

/// How Hermes lets go of a hosted object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectRelease {
    /// The proxy was garbage-collected.
    Collected,
    /// Hermes is done with the object, though someone may call it until unload.
    LetGo,
}

/// Receipt from releasing one hosted object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseReceipt {
    /// The unloaded load whose services ended when the last holder let go.
    pub load_ended: Option<PluginLoadKey>,
}

#[derive(Debug)]
struct HostedObject {
    plugin: String,
    owner_load: Option<u64>,
    service_load: Option<PluginLoadKey>,
    kind: HostedObjectKind,
}

/// Hosted object ownership and load-service lifetime.
///
/// The registry mirrors the plugin host's parent side: object proxies may
/// outlive a reload, their injected services stay alive until the last owner
/// lets go, and a disabled plugin is swept down to its sandbox and transport.
#[derive(Debug)]
pub struct HostedObjectRegistry {
    alive: bool,
    reloading: bool,
    current_loads: BTreeMap<String, u64>,
    retired_loads: BTreeSet<PluginLoadKey>,
    ended_loads: BTreeSet<PluginLoadKey>,
    objects: BTreeMap<HostedObjectId, HostedObject>,
    next_object_id: u64,
}

impl Default for HostedObjectRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl HostedObjectRegistry {
    /// Build an empty registry for a live host.
    #[must_use]
    pub fn new() -> Self {
        Self {
            alive: true,
            reloading: false,
            current_loads: BTreeMap::new(),
            retired_loads: BTreeSet::new(),
            ended_loads: BTreeSet::new(),
            objects: BTreeMap::new(),
            next_object_id: 1,
        }
    }

    /// Mark a plugin load current, retiring the load it replaces.
    pub fn register_load(&mut self, plugin: impl Into<String>, load: u64) {
        let plugin = plugin.into();
        let previous = self.current_loads.insert(plugin.clone(), load);
        self.ended_loads
            .retain(|key| key.plugin != plugin || key.load != load);
        if let Some(previous) = previous
            && previous != load
        {
            self.retire_load(&PluginLoadKey::new(plugin, previous));
        }
    }

    /// Whether a load or unload pass is running.
    #[must_use]
    pub const fn is_reloading(&self) -> bool {
        self.reloading
    }

    /// Begin one load or unload pass.
    pub fn begin_reload(&mut self) {
        self.reloading = true;
    }

    /// Finish one load or unload pass.
    pub fn finish_reload(&mut self) {
        self.reloading = false;
    }

    /// The load currently serving `plugin`, if any.
    #[must_use]
    pub fn current_load(&self, plugin: &str) -> Option<u64> {
        self.current_loads.get(plugin).copied()
    }

    /// Host one object for a load and return its reference.
    ///
    /// The load must still be current or retained as an unloaded load with
    /// held objects; a load that already ended cannot mint new references.
    pub fn host_object(
        &mut self,
        plugin: &str,
        load: u64,
        kind: HostedObjectKind,
    ) -> Result<HostedObjectId, HostedObjectError> {
        let key = PluginLoadKey::new(plugin, load);
        let current = self.current_loads.get(plugin).copied() == Some(load);
        if !current && !self.retired_loads.contains(&key) {
            return Err(HostedObjectError::Released);
        }
        let id = HostedObjectId(self.next_object_id);
        self.next_object_id = self.next_object_id.saturating_add(1);
        self.objects.insert(
            id,
            HostedObject {
                plugin: plugin.to_owned(),
                owner_load: Some(load),
                service_load: Some(key),
                kind,
            },
        );
        Ok(id)
    }

    /// Use an object if it may still answer.
    ///
    /// A retired object stays callable while its services live: a chat, a
    /// sandbox command, or a context-engine call in flight finishes. Once the
    /// plugin is disabled, only a sandbox and a chat transport may answer.
    pub fn invoke(&self, id: HostedObjectId) -> Result<(), HostedObjectError> {
        if !self.alive {
            return Err(HostedObjectError::HostUnavailable);
        }
        let Some(object) = self.objects.get(&id) else {
            return Err(HostedObjectError::Released);
        };
        if object
            .service_load
            .as_ref()
            .is_some_and(|key| self.ended_loads.contains(key))
        {
            return Err(HostedObjectError::Released);
        }
        let plugin_loaded = self.current_loads.contains_key(&object.plugin);
        if !plugin_loaded && !self.reloading && !object.kind.survives_disabled() {
            return Err(HostedObjectError::PluginDisabled);
        }
        Ok(())
    }

    /// Whether the object has outlived the load that handed it out.
    #[must_use]
    pub fn is_retired(&self, id: HostedObjectId) -> bool {
        if !self.alive {
            return true;
        }
        let Some(object) = self.objects.get(&id) else {
            return false;
        };
        let Some(load) = object.owner_load else {
            return false;
        };
        self.current_loads.get(&object.plugin).copied() != Some(load) && !self.reloading
    }

    /// Whether the load's injected services are still live for this object.
    #[must_use]
    pub fn services_available(&self, id: HostedObjectId) -> bool {
        self.objects.get(&id).is_some_and(|object| {
            object
                .service_load
                .as_ref()
                .is_some_and(|key| !self.ended_loads.contains(key))
        })
    }

    /// The kind of an object, if Hermes still holds it.
    #[must_use]
    pub fn object_kind(&self, id: HostedObjectId) -> Option<HostedObjectKind> {
        self.objects.get(&id).map(|object| object.kind)
    }

    /// Retained loads whose objects Hermes still holds.
    #[must_use]
    pub fn held_loads(&self) -> BTreeSet<PluginLoadKey> {
        self.retired_loads.clone()
    }

    /// Whether a load's services have ended.
    #[must_use]
    pub fn load_ended(&self, key: &PluginLoadKey) -> bool {
        self.ended_loads.contains(key)
    }

    /// Unload a plugin's current load.
    ///
    /// Provider objects Hermes still owns keep the load's services alive.
    /// Reference providers, secret sources, plain callables, and objects whose
    /// caller already let go are dropped at once.
    pub fn unload(&mut self, plugin: &str) -> UnloadReceipt {
        let Some(load) = self.current_loads.remove(plugin) else {
            return UnloadReceipt { held: false };
        };
        let key = PluginLoadKey::new(plugin, load);
        self.objects.retain(|_, object| {
            !(object.plugin == plugin
                && (object.owner_load.is_none() || !object.kind.outlives_unload()))
        });
        let held = self.objects.values().any(|object| {
            object.plugin == plugin
                && object.owner_load == Some(load)
                && object.kind.outlives_unload()
        });
        if held {
            self.retired_loads.insert(key);
        } else {
            self.end_load(&key);
        }
        UnloadReceipt { held }
    }

    /// Disable a plugin and immediately stop its hosted objects answering.
    ///
    /// A sandbox and a chat transport are retained until they are released;
    /// every other object is dropped now.
    pub fn disable(&mut self, plugin: &str) -> DisableReceipt {
        let receipt = self.unload(plugin);
        let dropped_objects = self.drop_stopped();
        DisableReceipt {
            held: receipt.held,
            dropped_objects,
        }
    }

    /// Drop the objects of plugins that did not come back after an unload.
    ///
    /// Returns the number of objects removed.
    pub fn drop_stopped(&mut self) -> usize {
        let stopped: BTreeSet<PluginLoadKey> = self
            .retired_loads
            .iter()
            .filter(|key| !self.current_loads.contains_key(&key.plugin))
            .cloned()
            .collect();
        if stopped.is_empty() {
            return 0;
        }
        let before = self.objects.len();
        self.objects.retain(|_, object| {
            let Some(load) = object.owner_load else {
                return true;
            };
            let key = PluginLoadKey::new(object.plugin.clone(), load);
            !stopped.contains(&key) || object.kind.survives_disabled()
        });
        for key in &stopped {
            self.end_load_if_unheld(key);
        }
        before.saturating_sub(self.objects.len())
    }

    /// Release one hosted object proxy.
    pub fn release_object(&mut self, id: HostedObjectId, release: ObjectRelease) -> ReleaseReceipt {
        let Some(object) = self.objects.get(&id) else {
            return ReleaseReceipt { load_ended: None };
        };
        let service_load = object.service_load.clone();
        let plugin = object.plugin.clone();
        let owner_load = object.owner_load;
        let owner_retired = owner_load.is_some_and(|load| {
            self.retired_loads
                .contains(&PluginLoadKey::new(plugin.clone(), load))
        });
        match release {
            ObjectRelease::Collected => {
                self.objects.remove(&id);
            }
            ObjectRelease::LetGo => {
                if owner_retired || owner_load.is_none() {
                    self.objects.remove(&id);
                } else if let Some(object) = self.objects.get_mut(&id) {
                    object.owner_load = None;
                }
            }
        }
        let load_ended = service_load.and_then(|key| self.end_load_if_unheld(&key).then_some(key));
        ReleaseReceipt { load_ended }
    }

    /// Hermes is done with an object but a reply may still be written through it.
    pub fn let_go_of_object(&mut self, id: HostedObjectId) -> ReleaseReceipt {
        self.release_object(id, ObjectRelease::LetGo)
    }

    /// Detach a transport the gateway dropped.
    ///
    /// The transport remains callable until its load unloads, then no longer
    /// keeps that load, and with it that load's services, alive.
    pub fn detach_transport(&mut self, id: HostedObjectId) -> ReleaseReceipt {
        self.let_go_of_object(id)
    }

    /// Mark the plugin host process gone, releasing every reference.
    pub fn shut_down(&mut self) {
        self.alive = false;
        self.objects.clear();
        self.current_loads.clear();
        self.retired_loads.clear();
    }

    fn retire_load(&mut self, key: &PluginLoadKey) {
        let held = self.objects.values().any(|object| {
            object.plugin == key.plugin
                && object.owner_load == Some(key.load)
                && object.kind.outlives_unload()
        });
        if held {
            self.retired_loads.insert(key.clone());
        } else {
            self.end_load(key);
        }
    }

    fn end_load_if_unheld(&mut self, key: &PluginLoadKey) -> bool {
        if !self.retired_loads.contains(key) {
            return false;
        }
        let held = self.objects.values().any(|object| {
            object.plugin == key.plugin
                && object.owner_load == Some(key.load)
                && object.kind.outlives_unload()
        });
        if held {
            return false;
        }
        self.end_load(key);
        true
    }

    fn end_load(&mut self, key: &PluginLoadKey) {
        self.retired_loads.remove(key);
        self.ended_loads.insert(key.clone());
        self.objects
            .retain(|_, object| object.service_load.as_ref() != Some(key));
    }
}

// ---------------------------------------------------------------------------
// Plugin request_approval, scoped grants, and tool-call binding
// ---------------------------------------------------------------------------

/// Answer a human gave to one plugin approval question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalAnswer {
    /// Refuse this question.
    Deny,
    /// Allow this one question.
    Once,
    /// Allow every matching question in this session.
    Session,
    /// Allow every matching question from now on.
    Always,
}

/// Availability of a human approval surface.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApprovalAvailability {
    /// A configuration mode turned approvals off.
    pub approvals_off: bool,
    /// The run is a cron job whose mode approves by itself.
    pub cron_auto_approves: bool,
    /// A person can be asked.
    pub human_surface: bool,
    /// Approval bypass is active, so only a stored grant may allow the action.
    pub bypass_active: bool,
}

impl ApprovalAvailability {
    /// A normal interactive surface.
    #[must_use]
    pub const fn human() -> Self {
        Self {
            approvals_off: false,
            cron_auto_approves: false,
            human_surface: true,
            bypass_active: false,
        }
    }

    /// No surface can answer.
    #[must_use]
    pub const fn no_surface() -> Self {
        Self {
            approvals_off: false,
            cron_auto_approves: false,
            human_surface: false,
            bypass_active: false,
        }
    }
}

/// The question a plugin asks through Hermes' own approval prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalQuestion {
    /// The tool call that asked.
    pub call_id: u64,
    /// The plugin asking.
    pub plugin_id: String,
    /// The action the plugin wants to take.
    pub action: String,
    /// The plugin's reason, shown to the person.
    pub reason: String,
    /// The line every surface shows, naming the plugin and the request.
    pub display_target: String,
    /// The canonical rule the answer covers.
    pub rule: String,
}

/// One `ctx.request_approval` request.
#[derive(Clone, PartialEq, Eq)]
pub struct PluginApprovalRequest {
    /// The plugin asking.
    pub plugin_id: String,
    /// The action the plugin wants to take.
    pub action: String,
    /// Why the plugin asks.
    pub reason: String,
    /// A stable rule name chosen by the plugin; absent derives one from action and reason.
    pub rule_key: Option<String>,
    /// The session that may receive a session grant.
    pub session_key: String,
    /// Whether the caller is on a running event loop that must stay free.
    pub on_event_loop: bool,
}

impl fmt::Debug for PluginApprovalRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PluginApprovalRequest")
            .field("plugin_id", &self.plugin_id)
            .field("action", &self.action)
            .field("reason", &self.reason)
            .field("rule_key", &self.rule_key)
            .field("session_key", &"<redacted>")
            .field("on_event_loop", &self.on_event_loop)
            .finish()
    }
}

impl PluginApprovalRequest {
    /// Build a request with an explicit rule.
    #[must_use]
    pub fn new(
        plugin_id: impl Into<String>,
        action: impl Into<String>,
        reason: impl Into<String>,
        session_key: impl Into<String>,
    ) -> Self {
        Self {
            plugin_id: plugin_id.into(),
            action: action.into(),
            reason: reason.into(),
            rule_key: None,
            session_key: session_key.into(),
            on_event_loop: false,
        }
    }

    /// Name the rule a session or always answer covers.
    #[must_use]
    pub fn with_rule_key(mut self, rule_key: impl Into<String>) -> Self {
        self.rule_key = Some(rule_key.into());
        self
    }

    /// Mark a call made on a running event loop.
    #[must_use]
    pub const fn on_event_loop(mut self, on_event_loop: bool) -> Self {
        self.on_event_loop = on_event_loop;
        self
    }
}

/// Result of one plugin approval request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalOutcome {
    /// Whether a person allowed this request.
    pub approved: bool,
    /// Whether a question was shown.
    pub asked: bool,
    /// The canonical grant the question covered.
    pub grant: String,
    /// How the requesting call stood while the question was open.
    pub call_state: ApprovalCallState,
}

/// How the requesting call stood while its approval question was open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalCallState {
    /// The call was still running.
    Running,
    /// The call ended while the question was open.
    Ended,
    /// The call was interrupted while the question was open.
    Interrupted,
}

/// Session and always grants for plugin `request_approval`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct PluginApprovalGrants {
    by_session: BTreeMap<String, BTreeSet<String>>,
    always: BTreeSet<String>,
}

impl fmt::Debug for PluginApprovalGrants {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PluginApprovalGrants")
            .field("by_session", &"<redacted>")
            .field("sessions", &self.by_session.len())
            .field(
                "session_grants",
                &self.by_session.values().map(BTreeSet::len).sum::<usize>(),
            )
            .field("always", &self.always)
            .finish()
    }
}

impl PluginApprovalGrants {
    /// Grant one canonical key to one session.
    pub fn grant_session(&mut self, session_key: impl Into<String>, grant: impl Into<String>) {
        self.by_session
            .entry(session_key.into())
            .or_default()
            .insert(grant.into());
    }

    /// Grant one canonical key everywhere.
    pub fn grant_always(&mut self, grant: impl Into<String>) {
        self.always.insert(grant.into());
    }

    /// Whether a session or always answer covers `grant`.
    #[must_use]
    pub fn is_approved(&self, session_key: &str, grant: &str) -> bool {
        self.always.contains(grant)
            || self
                .by_session
                .get(session_key)
                .is_some_and(|grants| grants.contains(grant))
    }

    /// Forget every session grant for `session_key`.
    pub fn clear_session(&mut self, session_key: &str) {
        self.by_session.remove(session_key);
    }
}

/// The one tool call a plugin question belongs to.
///
/// Contexts copied from the dispatch share this binding, so a question asked
/// from a worker thread still knows the call it serves. A question whose call
/// ends cannot allow a later action, and a launch that would start work after
/// such a question is refused.
#[derive(Debug, Clone)]
pub struct ToolCallBinding {
    state: Arc<ToolCallState>,
}

#[derive(Debug)]
struct ToolCallState {
    id: u64,
    ended: AtomicBool,
    interrupted: AtomicBool,
    question_dropped: AtomicBool,
    automated_surface: AtomicBool,
}

impl ToolCallBinding {
    /// Bind a new call identity.
    #[must_use]
    pub fn new(id: u64) -> Self {
        Self {
            state: Arc::new(ToolCallState {
                id,
                ended: AtomicBool::new(false),
                interrupted: AtomicBool::new(false),
                question_dropped: AtomicBool::new(false),
                automated_surface: AtomicBool::new(false),
            }),
        }
    }

    /// The call identity.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.state.id
    }

    /// Mark the dispatch returned.
    pub fn finish(&self) {
        self.state.ended.store(true, Ordering::Release);
    }

    /// Whether the dispatch returned.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.state.ended.load(Ordering::Acquire)
    }

    /// Set or clear this call's stop flag.
    pub fn set_interrupted(&self, interrupted: bool) {
        self.state.interrupted.store(interrupted, Ordering::Release);
    }

    /// Whether this call was stopped.
    #[must_use]
    pub fn is_interrupted(&self) -> bool {
        self.state.interrupted.load(Ordering::Acquire)
    }

    /// Mark the approval surface as automated rather than a person.
    pub fn set_automated_surface(&self, automated: bool) {
        self.state
            .automated_surface
            .store(automated, Ordering::Release);
    }

    /// Whether the approval surface is automated.
    #[must_use]
    pub fn is_automated_surface(&self) -> bool {
        self.state.automated_surface.load(Ordering::Acquire)
    }

    /// Note that a question closed; a call that ended meanwhile drops it.
    pub fn note_question_closed(&self) {
        if self.is_finished() || self.is_interrupted() {
            self.state.question_dropped.store(true, Ordering::Release);
        }
    }

    /// Whether a question outlived its call.
    #[must_use]
    pub fn question_dropped(&self) -> bool {
        self.state.question_dropped.load(Ordering::Acquire)
    }

    /// Refuse a launch after a question outlived the call.
    ///
    /// A sandbox prefix may ask just before it starts a command. If the call
    /// ended while the question was open, the late answer must start nothing.
    pub fn refuse_launch_after_dropped_question(&self) -> Result<(), DroppedQuestionRefusal> {
        if self.question_dropped() && (self.is_finished() || self.is_interrupted()) {
            return Err(DroppedQuestionRefusal);
        }
        Ok(())
    }
}

/// The call ended while a plugin question was open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DroppedQuestionRefusal;

impl fmt::Display for DroppedQuestionRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("the call was stopped while a question was open")
    }
}

impl Error for DroppedQuestionRefusal {}

/// Plugin approval gate with session and always grants.
#[derive(Clone, Default)]
pub struct PluginApprovalGate {
    availability: ApprovalAvailability,
    grants: PluginApprovalGrants,
}

impl fmt::Debug for PluginApprovalGate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PluginApprovalGate")
            .field("availability", &self.availability)
            .field("grants", &self.grants)
            .finish()
    }
}

impl PluginApprovalGate {
    /// Build a gate for one approval surface.
    #[must_use]
    pub fn new(availability: ApprovalAvailability) -> Self {
        Self {
            availability,
            grants: PluginApprovalGrants::default(),
        }
    }

    /// The approval surface.
    #[must_use]
    pub const fn availability(&self) -> ApprovalAvailability {
        self.availability
    }

    /// Replace the approval surface.
    pub fn set_availability(&mut self, availability: ApprovalAvailability) {
        self.availability = availability;
    }

    /// The stored grants.
    #[must_use]
    pub const fn grants(&self) -> &PluginApprovalGrants {
        &self.grants
    }

    /// Mutable access to the stored grants.
    pub fn grants_mut(&mut self) -> &mut PluginApprovalGrants {
        &mut self.grants
    }

    /// Ask for approval for one rule of one plugin, bound to one tool call.
    ///
    /// The approver is called only when a person is present and the request
    /// can be answered. A `Session` or `Always` answer is recorded under the
    /// canonical per-plugin rule. An answer that arrives after the call ended
    /// is refused and grants nothing.
    pub fn request<F>(
        &mut self,
        request: &PluginApprovalRequest,
        call: &ToolCallBinding,
        approver: F,
    ) -> ApprovalOutcome
    where
        F: FnOnce(&ApprovalQuestion) -> ApprovalAnswer,
    {
        let rule = request
            .rule_key
            .clone()
            .unwrap_or_else(|| default_approval_rule(&request.action, &request.reason));
        let grant = approval_grant(&request.plugin_id, &rule);
        let mut outcome = ApprovalOutcome {
            approved: false,
            asked: false,
            grant,
            call_state: approval_call_state(call),
        };
        if outcome.call_state != ApprovalCallState::Running || request.on_event_loop {
            return outcome;
        }
        if self
            .grants
            .is_approved(&request.session_key, &outcome.grant)
        {
            outcome.approved = true;
            return outcome;
        }
        if self.availability.bypass_active {
            return outcome;
        }
        if self.availability.approvals_off
            || self.availability.cron_auto_approves
            || !self.availability.human_surface
            || call.is_automated_surface()
        {
            return outcome;
        }
        outcome.asked = true;
        let question = ApprovalQuestion {
            call_id: call.id(),
            plugin_id: request.plugin_id.clone(),
            action: request.action.clone(),
            reason: request.reason.clone(),
            display_target: format!(
                "{}: {} [{}]",
                request.plugin_id, request.reason, request.action
            ),
            rule,
        };
        let answer = approver(&question);
        call.note_question_closed();
        outcome.call_state = approval_call_state(call);
        if outcome.call_state != ApprovalCallState::Running {
            return outcome;
        }
        match answer {
            ApprovalAnswer::Deny => {}
            ApprovalAnswer::Once => outcome.approved = true,
            ApprovalAnswer::Session => {
                self.grants
                    .grant_session(request.session_key.clone(), outcome.grant.clone());
                outcome.approved = true;
            }
            ApprovalAnswer::Always => {
                self.grants.grant_always(outcome.grant.clone());
                outcome.approved = true;
            }
        }
        outcome
    }
}

/// Capture how a requesting call stood at one moment.
fn approval_call_state(call: &ToolCallBinding) -> ApprovalCallState {
    if call.is_interrupted() {
        ApprovalCallState::Interrupted
    } else if call.is_finished() {
        ApprovalCallState::Ended
    } else {
        ApprovalCallState::Running
    }
}

/// Derive the default rule for a plugin request from its action and reason.
#[must_use]
pub fn default_approval_rule(action: &str, reason: &str) -> String {
    let source = format!("{action}\0{reason}");
    let encoded = hex::encode(Sha256::digest(source.as_bytes()));
    encoded
        .get(..12)
        .map_or_else(|| encoded.clone(), str::to_owned)
}

/// Build the canonical grant for one rule of one plugin.
///
/// The plugin identifier's character count prefixes the key, so a colon in a
/// plugin id or a rule can never make one grant read as another plugin's.
#[must_use]
pub fn approval_grant(plugin_id: &str, rule: &str) -> String {
    format!(
        "{PLUGIN_APPROVAL_GRANT_PREFIX}:{}:{plugin_id}:{rule}",
        plugin_id.chars().count()
    )
}

/// Build the separate grant a `pre_tool_call` rule uses.
///
/// Upstream requires the literal `plugin_rule:{plugin_id}:{rule}` shape for
/// these stored grants. The length-prefixed form belongs only to
/// `request_approval`, so colon-bearing pre-tool-call ids remain unchanged.
#[must_use]
pub fn pre_tool_call_grant(plugin_id: &str, rule: &str) -> String {
    format!("{PRE_TOOL_CALL_GRANT_PREFIX}:{plugin_id}:{rule}")
}

/// Whether a grant key was issued by `request_approval`.
#[must_use]
pub fn is_plugin_approval_grant(grant: &str) -> bool {
    grant.starts_with("plugin_approval:")
}

// ---------------------------------------------------------------------------
// Human-typed CLI and TUI provenance
// ---------------------------------------------------------------------------

/// Why an announced client identity is invalid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientIdentityError {
    /// The name does not match the client-name grammar.
    InvalidName,
    /// The kind is empty or too long.
    InvalidKind,
    /// The version has a character outside printable ASCII without spaces.
    InvalidVersion,
}

impl fmt::Display for ClientIdentityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName => formatter.write_str("client name is not a canonical name"),
            Self::InvalidKind => formatter.write_str("client kind is empty or too long"),
            Self::InvalidVersion => {
                formatter.write_str("client version is not printable ASCII without spaces")
            }
        }
    }
}

impl Error for ClientIdentityError {}

/// A client that announced itself on a gateway connection.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClientIdentity {
    /// Canonical client name.
    pub name: String,
    /// Client kind such as `desktop`, `tui`, `cli`, or a plugin-defined one.
    pub kind: String,
    /// Optional printable version.
    pub version: Option<String>,
}

impl ClientIdentity {
    /// Validate and build an announced identity.
    pub fn new(name: &str, kind: &str, version: Option<&str>) -> Result<Self, ClientIdentityError> {
        if !valid_client_name(name) {
            return Err(ClientIdentityError::InvalidName);
        }
        let kind_chars = kind.chars().count();
        if kind_chars == 0 || kind_chars > MAX_CLIENT_KIND_CHARS {
            return Err(ClientIdentityError::InvalidKind);
        }
        if let Some(version) = version
            && !valid_client_version(version)
        {
            return Err(ClientIdentityError::InvalidVersion);
        }
        Ok(Self {
            name: name.to_owned(),
            kind: kind.to_owned(),
            version: version.map(str::to_owned),
        })
    }

    /// The interactive CLI identity.
    #[must_use]
    pub fn cli() -> Self {
        Self {
            name: CLI_CLIENT_NAME.to_owned(),
            kind: CLI_CLIENT_KIND.to_owned(),
            version: None,
        }
    }

    /// The label a turn line shows: product names for known surfaces, else the
    /// announced name.
    #[must_use]
    pub fn label(&self) -> &str {
        match self.kind.as_str() {
            "desktop" => "Desktop",
            "tui" => "TUI",
            "cli" => "CLI",
            "webapp" => "Webapp",
            "mobile" => "Mobile",
            _ => self.name.as_str(),
        }
    }
}

/// Where one queued prompt came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PromptOrigin {
    automatic: bool,
    typed: bool,
    submitted_at: Option<u64>,
}

impl PromptOrigin {
    /// A prompt a person submitted at the terminal.
    #[must_use]
    pub const fn submitted(submitted_at: Option<u64>) -> Self {
        Self {
            automatic: false,
            typed: true,
            submitted_at,
        }
    }

    /// A prompt the client built by itself. `typed` means a person's command
    /// built it, as a wake-word request or a retried slash prompt does.
    #[must_use]
    pub const fn automatic(typed: bool) -> Self {
        Self {
            automatic: true,
            typed,
            submitted_at: None,
        }
    }

    /// A `/goal` or `/loop` round nobody typed.
    #[must_use]
    pub const fn goal_round() -> Self {
        Self::automatic(false)
    }

    /// A request spoken after the wake word.
    #[must_use]
    pub const fn wake_word_request() -> Self {
        Self::automatic(true)
    }

    /// A slash prompt retried through automatic dispatch.
    #[must_use]
    pub const fn retried_slash_prompt() -> Self {
        Self::automatic(true)
    }

    /// Whether a person asked for this turn.
    #[must_use]
    pub const fn is_typed(self) -> bool {
        self.typed
    }

    /// Whether the client built this prompt rather than receiving it.
    #[must_use]
    pub const fn is_automatic(self) -> bool {
        self.automatic
    }

    /// The submission timestamp preserved for a queued prompt.
    #[must_use]
    pub const fn submitted_at(self) -> Option<u64> {
        self.submitted_at
    }

    /// Whether the wire turn is marked `automatic`: built by the client and
    /// not built by a person's command.
    #[must_use]
    pub const fn wire_automatic(self) -> bool {
        self.automatic && !self.typed
    }

    /// A skill or note queued by this prompt keeps its owner.
    #[must_use]
    pub const fn queued_text(self) -> Self {
        Self {
            automatic: self.automatic,
            typed: self.typed,
            submitted_at: self.submitted_at,
        }
    }
}

/// A prompt queued while a slash command runs keeps the command's provenance.
#[must_use]
pub const fn queued_text(origin: PromptOrigin) -> PromptOrigin {
    origin.queued_text()
}

/// A retried literal slash prompt is still the person's request.
#[must_use]
pub const fn retried_slash_prompt() -> PromptOrigin {
    PromptOrigin::retried_slash_prompt()
}

/// A request spoken after the wake word is still the person's request.
#[must_use]
pub const fn wake_word_request() -> PromptOrigin {
    PromptOrigin::wake_word_request()
}

/// What a gateway turn is allowed to claim about its author.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnProvenance {
    /// Whether a person asked for the turn.
    pub typed: bool,
    /// Whether the submission carries `automatic: true`.
    pub submit_automatic: bool,
    /// The announced client identity, when the owner can distinguish turns.
    pub client: Option<ClientIdentity>,
    /// Whether the contact counts as having written.
    pub counts_as_presence: bool,
}

/// Parameters prepared for one gateway prompt submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmitPreparation {
    /// Whether to send `automatic: true`.
    pub params_automatic: bool,
    /// Whether to announce the CLI identity ahead of this input.
    pub announce_cli: bool,
}

/// Prepare submission parameters for a prompt on a gateway socket.
///
/// An owner that does not advertise `automatic_turns` is never told the
/// difference: it would name every `/goal` and `/loop` prompt as the person's.
#[must_use]
pub fn prepare_submit(
    origin: PromptOrigin,
    identity_announced: bool,
    automatic_turns_supported: bool,
) -> SubmitPreparation {
    let wire_automatic = origin.wire_automatic();
    SubmitPreparation {
        params_automatic: automatic_turns_supported && wire_automatic,
        announce_cli: automatic_turns_supported && !identity_announced && !wire_automatic,
    }
}

/// Derive a turn's provenance from its prompt and whether the owner supports
/// automatic turns.
#[must_use]
pub fn turn_provenance(origin: PromptOrigin, automatic_turns_supported: bool) -> TurnProvenance {
    let wire_automatic = origin.wire_automatic();
    let submit_automatic = automatic_turns_supported && wire_automatic;
    let client = (automatic_turns_supported && !wire_automatic).then(ClientIdentity::cli);
    TurnProvenance {
        typed: origin.is_typed(),
        submit_automatic,
        counts_as_presence: client.is_some(),
        client,
    }
}

/// Derive provenance for an owner whose `automatic_turns` support is known.
#[must_use]
pub fn cli_turn_provenance(
    origin: PromptOrigin,
    automatic_turns_supported: bool,
) -> TurnProvenance {
    turn_provenance(origin, automatic_turns_supported)
}

fn valid_client_name(name: &str) -> bool {
    let mut characters = name.chars();
    let Some(first) = characters.next() else {
        return false;
    };
    if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
        return false;
    }
    let rest = characters.as_str();
    rest.len() < MAX_CLIENT_NAME_CHARS
        && rest.chars().all(|character| {
            character.is_ascii_lowercase()
                || character.is_ascii_digit()
                || matches!(character, '.' | '_' | '-')
        })
}

fn valid_client_version(version: &str) -> bool {
    let length = version.chars().count();
    length > 0
        && length <= MAX_CLIENT_VERSION_CHARS
        && version
            .chars()
            .all(|character| character.is_ascii_graphic())
}

// ---------------------------------------------------------------------------
// Kanban exact-head acceptance
// ---------------------------------------------------------------------------

/// State of one GitHub check run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CheckStatus {
    /// Queued and not started.
    Queued,
    /// Running.
    InProgress,
    /// Waiting on something else.
    Pending,
    /// Finished; its conclusion is authoritative.
    Completed,
    /// A status this port does not know; treated as not completed.
    Other,
}

/// Conclusion of one GitHub check run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CheckConclusion {
    /// Passed.
    Success,
    /// Failed.
    Failure,
    /// The run errored.
    Error,
    /// Still waiting.
    Pending,
    /// Cancelled.
    Cancelled,
    /// Skipped.
    Skipped,
    /// Neutral.
    Neutral,
    /// Timed out.
    TimedOut,
    /// Action required.
    ActionRequired,
    /// Stale.
    Stale,
    /// Unknown.
    Other,
}

impl CheckConclusion {
    /// Stable identifier used in receipts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Failure => "failure",
            Self::Error => "error",
            Self::Pending => "pending",
            Self::Cancelled => "cancelled",
            Self::Skipped => "skipped",
            Self::Neutral => "neutral",
            Self::TimedOut => "timed_out",
            Self::ActionRequired => "action_required",
            Self::Stale => "stale",
            Self::Other => "other",
        }
    }
}

/// State of a legacy commit status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CommitState {
    /// Passed.
    Success,
    /// Failed.
    Failure,
    /// Errored.
    Error,
    /// Waiting.
    Pending,
    /// Unknown.
    Other,
}

/// One check run on the PR head.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckRun {
    /// GitHub check-run id; creation order breaks replay ties.
    pub id: u64,
    /// Check context or workflow job name.
    pub name: String,
    /// Head commit the run observed.
    pub head_sha: String,
    /// GitHub App that owns the run, if known.
    pub app_id: Option<i64>,
    /// Run status.
    pub status: CheckStatus,
    /// Run conclusion, present once completed.
    pub conclusion: Option<CheckConclusion>,
    /// Check suite id, used to find the workflow and trigger.
    pub suite_id: Option<u64>,
}

/// One legacy commit status on the PR head.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitStatus {
    /// Status id; the newest id is the latest status for a context.
    pub id: u64,
    /// Status context.
    pub context: String,
    /// Current state.
    pub state: CommitState,
}

/// One required context and the optional pinned app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequiredCheck {
    /// Required context name.
    pub context: String,
    /// Required app id; absent or `-1` means any app.
    pub app_id: Option<i64>,
}

impl RequiredCheck {
    /// Build a required context.
    #[must_use]
    pub fn new(context: impl Into<String>, app_id: Option<i64>) -> Self {
        Self {
            context: context.into(),
            app_id,
        }
    }

    /// Whether the app is unpinned.
    #[must_use]
    pub fn is_unpinned(&self) -> bool {
        matches!(self.app_id, None | Some(-1))
    }
}

/// Workflow and trigger that own one check suite.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkflowKey {
    /// GitHub Actions workflow id.
    pub workflow_id: u64,
    /// Trigger that created the run, such as `pull_request` or `workflow_dispatch`.
    pub trigger: String,
}

impl WorkflowKey {
    /// Build a workflow key.
    #[must_use]
    pub fn new(workflow_id: u64, trigger: impl Into<String>) -> Self {
        Self {
            workflow_id,
            trigger: trigger.into(),
        }
    }
}

/// Conclusion of a check suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckSuiteConclusion {
    /// The suite finished green.
    Success,
    /// The suite failed.
    Failure,
    /// The suite was cancelled.
    Cancelled,
    /// Another conclusion.
    Other,
}

/// Acceptance evidence read from GitHub.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AcceptanceInput {
    /// Current PR head SHA.
    pub head_sha: String,
    /// Repository-required contexts.
    pub required: Vec<RequiredCheck>,
    /// Check runs returned for the head.
    pub runs: Vec<CheckRun>,
    /// Legacy statuses returned for the head.
    pub statuses: Vec<CommitStatus>,
    /// Suite conclusions by suite id.
    pub suite_conclusions: BTreeMap<u64, CheckSuiteConclusion>,
    /// Suite-to-workflow ownership. A suite absent here has no known workflow.
    pub suite_workflows: BTreeMap<u64, WorkflowKey>,
}

/// Classification of one acceptance check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceptanceClassification {
    /// The check passed.
    Success,
    /// A check failed.
    Failure,
    /// A replacement has not reported.
    Pending,
    /// Required evidence is absent.
    Missing,
    /// The head changed while evidence was collected.
    Stale,
    /// The check errored or is unreadable.
    Infra,
    /// A required pinned status has no app attribution.
    UnverifiableApp,
}

impl AcceptanceClassification {
    /// Stable identifier used in receipts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Failure => "failure",
            Self::Pending => "pending",
            Self::Missing => "missing",
            Self::Stale => "stale",
            Self::Infra => "infra",
            Self::UnverifiableApp => "unverifiable_app",
        }
    }
}

/// One selected check in an acceptance receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReceiptCheck {
    /// Required context name.
    pub name: String,
    /// Check-run or status id when one was selected.
    pub id: Option<u64>,
    /// Head the evidence observed.
    pub head_sha: String,
    /// Classification.
    pub classification: AcceptanceClassification,
    /// Raw conclusion or state.
    pub conclusion: Option<String>,
    /// Configured app pin for an unverifiable legacy status.
    pub required_app_id: Option<i64>,
}

/// Result of one exact-head acceptance pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceptanceReceipt {
    /// Whether acceptance passed.
    pub ok: bool,
    /// Aggregate classification.
    pub classification: AcceptanceClassification,
    /// Head SHA the receipt judges.
    pub head_sha: String,
    /// Selected checks.
    pub checks: Vec<ReceiptCheck>,
    /// Optional operator detail.
    pub detail: Option<String>,
}

/// Keep the newest run of each workflow and trigger.
///
/// Newest is the highest run id: a run cancelled while queued may carry a later
/// timestamp than the replacement that cancelled it. A run whose workflow is
/// unknown is always kept, keyed by its own id, so two unrelated workflows with
/// one check name never supersede each other.
#[must_use]
pub fn newest_per_workflow(
    runs: &[CheckRun],
    workflows: &BTreeMap<u64, WorkflowKey>,
) -> Vec<CheckRun> {
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    enum SelectionKey {
        Workflow(WorkflowKey),
        Run(u64),
    }

    let mut sorted = runs.to_vec();
    sorted.sort_by_key(|run| run.id);
    let mut newest: BTreeMap<SelectionKey, CheckRun> = BTreeMap::new();
    for run in sorted {
        let key = run
            .suite_id
            .and_then(|suite| workflows.get(&suite))
            .map_or(SelectionKey::Run(run.id), |workflow| {
                SelectionKey::Workflow(workflow.clone())
            });
        newest.insert(key, run);
    }
    let mut selected: Vec<CheckRun> = newest.into_values().collect();
    selected.sort_by_key(|run| run.id);
    selected
}

/// Judge one exact-head acceptance evidence set.
///
/// A required context selects each app's newest run of each workflow and
/// trigger, plus the latest legacy status for an unpinned context. A pinned
/// context with only legacy status evidence is unverifiable. A failure whose
/// check suite concluded cancelled waits for the replacement run.
#[must_use]
pub fn evaluate_acceptance(input: &AcceptanceInput) -> AcceptanceReceipt {
    let mut outcomes = Vec::new();
    let mut checks = Vec::new();
    let mut detail = None;
    let mut required = input.required.clone();
    required
        .sort_by(|left, right| (&left.context, left.app_id).cmp(&(&right.context, right.app_id)));
    for requirement in &required {
        let evaluation = evaluate_requirement(input, requirement);
        outcomes.extend(evaluation.outcomes);
        checks.extend(evaluation.checks);
        if evaluation.detail.is_some() {
            detail = evaluation.detail;
        }
    }
    let classification = aggregate_acceptance(&outcomes);
    AcceptanceReceipt {
        ok: classification == AcceptanceClassification::Success,
        classification,
        head_sha: input.head_sha.clone(),
        checks,
        detail,
    }
}

#[derive(Default)]
struct RequirementEvaluation {
    outcomes: Vec<AcceptanceClassification>,
    checks: Vec<ReceiptCheck>,
    detail: Option<String>,
}

impl RequirementEvaluation {
    fn push(&mut self, check: ReceiptCheck) {
        self.outcomes.push(check.classification);
        self.checks.push(check);
    }
}

fn evaluate_requirement(
    input: &AcceptanceInput,
    requirement: &RequiredCheck,
) -> RequirementEvaluation {
    let matching: Vec<CheckRun> = input
        .runs
        .iter()
        .filter(|run| {
            run.name == requirement.context
                && (requirement.is_unpinned() || run.app_id == requirement.app_id)
        })
        .cloned()
        .collect();
    let latest_status = input
        .statuses
        .iter()
        .filter(|status| status.context == requirement.context)
        .max_by_key(|status| status.id);
    let selected_runs = newest_per_workflow(&matching, &input.suite_workflows);
    let selected_status = requirement.is_unpinned().then_some(latest_status).flatten();
    if selected_runs.is_empty() && selected_status.is_none() {
        return missing_evidence(input, requirement, latest_status);
    }
    let mut evaluation = RequirementEvaluation::default();
    for run in selected_runs {
        evaluation.push(run_receipt(input, requirement, run));
    }
    if let Some(status) = selected_status {
        evaluation.push(status_receipt(input, requirement, status));
    }
    evaluation
}

fn missing_evidence(
    input: &AcceptanceInput,
    requirement: &RequiredCheck,
    latest_status: Option<&CommitStatus>,
) -> RequirementEvaluation {
    let mut evaluation = RequirementEvaluation::default();
    if let Some(status) = latest_status.filter(|_| !requirement.is_unpinned()) {
        evaluation.push(ReceiptCheck {
            name: requirement.context.clone(),
            id: Some(status.id),
            head_sha: input.head_sha.clone(),
            classification: AcceptanceClassification::UnverifiableApp,
            conclusion: Some(commit_state_name(status.state).to_owned()),
            required_app_id: requirement.app_id,
        });
        evaluation.detail = Some(
            "A required context is a commit status without verifiable App attribution.".to_owned(),
        );
    } else {
        evaluation.push(ReceiptCheck {
            name: requirement.context.clone(),
            id: None,
            head_sha: input.head_sha.clone(),
            classification: AcceptanceClassification::Missing,
            conclusion: None,
            required_app_id: requirement.app_id,
        });
    }
    evaluation
}

fn run_receipt(
    input: &AcceptanceInput,
    requirement: &RequiredCheck,
    run: CheckRun,
) -> ReceiptCheck {
    let mut classification = classify_run(&run, &input.head_sha);
    if classification == AcceptanceClassification::Failure
        && run.conclusion == Some(CheckConclusion::Failure)
        && suite_cancelled(&run, &input.suite_conclusions)
    {
        classification = AcceptanceClassification::Pending;
    }
    ReceiptCheck {
        name: requirement.context.clone(),
        id: Some(run.id),
        head_sha: run.head_sha,
        classification,
        conclusion: run
            .conclusion
            .map(CheckConclusion::as_str)
            .map(str::to_owned),
        required_app_id: requirement.app_id,
    }
}

fn status_receipt(
    input: &AcceptanceInput,
    requirement: &RequiredCheck,
    status: &CommitStatus,
) -> ReceiptCheck {
    ReceiptCheck {
        name: requirement.context.clone(),
        id: Some(status.id),
        head_sha: input.head_sha.clone(),
        classification: classify_status(status),
        conclusion: Some(commit_state_name(status.state).to_owned()),
        required_app_id: requirement.app_id,
    }
}

fn aggregate_acceptance(outcomes: &[AcceptanceClassification]) -> AcceptanceClassification {
    let first = outcomes
        .iter()
        .copied()
        .find(|classification| *classification != AcceptanceClassification::Success)
        .unwrap_or(if outcomes.is_empty() {
            AcceptanceClassification::Missing
        } else {
            AcceptanceClassification::Success
        });
    if first == AcceptanceClassification::Pending
        && outcomes.contains(&AcceptanceClassification::Failure)
    {
        AcceptanceClassification::Failure
    } else {
        first
    }
}

fn commit_state_name(state: CommitState) -> &'static str {
    match state {
        CommitState::Success => "success",
        CommitState::Failure => "failure",
        CommitState::Error => "error",
        CommitState::Pending => "pending",
        CommitState::Other => "other",
    }
}

fn classify_run(run: &CheckRun, head_sha: &str) -> AcceptanceClassification {
    if run.head_sha != head_sha {
        return AcceptanceClassification::Stale;
    }
    if run.status != CheckStatus::Completed {
        return AcceptanceClassification::Pending;
    }
    match run.conclusion {
        Some(CheckConclusion::Success) => AcceptanceClassification::Success,
        Some(CheckConclusion::Failure) => AcceptanceClassification::Failure,
        Some(CheckConclusion::Pending) => AcceptanceClassification::Pending,
        None
        | Some(
            CheckConclusion::Error
            | CheckConclusion::Cancelled
            | CheckConclusion::Skipped
            | CheckConclusion::Neutral
            | CheckConclusion::TimedOut
            | CheckConclusion::ActionRequired
            | CheckConclusion::Stale
            | CheckConclusion::Other,
        ) => AcceptanceClassification::Infra,
    }
}

fn classify_status(status: &CommitStatus) -> AcceptanceClassification {
    match status.state {
        CommitState::Success => AcceptanceClassification::Success,
        CommitState::Failure => AcceptanceClassification::Failure,
        CommitState::Error | CommitState::Other => AcceptanceClassification::Infra,
        CommitState::Pending => AcceptanceClassification::Pending,
    }
}

fn suite_cancelled(run: &CheckRun, suites: &BTreeMap<u64, CheckSuiteConclusion>) -> bool {
    run.suite_id
        .and_then(|suite| suites.get(&suite))
        .is_some_and(|conclusion| *conclusion == CheckSuiteConclusion::Cancelled)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const PLUGIN: &str = "sandbox";

    fn registry_with_load() -> (HostedObjectRegistry, u64) {
        let mut registry = HostedObjectRegistry::new();
        registry.register_load(PLUGIN, 1);
        (registry, 1)
    }

    #[test]
    fn a_held_context_engine_survives_a_reload_with_its_services() {
        let (mut registry, first_load) = registry_with_load();
        let engine = registry
            .host_object(PLUGIN, first_load, HostedObjectKind::ContextEngine)
            .unwrap();
        registry.begin_reload();
        assert!(!registry.is_retired(engine));
        registry.register_load(PLUGIN, 2);
        registry.finish_reload();
        assert!(registry.is_retired(engine));
        assert!(registry.invoke(engine).is_ok());
        assert!(registry.services_available(engine));
        assert_eq!(
            registry.held_loads(),
            BTreeSet::from([PluginLoadKey::new(PLUGIN, 1)])
        );
        assert!(!registry.unload(PLUGIN).held);
        assert!(registry.services_available(engine));
        let released = registry.let_go_of_object(engine);
        assert_eq!(released.load_ended, Some(PluginLoadKey::new(PLUGIN, 1)));
        assert!(!registry.services_available(engine));
        assert_eq!(
            registry.invoke(engine).unwrap_err(),
            HostedObjectError::Released
        );
    }

    #[test]
    fn a_disabled_plugin_leaves_only_its_sandbox_and_transport_callable() {
        let (mut registry, load) = registry_with_load();
        let engine = registry
            .host_object(PLUGIN, load, HostedObjectKind::ContextEngine)
            .unwrap();
        let sandbox = registry
            .host_object(PLUGIN, load, HostedObjectKind::Sandbox)
            .unwrap();
        let transport = registry
            .host_object(PLUGIN, load, HostedObjectKind::PlatformTransport)
            .unwrap();
        let receipt = registry.disable(PLUGIN);
        assert!(receipt.held);
        assert_eq!(receipt.dropped_objects, 1);
        assert_eq!(
            registry.invoke(engine).unwrap_err(),
            HostedObjectError::Released
        );
        assert!(registry.invoke(sandbox).is_ok());
        assert!(registry.invoke(transport).is_ok());
        assert!(registry.services_available(sandbox));
        assert!(registry.services_available(transport));
    }

    #[test]
    fn a_transport_the_gateway_dropped_does_not_keep_its_old_load() {
        let (mut registry, first_load) = registry_with_load();
        let transport = registry
            .host_object(PLUGIN, first_load, HostedObjectKind::PlatformTransport)
            .unwrap();
        assert_eq!(registry.detach_transport(transport).load_ended, None);
        assert!(registry.invoke(transport).is_ok());
        registry.register_load(PLUGIN, 2);
        assert!(!registry.services_available(transport));
        assert_eq!(
            registry.invoke(transport).unwrap_err(),
            HostedObjectError::Released
        );

        let (mut registry, first_load) = registry_with_load();
        let transport = registry
            .host_object(PLUGIN, first_load, HostedObjectKind::PlatformTransport)
            .unwrap();
        registry.register_load(PLUGIN, 2);
        assert!(registry.services_available(transport));
        let released = registry.detach_transport(transport);
        assert_eq!(released.load_ended, Some(PluginLoadKey::new(PLUGIN, 1)));
        assert!(!registry.services_available(transport));
        assert_eq!(
            registry.invoke(transport).unwrap_err(),
            HostedObjectError::Released
        );
    }

    #[test]
    fn a_let_go_object_stays_callable_until_its_load_unloads() {
        let (mut registry, load) = registry_with_load();
        let engine = registry
            .host_object(PLUGIN, load, HostedObjectKind::ContextEngine)
            .unwrap();
        let released = registry.let_go_of_object(engine);
        assert_eq!(released.load_ended, None);
        assert!(registry.invoke(engine).is_ok());
        assert!(registry.services_available(engine));
        assert!(!registry.unload(PLUGIN).held);
        assert_eq!(
            registry.invoke(engine).unwrap_err(),
            HostedObjectError::Released
        );
    }

    #[test]
    fn reference_providers_and_secret_sources_do_not_keep_a_load_alive() {
        for kind in [
            HostedObjectKind::ReferenceProvider,
            HostedObjectKind::SecretSource,
            HostedObjectKind::Other,
        ] {
            let mut registry = HostedObjectRegistry::new();
            registry.register_load(PLUGIN, 7);
            let object = registry.host_object(PLUGIN, 7, kind).unwrap();
            assert!(!registry.unload(PLUGIN).held);
            assert!(!registry.services_available(object));
            assert_eq!(
                registry.invoke(object).unwrap_err(),
                HostedObjectError::Released
            );
        }
    }

    #[test]
    fn a_retired_context_engine_stops_answering_once_disabled() {
        let (mut registry, first_load) = registry_with_load();
        let engine = registry
            .host_object(PLUGIN, first_load, HostedObjectKind::ContextEngine)
            .unwrap();
        registry.register_load(PLUGIN, 2);
        assert!(registry.invoke(engine).is_ok());
        registry.unload(PLUGIN);
        assert_eq!(
            registry.invoke(engine).unwrap_err(),
            HostedObjectError::PluginDisabled
        );
        registry.drop_stopped();
        assert_eq!(
            registry.invoke(engine).unwrap_err(),
            HostedObjectError::Released
        );
    }

    #[test]
    fn a_dead_host_releases_every_held_object() {
        let (mut registry, load) = registry_with_load();
        let sandbox = registry
            .host_object(PLUGIN, load, HostedObjectKind::Sandbox)
            .unwrap();
        registry.shut_down();
        assert_eq!(
            registry.invoke(sandbox).unwrap_err(),
            HostedObjectError::HostUnavailable
        );
        assert!(registry.held_loads().is_empty());
    }

    #[test]
    fn approval_grants_are_canonical_per_rule_and_plugin() {
        let work = approval_grant("sandbox", "/work");
        assert_eq!(work, "plugin_approval:7:sandbox:/work");
        assert_ne!(approval_grant("a", "b:c"), approval_grant("a:b", "c"));
        assert_ne!(work, pre_tool_call_grant("sandbox", "/work"));
        assert!(is_plugin_approval_grant(&work));
        assert!(!is_plugin_approval_grant(&pre_tool_call_grant(
            "sandbox", "/work"
        )));
        assert_eq!(
            default_approval_rule("terminal", "make it writable").len(),
            12
        );
    }

    #[test]
    fn approval_debug_output_never_prints_session_keys() {
        const SESSION_KEY: &str = "session-private-sentinel";

        let request =
            PluginApprovalRequest::new(PLUGIN, "terminal", "make it writable", SESSION_KEY);
        let mut gate = PluginApprovalGate::new(ApprovalAvailability::human());
        gate.grants_mut()
            .grant_session(SESSION_KEY, approval_grant(PLUGIN, "/work"));
        let rendered = [
            format!("{request:?}"),
            format!("{:?}", gate.grants()),
            format!("{gate:?}"),
        ];
        assert!(rendered[0].contains("<redacted>"));
        assert!(rendered.iter().all(|debug| !debug.contains(SESSION_KEY)));
    }

    #[test]
    fn a_pre_tool_call_grant_never_answers_request_approval() {
        let mut gate = PluginApprovalGate::new(ApprovalAvailability::human());
        gate.grants_mut()
            .grant_session("session", pre_tool_call_grant(PLUGIN, "/work"));
        let request =
            PluginApprovalRequest::new(PLUGIN, "terminal", "make /work writable", "session")
                .with_rule_key("/work");
        let call = ToolCallBinding::new(10);
        let outcome = gate.request(&request, &call, |_| ApprovalAnswer::Deny);
        assert!(!outcome.approved);
        assert!(outcome.asked);
    }

    #[test]
    fn a_session_grant_covers_one_rule_of_one_plugin() {
        let mut gate = PluginApprovalGate::new(ApprovalAvailability::human());
        let request = PluginApprovalRequest::new("a", "terminal", "make it writable", "session")
            .with_rule_key("b:c");
        let call = ToolCallBinding::new(1);
        let first = gate.request(&request, &call, |_| ApprovalAnswer::Session);
        assert!(first.approved);
        assert!(
            gate.request(&request, &call, |_| ApprovalAnswer::Deny)
                .approved
        );
        let sibling = PluginApprovalRequest::new("a:b", "terminal", "make it writable", "session")
            .with_rule_key("c");
        let asked = std::cell::Cell::new(false);
        let denied = gate.request(&sibling, &call, |_| {
            asked.set(true);
            ApprovalAnswer::Deny
        });
        assert!(!denied.approved);
        assert!(asked.get());
        let other_rule = PluginApprovalRequest::new("a", "terminal", "make it writable", "session")
            .with_rule_key("another");
        assert!(
            !gate
                .request(&other_rule, &call, |_| ApprovalAnswer::Deny)
                .approved
        );
    }

    #[test]
    fn only_a_person_can_allow_a_plugin_request() {
        let request = PluginApprovalRequest::new(PLUGIN, "terminal", "make /work writable", "s");
        let call = ToolCallBinding::new(1);
        for availability in [
            ApprovalAvailability {
                approvals_off: true,
                ..ApprovalAvailability::human()
            },
            ApprovalAvailability {
                cron_auto_approves: true,
                ..ApprovalAvailability::human()
            },
            ApprovalAvailability::no_surface(),
        ] {
            let mut gate = PluginApprovalGate::new(availability);
            let asked = std::cell::Cell::new(false);
            let outcome = gate.request(&request, &call, |_| {
                asked.set(true);
                ApprovalAnswer::Once
            });
            assert!(!outcome.approved && !outcome.asked && !asked.get());
        }
        let mut gate = PluginApprovalGate::new(ApprovalAvailability::human());
        call.set_automated_surface(true);
        let outcome = gate.request(&request, &call, |_| ApprovalAnswer::Once);
        assert!(!outcome.approved && !outcome.asked);
    }

    #[test]
    fn a_request_never_runs_on_an_event_loop_or_after_an_interrupt() {
        let mut gate = PluginApprovalGate::new(ApprovalAvailability::human());
        let mut request = PluginApprovalRequest::new(PLUGIN, "terminal", "make it writable", "s");
        request.on_event_loop = true;
        let call = ToolCallBinding::new(1);
        assert!(
            !gate
                .request(&request, &call, |_| ApprovalAnswer::Once)
                .approved
        );
        request.on_event_loop = false;
        call.set_interrupted(true);
        assert!(
            !gate
                .request(&request, &call, |_| ApprovalAnswer::Once)
                .approved
        );
    }

    #[test]
    fn a_late_yes_after_the_call_ended_grants_nothing() {
        let mut gate = PluginApprovalGate::new(ApprovalAvailability::human());
        let request = PluginApprovalRequest::new(PLUGIN, "terminal", "make it writable", "s")
            .with_rule_key("/work");
        let call = ToolCallBinding::new(9);
        let outcome = gate.request(&request, &call, |_| {
            call.finish();
            ApprovalAnswer::Once
        });
        assert!(
            !outcome.approved && outcome.asked && outcome.call_state == ApprovalCallState::Ended
        );
        assert!(call.question_dropped());
        assert_eq!(
            call.refuse_launch_after_dropped_question().unwrap_err(),
            DroppedQuestionRefusal
        );
        assert!(
            !gate
                .grants()
                .is_approved("s", &approval_grant(PLUGIN, "/work"))
        );
    }

    #[test]
    fn a_late_yes_after_a_stop_grants_nothing() {
        let mut gate = PluginApprovalGate::new(ApprovalAvailability::human());
        let request = PluginApprovalRequest::new(PLUGIN, "terminal", "make it writable", "s");
        let call = ToolCallBinding::new(9);
        let outcome = gate.request(&request, &call, |_| {
            call.set_interrupted(true);
            ApprovalAnswer::Once
        });
        assert!(!outcome.approved && outcome.call_state == ApprovalCallState::Interrupted);
        assert!(call.refuse_launch_after_dropped_question().is_err());
    }

    #[test]
    fn two_calls_keep_their_own_questions() {
        let mut gate = PluginApprovalGate::new(ApprovalAvailability::human());
        let one = ToolCallBinding::new(1);
        let two = ToolCallBinding::new(2);
        let mut seen = Vec::new();
        let first = PluginApprovalRequest::new(PLUGIN, "terminal", "one", "s");
        let second = PluginApprovalRequest::new(PLUGIN, "terminal", "two", "s");
        let outcome_one = gate.request(&first, &one, |question| {
            seen.push((question.call_id, question.reason.clone()));
            ApprovalAnswer::Once
        });
        let outcome_two = gate.request(&second, &two, |question| {
            seen.push((question.call_id, question.reason.clone()));
            ApprovalAnswer::Deny
        });
        assert!(outcome_one.approved && !outcome_two.approved);
        assert_eq!(seen, vec![(1, "one".to_owned()), (2, "two".to_owned())]);
    }

    #[test]
    fn bypass_allows_only_an_already_granted_rule() {
        let availability = ApprovalAvailability {
            bypass_active: true,
            ..ApprovalAvailability::human()
        };
        let mut gate = PluginApprovalGate::new(availability);
        let request = PluginApprovalRequest::new(PLUGIN, "terminal", "make it writable", "s")
            .with_rule_key("/work");
        let call = ToolCallBinding::new(1);
        assert!(
            !gate
                .request(&request, &call, |_| ApprovalAnswer::Once)
                .approved
        );
        gate.grants_mut()
            .grant_always(approval_grant(PLUGIN, "/work"));
        assert!(
            gate.request(&request, &call, |_| ApprovalAnswer::Deny)
                .approved
        );
    }

    #[test]
    fn a_typed_submission_is_named_and_counts_as_presence() {
        let origin = PromptOrigin::submitted(Some(4));
        assert_eq!(
            prepare_submit(origin, false, true),
            SubmitPreparation {
                params_automatic: false,
                announce_cli: true,
            }
        );
        let provenance = turn_provenance(origin, true);
        assert!(provenance.typed && provenance.counts_as_presence);
        assert_eq!(provenance.client, Some(ClientIdentity::cli()));
        assert!(!prepare_submit(origin, true, true).announce_cli);
    }

    #[test]
    fn a_goal_round_is_automatic_and_nobody_wrote() {
        let origin = PromptOrigin::goal_round();
        assert!(origin.wire_automatic());
        assert_eq!(
            prepare_submit(origin, false, true),
            SubmitPreparation {
                params_automatic: true,
                announce_cli: false,
            }
        );
        let provenance = cli_turn_provenance(origin, true);
        assert!(provenance.submit_automatic && !provenance.counts_as_presence);
        assert!(provenance.client.is_none());
    }

    #[test]
    fn a_spoken_wake_word_request_is_the_persons() {
        let origin = wake_word_request();
        assert!(origin.is_typed() && !origin.wire_automatic());
        let provenance = cli_turn_provenance(origin, true);
        assert!(provenance.typed && provenance.counts_as_presence);
        assert_eq!(provenance.client, Some(ClientIdentity::cli()));
    }

    #[test]
    fn a_retried_slash_prompt_and_a_queued_skill_keep_their_owner() {
        let retried = retried_slash_prompt();
        assert!(retried.is_typed() && !retried.wire_automatic());
        let loop_tick = queued_text(PromptOrigin::goal_round());
        assert!(loop_tick.wire_automatic() && !loop_tick.is_typed());
        let typed_slash = queued_text(PromptOrigin::retried_slash_prompt());
        assert!(typed_slash.is_typed() && !typed_slash.wire_automatic());
        let submitted = PromptOrigin::submitted(Some(9));
        assert_eq!(queued_text(submitted).submitted_at(), Some(9));
    }

    #[test]
    fn an_older_owner_is_never_told_the_difference() {
        let automatic = PromptOrigin::goal_round();
        assert_eq!(
            prepare_submit(automatic, false, false),
            SubmitPreparation {
                params_automatic: false,
                announce_cli: false,
            }
        );
        let provenance = cli_turn_provenance(automatic, false);
        assert!(!provenance.submit_automatic && provenance.client.is_none());
        assert!(!provenance.counts_as_presence);
    }

    #[test]
    fn a_client_identity_validates_and_labels_known_surfaces() {
        let cli = ClientIdentity::new("hermes-cli", "cli", Some("1.2.3")).unwrap();
        assert_eq!(cli.label(), "CLI");
        assert_eq!(
            ClientIdentity::new("other-bot", "other", None)
                .unwrap()
                .label(),
            "other-bot"
        );
        assert_eq!(
            ClientIdentity::new("", "cli", None).unwrap_err(),
            ClientIdentityError::InvalidName
        );
        assert_eq!(
            ClientIdentity::new("bot", "", None).unwrap_err(),
            ClientIdentityError::InvalidKind
        );
        assert_eq!(
            ClientIdentity::new("bot", "cli", Some("a b")).unwrap_err(),
            ClientIdentityError::InvalidVersion
        );
    }

    fn run(
        id: u64,
        name: &str,
        conclusion: Option<CheckConclusion>,
        app_id: i64,
        suite_id: u64,
        head_sha: &str,
    ) -> CheckRun {
        CheckRun {
            id,
            name: name.to_owned(),
            head_sha: head_sha.to_owned(),
            app_id: Some(app_id),
            status: if conclusion.is_some() {
                CheckStatus::Completed
            } else {
                CheckStatus::Queued
            },
            conclusion,
            suite_id: Some(suite_id),
        }
    }

    #[test]
    fn only_the_newest_run_of_a_workflow_supersedes_its_cancelled_attempt() {
        let sha = "a".repeat(40);
        let mut workflows = BTreeMap::new();
        workflows.insert(1, WorkflowKey::new(10, "pull_request"));
        workflows.insert(2, WorkflowKey::new(10, "pull_request"));
        let mut input = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![RequiredCheck::new("required", Some(1))],
            runs: vec![
                run(10, "required", Some(CheckConclusion::Cancelled), 1, 1, &sha),
                run(11, "required", Some(CheckConclusion::Success), 1, 2, &sha),
            ],
            suite_workflows: workflows,
            ..AcceptanceInput::default()
        };
        let receipt = evaluate_acceptance(&input);
        assert!(receipt.ok);
        assert_eq!(receipt.checks.len(), 1);
        assert_eq!(receipt.checks[0].id, Some(11));
        input.runs.reverse();
        assert_eq!(
            evaluate_acceptance(&input).classification,
            AcceptanceClassification::Success
        );
    }

    #[test]
    fn a_newer_failure_still_decides() {
        let sha = "a".repeat(40);
        let mut workflows = BTreeMap::new();
        workflows.insert(1, WorkflowKey::new(10, "pull_request"));
        workflows.insert(2, WorkflowKey::new(10, "pull_request"));
        let input = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![RequiredCheck::new("required", Some(1))],
            runs: vec![
                run(10, "required", Some(CheckConclusion::Success), 1, 1, &sha),
                run(11, "required", Some(CheckConclusion::Failure), 1, 2, &sha),
            ],
            suite_workflows: workflows,
            ..AcceptanceInput::default()
        };
        assert_eq!(
            evaluate_acceptance(&input).classification,
            AcceptanceClassification::Failure
        );
    }

    #[test]
    fn a_queued_replacement_without_a_timestamp_is_pending() {
        let sha = "a".repeat(40);
        let mut workflows = BTreeMap::new();
        workflows.insert(1, WorkflowKey::new(10, "pull_request"));
        workflows.insert(2, WorkflowKey::new(10, "pull_request"));
        let input = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![RequiredCheck::new("required", Some(1))],
            runs: vec![
                run(10, "required", Some(CheckConclusion::Success), 1, 1, &sha),
                run(11, "required", None, 1, 2, &sha),
            ],
            suite_workflows: workflows,
            ..AcceptanceInput::default()
        };
        let receipt = evaluate_acceptance(&input);
        assert_eq!(receipt.classification, AcceptanceClassification::Pending);
        assert_eq!(receipt.checks[0].id, Some(11));
    }

    #[test]
    fn an_unpinned_context_keeps_each_apps_newest_run() {
        let sha = "a".repeat(40);
        let mut workflows = BTreeMap::new();
        workflows.insert(1, WorkflowKey::new(10, "pull_request"));
        workflows.insert(2, WorkflowKey::new(20, "pull_request"));
        let input = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![RequiredCheck::new("required", None)],
            runs: vec![
                run(10, "required", Some(CheckConclusion::Failure), 1, 1, &sha),
                run(11, "required", Some(CheckConclusion::Success), 2, 2, &sha),
            ],
            suite_workflows: workflows,
            ..AcceptanceInput::default()
        };
        let receipt = evaluate_acceptance(&input);
        assert_eq!(receipt.classification, AcceptanceClassification::Failure);
        assert_eq!(receipt.checks.len(), 2);
        assert_eq!(receipt.checks[0].id, Some(10));
        assert_eq!(receipt.checks[1].id, Some(11));
    }

    #[test]
    fn two_workflows_of_one_app_do_not_supersede_each_other() {
        let sha = "a".repeat(40);
        let mut workflows = BTreeMap::new();
        workflows.insert(1, WorkflowKey::new(10, "pull_request"));
        workflows.insert(2, WorkflowKey::new(11, "pull_request"));
        let input = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![RequiredCheck::new("required", Some(1))],
            runs: vec![
                run(10, "required", Some(CheckConclusion::Failure), 1, 1, &sha),
                run(11, "required", Some(CheckConclusion::Success), 1, 2, &sha),
            ],
            suite_workflows: workflows,
            ..AcceptanceInput::default()
        };
        let receipt = evaluate_acceptance(&input);
        assert_eq!(receipt.classification, AcceptanceClassification::Failure);
        assert_eq!(receipt.checks.len(), 2);
    }

    #[test]
    fn an_unknown_workflow_never_supersedes_another_run() {
        let sha = "a".repeat(40);
        let input = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![RequiredCheck::new("required", Some(1))],
            runs: vec![
                run(10, "required", Some(CheckConclusion::Failure), 1, 1, &sha),
                run(11, "required", Some(CheckConclusion::Success), 1, 2, &sha),
            ],
            ..AcceptanceInput::default()
        };
        let receipt = evaluate_acceptance(&input);
        assert_eq!(receipt.classification, AcceptanceClassification::Failure);
        assert_eq!(receipt.checks.len(), 2);
    }

    #[test]
    fn a_gate_failure_in_a_cancelled_suite_waits() {
        let sha = "a".repeat(40);
        let mut input = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![RequiredCheck::new("gate", Some(1))],
            runs: vec![run(42, "gate", Some(CheckConclusion::Failure), 1, 7, &sha)],
            ..AcceptanceInput::default()
        };
        input
            .suite_conclusions
            .insert(7, CheckSuiteConclusion::Cancelled);
        let receipt = evaluate_acceptance(&input);
        assert_eq!(receipt.classification, AcceptanceClassification::Pending);
        assert!(!receipt.ok);
        input
            .suite_conclusions
            .insert(7, CheckSuiteConclusion::Failure);
        assert_eq!(
            evaluate_acceptance(&input).classification,
            AcceptanceClassification::Failure
        );
        input.suite_conclusions.clear();
        assert_eq!(
            evaluate_acceptance(&input).classification,
            AcceptanceClassification::Failure
        );
    }

    #[test]
    fn a_real_failure_is_named_ahead_of_a_waiting_check() {
        let sha = "a".repeat(40);
        let input = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![
                RequiredCheck::new("pending", Some(1)),
                RequiredCheck::new("failed", Some(1)),
            ],
            runs: vec![
                run(1, "pending", Some(CheckConclusion::Failure), 1, 1, &sha),
                run(2, "failed", Some(CheckConclusion::Failure), 1, 2, &sha),
            ],
            suite_conclusions: BTreeMap::from([(1, CheckSuiteConclusion::Cancelled)]),
            ..AcceptanceInput::default()
        };
        let receipt = evaluate_acceptance(&input);
        assert_eq!(receipt.classification, AcceptanceClassification::Failure);
    }

    #[test]
    fn stale_and_infra_evidence_cannot_accept_a_card() {
        let sha = "a".repeat(40);
        let stale = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![RequiredCheck::new("required", Some(1))],
            runs: vec![run(
                1,
                "required",
                Some(CheckConclusion::Success),
                1,
                1,
                &"b".repeat(40),
            )],
            ..AcceptanceInput::default()
        };
        assert_eq!(
            evaluate_acceptance(&stale).classification,
            AcceptanceClassification::Stale
        );
        let errored = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![RequiredCheck::new("required", Some(1))],
            runs: vec![run(1, "required", Some(CheckConclusion::Error), 1, 1, &sha)],
            ..AcceptanceInput::default()
        };
        assert_eq!(
            evaluate_acceptance(&errored).classification,
            AcceptanceClassification::Infra
        );
    }

    #[test]
    fn an_unpinned_context_adds_the_latest_legacy_status() {
        let sha = "a".repeat(40);
        let input = AcceptanceInput {
            head_sha: sha.clone(),
            required: vec![RequiredCheck::new("legacy", None)],
            statuses: vec![
                CommitStatus {
                    id: 4,
                    context: "legacy".to_owned(),
                    state: CommitState::Pending,
                },
                CommitStatus {
                    id: 5,
                    context: "legacy".to_owned(),
                    state: CommitState::Success,
                },
            ],
            ..AcceptanceInput::default()
        };
        let receipt = evaluate_acceptance(&input);
        assert!(receipt.ok);
        assert_eq!(receipt.checks[0].id, Some(5));
    }

    #[test]
    fn a_pinned_context_with_only_legacy_status_is_unverifiable() {
        let sha = "a".repeat(40);
        let input = AcceptanceInput {
            head_sha: sha,
            required: vec![RequiredCheck::new("legacy", Some(9))],
            statuses: vec![CommitStatus {
                id: 5,
                context: "legacy".to_owned(),
                state: CommitState::Success,
            }],
            ..AcceptanceInput::default()
        };
        let receipt = evaluate_acceptance(&input);
        assert_eq!(
            receipt.classification,
            AcceptanceClassification::UnverifiableApp
        );
        assert_eq!(receipt.checks[0].required_app_id, Some(9));
        assert!(receipt.detail.is_some());
    }

    #[test]
    fn no_required_evidence_is_missing_not_success() {
        let receipt = evaluate_acceptance(&AcceptanceInput {
            head_sha: "a".repeat(40),
            required: vec![RequiredCheck::new("required", Some(1))],
            ..AcceptanceInput::default()
        });
        assert_eq!(receipt.classification, AcceptanceClassification::Missing);
        assert!(!receipt.ok);
    }
}
