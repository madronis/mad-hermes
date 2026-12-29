//! Replaced sandbox lifecycle, delegation scoping, external-process side requests,
//! gateway peer-wait holds, and `tool_progress_grouping: latest`.
//!
//! A retired sandbox is never closed under an active caller: calls, background
//! jobs, and Python cells hold it by reference, and the last holder closes it
//! after stopping its idle kernels. A routed profile caps its child to tools the
//! profile also has, its disabled toolsets join the child's, and an MCP server
//! never resolves through a built-in toolset of the same bare name. A platform
//! that only accepts a send after the contact writes holds the text without
//! spending attempts or resumes, while `latest` progress replaces only the
//! current tool action and posts a single live message.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Marker a platform puts in a refused send that only the contact's next
/// message lifts.
pub const PEER_WAIT_ERROR: &str = "peer_must_write_first";
/// Prefix a held text gets when it is finally released to the contact.
pub const PEER_WAIT_MARKER: &str = "\u{267b}\u{fe0f} Delayed message \u{2014} it could not be delivered until you wrote again:\n\n";
/// Newest held texts one quiet chat gets when it writes again.
pub const PEER_WAIT_MAX_PER_CHAT: usize = 20;
/// Held texts are dropped after this long even when the chat writes again.
pub const PEER_WAIT_STALE_AFTER: Duration = Duration::from_secs(24 * 60 * 60);
/// Attempts a held text may spend across contact writes.
pub const PEER_WAIT_MAX_ATTEMPTS: u32 = 4;
/// Default tool-progress grouping.
pub const DEFAULT_TOOL_PROGRESS_GROUPING: &str = "accumulate";
/// Tools a delegated child may never receive.
pub const DELEGATE_BLOCKED_TOOLS: &[&str] = &[
    "delegate_task",
    "clarify",
    "memory",
    "send_message",
    "cronjob_manage",
    "desktop_project",
];
/// Toolsets a child gets when neither the parent nor a route names any.
pub const DEFAULT_CHILD_TOOLSETS: &[&str] = &["terminal", "file", "web"];

// ---------------------------------------------------------------------------
// Sandbox replacement lifecycle
// ---------------------------------------------------------------------------

/// Identity of one opened sandbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SandboxId(pub u64);

/// Identity of one container a sandbox may share with its replacement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerId(pub u64);

/// Identity of one Python kernel in a sandbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KernelId(pub u64);

/// Lifecycle of one Python kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelState {
    /// Started and waiting for a cell.
    Idle,
    /// Running a cell and therefore an active sandbox user.
    Running,
    /// Stopped, so the sandbox may close.
    Stopped,
}

/// One caller's hold on a sandbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SandboxUser {
    /// The sandbox this caller holds.
    pub sandbox: SandboxId,
}

/// A sandbox that left the active cache but may still have users.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiredSandbox {
    /// The retired sandbox.
    pub id: SandboxId,
    /// The container its replacement may resume.
    pub container: ContainerId,
}

/// Why a sandbox lifecycle operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxLifecycleError {
    /// No such sandbox.
    UnknownSandbox,
    /// No such container.
    UnknownContainer,
    /// No such kernel.
    UnknownKernel,
    /// The kernel was already stopped.
    KernelStopped,
}

impl fmt::Display for SandboxLifecycleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSandbox => formatter.write_str("unknown sandbox"),
            Self::UnknownContainer => formatter.write_str("unknown container"),
            Self::UnknownKernel => formatter.write_str("unknown kernel"),
            Self::KernelStopped => formatter.write_str("the Python kernel is stopped"),
        }
    }
}

impl Error for SandboxLifecycleError {}

#[derive(Debug)]
struct SandboxRecord {
    container: ContainerId,
    retired: bool,
    users: u32,
    background_jobs: u32,
    kernels: BTreeMap<KernelId, KernelState>,
}

#[derive(Debug)]
struct ContainerRecord {
    sandboxes: u32,
    closed: bool,
}

/// Reference-counted lifecycle of opened, retired, and replaced sandboxes.
///
/// Closing a retired sandbox is deferred until its last call, background job,
/// and running Python cell let go. Idle kernels are stopped before the close,
/// and a container shared with a replacement closes only when both shells are
/// done, so a resumed container is never closed under its new user.
#[derive(Debug)]
pub struct SandboxLifecycle {
    next_sandbox: u64,
    next_container: u64,
    next_kernel: u64,
    sandboxes: BTreeMap<SandboxId, SandboxRecord>,
    containers: BTreeMap<ContainerId, ContainerRecord>,
    active: BTreeMap<String, SandboxId>,
    close_events: Vec<SandboxId>,
    container_close_events: Vec<ContainerId>,
    stopped_kernels: usize,
}

impl Default for SandboxLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl SandboxLifecycle {
    /// Build an empty lifecycle.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_sandbox: 1,
            next_container: 1,
            next_kernel: 1,
            sandboxes: BTreeMap::new(),
            containers: BTreeMap::new(),
            active: BTreeMap::new(),
            close_events: Vec::new(),
            container_close_events: Vec::new(),
            stopped_kernels: 0,
        }
    }

    /// Create a container that a sandbox and its replacement may share.
    pub fn create_container(&mut self) -> ContainerId {
        let container = ContainerId(self.next_container);
        self.next_container = self.next_container.saturating_add(1);
        self.containers.insert(
            container,
            ContainerRecord {
                sandboxes: 0,
                closed: false,
            },
        );
        container
    }

    /// Open a sandbox in a new container and give the caller its first hold.
    pub fn open_sandbox(&mut self, key: &str) -> (SandboxId, SandboxUser) {
        let container = self.create_container();
        self.insert_sandbox(key, container)
    }

    /// Open a sandbox in an existing container and give the caller its first hold.
    pub fn open_sandbox_in(
        &mut self,
        key: &str,
        container: ContainerId,
    ) -> Result<(SandboxId, SandboxUser), SandboxLifecycleError> {
        if self
            .containers
            .get(&container)
            .is_none_or(|record| record.closed)
        {
            return Err(SandboxLifecycleError::UnknownContainer);
        }
        Ok(self.insert_sandbox(key, container))
    }

    /// The sandbox currently cached under `key`.
    #[must_use]
    pub fn active_sandbox(&self, key: &str) -> Option<SandboxId> {
        self.active.get(key).copied()
    }

    /// Take another hold on a sandbox.
    pub fn acquire_user(
        &mut self,
        sandbox: SandboxId,
    ) -> Result<SandboxUser, SandboxLifecycleError> {
        let record = self
            .sandboxes
            .get_mut(&sandbox)
            .ok_or(SandboxLifecycleError::UnknownSandbox)?;
        record.users = record.users.saturating_add(1);
        Ok(SandboxUser { sandbox })
    }

    /// Let go of one hold, closing the sandbox if it is the last user.
    pub fn release_user(&mut self, user: SandboxUser) -> bool {
        let Some(record) = self.sandboxes.get_mut(&user.sandbox) else {
            return false;
        };
        record.users = record.users.saturating_sub(1);
        self.try_close(user.sandbox)
    }

    /// Begin one background job in a sandbox.
    pub fn begin_background_job(
        &mut self,
        sandbox: SandboxId,
    ) -> Result<(), SandboxLifecycleError> {
        let record = self
            .sandboxes
            .get_mut(&sandbox)
            .ok_or(SandboxLifecycleError::UnknownSandbox)?;
        record.background_jobs = record.background_jobs.saturating_add(1);
        Ok(())
    }

    /// Finish one background job, closing a retired sandbox when it was last.
    pub fn finish_background_job(&mut self, sandbox: SandboxId) -> bool {
        let Some(record) = self.sandboxes.get_mut(&sandbox) else {
            return false;
        };
        record.background_jobs = record.background_jobs.saturating_sub(1);
        self.try_close(sandbox)
    }

    /// Attach an idle Python kernel to a sandbox.
    pub fn attach_kernel(&mut self, sandbox: SandboxId) -> Result<KernelId, SandboxLifecycleError> {
        let record = self
            .sandboxes
            .get_mut(&sandbox)
            .ok_or(SandboxLifecycleError::UnknownSandbox)?;
        let kernel = KernelId(self.next_kernel);
        self.next_kernel = self.next_kernel.saturating_add(1);
        record.kernels.insert(kernel, KernelState::Idle);
        Ok(kernel)
    }

    /// Mark a kernel as running a cell.
    pub fn start_cell(&mut self, kernel: KernelId) -> Result<(), SandboxLifecycleError> {
        for record in self.sandboxes.values_mut() {
            if let Some(state) = record.kernels.get_mut(&kernel) {
                if *state == KernelState::Stopped {
                    return Err(SandboxLifecycleError::KernelStopped);
                }
                *state = KernelState::Running;
                return Ok(());
            }
        }
        Err(SandboxLifecycleError::UnknownKernel)
    }

    /// Finish a cell; a retired sandbox may now close after stopping the kernel.
    pub fn finish_cell(&mut self, kernel: KernelId) -> bool {
        let Some(sandbox) = self.kernel_sandbox(kernel) else {
            return false;
        };
        if let Some(record) = self.sandboxes.get_mut(&sandbox)
            && let Some(state) = record.kernels.get_mut(&kernel)
        {
            *state = KernelState::Idle;
        }
        self.try_close(sandbox)
    }

    /// The state of one kernel.
    #[must_use]
    pub fn kernel_state(&self, kernel: KernelId) -> Option<KernelState> {
        self.sandboxes
            .values()
            .find_map(|record| record.kernels.get(&kernel).copied())
    }

    /// Stop every idle kernel in a sandbox and return how many stopped.
    pub fn stop_idle_kernels(&mut self, sandbox: SandboxId) -> usize {
        let Some(record) = self.sandboxes.get_mut(&sandbox) else {
            return 0;
        };
        let mut stopped = 0;
        for state in record.kernels.values_mut() {
            if *state == KernelState::Idle {
                *state = KernelState::Stopped;
                stopped += 1;
            }
        }
        self.stopped_kernels = self.stopped_kernels.saturating_add(stopped);
        stopped
    }

    /// Remove the sandbox cached under `key` from the cache and retire it.
    pub fn retire_active(&mut self, key: &str) -> Option<RetiredSandbox> {
        let id = self.active.remove(key)?;
        let container = self.sandboxes.get(&id)?.container;
        if let Some(record) = self.sandboxes.get_mut(&id) {
            record.retired = true;
        }
        self.try_close(id);
        Some(RetiredSandbox { id, container })
    }

    /// Retire a sandbox without waiting for its users.
    pub fn retire_sandbox(&mut self, sandbox: SandboxId) -> bool {
        let Some(record) = self.sandboxes.get_mut(&sandbox) else {
            return false;
        };
        record.retired = true;
        self.active.retain(|_, cached| *cached != sandbox);
        true
    }

    /// Close a sandbox when it has no active user, background job, or cell.
    pub fn cleanup_sandbox(&mut self, sandbox: SandboxId) -> bool {
        if let Some(record) = self.sandboxes.get_mut(&sandbox) {
            record.retired = true;
        }
        self.active.retain(|_, cached| *cached != sandbox);
        self.try_close(sandbox)
    }

    /// Whether a sandbox is closed.
    #[must_use]
    pub fn is_closed(&self, sandbox: SandboxId) -> bool {
        !self.sandboxes.contains_key(&sandbox)
    }

    /// Whether a container is closed.
    #[must_use]
    pub fn container_is_closed(&self, container: ContainerId) -> bool {
        self.containers
            .get(&container)
            .is_none_or(|record| record.closed)
    }

    /// Sandboxes closed so far.
    #[must_use]
    pub fn close_events(&self) -> &[SandboxId] {
        &self.close_events
    }

    /// Containers closed so far.
    #[must_use]
    pub fn container_close_events(&self) -> &[ContainerId] {
        &self.container_close_events
    }

    /// Number of kernels stopped so far.
    #[must_use]
    pub const fn stopped_kernel_count(&self) -> usize {
        self.stopped_kernels
    }

    /// Number of active holds on a sandbox.
    #[must_use]
    pub fn user_count(&self, sandbox: SandboxId) -> Option<u32> {
        self.sandboxes.get(&sandbox).map(|record| record.users)
    }

    /// Close every sandbox at exit, stopping running kernels first.
    pub fn shutdown_all(&mut self) {
        let ids: Vec<SandboxId> = self.sandboxes.keys().copied().collect();
        for id in ids {
            let Some(mut record) = self.sandboxes.remove(&id) else {
                continue;
            };
            for state in record.kernels.values_mut() {
                if *state != KernelState::Stopped {
                    *state = KernelState::Stopped;
                    self.stopped_kernels = self.stopped_kernels.saturating_add(1);
                }
            }
            self.close_events.push(id);
            self.release_container_use(record.container);
        }
        self.active.clear();
    }

    fn insert_sandbox(&mut self, key: &str, container: ContainerId) -> (SandboxId, SandboxUser) {
        let sandbox = SandboxId(self.next_sandbox);
        self.next_sandbox = self.next_sandbox.saturating_add(1);
        if let Some(record) = self.containers.get_mut(&container) {
            record.sandboxes = record.sandboxes.saturating_add(1);
        }
        self.sandboxes.insert(
            sandbox,
            SandboxRecord {
                container,
                retired: false,
                users: 1,
                background_jobs: 0,
                kernels: BTreeMap::new(),
            },
        );
        self.active.insert(key.to_owned(), sandbox);
        (sandbox, SandboxUser { sandbox })
    }

    fn kernel_sandbox(&self, kernel: KernelId) -> Option<SandboxId> {
        self.sandboxes
            .iter()
            .find_map(|(id, record)| record.kernels.contains_key(&kernel).then_some(*id))
    }

    fn try_close(&mut self, sandbox: SandboxId) -> bool {
        let Some(record) = self.sandboxes.get(&sandbox) else {
            return false;
        };
        if !record.retired || record.users > 0 || record.background_jobs > 0 {
            return false;
        }
        if record
            .kernels
            .values()
            .any(|state| *state == KernelState::Running)
        {
            return false;
        }
        let container = record.container;
        let Some(mut record) = self.sandboxes.remove(&sandbox) else {
            return false;
        };
        let mut stopped = 0;
        for state in record.kernels.values_mut() {
            if *state == KernelState::Idle {
                *state = KernelState::Stopped;
                stopped += 1;
            }
        }
        self.stopped_kernels = self.stopped_kernels.saturating_add(stopped);
        self.close_events.push(sandbox);
        self.release_container_use(container);
        true
    }

    fn release_container_use(&mut self, container: ContainerId) {
        if let Some(record) = self.containers.get_mut(&container) {
            record.sandboxes = record.sandboxes.saturating_sub(1);
            if record.sandboxes == 0 && !record.closed {
                record.closed = true;
                self.container_close_events.push(container);
            }
        }
    }
}

/// One sandbox call that may ask the user a question.
#[derive(Debug, Clone)]
pub struct SandboxCall {
    state: Arc<SandboxCallState>,
}

#[derive(Debug)]
struct SandboxCallState {
    ended: AtomicBool,
    interrupted: AtomicBool,
    question_dropped: AtomicBool,
}

impl SandboxCall {
    /// Bind a call identity.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(SandboxCallState {
                ended: AtomicBool::new(false),
                interrupted: AtomicBool::new(false),
                question_dropped: AtomicBool::new(false),
            }),
        }
    }

    /// Mark the command's call finished.
    pub fn finish(&self) {
        self.state.ended.store(true, Ordering::Release);
    }

    /// Whether the call finished.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.state.ended.load(Ordering::Acquire)
    }

    /// Set or clear the call's stop flag.
    pub fn set_interrupted(&self, interrupted: bool) {
        self.state.interrupted.store(interrupted, Ordering::Release);
    }

    /// Whether the call was stopped.
    #[must_use]
    pub fn is_interrupted(&self) -> bool {
        self.state.interrupted.load(Ordering::Acquire)
    }

    /// Note that a question closed. A call that ended or was stopped meanwhile
    /// drops the question, so a late answer starts nothing.
    pub fn note_question_closed(&self) {
        if self.is_finished() || self.is_interrupted() {
            self.state.question_dropped.store(true, Ordering::Release);
        }
    }

    /// Whether a question outlived this call.
    #[must_use]
    pub fn question_dropped(&self) -> bool {
        self.state.question_dropped.load(Ordering::Acquire)
    }

    /// Refuse a command launch after a question outlived the call.
    pub fn refuse_after_dropped_question(&self) -> Result<(), SandboxCallEnded> {
        if self.question_dropped() && (self.is_finished() || self.is_interrupted()) {
            return Err(SandboxCallEnded);
        }
        Ok(())
    }
}

impl Default for SandboxCall {
    fn default() -> Self {
        Self::new()
    }
}

/// The call ended while a sandbox question was open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SandboxCallEnded;

impl fmt::Display for SandboxCallEnded {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("the call was stopped while a question was open")
    }
}

impl Error for SandboxCallEnded {}

/// Outcome of a sandbox question that is bound to its command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxQuestionOutcome {
    /// A person allowed the action and the call is still active.
    Allowed,
    /// A person refused the action.
    Denied,
    /// The call had already ended before the question could be shown.
    EndedBeforeQuestion,
    /// The call ended while the question was open.
    CallEnded,
    /// The call was stopped while the question was open.
    Interrupted,
}

/// Ask one sandbox question without letting it outlive its command.
pub fn ask_sandbox_question<F>(call: &SandboxCall, prompt: F) -> SandboxQuestionOutcome
where
    F: FnOnce() -> bool,
{
    if call.is_finished() || call.is_interrupted() {
        return SandboxQuestionOutcome::EndedBeforeQuestion;
    }
    let approved = prompt();
    call.note_question_closed();
    if call.is_finished() {
        return SandboxQuestionOutcome::CallEnded;
    }
    if call.is_interrupted() {
        return SandboxQuestionOutcome::Interrupted;
    }
    if approved {
        SandboxQuestionOutcome::Allowed
    } else {
        SandboxQuestionOutcome::Denied
    }
}

/// A command deadline that leaves out time spent waiting for a person.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandDeadline {
    /// The command's wall-clock limit.
    pub limit: Duration,
}

impl CommandDeadline {
    /// Build a deadline.
    #[must_use]
    pub const fn new(limit: Duration) -> Self {
        Self { limit }
    }

    /// Remaining time after charging only time not spent waiting for a person.
    ///
    /// A sandbox prefix may ask a question before it spawns, so that wait is
    /// not the command's and cannot make a late yes start nothing by itself.
    #[must_use]
    pub fn remaining_after_human_wait(
        self,
        wall_elapsed: Duration,
        human_wait: Duration,
    ) -> Duration {
        let charged = wall_elapsed.saturating_sub(human_wait);
        self.limit.saturating_sub(charged)
    }
}

/// Result of a directory check after a command already ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectoryCheck {
    /// The policy accepted the observed directory.
    Accepted,
    /// The policy refused the observed directory.
    Rejected,
    /// The policy could not answer, for example because its plugin reloaded.
    Unavailable,
}

/// What the terminal did after the command finished.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandCompletion {
    /// The command's exit code.
    pub exit_code: i32,
    /// The session directory after the command.
    pub cwd: String,
    /// Whether the observed directory was accepted.
    pub cwd_accepted: bool,
    /// Whether the command must be run again. A finished command never is.
    pub rerun_requested: bool,
}

/// Settle a finished command whose directory check failed or was unavailable.
///
/// The command already ran, so a failed check keeps the session in its current
/// directory rather than asking the terminal to run the command a second time.
#[must_use]
pub fn finalize_finished_command(
    current_cwd: &str,
    observed_cwd: &str,
    check: DirectoryCheck,
    exit_code: i32,
) -> CommandCompletion {
    let accepted = check == DirectoryCheck::Accepted;
    CommandCompletion {
        exit_code,
        cwd: if accepted {
            observed_cwd.to_owned()
        } else {
            current_cwd.to_owned()
        },
        cwd_accepted: accepted,
        rerun_requested: false,
    }
}

/// Whether a Python runtime from one sandbox may serve a request in another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelReuseDecision {
    /// The kernel is alive in the current sandbox.
    Reuse,
    /// The kernel is gone; start a fresh one.
    Fresh,
    /// The kernel lives in a replaced sandbox; stop it and start fresh elsewhere.
    StopAndRespawn,
}

/// Decide whether a Python kernel may be reused.
#[must_use]
pub fn kernel_reuse_decision(kernel_alive: bool, sandbox_retired: bool) -> KernelReuseDecision {
    if sandbox_retired {
        KernelReuseDecision::StopAndRespawn
    } else if kernel_alive {
        KernelReuseDecision::Reuse
    } else {
        KernelReuseDecision::Fresh
    }
}

// ---------------------------------------------------------------------------
// Delegation toolset and profile scoping
// ---------------------------------------------------------------------------

/// One named group of tools and the groups it includes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolsetSpec {
    /// Exact tool names in this group.
    pub tools: Vec<String>,
    /// Other groups whose tools this group includes.
    pub includes: Vec<String>,
}

impl ToolsetSpec {
    /// Build a toolset from exact tools.
    #[must_use]
    pub fn tools(tools: &[&str]) -> Self {
        Self {
            tools: tools.iter().map(|tool| (*tool).to_owned()).collect(),
            includes: Vec::new(),
        }
    }
}

/// Toolsets known to one delegation pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolsetCatalog {
    /// Static built-in toolset definitions.
    pub builtins: BTreeMap<String, ToolsetSpec>,
    /// Toolset names registered by plugins.
    pub plugin_toolsets: BTreeSet<String>,
    /// Exact MCP server toolsets by canonical `mcp-` name.
    pub mcp_toolsets: BTreeMap<String, Vec<String>>,
    /// Other registered toolset names with no static definition.
    pub registered_toolsets: BTreeSet<String>,
    /// Session-only platform names excluded from `all` and `*`.
    pub session_platforms: BTreeSet<String>,
}

impl ToolsetCatalog {
    /// Resolve one toolset by its exact name.
    #[must_use]
    pub fn resolve_tools(&self, name: &str) -> BTreeSet<String> {
        let mut tools = BTreeSet::new();
        let mut visited = BTreeSet::new();
        self.resolve_into(name, &mut visited, &mut tools);
        tools
    }

    /// Expand `all` and `*` into every non-session toolset name.
    #[must_use]
    pub fn expand_wildcards(&self, toolsets: &BTreeSet<String>) -> Vec<String> {
        let wildcard = toolsets.contains("all") || toolsets.contains("*");
        if !wildcard {
            return toolsets.iter().cloned().collect();
        }
        let mut expanded: BTreeSet<String> = toolsets
            .iter()
            .filter(|name| name.as_str() != "all" && name.as_str() != "*")
            .cloned()
            .collect();
        for name in self.known_toolset_names() {
            if !self.session_platforms.contains(&name) {
                expanded.insert(name);
            }
        }
        expanded.into_iter().collect()
    }

    /// Add every built-in toolset whose tools the parent genuinely holds.
    #[must_use]
    pub fn expand_parent_toolsets(&self, toolsets: &BTreeSet<String>) -> BTreeSet<String> {
        let parent_tools: BTreeSet<String> = toolsets
            .iter()
            .filter(|name| self.builtins.contains_key(*name))
            .flat_map(|name| self.resolve_tools(name))
            .collect();
        let mut expanded = toolsets.clone();
        for (name, spec) in &self.builtins {
            if spec.tools.is_empty() {
                continue;
            }
            let resolved = self.resolve_tools(name);
            if !resolved.is_empty() && resolved.is_subset(&parent_tools) {
                expanded.insert(name.clone());
            }
        }
        expanded
    }

    /// The other name selecting only `name`'s MCP server, when there is one.
    ///
    /// A bare name may cover `mcp-<name>`, but an `mcp-` name never covers a
    /// built-in or plugin toolset that shares the bare name. That reverse
    /// mapping is what would turn an MCP server `mcp-file` into the built-in
    /// `file` tools.
    #[must_use]
    pub fn other_mcp_spelling(&self, name: &str) -> Option<String> {
        if let Some(bare) = name.strip_prefix("mcp-") {
            if self.plugin_toolsets.contains(bare) || self.builtins.contains_key(bare) {
                None
            } else {
                Some(bare.to_owned())
            }
        } else if self.plugin_toolsets.contains(name) {
            None
        } else {
            Some(format!("mcp-{name}"))
        }
    }

    /// Resolve the exact post-expansion tool names a session gets.
    ///
    /// A disabled toolset subtracts its exact tools. A bare disabled name with
    /// no exact definition subtracts only that exact name. Nothing here strips
    /// an `mcp-` prefix, so an MCP name can never fall through to a built-in.
    #[must_use]
    pub fn select_tool_names(&self, enabled: &[String], disabled: &[String]) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        for name in enabled {
            names.extend(self.resolve_tools(name));
        }
        for name in disabled {
            let denied = self.resolve_tools(name);
            if denied.is_empty() {
                names.remove(name);
            } else {
                names.retain(|tool| !denied.contains(tool));
            }
        }
        names
    }

    fn known_toolset_names(&self) -> BTreeSet<String> {
        self.builtins
            .keys()
            .chain(self.plugin_toolsets.iter())
            .chain(self.mcp_toolsets.keys())
            .chain(self.registered_toolsets.iter())
            .cloned()
            .collect()
    }

    fn resolve_into(
        &self,
        name: &str,
        visited: &mut BTreeSet<String>,
        tools: &mut BTreeSet<String>,
    ) {
        if !visited.insert(name.to_owned()) {
            return;
        }
        if let Some(spec) = self.builtins.get(name) {
            tools.extend(spec.tools.iter().cloned());
            for included in &spec.includes {
                self.resolve_into(included, visited, tools);
            }
        } else if let Some(exact) = self.mcp_toolsets.get(name) {
            tools.extend(exact.iter().cloned());
        }
    }
}

/// What one routed profile lets its delegated child use.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileToolLimits {
    /// The profile's saved tool list; `None` means it never saved one.
    pub toolsets: Option<BTreeSet<String>>,
    /// Toolsets the profile itself disables.
    pub disabled_toolsets: BTreeSet<String>,
}

impl ProfileToolLimits {
    /// Build limits from an optional saved list and its disabled toolsets.
    #[must_use]
    pub fn new(toolsets: Option<BTreeSet<String>>, disabled_toolsets: BTreeSet<String>) -> Self {
        Self {
            toolsets,
            disabled_toolsets,
        }
    }

    /// Whether the profile may delegate at all.
    #[must_use]
    pub fn may_delegate(&self) -> bool {
        !self.disabled_toolsets.contains("delegation")
            && self
                .toolsets
                .as_ref()
                .is_none_or(|toolsets| toolsets.contains("delegation"))
    }

    /// Keep the part of the child's toolsets the profile also has.
    #[must_use]
    pub fn narrow(&self, child_toolsets: &[String], catalog: &ToolsetCatalog) -> Vec<String> {
        let Some(profile_toolsets) = &self.toolsets else {
            return child_toolsets.to_vec();
        };
        let child: BTreeSet<String> = child_toolsets.iter().cloned().collect();
        let child = catalog.expand_wildcards(&child);
        let profile = catalog.expand_wildcards(profile_toolsets);
        let profile_has = covered_toolsets(catalog, &profile);
        let child_has = covered_toolsets(catalog, &child);
        let mut narrowed = Vec::new();
        for name in &child {
            if profile_has.contains(name) {
                push_unique(&mut narrowed, name);
            }
        }
        for name in &profile {
            if child_has.contains(name) {
                push_unique(&mut narrowed, name);
            }
        }
        narrowed
    }
}

fn covered_toolsets(catalog: &ToolsetCatalog, toolsets: &[String]) -> BTreeSet<String> {
    let set: BTreeSet<String> = toolsets.iter().cloned().collect();
    let mut covered = catalog.expand_parent_toolsets(&set);
    for name in toolsets {
        if let Some(other) = catalog.other_mcp_spelling(name) {
            covered.insert(other);
        }
    }
    covered
}

/// Role a delegated child is built with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DelegationRole {
    /// May spawn further children.
    Orchestrator,
    /// May not spawn further children.
    Leaf,
}

impl DelegationRole {
    /// Stable identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Orchestrator => "orchestrator",
            Self::Leaf => "leaf",
        }
    }
}

/// Inputs for one delegated child build.
#[derive(Debug, Clone)]
pub struct DelegationRequest<'a> {
    /// Toolsets the parent has enabled.
    pub parent_enabled: &'a BTreeSet<String>,
    /// Toolsets the parent disables.
    pub parent_disabled: &'a BTreeSet<String>,
    /// A route's explicit cap; absent inherits the parent.
    pub requested_toolsets: Option<&'a [String]>,
    /// Whether orchestration is enabled for this session.
    pub orchestrator_enabled: bool,
    /// Depth of the child being built.
    pub child_depth: u32,
    /// Maximum spawn depth.
    pub max_spawn: u32,
    /// Whether a narrow child still inherits the parent's MCP servers.
    pub inherit_mcp_toolsets: bool,
    /// The routed profile's own limits, if this is a profile route.
    pub limits: Option<&'a ProfileToolLimits>,
}

/// Toolsets and role one delegated child receives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegationPlan {
    /// Enabled toolsets.
    pub enabled_toolsets: Vec<String>,
    /// Disabled toolsets subtracted after composite expansion.
    pub disabled_toolsets: Vec<String>,
    /// Role for the child.
    pub role: DelegationRole,
}

/// Choose the role of a child from its explicit tool list and depth.
#[must_use]
pub fn child_role(
    tool_list: Option<&[String]>,
    orchestrator_enabled: bool,
    child_depth: u32,
    max_spawn: u32,
) -> DelegationRole {
    if tool_list.is_some_and(|tools| {
        !tools.is_empty() && !tools.iter().any(|name| name.as_str() == "delegation")
    }) {
        return DelegationRole::Leaf;
    }
    if orchestrator_enabled && child_depth < max_spawn {
        DelegationRole::Orchestrator
    } else {
        DelegationRole::Leaf
    }
}

/// Build the toolsets and role of one delegated child.
///
/// The child never gains a toolset the parent lacks. A profile route narrows
/// the result to what the profile also has, adds the profile's disabled
/// toolsets, and forces a leaf role when the profile may not delegate.
#[must_use]
pub fn build_delegated_child(
    catalog: &ToolsetCatalog,
    request: &DelegationRequest<'_>,
) -> DelegationPlan {
    let mut role = child_role(
        request.requested_toolsets,
        request.orchestrator_enabled,
        request.child_depth,
        request.max_spawn,
    );
    if let Some(limits) = request.limits
        && !limits.may_delegate()
    {
        role = DelegationRole::Leaf;
    }
    let mut enabled =
        if let Some(requested) = request.requested_toolsets.filter(|tools| !tools.is_empty()) {
            let expanded_parent = catalog.expand_parent_toolsets(request.parent_enabled);
            let mut child: Vec<String> = requested
                .iter()
                .filter(|name| expanded_parent.contains(*name))
                .cloned()
                .collect();
            if request.inherit_mcp_toolsets {
                for name in request.parent_enabled {
                    if name.starts_with("mcp-") && !child.contains(name) {
                        child.push(name.clone());
                    }
                }
            }
            child
        } else if !request.parent_enabled.is_empty() {
            request.parent_enabled.iter().cloned().collect()
        } else {
            DEFAULT_CHILD_TOOLSETS
                .iter()
                .map(|name| (*name).to_owned())
                .collect()
        };
    if let Some(limits) = request.limits {
        enabled = limits.narrow(&enabled, catalog);
    }
    let blocked = blocked_toolsets(catalog, role);
    enabled.retain(|name| {
        name.as_str() != "delegation" && name.as_str() != "kanban" && !blocked.contains(name)
    });
    if role == DelegationRole::Orchestrator
        && !enabled.iter().any(|name| name.as_str() == "delegation")
    {
        enabled.push("delegation".to_owned());
    }
    let mut disabled = Vec::new();
    for name in request.parent_disabled {
        push_unique(&mut disabled, name);
    }
    if let Some(limits) = request.limits {
        for name in &limits.disabled_toolsets {
            push_unique(&mut disabled, name);
        }
    }
    for name in &blocked {
        push_unique(&mut disabled, name);
    }
    push_unique(&mut disabled, "kanban");
    if role == DelegationRole::Orchestrator {
        disabled.retain(|name| name.as_str() != "delegation");
    }
    DelegationPlan {
        enabled_toolsets: enabled,
        disabled_toolsets: disabled,
        role,
    }
}

fn blocked_toolsets(catalog: &ToolsetCatalog, role: DelegationRole) -> BTreeSet<String> {
    let mut blocked_names: BTreeSet<&str> = DELEGATE_BLOCKED_TOOLS.iter().copied().collect();
    if role == DelegationRole::Orchestrator {
        blocked_names.remove("delegate_task");
    }
    let mut blocked = BTreeSet::new();
    for (name, spec) in &catalog.builtins {
        if !spec.tools.is_empty()
            && spec
                .tools
                .iter()
                .all(|tool| blocked_names.contains(tool.as_str()))
        {
            blocked.insert(name.clone());
        }
    }
    blocked
}

fn push_unique(values: &mut Vec<String>, value: &str) {
    if !values.iter().any(|existing| existing.as_str() == value) {
        values.push(value.to_owned());
    }
}

// ---------------------------------------------------------------------------
// External-process side requests
// ---------------------------------------------------------------------------

/// A provider profile launched as an external process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalProcessProfile {
    /// Provider name.
    pub provider: String,
    /// Whether the CLI may execute tools itself. The default is `true`.
    pub process_runs_own_tools: bool,
    /// Environment variable whose non-empty value overrides the whole argv.
    pub process_args_env_var: String,
}

impl Default for ExternalProcessProfile {
    fn default() -> Self {
        Self {
            provider: String::new(),
            process_runs_own_tools: true,
            process_args_env_var: String::new(),
        }
    }
}

impl ExternalProcessProfile {
    /// Build an external-process profile whose tools are off.
    #[must_use]
    pub fn tool_free(provider: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            process_runs_own_tools: false,
            process_args_env_var: String::new(),
        }
    }

    /// Name the argv override variable.
    #[must_use]
    pub fn with_args_env_var(mut self, name: impl Into<String>) -> Self {
        self.process_args_env_var = name.into();
        self
    }
}

/// One agent runtime being considered for a text-only side request.
#[derive(Clone)]
pub struct SideRequestContext<'a> {
    /// Runtime provider name.
    pub provider_name: &'a str,
    /// Base URL. It is never printed by this type.
    pub base_url: &'a str,
    /// API mode.
    pub api_mode: &'a str,
    /// Whether the provider is an external process.
    pub is_external_process: bool,
    /// Whether a parent turn may emit tool calls.
    pub parent_can_emit_tool_calls: bool,
    /// The provider profile, used only for external processes.
    pub profile: &'a ExternalProcessProfile,
}

impl fmt::Debug for SideRequestContext<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SideRequestContext")
            .field("provider_name", &self.provider_name)
            .field("base_url", &"<redacted>")
            .field("api_mode", &self.api_mode)
            .field("is_external_process", &self.is_external_process)
            .field(
                "parent_can_emit_tool_calls",
                &self.parent_can_emit_tool_calls,
            )
            .field("profile", &self.profile)
            .finish()
    }
}

/// Why a runtime cannot serve a text-only side request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SideRequestRefusal {
    /// Mixture-of-agents fans out to other models.
    Moa,
    /// An ACP URL or codex app-server URL is an agent that runs tools remotely.
    AgentProvider,
    /// The parent cannot emit tool calls at all.
    ParentCannotEmitToolCalls,
}

impl fmt::Display for SideRequestRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Moa => formatter.write_str("moa"),
            Self::AgentProvider => formatter.write_str("agent_provider"),
            Self::ParentCannotEmitToolCalls => formatter.write_str("parent_cannot_emit_tool_calls"),
        }
    }
}

impl Error for SideRequestRefusal {}

/// Whether an external process was launched with its own tools disabled.
///
/// A non-empty argv override replaces the whole argv, including whatever
/// disabled the CLI's tools, so the profile's promise no longer holds.
#[must_use]
pub fn process_runs_own_tools(profile: &ExternalProcessProfile, argv_override: bool) -> bool {
    profile.process_runs_own_tools || (!profile.process_args_env_var.is_empty() && argv_override)
}

/// Read whether the configured argv override is present and non-empty.
#[must_use]
pub fn argv_override_present(
    profile: &ExternalProcessProfile,
    environment: &BTreeMap<String, String>,
) -> bool {
    !profile.process_args_env_var.is_empty()
        && environment
            .get(&profile.process_args_env_var)
            .is_some_and(|value| !value.trim().is_empty())
}

/// Why a side request is refused, if it is.
///
/// An ACP URL always names an agent provider, even when the profile claims its
/// tools are off: the URL form ignores `process_runs_own_tools`.
#[must_use]
pub fn side_request_refusal(
    context: &SideRequestContext<'_>,
    argv_override: bool,
) -> Option<SideRequestRefusal> {
    if context.provider_name == "moa" {
        return Some(SideRequestRefusal::Moa);
    }
    let base = context.base_url.to_ascii_lowercase();
    if base.starts_with("acp://") || base.starts_with("acp+tcp://") {
        return Some(SideRequestRefusal::AgentProvider);
    }
    if context.api_mode == "codex_app_server" {
        return Some(SideRequestRefusal::AgentProvider);
    }
    if context.is_external_process && process_runs_own_tools(context.profile, argv_override) {
        return Some(SideRequestRefusal::AgentProvider);
    }
    if !context.parent_can_emit_tool_calls {
        return Some(SideRequestRefusal::ParentCannotEmitToolCalls);
    }
    None
}

/// Whether a text-only side request may run.
#[must_use]
pub fn side_requests_allowed(context: &SideRequestContext<'_>, argv_override: bool) -> bool {
    side_request_refusal(context, argv_override).is_none()
}

// ---------------------------------------------------------------------------
// Gateway peer-wait delivery ledger
// ---------------------------------------------------------------------------

/// Normalize a peer-wait error so the store keeps the marker at its start.
#[must_use]
pub fn normalize_peer_wait_error(error: &str) -> String {
    if is_peer_wait(error) && !error.starts_with(PEER_WAIT_ERROR) {
        format!("{}: {error}", PEER_WAIT_ERROR)
    } else {
        error.to_owned()
    }
}

/// Whether a refused send waits for the contact's next message.
#[must_use]
pub fn is_peer_wait(error: &str) -> bool {
    error.contains(PEER_WAIT_ERROR)
}

/// State of one held text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeldTextState {
    /// Waiting for the contact to write.
    Failed,
    /// Claimed immediately before a send.
    Attempting,
    /// Sent.
    Delivered,
    /// Dropped: too old, over the limit, or its conversation ended.
    Abandoned,
}

/// Identity of one held text in this ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeldTextId(pub u64);

/// A text a platform refused until the contact writes again.
#[derive(Clone)]
pub struct HeldTextDraft {
    /// Caller-computed obligation identity. Each cron run gets its own.
    pub obligation_id: String,
    /// Session whose conversation must still exist.
    pub session_key: String,
    /// Platform name.
    pub platform: String,
    /// Chat that must write again.
    pub chat_id: String,
    /// Bot profile that owes the text.
    pub profile: Option<String>,
    /// Text to send when the chat writes.
    pub content: String,
}

impl fmt::Debug for HeldTextDraft {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HeldTextDraft")
            .field("obligation_id", &self.obligation_id)
            .field("session_key", &"<redacted>")
            .field("platform", &self.platform)
            .field("chat_id", &"<redacted>")
            .field("profile", &self.profile)
            .field("content", &"<redacted>")
            .finish()
    }
}

/// One held text and its guarded state.
#[derive(Clone)]
pub struct HeldText {
    /// Ledger identity.
    pub id: HeldTextId,
    /// Caller-computed obligation identity.
    pub obligation_id: String,
    /// Session whose conversation must still exist.
    pub session_key: String,
    /// Platform name.
    pub platform: String,
    /// Chat that must write again.
    pub chat_id: String,
    /// Bot profile that owes the text.
    pub profile: Option<String>,
    /// Text to send when the chat writes.
    pub content: String,
    /// Creation time in milliseconds.
    pub created_at: u64,
    /// Attempts spent at send time, never by a timer or restart.
    pub attempts: u32,
    /// Last refusal.
    pub last_error: Option<String>,
    /// Current state.
    pub state: HeldTextState,
    revision: u64,
}

impl fmt::Debug for HeldText {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HeldText")
            .field("id", &self.id)
            .field("obligation_id", &self.obligation_id)
            .field("session_key", &"<redacted>")
            .field("platform", &self.platform)
            .field("chat_id", &"<redacted>")
            .field("profile", &self.profile)
            .field("content", &"<redacted>")
            .field("created_at", &self.created_at)
            .field("attempts", &self.attempts)
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

/// One claimed held text, immediately before its send.
#[derive(Clone, PartialEq, Eq)]
pub struct ClaimedHeldText {
    /// Ledger identity.
    pub id: HeldTextId,
    /// Caller-computed obligation identity.
    pub obligation_id: String,
    /// Session key.
    pub session_key: String,
    /// Platform.
    pub platform: String,
    /// Chat.
    pub chat_id: String,
    /// Bot profile.
    pub profile: Option<String>,
    /// Text, without the late marker.
    pub content: String,
    /// Attempt count including this claim.
    pub attempts: u32,
    /// Creation time used to tell whether an older reply answers the turn.
    pub held_since: u64,
}

impl fmt::Debug for ClaimedHeldText {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClaimedHeldText")
            .field("id", &self.id)
            .field("obligation_id", &self.obligation_id)
            .field("session_key", &"<redacted>")
            .field("platform", &self.platform)
            .field("chat_id", &"<redacted>")
            .field("profile", &self.profile)
            .field("content", &"<redacted>")
            .field("attempts", &self.attempts)
            .field("held_since", &self.held_since)
            .finish()
    }
}

impl ClaimedHeldText {
    /// The text to send, prefixed because it was delayed.
    #[must_use]
    pub fn render_late_text(&self) -> String {
        format!("{}{}", PEER_WAIT_MARKER, self.content)
    }
}

/// Result of asking for the next held text after a contact wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PeerWriteClaim {
    /// Nothing is held for this chat.
    None,
    /// The oldest eligible text, now attempting.
    Claimed(ClaimedHeldText),
}

/// Why a held text could not be recorded or settled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerWaitLedgerError {
    /// The error did not name a peer wait.
    NotPeerWait,
    /// The obligation identity is already held or delivered.
    DuplicateObligation,
    /// No such held text.
    UnknownText,
}

impl fmt::Display for PeerWaitLedgerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPeerWait => formatter.write_str("the refusal is not a peer wait"),
            Self::DuplicateObligation => formatter.write_str("the obligation is already held"),
            Self::UnknownText => formatter.write_str("unknown held text"),
        }
    }
}

impl Error for PeerWaitLedgerError {}

/// Held texts waiting for their contacts to write again.
///
/// A hold spends no timer and no attempt. The contact's next ordinary message
/// claims the oldest eligible text; a renewal refusal stops the drain so the
/// rest keep their attempts for later contact messages.
#[derive(Debug)]
pub struct PeerWaitLedger {
    rows: BTreeMap<HeldTextId, HeldText>,
    next_id: u64,
    max_attempts: u32,
    stale_after_ms: u64,
    max_per_chat: usize,
}

impl Default for PeerWaitLedger {
    fn default() -> Self {
        Self::new(
            PEER_WAIT_MAX_ATTEMPTS,
            PEER_WAIT_STALE_AFTER,
            PEER_WAIT_MAX_PER_CHAT,
        )
    }
}

impl PeerWaitLedger {
    /// Build a ledger with explicit limits.
    #[must_use]
    pub fn new(max_attempts: u32, stale_after: Duration, max_per_chat: usize) -> Self {
        Self {
            rows: BTreeMap::new(),
            next_id: 1,
            max_attempts,
            stale_after_ms: u64::try_from(stale_after.as_millis()).unwrap_or(u64::MAX),
            max_per_chat,
        }
    }

    /// Hold a text a platform refused only for its peer.
    pub fn hold_refused_text(
        &mut self,
        draft: HeldTextDraft,
        error: &str,
        now: u64,
    ) -> Result<HeldTextId, PeerWaitLedgerError> {
        if !is_peer_wait(error) {
            return Err(PeerWaitLedgerError::NotPeerWait);
        }
        if self.rows.values().any(|row| {
            row.obligation_id == draft.obligation_id
                && matches!(row.state, HeldTextState::Failed | HeldTextState::Attempting)
        }) {
            return Err(PeerWaitLedgerError::DuplicateObligation);
        }
        let id = HeldTextId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        self.rows.insert(
            id,
            HeldText {
                id,
                obligation_id: draft.obligation_id,
                session_key: draft.session_key,
                platform: draft.platform,
                chat_id: draft.chat_id,
                profile: draft.profile,
                content: draft.content,
                created_at: now,
                attempts: 0,
                last_error: Some(normalize_peer_wait_error(error)),
                state: HeldTextState::Failed,
                revision: 1,
            },
        );
        Ok(id)
    }

    /// Iterate held texts without exposing their content through `Debug`.
    pub fn rows(&self) -> impl Iterator<Item = &HeldText> {
        self.rows.values()
    }

    /// One held text by identity.
    #[must_use]
    pub fn row(&self, id: HeldTextId) -> Option<&HeldText> {
        self.rows.get(&id)
    }

    /// Attempts a held text has spent.
    #[must_use]
    pub fn attempts(&self, id: HeldTextId) -> Option<u32> {
        self.rows.get(&id).map(|row| row.attempts)
    }

    /// A held text's state.
    #[must_use]
    pub fn state(&self, id: HeldTextId) -> Option<HeldTextState> {
        self.rows.get(&id).map(|row| row.state)
    }

    /// Whether a timer should retry this text. A peer wait never uses one.
    #[must_use]
    pub fn timer_retry_wanted(&self, id: HeldTextId) -> bool {
        self.rows
            .get(&id)
            .is_some_and(|row| !is_peer_wait(row.last_error.as_deref().unwrap_or_default()))
    }

    /// Timer retries due now. Peer-wait rows are never due.
    #[must_use]
    pub fn timer_retry_rows(&self, _now: u64) -> Vec<HeldTextId> {
        self.rows
            .values()
            .filter(|row| {
                row.state == HeldTextState::Failed
                    && !is_peer_wait(row.last_error.as_deref().unwrap_or_default())
            })
            .map(|row| row.id)
            .collect()
    }

    /// Sessions whose undelivered obligation answers the session's interrupted
    /// turn, so auto-resume must leave them alone.
    ///
    /// A held reply can be much older than a newer turn. Counting it as that
    /// turn's answer would suppress a legitimate resume. A peer wait without a
    /// recorded turn start counts as answering: without one, every reply is
    /// treated as the interrupted turn's.
    #[must_use]
    pub fn pending_resume_sessions(&self, turn_starts: &BTreeMap<String, u64>) -> BTreeSet<String> {
        self.rows
            .values()
            .filter(|row| {
                let peer_wait = is_peer_wait(row.last_error.as_deref().unwrap_or_default());
                let turn_start = turn_starts.get(&row.session_key).copied().unwrap_or(0);
                matches!(row.state, HeldTextState::Failed | HeldTextState::Attempting)
                    && !(peer_wait && row.created_at < turn_start)
            })
            .map(|row| row.session_key.clone())
            .collect()
    }

    /// Claim the oldest eligible held text for a chat that just wrote.
    ///
    /// Newest-text retention and the maximum attempt and age checks happen in
    /// the same call. Unwanted rows are abandoned only while their revision is
    /// the one the read saw. At most one text is claimed, so a refusal during
    /// its send leaves the others untouched.
    pub fn claim_next_after_peer_wrote<S>(
        &mut self,
        platform: &str,
        chat_id: &str,
        profile: Option<&str>,
        now: u64,
        still_wanted: &S,
    ) -> PeerWriteClaim
    where
        S: Fn(&str, u64) -> bool + ?Sized,
    {
        let mut candidates: Vec<HeldText> = self
            .rows
            .values()
            .filter(|row| {
                row.state == HeldTextState::Failed
                    && row.platform == platform
                    && row.chat_id == chat_id
                    && row.profile.as_deref() == profile
                    && is_peer_wait(row.last_error.as_deref().unwrap_or_default())
            })
            .cloned()
            .collect();
        if candidates.is_empty() {
            return PeerWriteClaim::None;
        }
        candidates.sort_by_key(|row| (row.created_at, row.id.0));
        let eligible: Vec<HeldText> = candidates
            .iter()
            .filter(|row| {
                row.attempts < self.max_attempts
                    && now.saturating_sub(row.created_at) <= self.stale_after_ms
                    && still_wanted(&row.session_key, row.created_at)
            })
            .cloned()
            .collect();
        let keep_from = eligible.len().saturating_sub(self.max_per_chat);
        let wanted: Vec<HeldText> = eligible
            .get(keep_from..)
            .map_or_else(Vec::new, |slice| slice.to_vec());
        let wanted_ids: BTreeSet<HeldTextId> = wanted.iter().map(|row| row.id).collect();
        for candidate in &candidates {
            if !wanted_ids.contains(&candidate.id) {
                self.abandon_if_unchanged(candidate.id, candidate.revision);
            }
        }
        let Some(selected) = wanted.first() else {
            return PeerWriteClaim::None;
        };
        let Some(row) = self.rows.get_mut(&selected.id) else {
            return PeerWriteClaim::None;
        };
        if row.revision != selected.revision || row.state != HeldTextState::Failed {
            return PeerWriteClaim::None;
        }
        row.state = HeldTextState::Attempting;
        row.attempts = row.attempts.saturating_add(1);
        row.revision = row.revision.saturating_add(1);
        PeerWriteClaim::Claimed(ClaimedHeldText {
            id: row.id,
            obligation_id: row.obligation_id.clone(),
            session_key: row.session_key.clone(),
            platform: row.platform.clone(),
            chat_id: row.chat_id.clone(),
            profile: row.profile.clone(),
            content: row.content.clone(),
            attempts: row.attempts,
            held_since: row.created_at,
        })
    }

    /// Settle a claimed text after its send.
    pub fn record_send_result(
        &mut self,
        id: HeldTextId,
        delivered: bool,
        error: &str,
    ) -> Result<(), PeerWaitLedgerError> {
        let row = self
            .rows
            .get_mut(&id)
            .ok_or(PeerWaitLedgerError::UnknownText)?;
        if delivered {
            row.state = HeldTextState::Delivered;
            row.last_error = None;
        } else {
            row.state = HeldTextState::Failed;
            row.last_error = Some(normalize_peer_wait_error(error));
        }
        row.revision = row.revision.saturating_add(1);
        Ok(())
    }

    /// Release held texts for one chat, oldest first, until one is not taken.
    ///
    /// A slash command releases nothing. The return value is the number of
    /// texts sent. A renewed refusal stops the drain so later texts keep their
    /// remaining attempts for a later ordinary message.
    pub fn redeliver_after_peer_wrote<S, F>(
        &mut self,
        platform: &str,
        chat_id: &str,
        profile: Option<&str>,
        text: &str,
        now: u64,
        still_wanted: S,
        mut send: F,
    ) -> usize
    where
        S: Fn(&str, u64) -> bool,
        F: FnMut(&ClaimedHeldText) -> bool,
    {
        if text.trim_start().starts_with('/') {
            return 0;
        }
        let mut sent = 0;
        loop {
            let claim =
                self.claim_next_after_peer_wrote(platform, chat_id, profile, now, &still_wanted);
            let PeerWriteClaim::Claimed(claimed) = claim else {
                break;
            };
            if send(&claimed) {
                if self.record_send_result(claimed.id, true, "").is_err() {
                    break;
                }
                sent += 1;
            } else {
                let _ = self.record_send_result(
                    claimed.id,
                    false,
                    &format!("{}: renewed refusal", PEER_WAIT_ERROR),
                );
                break;
            }
        }
        sent
    }

    fn abandon_if_unchanged(&mut self, id: HeldTextId, revision: u64) -> bool {
        let Some(row) = self.rows.get_mut(&id) else {
            return false;
        };
        if row.revision != revision || row.state != HeldTextState::Failed {
            return false;
        }
        row.state = HeldTextState::Abandoned;
        row.revision = row.revision.saturating_add(1);
        true
    }
}

/// Whether a conversation still wants a held text.
///
/// A `/new`-created session (`created_at` after the hold) or a deleted session
/// (`present` false) no longer wants it.
#[must_use]
pub fn conversation_still_wants(held_at: u64, session_created_at: u64, present: bool) -> bool {
    present && session_created_at <= held_at
}

/// Identity of one cron run's owed report.
#[must_use]
pub fn cron_obligation_id(job_id: &str, execution_id: &str, peer_wait: bool) -> String {
    if peer_wait {
        format!("job:{job_id}:{execution_id}")
    } else {
        format!("job:{job_id}")
    }
}

// ---------------------------------------------------------------------------
// Tool progress grouping: latest
// ---------------------------------------------------------------------------

/// How tool progress is grouped on an editing platform.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ToolProgressGrouping {
    /// One message accumulates every tool line.
    #[default]
    Accumulate,
    /// One message shows only the current tool action.
    Latest,
    /// One message per tool.
    Separate,
}

impl ToolProgressGrouping {
    /// Parse a configured value, falling back to the default.
    #[must_use]
    pub fn parse(value: &str) -> Self {
        match value {
            "latest" => Self::Latest,
            "separate" => Self::Separate,
            _ => Self::Accumulate,
        }
    }

    /// Stable configuration value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Accumulate => "accumulate",
            Self::Latest => "latest",
            Self::Separate => "separate",
        }
    }

    /// Whether only the current action is shown.
    #[must_use]
    pub const fn is_latest(self) -> bool {
        matches!(self, Self::Latest)
    }
}

/// Kind of one progress entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressEntryKind {
    /// A replaceable tool action.
    ToolAction,
    /// Hint or thinking text that is never replaced by an action.
    Text,
}

/// One line in the latest progress view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressEntry {
    /// Entry kind.
    pub kind: ProgressEntryKind,
    /// Rendered line, without tool arguments.
    pub text: String,
}

/// The lines a `latest` view shows.
///
/// Tool actions replace each other. Plain text is retained and never replaced,
/// so a hint or thinking line is not dropped when the next tool starts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolProgressView {
    entries: Vec<ProgressEntry>,
}

impl ToolProgressView {
    /// Show a new tool action, replacing the previous action only.
    pub fn absorb_action(&mut self, text: impl Into<String>) {
        self.entries
            .retain(|entry| entry.kind != ProgressEntryKind::ToolAction);
        self.entries.push(ProgressEntry {
            kind: ProgressEntryKind::ToolAction,
            text: text.into(),
        });
    }

    /// Add text below the current action.
    pub fn absorb_text(&mut self, text: impl Into<String>) {
        self.entries.push(ProgressEntry {
            kind: ProgressEntryKind::Text,
            text: text.into(),
        });
    }

    /// The rendered lines.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        self.entries
            .iter()
            .map(|entry| entry.text.clone())
            .collect()
    }

    /// The rendered message.
    #[must_use]
    pub fn render(&self) -> String {
        self.lines().join("\n")
    }

    /// Whether the view holds no lines.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drop the current tool action while keeping plain text.
    pub fn clear_action(&mut self) {
        self.entries
            .retain(|entry| entry.kind != ProgressEntryKind::ToolAction);
    }
}

/// A transport acknowledgement for one progress message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressAck {
    /// The message id to edit, when the platform names one.
    pub message_id: Option<String>,
}

impl ProgressAck {
    /// A send that returned a message id.
    #[must_use]
    pub fn with_message_id(id: impl Into<String>) -> Self {
        Self {
            message_id: Some(id.into()),
        }
    }

    /// A send that succeeded without naming a message.
    #[must_use]
    pub const fn unnamed() -> Self {
        Self { message_id: None }
    }
}

/// Transport operations used by the latest progress publisher.
pub trait ProgressTransport {
    /// Send a new progress message.
    fn send_progress(&mut self, text: &str) -> ProgressAck;
    /// Edit the live progress message.
    fn edit_progress(&mut self, message_id: &str, text: &str) -> bool;
}

/// What one publish operation did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressPublication {
    /// A new live message was sent.
    Sent,
    /// The live message was edited.
    Edited,
    /// Nothing changed on screen.
    Skipped,
}

/// Publisher for `tool_progress_grouping: latest`.
///
/// It keeps one live message. Tool actions edit that message, plain text is
/// added below the current action, and a refused edit never degrades into one
/// message per tool.
#[derive(Debug, Default)]
pub struct LatestToolProgress {
    view: ToolProgressView,
    message_id: Option<String>,
    message_attempted: bool,
    can_edit: bool,
    shown: Option<String>,
}

impl LatestToolProgress {
    /// Build an empty publisher.
    #[must_use]
    pub fn new() -> Self {
        Self {
            view: ToolProgressView::default(),
            message_id: None,
            message_attempted: false,
            can_edit: false,
            shown: None,
        }
    }

    /// The current view.
    #[must_use]
    pub const fn view(&self) -> &ToolProgressView {
        &self.view
    }

    /// The live message id, if the platform named one.
    #[must_use]
    pub fn message_id(&self) -> Option<&str> {
        self.message_id.as_deref()
    }

    /// Show a tool action, replacing only an earlier tool action.
    pub fn emit_action<T: ProgressTransport>(
        &mut self,
        action: &str,
        transport: &mut T,
    ) -> ProgressPublication {
        self.view.absorb_action(action);
        if !self.message_attempted {
            self.message_attempted = true;
            let content = self.view.render();
            let ack = transport.send_progress(&content);
            self.shown = Some(content);
            self.message_id = ack.message_id;
            self.can_edit = self.message_id.is_some();
            return ProgressPublication::Sent;
        }
        if !self.can_edit {
            return ProgressPublication::Skipped;
        }
        let content = self.view.render();
        if self.shown.as_deref() == Some(content.as_str()) {
            return ProgressPublication::Skipped;
        }
        let Some(message_id) = self.message_id.clone() else {
            self.can_edit = false;
            return ProgressPublication::Skipped;
        };
        if transport.edit_progress(&message_id, &content) {
            self.shown = Some(content);
            ProgressPublication::Edited
        } else {
            self.can_edit = false;
            ProgressPublication::Skipped
        }
    }

    /// Add plain text, which is never replaced by a tool action.
    pub fn emit_text<T: ProgressTransport>(
        &mut self,
        text: &str,
        transport: &mut T,
    ) -> ProgressPublication {
        self.view.absorb_text(text);
        if !self.message_attempted {
            self.message_attempted = true;
            let content = self.view.render();
            let ack = transport.send_progress(&content);
            self.shown = Some(content);
            self.message_id = ack.message_id;
            self.can_edit = self.message_id.is_some();
            return ProgressPublication::Sent;
        }
        if self.can_edit {
            let content = self.view.render();
            let Some(message_id) = self.message_id.clone() else {
                self.can_edit = false;
                return ProgressPublication::Skipped;
            };
            if transport.edit_progress(&message_id, &content) {
                self.shown = Some(content);
                return ProgressPublication::Edited;
            }
            self.can_edit = false;
        }
        let _ = transport.send_progress(text);
        ProgressPublication::Sent
    }

    /// Finish the turn without ever sending one message per tool.
    pub fn finish<T: ProgressTransport>(&mut self, transport: &mut T) {
        if !self.can_edit {
            return;
        }
        let content = self.view.render();
        if content.is_empty() || self.shown.as_deref() == Some(content.as_str()) {
            return;
        }
        if let Some(message_id) = self.message_id.clone() {
            if transport.edit_progress(&message_id, &content) {
                self.shown = Some(content);
            } else {
                self.can_edit = false;
            }
        }
    }
}

/// Status of one live task in a task card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStatus {
    /// Running.
    Running,
    /// Complete.
    Complete,
    /// Errored.
    Error,
}

impl TaskStatus {
    /// Stable status identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Complete => "complete",
            Self::Error => "error",
        }
    }
}

/// One task in a task-card fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressTask {
    /// Title, optionally followed by ` - ` and a preview.
    pub title: String,
    /// Current status.
    pub status: TaskStatus,
}

/// Render the newest running task, else the newest task, without its preview.
#[must_use]
pub fn latest_task_card_text(tasks: &[ProgressTask]) -> Option<String> {
    let running: Vec<&ProgressTask> = tasks
        .iter()
        .filter(|task| task.status == TaskStatus::Running)
        .collect();
    let task = running.last().copied().or_else(|| tasks.last())?;
    let title = task
        .title
        .split(" - ")
        .next()
        .unwrap_or(task.title.as_str());
    Some(format!(
        "Task progress\n- {title} ({})",
        task.status.as_str()
    ))
}

/// One-message fallback for a task card the platform could not show natively.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LatestTaskCard {
    published: bool,
}

impl LatestTaskCard {
    /// Build a fallback that has not posted.
    #[must_use]
    pub const fn new() -> Self {
        Self { published: false }
    }

    /// Whether a fallback message was already posted.
    #[must_use]
    pub const fn published(self) -> bool {
        self.published
    }

    /// Post the fallback once. Returns whether this call posted.
    pub fn publish<T: ProgressTransport>(
        &mut self,
        tasks: &[ProgressTask],
        transport: &mut T,
    ) -> bool {
        if self.published {
            return false;
        }
        let Some(text) = latest_task_card_text(tasks) else {
            return false;
        };
        let _ = transport.send_progress(&text);
        self.published = true;
        true
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn draft(obligation: &str, chat: &str, content: &str) -> HeldTextDraft {
        HeldTextDraft {
            obligation_id: obligation.to_owned(),
            session_key: format!("s:{chat}"),
            platform: "telegram".to_owned(),
            chat_id: chat.to_owned(),
            profile: None,
            content: content.to_owned(),
        }
    }

    #[test]
    fn a_replaced_sandbox_is_not_closed_under_its_active_user() {
        let mut lifecycle = SandboxLifecycle::new();
        let (sandbox, first) = lifecycle.open_sandbox("chat");
        let second = lifecycle.acquire_user(sandbox).unwrap();
        let retired = lifecycle.retire_active("chat").unwrap();
        assert_eq!(retired.id, sandbox);
        assert!(!lifecycle.cleanup_sandbox(sandbox));
        assert!(!lifecycle.is_closed(sandbox));
        assert!(!lifecycle.release_user(first));
        assert!(!lifecycle.is_closed(sandbox));
        assert!(lifecycle.release_user(second));
        assert!(lifecycle.is_closed(sandbox));
        assert_eq!(lifecycle.close_events(), &[sandbox]);
    }

    #[test]
    fn a_replaced_sandbox_closes_after_its_last_background_job() {
        let mut lifecycle = SandboxLifecycle::new();
        let (sandbox, user) = lifecycle.open_sandbox("jobs");
        lifecycle.begin_background_job(sandbox).unwrap();
        lifecycle.retire_active("jobs");
        assert!(!lifecycle.release_user(user));
        assert!(!lifecycle.is_closed(sandbox));
        assert!(lifecycle.finish_background_job(sandbox));
        assert!(lifecycle.is_closed(sandbox));
    }

    #[test]
    fn a_running_python_cell_keeps_its_replaced_sandbox_open_then_stops() {
        let mut lifecycle = SandboxLifecycle::new();
        let (sandbox, user) = lifecycle.open_sandbox("kernel");
        let kernel = lifecycle.attach_kernel(sandbox).unwrap();
        lifecycle.start_cell(kernel).unwrap();
        lifecycle.retire_active("kernel");
        assert!(!lifecycle.release_user(user));
        assert!(!lifecycle.is_closed(sandbox));
        assert!(lifecycle.finish_cell(kernel));
        assert!(lifecycle.is_closed(sandbox));
        assert_eq!(lifecycle.kernel_state(kernel), None);
        assert_eq!(lifecycle.stopped_kernel_count(), 1);
    }

    #[test]
    fn idle_python_is_stopped_before_the_replaced_sandbox_closes() {
        let mut lifecycle = SandboxLifecycle::new();
        let (sandbox, user) = lifecycle.open_sandbox("python");
        let kernel = lifecycle.attach_kernel(sandbox).unwrap();
        lifecycle.retire_active("python");
        assert_eq!(lifecycle.stop_idle_kernels(sandbox), 1);
        assert_eq!(lifecycle.kernel_state(kernel), Some(KernelState::Stopped));
        assert!(lifecycle.release_user(user));
        assert!(lifecycle.is_closed(sandbox));
        assert_eq!(lifecycle.stopped_kernel_count(), 1);
    }

    #[test]
    fn a_shared_container_closes_only_after_its_replacement() {
        let mut lifecycle = SandboxLifecycle::new();
        let container = lifecycle.create_container();
        let (old, old_user) = lifecycle.open_sandbox_in("chat", container).unwrap();
        lifecycle.retire_active("chat");
        let (new, new_user) = lifecycle.open_sandbox_in("chat", container).unwrap();
        assert!(!lifecycle.cleanup_sandbox(old));
        assert!(lifecycle.release_user(old_user));
        assert!(!lifecycle.container_is_closed(container));
        assert!(!lifecycle.release_user(new_user));
        assert!(!lifecycle.container_is_closed(container));
        assert!(lifecycle.cleanup_sandbox(new));
        assert!(lifecycle.container_is_closed(container));
        assert_eq!(lifecycle.container_close_events(), &[container]);
        assert!(lifecycle.open_sandbox_in("again", container).is_err());
    }

    #[test]
    fn exit_stops_running_python_and_closes_every_container() {
        let mut lifecycle = SandboxLifecycle::new();
        let (sandbox, _user) = lifecycle.open_sandbox("chat");
        let kernel = lifecycle.attach_kernel(sandbox).unwrap();
        lifecycle.start_cell(kernel).unwrap();
        let container = lifecycle
            .sandboxes
            .get(&sandbox)
            .map(|record| record.container)
            .unwrap();
        lifecycle.shutdown_all();
        assert!(lifecycle.is_closed(sandbox));
        assert!(lifecycle.container_is_closed(container));
        assert_eq!(lifecycle.stopped_kernel_count(), 1);
    }

    #[test]
    fn a_sandbox_question_never_outlives_its_command() {
        let call = SandboxCall::new();
        let outcome = ask_sandbox_question(&call, || {
            call.finish();
            true
        });
        assert_eq!(outcome, SandboxQuestionOutcome::CallEnded);
        assert!(call.question_dropped());
        assert_eq!(
            call.refuse_after_dropped_question().unwrap_err(),
            SandboxCallEnded
        );
        let stopped = SandboxCall::new();
        let outcome = ask_sandbox_question(&stopped, || {
            stopped.set_interrupted(true);
            true
        });
        assert_eq!(outcome, SandboxQuestionOutcome::Interrupted);
        assert!(stopped.refuse_after_dropped_question().is_err());
    }

    #[test]
    fn a_question_that_ends_cleanly_still_allows_the_command() {
        let call = SandboxCall::new();
        assert_eq!(
            ask_sandbox_question(&call, || true),
            SandboxQuestionOutcome::Allowed
        );
        assert!(call.refuse_after_dropped_question().is_ok());
        let denied = SandboxCall::new();
        assert_eq!(
            ask_sandbox_question(&denied, || false),
            SandboxQuestionOutcome::Denied
        );
    }

    #[test]
    fn waiting_for_a_person_does_not_charge_the_command_deadline() {
        let deadline = CommandDeadline::new(Duration::from_secs(1));
        assert_eq!(
            deadline.remaining_after_human_wait(
                Duration::from_millis(4_000),
                Duration::from_millis(3_500)
            ),
            Duration::from_millis(500)
        );
        assert_eq!(
            deadline
                .remaining_after_human_wait(Duration::from_millis(4_000), Duration::from_secs(0)),
            Duration::ZERO
        );
    }

    #[test]
    fn a_finished_command_is_never_rerun_after_a_failed_directory_check() {
        let rejected = finalize_finished_command("work", "scratch", DirectoryCheck::Rejected, 0);
        assert_eq!(rejected.cwd, "work");
        assert!(!rejected.cwd_accepted && !rejected.rerun_requested);
        let unavailable =
            finalize_finished_command("work", "scratch", DirectoryCheck::Unavailable, 7);
        assert_eq!(unavailable.exit_code, 7);
        assert_eq!(unavailable.cwd, "work");
        assert!(!unavailable.rerun_requested);
        let accepted = finalize_finished_command("work", "project", DirectoryCheck::Accepted, 0);
        assert_eq!(accepted.cwd, "project");
        assert!(accepted.cwd_accepted && !accepted.rerun_requested);
    }

    #[test]
    fn python_is_never_reused_from_a_replaced_sandbox() {
        assert_eq!(
            kernel_reuse_decision(true, true),
            KernelReuseDecision::StopAndRespawn
        );
        assert_eq!(
            kernel_reuse_decision(true, false),
            KernelReuseDecision::Reuse
        );
        assert_eq!(
            kernel_reuse_decision(false, false),
            KernelReuseDecision::Fresh
        );
    }

    fn catalog() -> ToolsetCatalog {
        let mut builtins = BTreeMap::new();
        builtins.insert(
            "hermes-cli".to_owned(),
            ToolsetSpec {
                tools: [
                    "terminal",
                    "process_manage",
                    "read_file",
                    "write_file",
                    "patch",
                    "search_files",
                    "web_search",
                    "web_extract",
                    "execute_code",
                    "text_to_speech",
                    "session_search",
                    "manage_connections",
                    "delegate_task",
                    "x_search",
                ]
                .iter()
                .map(|tool| (*tool).to_owned())
                .collect(),
                includes: Vec::new(),
            },
        );
        builtins.insert(
            "file".to_owned(),
            ToolsetSpec::tools(&["read_file", "write_file", "patch", "search_files"]),
        );
        builtins.insert(
            "web".to_owned(),
            ToolsetSpec::tools(&["web_search", "web_extract"]),
        );
        builtins.insert(
            "terminal".to_owned(),
            ToolsetSpec::tools(&["terminal", "process_manage"]),
        );
        builtins.insert(
            "code_execution".to_owned(),
            ToolsetSpec::tools(&["execute_code"]),
        );
        builtins.insert("tts".to_owned(), ToolsetSpec::tools(&["text_to_speech"]));
        builtins.insert(
            "session_search".to_owned(),
            ToolsetSpec::tools(&["session_search"]),
        );
        builtins.insert(
            "connections".to_owned(),
            ToolsetSpec::tools(&["manage_connections"]),
        );
        builtins.insert(
            "delegation".to_owned(),
            ToolsetSpec::tools(&["delegate_task"]),
        );
        builtins.insert("kanban".to_owned(), ToolsetSpec::tools(&["kanban_show"]));
        builtins.insert("clarify".to_owned(), ToolsetSpec::tools(&["clarify"]));
        builtins.insert("memory".to_owned(), ToolsetSpec::tools(&["memory"]));
        let mut plugin_toolsets = BTreeSet::new();
        plugin_toolsets.insert("spotify".to_owned());
        ToolsetCatalog {
            builtins,
            plugin_toolsets,
            mcp_toolsets: BTreeMap::new(),
            registered_toolsets: BTreeSet::new(),
            session_platforms: BTreeSet::new(),
        }
    }

    fn set(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    fn profile_limits(toolsets: Option<&[&str]>, disabled: &[&str]) -> ProfileToolLimits {
        ProfileToolLimits::new(toolsets.map(set), set(disabled))
    }

    #[test]
    fn a_profile_saved_tool_list_caps_the_routed_child() {
        let catalog = catalog();
        let parent_enabled = set(&["hermes-cli", "x_search", "crm"]);
        let parent_disabled = BTreeSet::new();
        let limits = profile_limits(Some(&["web", "spotify", "no_mcp"]), &[]);
        let plan = build_delegated_child(
            &catalog,
            &DelegationRequest {
                parent_enabled: &parent_enabled,
                parent_disabled: &parent_disabled,
                requested_toolsets: None,
                orchestrator_enabled: true,
                child_depth: 1,
                max_spawn: 2,
                inherit_mcp_toolsets: false,
                limits: Some(&limits),
            },
        );
        assert_eq!(plan.enabled_toolsets, vec!["web".to_owned()]);
        assert_eq!(plan.role, DelegationRole::Leaf);
        let names = catalog.select_tool_names(&plan.enabled_toolsets, &plan.disabled_toolsets);
        assert_eq!(names, set(&["web_search", "web_extract"]));
    }

    #[test]
    fn a_profile_that_never_saved_a_list_leaves_the_parent_tools_alone() {
        let catalog = catalog();
        let parent_enabled = set(&["web", "terminal", "crm"]);
        let parent_disabled = BTreeSet::new();
        let limits = profile_limits(None, &["tts"]);
        let plan = build_delegated_child(
            &catalog,
            &DelegationRequest {
                parent_enabled: &parent_enabled,
                parent_disabled: &parent_disabled,
                requested_toolsets: None,
                orchestrator_enabled: false,
                child_depth: 1,
                max_spawn: 2,
                inherit_mcp_toolsets: false,
                limits: Some(&limits),
            },
        );
        assert!(plan.enabled_toolsets.contains(&"web".to_owned()));
        assert!(plan.enabled_toolsets.contains(&"terminal".to_owned()));
        assert!(plan.enabled_toolsets.contains(&"crm".to_owned()));
        assert!(plan.disabled_toolsets.contains(&"tts".to_owned()));
    }

    #[test]
    fn a_profile_disabled_toolset_joins_the_childs_disabled_list() {
        let catalog = catalog();
        let parent_enabled = set(&["hermes-cli"]);
        let parent_disabled = set(&["tts"]);
        let limits = profile_limits(None, &["code_execution", "connections"]);
        let plan = build_delegated_child(
            &catalog,
            &DelegationRequest {
                parent_enabled: &parent_enabled,
                parent_disabled: &parent_disabled,
                requested_toolsets: None,
                orchestrator_enabled: true,
                child_depth: 1,
                max_spawn: 2,
                inherit_mcp_toolsets: false,
                limits: Some(&limits),
            },
        );
        assert!(plan.disabled_toolsets.contains(&"tts".to_owned()));
        assert!(
            plan.disabled_toolsets
                .contains(&"code_execution".to_owned())
        );
        assert!(plan.disabled_toolsets.contains(&"connections".to_owned()));
        let names = catalog.select_tool_names(&plan.enabled_toolsets, &plan.disabled_toolsets);
        assert!(!names.contains("execute_code"));
        assert!(!names.contains("manage_connections"));
        assert!(!names.contains("text_to_speech"));
    }

    #[test]
    fn a_profile_that_may_not_delegate_forces_a_leaf() {
        let catalog = catalog();
        let parent_enabled = set(&["hermes-cli"]);
        let parent_disabled = BTreeSet::new();
        let limits = profile_limits(Some(&["delegation", "web"]), &["delegation"]);
        let plan = build_delegated_child(
            &catalog,
            &DelegationRequest {
                parent_enabled: &parent_enabled,
                parent_disabled: &parent_disabled,
                requested_toolsets: None,
                orchestrator_enabled: true,
                child_depth: 1,
                max_spawn: 2,
                inherit_mcp_toolsets: false,
                limits: Some(&limits),
            },
        );
        assert_eq!(plan.role, DelegationRole::Leaf);
        assert!(!plan.enabled_toolsets.contains(&"delegation".to_owned()));
        assert!(plan.disabled_toolsets.contains(&"delegation".to_owned()));
    }

    #[test]
    fn an_mcp_server_never_falls_through_to_a_builtin_of_the_same_name() {
        let catalog = catalog();
        let parent_enabled = set(&["mcp-file", "mcp-crm"]);
        let parent_disabled = BTreeSet::new();
        let limits = profile_limits(Some(&["file", "crm"]), &[]);
        let plan = build_delegated_child(
            &catalog,
            &DelegationRequest {
                parent_enabled: &parent_enabled,
                parent_disabled: &parent_disabled,
                requested_toolsets: None,
                orchestrator_enabled: false,
                child_depth: 1,
                max_spawn: 2,
                inherit_mcp_toolsets: false,
                limits: Some(&limits),
            },
        );
        assert!(plan.enabled_toolsets.contains(&"mcp-file".to_owned()));
        assert!(plan.enabled_toolsets.contains(&"mcp-crm".to_owned()));
        assert!(!plan.enabled_toolsets.contains(&"file".to_owned()));
        let names = catalog.select_tool_names(&plan.enabled_toolsets, &plan.disabled_toolsets);
        assert!(!names.contains("read_file"));
        assert!(!names.contains("write_file"));
    }

    #[test]
    fn mcp_servers_with_their_own_tools_resolve_exactly() {
        let mut catalog = catalog();
        catalog.mcp_toolsets.insert(
            "mcp-file".to_owned(),
            vec!["mcp_file_read".to_owned(), "mcp_file_write".to_owned()],
        );
        let names = catalog.select_tool_names(&["mcp-file".to_owned()], &[]);
        assert_eq!(names, set(&["mcp_file_read", "mcp_file_write"]));
        assert!(!names.contains("read_file"));
    }

    #[test]
    fn wildcards_expand_before_the_profile_cap() {
        let catalog = catalog();
        let parent_enabled = set(&["all"]);
        let parent_disabled = BTreeSet::new();
        let limits = profile_limits(Some(&["web", "no_mcp"]), &[]);
        let plan = build_delegated_child(
            &catalog,
            &DelegationRequest {
                parent_enabled: &parent_enabled,
                parent_disabled: &parent_disabled,
                requested_toolsets: None,
                orchestrator_enabled: false,
                child_depth: 1,
                max_spawn: 2,
                inherit_mcp_toolsets: false,
                limits: Some(&limits),
            },
        );
        let names = catalog.select_tool_names(&plan.enabled_toolsets, &plan.disabled_toolsets);
        assert_eq!(names, set(&["web_search", "web_extract"]));
    }

    #[test]
    fn a_route_cap_is_intersected_with_the_parent() {
        let catalog = catalog();
        let parent_enabled = set(&["hermes-cli"]);
        let parent_disabled = BTreeSet::new();
        let requested = vec!["web".to_owned(), "spotify".to_owned()];
        let plan = build_delegated_child(
            &catalog,
            &DelegationRequest {
                parent_enabled: &parent_enabled,
                parent_disabled: &parent_disabled,
                requested_toolsets: Some(requested.as_slice()),
                orchestrator_enabled: true,
                child_depth: 1,
                max_spawn: 2,
                inherit_mcp_toolsets: false,
                limits: None,
            },
        );
        assert_eq!(plan.enabled_toolsets, vec!["web".to_owned()]);
        assert_eq!(plan.role, DelegationRole::Leaf);
    }

    #[test]
    fn a_narrow_child_still_inherits_parent_mcp_servers_when_asked() {
        let catalog = catalog();
        let parent_enabled = set(&["web", "mcp-crm"]);
        let parent_disabled = BTreeSet::new();
        let requested = vec!["web".to_owned()];
        let plan = build_delegated_child(
            &catalog,
            &DelegationRequest {
                parent_enabled: &parent_enabled,
                parent_disabled: &parent_disabled,
                requested_toolsets: Some(requested.as_slice()),
                orchestrator_enabled: false,
                child_depth: 1,
                max_spawn: 2,
                inherit_mcp_toolsets: true,
                limits: None,
            },
        );
        assert!(plan.enabled_toolsets.contains(&"mcp-crm".to_owned()));
    }

    #[test]
    fn an_external_process_with_tools_off_allows_a_side_request() {
        let profile = ExternalProcessProfile::tool_free("process");
        let context = SideRequestContext {
            provider_name: "process",
            base_url: "process://process",
            api_mode: "chat",
            is_external_process: true,
            parent_can_emit_tool_calls: true,
            profile: &profile,
        };
        assert!(side_requests_allowed(&context, false));
        assert_eq!(side_request_refusal(&context, false), None);
    }

    #[test]
    fn an_undeclared_external_process_still_runs_its_own_tools() {
        let profile = ExternalProcessProfile {
            provider: "process".to_owned(),
            ..ExternalProcessProfile::default()
        };
        let context = SideRequestContext {
            provider_name: "process",
            base_url: "process://process",
            api_mode: "chat",
            is_external_process: true,
            parent_can_emit_tool_calls: true,
            profile: &profile,
        };
        assert_eq!(
            side_request_refusal(&context, false),
            Some(SideRequestRefusal::AgentProvider)
        );
    }

    #[test]
    fn an_argv_override_ends_the_tool_free_promise() {
        let profile =
            ExternalProcessProfile::tool_free("process").with_args_env_var("TEST_PROCESS_ARGS");
        let context = SideRequestContext {
            provider_name: "process",
            base_url: "process://process",
            api_mode: "chat",
            is_external_process: true,
            parent_can_emit_tool_calls: true,
            profile: &profile,
        };
        assert!(side_requests_allowed(&context, false));
        assert_eq!(
            side_request_refusal(&context, true),
            Some(SideRequestRefusal::AgentProvider)
        );
        let mut environment = BTreeMap::new();
        environment.insert("TEST_PROCESS_ARGS".to_owned(), "  ".to_owned());
        assert!(!argv_override_present(&profile, &environment));
        assert!(side_requests_allowed(&context, false));
        environment.insert("TEST_PROCESS_ARGS".to_owned(), "--tools Bash".to_owned());
        assert!(argv_override_present(&profile, &environment));
        assert!(!side_requests_allowed(&context, true));
    }

    #[test]
    fn an_acp_url_ignores_the_tool_free_profile() {
        let profile = ExternalProcessProfile::tool_free("process");
        for base_url in ["acp://process", "ACP+TCP://Process"] {
            let context = SideRequestContext {
                provider_name: "process",
                base_url,
                api_mode: "chat",
                is_external_process: true,
                parent_can_emit_tool_calls: true,
                profile: &profile,
            };
            assert_eq!(
                side_request_refusal(&context, false),
                Some(SideRequestRefusal::AgentProvider)
            );
        }
    }

    #[test]
    fn a_codex_app_server_and_a_tool_less_parent_refuse_side_requests() {
        let profile = ExternalProcessProfile::tool_free("process");
        let codex = SideRequestContext {
            provider_name: "process",
            base_url: "process://process",
            api_mode: "codex_app_server",
            is_external_process: true,
            parent_can_emit_tool_calls: true,
            profile: &profile,
        };
        assert_eq!(
            side_request_refusal(&codex, false),
            Some(SideRequestRefusal::AgentProvider)
        );
        let no_tools = SideRequestContext {
            provider_name: "plain",
            base_url: "https://api.example.invalid/v1",
            api_mode: "chat",
            is_external_process: false,
            parent_can_emit_tool_calls: false,
            profile: &profile,
        };
        assert_eq!(
            side_request_refusal(&no_tools, false),
            Some(SideRequestRefusal::ParentCannotEmitToolCalls)
        );
        let moa = SideRequestContext {
            provider_name: "moa",
            ..no_tools
        };
        assert_eq!(
            side_request_refusal(&moa, false),
            Some(SideRequestRefusal::Moa)
        );
    }

    #[test]
    fn a_redacted_debug_never_prints_the_base_url() {
        let profile = ExternalProcessProfile::tool_free("process");
        let context = SideRequestContext {
            provider_name: "process",
            base_url: "https://example.invalid/private-endpoint",
            api_mode: "chat",
            is_external_process: true,
            parent_can_emit_tool_calls: true,
            profile: &profile,
        };
        let rendered = format!("{context:?}");
        assert!(rendered.contains("<redacted>"));
        assert!(!rendered.contains("private-endpoint"));
    }

    #[test]
    fn a_held_text_waits_without_a_timer_or_attempt() {
        let mut ledger = PeerWaitLedger::default();
        let id = ledger
            .hold_refused_text(
                draft("o1", "a", "the report"),
                "send refused: peer_must_write_first",
                100,
            )
            .unwrap();
        assert_eq!(ledger.attempts(id), Some(0));
        assert!(ledger.timer_retry_rows(10_000).is_empty());
        assert!(!ledger.timer_retry_wanted(id));
        let wanted = |_key: &str, _held: u64| true;
        assert_eq!(
            ledger.claim_next_after_peer_wrote("telegram", "b", None, 10_000, &wanted),
            PeerWriteClaim::None
        );
        assert_eq!(ledger.attempts(id), Some(0));
    }

    #[test]
    fn a_refused_reply_waits_for_its_own_chat_and_profile() {
        let mut ledger = PeerWaitLedger::default();
        let first = ledger
            .hold_refused_text(draft("a", "a", "answer a"), PEER_WAIT_ERROR, 100)
            .unwrap();
        let other = HeldTextDraft {
            profile: Some("other".to_owned()),
            ..draft("b", "a", "other bot")
        };
        let _other = ledger
            .hold_refused_text(other, PEER_WAIT_ERROR, 100)
            .unwrap();
        let wanted = |_key: &str, _held: u64| true;
        assert_eq!(
            ledger.claim_next_after_peer_wrote("telegram", "b", None, 200, &wanted),
            PeerWriteClaim::None
        );
        let PeerWriteClaim::Claimed(claimed) =
            ledger.claim_next_after_peer_wrote("telegram", "a", None, 200, &wanted)
        else {
            panic!("the held reply was not claimed");
        };
        assert_eq!(claimed.id, first);
        assert_eq!(claimed.attempts, 1);
        assert_eq!(
            claimed.render_late_text(),
            format!("{}answer a", PEER_WAIT_MARKER)
        );
        ledger.record_send_result(first, true, "").unwrap();
        assert_eq!(ledger.state(first), Some(HeldTextState::Delivered));
        // The other profile's reply is still owed. With no recorded turn start
        // every held reply counts as answering, so auto-resume leaves s:a alone.
        assert_eq!(ledger.state(_other), Some(HeldTextState::Failed));
        assert!(
            ledger
                .pending_resume_sessions(&BTreeMap::new())
                .contains("s:a")
        );
        let mut newer_turn = BTreeMap::new();
        newer_turn.insert("s:a".to_owned(), 200);
        assert!(ledger.pending_resume_sessions(&newer_turn).is_empty());
    }

    #[test]
    fn a_contact_write_releases_oldest_first_and_stops_at_a_renewed_refusal() {
        let mut ledger = PeerWaitLedger::default();
        let one = ledger
            .hold_refused_text(draft("one", "a", "n1"), PEER_WAIT_ERROR, 100)
            .unwrap();
        let two = ledger
            .hold_refused_text(draft("two", "a", "n2"), PEER_WAIT_ERROR, 101)
            .unwrap();
        let wanted = |_key: &str, _held: u64| true;
        let mut attempts = Vec::new();
        let sent =
            ledger.redeliver_after_peer_wrote("telegram", "a", None, "hi", 200, wanted, |claim| {
                attempts.push(claim.content.clone());
                claim.id == one
            });
        assert_eq!(sent, 1);
        assert_eq!(attempts, vec!["n1".to_owned(), "n2".to_owned()]);
        assert_eq!(ledger.state(one), Some(HeldTextState::Delivered));
        assert_eq!(ledger.state(two), Some(HeldTextState::Failed));
        assert_eq!(ledger.attempts(two), Some(1));
    }

    #[test]
    fn a_slash_command_releases_nothing() {
        let mut ledger = PeerWaitLedger::default();
        let id = ledger
            .hold_refused_text(draft("one", "a", "n1"), PEER_WAIT_ERROR, 100)
            .unwrap();
        let sent = ledger.redeliver_after_peer_wrote(
            "telegram",
            "a",
            None,
            "/new",
            200,
            |_key: &str, _held: u64| true,
            |_claim| true,
        );
        assert_eq!(sent, 0);
        assert_eq!(ledger.state(id), Some(HeldTextState::Failed));
        assert_eq!(ledger.attempts(id), Some(0));
    }

    #[test]
    fn a_reset_or_deleted_conversation_drops_its_held_text() {
        let mut ledger = PeerWaitLedger::default();
        let reset = ledger
            .hold_refused_text(draft("reset", "a", "old"), PEER_WAIT_ERROR, 100)
            .unwrap();
        let deleted = ledger
            .hold_refused_text(draft("deleted", "b", "gone"), PEER_WAIT_ERROR, 100)
            .unwrap();
        let sent = ledger.redeliver_after_peer_wrote(
            "telegram",
            "a",
            None,
            "hi",
            300,
            |_session: &str, held: u64| conversation_still_wants(held, 200, true),
            |_claim| true,
        );
        assert_eq!(sent, 0);
        assert_eq!(ledger.state(reset), Some(HeldTextState::Abandoned));
        let sent = ledger.redeliver_after_peer_wrote(
            "telegram",
            "b",
            None,
            "hi",
            300,
            |_session: &str, held: u64| conversation_still_wants(held, 100, false),
            |_claim| true,
        );
        assert_eq!(sent, 0);
        assert_eq!(ledger.state(deleted), Some(HeldTextState::Abandoned));
    }

    #[test]
    fn a_quiet_chat_gets_only_the_newest_held_texts() {
        let mut ledger = PeerWaitLedger::default();
        for index in 0..(PEER_WAIT_MAX_PER_CHAT + 2) {
            let id = format!("n{index}");
            let content = format!("text {index}");
            let created = 100 + u64::try_from(index).unwrap();
            ledger
                .hold_refused_text(draft(&id, "a", &content), PEER_WAIT_ERROR, created)
                .unwrap();
        }
        let wanted = |_key: &str, _held: u64| true;
        let mut released = Vec::new();
        loop {
            let PeerWriteClaim::Claimed(claimed) =
                ledger.claim_next_after_peer_wrote("telegram", "a", None, 1_000, &wanted)
            else {
                break;
            };
            released.push(claimed.content.clone());
            ledger.record_send_result(claimed.id, true, "").unwrap();
        }
        let expected_last = format!("text {}", PEER_WAIT_MAX_PER_CHAT + 1);
        assert_eq!(released.len(), PEER_WAIT_MAX_PER_CHAT);
        assert_eq!(released.first().map(String::as_str), Some("text 2"));
        assert_eq!(
            released.last().map(String::as_str),
            Some(expected_last.as_str())
        );
        let abandoned = ledger
            .rows()
            .filter(|row| row.state == HeldTextState::Abandoned)
            .count();
        assert_eq!(abandoned, 2);
    }

    #[test]
    fn a_held_text_older_than_its_turn_does_not_suppress_a_resume() {
        let mut ledger = PeerWaitLedger::default();
        ledger
            .hold_refused_text(draft("old", "a", "old answer"), PEER_WAIT_ERROR, 100)
            .unwrap();
        let mut starts = BTreeMap::new();
        starts.insert("s:a".to_owned(), 200);
        assert!(ledger.pending_resume_sessions(&starts).is_empty());
        starts.insert("s:a".to_owned(), 100);
        assert!(ledger.pending_resume_sessions(&starts).contains("s:a"));
        let mut fresh = PeerWaitLedger::default();
        fresh
            .hold_refused_text(draft("new", "b", "new answer"), PEER_WAIT_ERROR, 300)
            .unwrap();
        let mut later = BTreeMap::new();
        later.insert("s:b".to_owned(), 250);
        assert!(fresh.pending_resume_sessions(&later).contains("s:b"));
    }

    #[test]
    fn stale_rows_are_dropped_and_never_delivered() {
        let mut ledger = PeerWaitLedger::default();
        let expired = ledger
            .hold_refused_text(draft("old", "a", "old"), PEER_WAIT_ERROR, 0)
            .unwrap();
        let stale = u64::try_from(PEER_WAIT_STALE_AFTER.as_millis()).unwrap() + 1;
        let sent = ledger.redeliver_after_peer_wrote(
            "telegram",
            "a",
            None,
            "hi",
            stale,
            |_key: &str, _held: u64| true,
            |_claim| true,
        );
        assert_eq!(sent, 0);
        assert_eq!(ledger.state(expired), Some(HeldTextState::Abandoned));
    }

    #[test]
    fn each_cron_run_owes_its_own_report() {
        assert_ne!(
            cron_obligation_id("job", "run-1", true),
            cron_obligation_id("job", "run-2", true)
        );
        assert_eq!(cron_obligation_id("job", "run-1", false), "job:job");
        let mut ledger = PeerWaitLedger::default();
        let first = ledger
            .hold_refused_text(
                HeldTextDraft {
                    obligation_id: cron_obligation_id("job", "run-1", true),
                    ..draft("unused", "a", "the report")
                },
                PEER_WAIT_ERROR,
                100,
            )
            .unwrap();
        let second = ledger
            .hold_refused_text(
                HeldTextDraft {
                    obligation_id: cron_obligation_id("job", "run-2", true),
                    ..draft("unused", "a", "the report")
                },
                PEER_WAIT_ERROR,
                101,
            )
            .unwrap();
        assert_ne!(first, second);
    }

    #[test]
    fn duplicate_obligations_and_foreign_errors_are_refused() {
        let mut ledger = PeerWaitLedger::default();
        assert_eq!(
            ledger.hold_refused_text(draft("one", "a", "x"), "offline", 1),
            Err(PeerWaitLedgerError::NotPeerWait)
        );
        ledger
            .hold_refused_text(draft("one", "a", "x"), PEER_WAIT_ERROR, 1)
            .unwrap();
        assert_eq!(
            ledger.hold_refused_text(draft("one", "a", "x"), PEER_WAIT_ERROR, 2),
            Err(PeerWaitLedgerError::DuplicateObligation)
        );
    }

    #[test]
    fn held_text_debug_redacts_content_and_chat() {
        let mut ledger = PeerWaitLedger::default();
        let id = ledger
            .hold_refused_text(
                draft("one", "chat-private", "private words"),
                PEER_WAIT_ERROR,
                1,
            )
            .unwrap();
        let rendered = format!("{:?}", ledger.row(id).unwrap());
        assert!(rendered.contains("<redacted>"));
        assert!(!rendered.contains("private"));
        assert!(!rendered.contains("chat-private"));
    }

    #[test]
    fn progress_grouping_parses_latest_and_keeps_the_default() {
        assert_eq!(
            ToolProgressGrouping::parse("latest"),
            ToolProgressGrouping::Latest
        );
        assert_eq!(
            ToolProgressGrouping::parse("separate"),
            ToolProgressGrouping::Separate
        );
        assert_eq!(
            ToolProgressGrouping::parse("unknown"),
            ToolProgressGrouping::Accumulate
        );
        assert_eq!(ToolProgressGrouping::default().as_str(), "accumulate");
        assert!(ToolProgressGrouping::Latest.is_latest());
    }

    #[test]
    fn latest_replaces_only_tool_actions_and_keeps_hints() {
        let mut view = ToolProgressView::default();
        view.absorb_action("Reading a file");
        view.absorb_text("a hint");
        view.absorb_action("Running a command");
        assert_eq!(
            view.lines(),
            vec!["a hint".to_owned(), "Running a command".to_owned()]
        );
        view.absorb_text("a thought");
        assert_eq!(view.lines().len(), 3);
        view.clear_action();
        assert_eq!(
            view.lines(),
            vec!["a hint".to_owned(), "a thought".to_owned()]
        );
    }

    #[derive(Debug, Default)]
    struct FakeTransport {
        edits: bool,
        message_id: Option<String>,
        log: Vec<(&'static str, String)>,
    }

    impl FakeTransport {
        fn editable() -> Self {
            Self {
                edits: true,
                message_id: Some("m1".to_owned()),
                log: Vec::new(),
            }
        }

        fn frozen() -> Self {
            Self {
                edits: false,
                message_id: Some("m1".to_owned()),
                log: Vec::new(),
            }
        }

        fn unnamed() -> Self {
            Self {
                edits: true,
                message_id: None,
                log: Vec::new(),
            }
        }
    }

    impl ProgressTransport for FakeTransport {
        fn send_progress(&mut self, text: &str) -> ProgressAck {
            self.log.push(("send", text.to_owned()));
            match &self.message_id {
                Some(id) => ProgressAck::with_message_id(id.clone()),
                None => ProgressAck::unnamed(),
            }
        }

        fn edit_progress(&mut self, _message_id: &str, text: &str) -> bool {
            self.log.push(("edit", text.to_owned()));
            self.edits
        }
    }

    #[test]
    fn latest_posts_one_live_message_and_edits_it() {
        let mut publisher = LatestToolProgress::new();
        let mut transport = FakeTransport::editable();
        assert_eq!(
            publisher.emit_action("Reading a file", &mut transport),
            ProgressPublication::Sent
        );
        assert_eq!(
            publisher.emit_action("Running a command", &mut transport),
            ProgressPublication::Edited
        );
        assert_eq!(
            publisher.emit_text("a hint", &mut transport),
            ProgressPublication::Edited
        );
        assert_eq!(
            publisher.emit_action("Using my_tool", &mut transport),
            ProgressPublication::Edited
        );
        publisher.finish(&mut transport);
        assert_eq!(
            transport
                .log
                .iter()
                .filter(|entry| entry.0 == "send")
                .count(),
            1
        );
        assert_eq!(
            publisher.view().lines(),
            vec!["a hint".to_owned(), "Using my_tool".to_owned()]
        );
        assert_eq!(
            transport.log.last().map(|entry| entry.1.as_str()),
            Some("a hint\nUsing my_tool")
        );
        assert_eq!(publisher.message_id(), Some("m1"));
    }

    #[test]
    fn a_refused_edit_never_becomes_a_message_per_tool() {
        let mut publisher = LatestToolProgress::new();
        let mut transport = FakeTransport::frozen();
        publisher.emit_action("Reading a file", &mut transport);
        assert_eq!(
            publisher.emit_action("Running a command", &mut transport),
            ProgressPublication::Skipped
        );
        assert_eq!(
            publisher.emit_text("a hint", &mut transport),
            ProgressPublication::Sent
        );
        assert_eq!(
            publisher.emit_action("Using my_tool", &mut transport),
            ProgressPublication::Skipped
        );
        publisher.finish(&mut transport);
        let sends: Vec<&str> = transport
            .log
            .iter()
            .filter(|entry| entry.0 == "send")
            .map(|entry| entry.1.as_str())
            .collect();
        assert_eq!(sends, vec!["Reading a file", "a hint"]);
    }

    #[test]
    fn a_platform_naming_no_message_sends_no_tool_message_after_the_first() {
        let mut publisher = LatestToolProgress::new();
        let mut transport = FakeTransport::unnamed();
        publisher.emit_action("Reading a file", &mut transport);
        assert_eq!(
            publisher.emit_action("Running a command", &mut transport),
            ProgressPublication::Skipped
        );
        assert_eq!(
            publisher.emit_text("a hint", &mut transport),
            ProgressPublication::Sent
        );
        publisher.finish(&mut transport);
        let sends: Vec<&str> = transport
            .log
            .iter()
            .filter(|entry| entry.0 == "send")
            .map(|entry| entry.1.as_str())
            .collect();
        assert_eq!(sends, vec!["Reading a file", "a hint"]);
    }

    #[test]
    fn a_task_card_fallback_names_the_newest_running_task_once() {
        let tasks = vec![
            ProgressTask {
                title: "slow - secret preview".to_owned(),
                status: TaskStatus::Running,
            },
            ProgressTask {
                title: "quick - another secret".to_owned(),
                status: TaskStatus::Running,
            },
            ProgressTask {
                title: "done - hidden".to_owned(),
                status: TaskStatus::Complete,
            },
        ];
        let text = latest_task_card_text(&tasks).unwrap();
        assert!(text.contains("quick (running)"));
        assert!(!text.contains("secret"));
        let mut fallback = LatestTaskCard::new();
        let mut transport = FakeTransport::editable();
        assert!(fallback.publish(&tasks, &mut transport));
        assert!(!fallback.publish(&tasks, &mut transport));
        assert_eq!(transport.log.len(), 1);
        assert!(fallback.published());
    }
}
