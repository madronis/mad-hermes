//! Memory-provider surface routing, conversation scope, and harness invariant.
//!
//! Status and warning callbacks are available only on local interactive
//! surfaces that render them out of band. Messaging chats receive notices but
//! never provider status or warning callbacks. Compaction helpers retain the
//! real conversation identity and explicitly run in the `flush` agent context.
//!
//! [`ProviderHarness`] registers cleanup as setup lands, unwinds it after any
//! setup error, and closes the provider before restoring hooks on normal exit.
//! Recall assertions inspect only the newest user row, where the host injects
//! memory context, rather than finding an old fact elsewhere in history.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;

use serde_json::Value;

/// Opening tag of the host's memory recall injection.
pub const MEMORY_CONTEXT_OPEN: &str = "<memory-context>";
/// Closing tag of the host's memory recall injection.
pub const MEMORY_CONTEXT_CLOSE: &str = "</memory-context>";

/// Presentation surface known by the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemorySurface {
    /// Interactive terminal with out-of-band status.
    Cli,
    /// Local terminal UI with out-of-band status.
    Tui,
    /// Local desktop UI with out-of-band status.
    Desktop,
    /// Messaging chat where a status callback becomes chat traffic.
    Messaging(String),
    /// Scheduler context, not an interactive display.
    Cron,
    /// Delegated child context, not an interactive display.
    Subagent,
    /// Unknown surface, denied local-only callbacks by default.
    Other(String),
}

impl MemorySurface {
    /// Resolve a platform name without assuming unknown names are local.
    #[must_use]
    pub fn from_platform(platform: &str) -> Self {
        match platform {
            "cli" => Self::Cli,
            "tui" => Self::Tui,
            "desktop" => Self::Desktop,
            "cron" => Self::Cron,
            "subagent" => Self::Subagent,
            "telegram" | "slack" | "discord" | "feishu" | "whatsapp" | "matrix" => {
                Self::Messaging(platform.to_owned())
            }
            other => Self::Other(other.to_owned()),
        }
    }

    /// Whether provider status and warning callbacks may cross to this surface.
    #[must_use]
    pub const fn allows_status_and_warnings(&self) -> bool {
        matches!(self, Self::Cli | Self::Tui | Self::Desktop)
    }
}

/// Kind assigned to a provider line emitted through the late-bound bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryEventKind {
    /// Ordinary provider lifecycle status.
    Lifecycle,
    /// Degraded backend or provider warning.
    Warning,
    /// Important provider notice allowed on every surface.
    Notice,
}

/// Destination resolved at emission time, not at provider construction time.
pub trait MemoryEventSink {
    /// Emit one already classified provider event.
    fn emit(&mut self, kind: MemoryEventKind, text: &str);
}

/// Provider callback policy for one surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySurfaceCallbacks {
    /// Whether a status callback is installed.
    pub status: bool,
    /// Whether a warning callback is installed.
    pub warning: bool,
    /// Whether a notice callback is installed. This is always true.
    pub notice: bool,
}

impl MemorySurfaceCallbacks {
    /// Resolve callbacks for `surface`.
    #[must_use]
    pub const fn for_surface(surface: &MemorySurface) -> Self {
        let local = surface.allows_status_and_warnings();
        Self {
            status: local,
            warning: local,
            notice: true,
        }
    }

    /// Emit lifecycle status only where the callback contract includes it.
    pub fn emit_status<S: MemoryEventSink + ?Sized>(&self, sink: &mut S, text: &str) {
        if self.status {
            sink.emit(MemoryEventKind::Lifecycle, text);
        }
    }

    /// Emit a warning only where the callback contract includes it.
    pub fn emit_warning<S: MemoryEventSink + ?Sized>(&self, sink: &mut S, text: &str) {
        if self.warning {
            sink.emit(MemoryEventKind::Warning, text);
        }
    }

    /// Emit a provider notice on every surface.
    pub fn emit_notice<S: MemoryEventSink + ?Sized>(&self, sink: &mut S, text: &str) {
        if self.notice {
            sink.emit(MemoryEventKind::Notice, text);
        }
    }
}

/// Real conversation identity inherited by temporary compaction agents.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConversationIdentity {
    /// Original conversation platform.
    pub platform: String,
    /// Primary stable user identifier.
    pub user_id: Option<String>,
    /// Alternate platform user identifier.
    pub user_id_alt: Option<String>,
    /// Display user name, when the provider scopes by it.
    pub user_name: Option<String>,
    /// Stable chat identifier.
    pub chat_id: Option<String>,
    /// Display chat name.
    pub chat_name: Option<String>,
    /// Direct message, group, or other chat shape.
    pub chat_type: Option<String>,
    /// Optional thread within a chat.
    pub thread_id: Option<String>,
}

/// Memory scope supplied to a hygiene or manual-compaction helper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionMemoryScope {
    /// Original conversation identity, never a synthetic CLI identity.
    pub identity: ConversationIdentity,
    /// Stable gateway session key.
    pub gateway_session_key: String,
    /// Helper agent context recorded for the provider.
    pub agent_context: &'static str,
}

/// Why a temporary compaction agent cannot be scoped safely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingGatewaySessionKey;

impl fmt::Display for MissingGatewaySessionKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a compaction memory scope requires its gateway session key")
    }
}

impl Error for MissingGatewaySessionKey {}

/// Bind a hygiene or `/compress` helper to the real conversation and `flush`.
pub fn compaction_agent_scope(
    identity: &ConversationIdentity,
    gateway_session_key: &str,
) -> Result<CompactionMemoryScope, MissingGatewaySessionKey> {
    if gateway_session_key.trim().is_empty() {
        return Err(MissingGatewaySessionKey);
    }
    Ok(CompactionMemoryScope {
        identity: identity.clone(),
        gateway_session_key: gateway_session_key.to_owned(),
        agent_context: "flush",
    })
}

/// Hooks recorded by a provider harness in host call order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderHook {
    /// Provider initialization.
    Initialize,
    /// Beginning of one model turn.
    OnTurnStart,
    /// Synchronous recall read for the current turn.
    Prefetch,
    /// Persist a completed turn.
    SyncTurn,
    /// Prepare recall for a later turn.
    QueuePrefetch,
    /// Provider checkpoint before compaction.
    OnPreCompress,
    /// Session identity changed.
    OnSessionSwitch,
    /// Session transcript ended.
    OnSessionEnd,
    /// Explicit memory write.
    OnMemoryWrite,
    /// Delegation boundary.
    OnDelegation,
    /// Provider shutdown.
    Shutdown,
}

/// A hand-written hook sequence that the real host cannot produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostHookOrderError {
    /// A non-empty sequence must initialize first and shut down last.
    MissingLifecycleEnvelope,
    /// Initialization and shutdown each occur exactly once at their edges.
    MisplacedLifecycleHook,
    /// Recall was read outside an active turn.
    PrefetchOutsideTurn,
    /// Queueing after turn start and before recall invents a host order.
    QueueBetweenTurnStartAndPrefetch,
}

impl fmt::Display for HostHookOrderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::MissingLifecycleEnvelope => {
                "provider hooks must start with initialize and end with shutdown"
            }
            Self::MisplacedLifecycleHook => "provider lifecycle hook is duplicated or misplaced",
            Self::PrefetchOutsideTurn => "provider prefetch occurred outside an active turn",
            Self::QueueBetweenTurnStartAndPrefetch => {
                "queue_prefetch cannot be inserted between on_turn_start and prefetch"
            }
        };
        formatter.write_str(text)
    }
}

impl Error for HostHookOrderError {}

/// Validate the harness's host-order contract.
///
/// A later turn's prepared recall is queued after the previous turn's prefetch
/// or sync. Once `on_turn_start` fires, `prefetch` must happen before another
/// `queue_prefetch`; this catches tests that accidentally prepare recall after
/// a provider has cleared its turn-local state.
pub fn validate_host_hook_order(hooks: &[ProviderHook]) -> Result<(), HostHookOrderError> {
    if hooks.is_empty()
        || hooks.first() != Some(&ProviderHook::Initialize)
        || hooks.last() != Some(&ProviderHook::Shutdown)
    {
        return Err(HostHookOrderError::MissingLifecycleEnvelope);
    }
    let mut in_turn = false;
    for (index, hook) in hooks.iter().copied().enumerate() {
        let edge = index == 0 || index.saturating_add(1) == hooks.len();
        match hook {
            ProviderHook::Initialize if index != 0 => {
                return Err(HostHookOrderError::MisplacedLifecycleHook);
            }
            ProviderHook::Shutdown if !edge || index == 0 => {
                return Err(HostHookOrderError::MisplacedLifecycleHook);
            }
            ProviderHook::OnTurnStart => in_turn = true,
            ProviderHook::Prefetch => {
                if !in_turn {
                    return Err(HostHookOrderError::PrefetchOutsideTurn);
                }
                in_turn = false;
            }
            ProviderHook::QueuePrefetch if in_turn => {
                return Err(HostHookOrderError::QueueBetweenTurnStartAndPrefetch);
            }
            ProviderHook::SyncTurn => in_turn = false,
            _ => {}
        }
    }
    Ok(())
}

/// Extract the newest user text from one model request.
///
/// String content and text blocks are supported. A malformed newest user row
/// yields an empty string instead of exposing an older row as recall evidence.
#[must_use]
pub fn latest_user_input(messages: &[Value]) -> String {
    let Some(message) = messages
        .iter()
        .rev()
        .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))
    else {
        return String::new();
    };
    match message.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Extract the memory block from the newest user row, or an empty string.
/// Historical user rows are deliberately never searched.
#[must_use]
pub fn latest_recall(messages: &[Value]) -> String {
    let input = latest_user_input(messages);
    let Some(start) = input.find(MEMORY_CONTEXT_OPEN) else {
        return String::new();
    };
    let after_start = start.saturating_add(MEMORY_CONTEXT_OPEN.len());
    let Some(relative_end) = input[after_start..].find(MEMORY_CONTEXT_CLOSE) else {
        return String::new();
    };
    let end = after_start.saturating_add(relative_end);
    input.get(start..end).unwrap_or_default().to_owned()
}

/// Recorded model requests and their latest-user-only recall projection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProviderRequestLog {
    requests: Vec<Vec<Value>>,
    latest_user_inputs: Vec<String>,
}

impl ProviderRequestLog {
    /// Record one complete model request and its newest user row.
    pub fn record(&mut self, messages: &[Value]) {
        self.requests.push(messages.to_vec());
        self.latest_user_inputs.push(latest_user_input(messages));
    }

    /// Every complete request, including historical rows.
    #[must_use]
    pub fn requests(&self) -> &[Vec<Value>] {
        &self.requests
    }

    /// Latest user row from each request, aligned with [`Self::requests`].
    #[must_use]
    pub fn latest_user_inputs(&self) -> &[String] {
        &self.latest_user_inputs
    }

    /// Recall block from the newest request, or an empty string.
    #[must_use]
    pub fn latest_recall(&self) -> String {
        self.requests
            .last()
            .map_or_else(String::new, |messages| latest_recall(messages))
    }
}

/// Reverse-order cleanup registered immediately after each setup step.
#[derive(Default)]
pub struct CleanupStack {
    callbacks: Vec<Box<dyn FnOnce() + 'static>>,
}

impl fmt::Debug for CleanupStack {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CleanupStack")
            .field("callbacks", &self.callbacks.len())
            .finish()
    }
}

impl CleanupStack {
    /// Register one undo action immediately after its corresponding setup step.
    pub fn defer<F>(&mut self, cleanup: F)
    where
        F: FnOnce() + 'static,
    {
        self.callbacks.push(Box::new(cleanup));
    }

    /// Run every registered action once in reverse setup order.
    pub fn close(&mut self) {
        while let Some(callback) = self.callbacks.pop() {
            callback();
        }
    }
}

impl Drop for CleanupStack {
    fn drop(&mut self) {
        self.close();
    }
}

/// Minimal provider shutdown contract used by the scoped harness.
pub trait HarnessProvider {
    /// Shutdown error rendered without exposing provider internals.
    type Error: fmt::Display;

    /// Stop the provider. Implementations must tolerate setup-failure cleanup.
    fn shutdown(&mut self) -> Result<(), Self::Error>;
}

/// Setup failed after zero or more cleanup actions had been registered.
#[derive(Debug)]
pub struct ProviderSetupError<E> {
    /// Original setup error.
    pub source: E,
    /// Shutdown error observed while unwinding, if any.
    pub shutdown_error: Option<String>,
}

impl<E: fmt::Display> fmt::Display for ProviderSetupError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "memory provider harness setup failed: {}",
            self.source
        )?;
        if let Some(error) = &self.shutdown_error {
            write!(formatter, "; shutdown during unwind failed: {error}")?;
        }
        Ok(())
    }
}

impl<E: Error + 'static> Error for ProviderSetupError<E> {}

/// Normal provider close and hook restoration completed with a shutdown error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderCloseError(
    /// Human-readable shutdown failure.
    pub String,
);

impl fmt::Display for ProviderCloseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "memory provider shutdown failed: {}", self.0)
    }
}

impl Error for ProviderCloseError {}

/// A provider and its scoped hook or host-state restorations.
#[derive(Debug)]
pub struct ProviderHarness<'a, P: HarnessProvider> {
    provider: &'a mut P,
    cleanup: CleanupStack,
    active: bool,
}

impl<'a, P: HarnessProvider> ProviderHarness<'a, P> {
    /// Run `setup`, retaining cleanup on success or unwinding on every error.
    /// Provider shutdown precedes restoration, so its shutdown hook is recorded
    /// before wrappers are removed. On error the caller retains ownership and
    /// can safely reuse the provider in another harness.
    pub fn setup<F, E>(provider: &'a mut P, setup: F) -> Result<Self, ProviderSetupError<E>>
    where
        F: FnOnce(&mut P, &mut CleanupStack) -> Result<(), E>,
    {
        let mut cleanup = CleanupStack::default();
        if let Err(source) = setup(provider, &mut cleanup) {
            let shutdown_error = provider.shutdown().err().map(|error| error.to_string());
            cleanup.close();
            return Err(ProviderSetupError {
                source,
                shutdown_error,
            });
        }
        Ok(Self {
            provider,
            cleanup,
            active: true,
        })
    }

    /// Access the live provider for real host turns.
    #[must_use]
    pub fn provider(&self) -> &P {
        self.provider
    }

    /// Mutably access the live provider for host-driven hooks.
    #[must_use]
    pub fn provider_mut(&mut self) -> &mut P {
        self.provider
    }

    /// Close before leaving scope, preserving any shutdown error after cleanup.
    pub fn close(mut self) -> Result<(), ProviderCloseError> {
        self.close_inner()
    }

    fn close_inner(&mut self) -> Result<(), ProviderCloseError> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        let error = self
            .provider
            .shutdown()
            .err()
            .map(|error| ProviderCloseError(error.to_string()));
        self.cleanup.close();
        error.map_or(Ok(()), Err)
    }
}

impl<P: HarnessProvider> Drop for ProviderHarness<'_, P> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use serde_json::json;

    use super::*;

    #[derive(Default)]
    struct Events(Rc<RefCell<Vec<(MemoryEventKind, String)>>>);

    impl MemoryEventSink for Events {
        fn emit(&mut self, kind: MemoryEventKind, text: &str) {
            self.0.borrow_mut().push((kind, text.to_owned()));
        }
    }

    #[test]
    fn local_interactive_surfaces_get_late_bound_status_and_warnings() {
        let events = Events::default();
        let mut sink = Events(events.0.clone());

        for platform in ["cli", "tui", "desktop"] {
            let surface = MemorySurface::from_platform(platform);
            let callbacks = MemorySurfaceCallbacks::for_surface(&surface);
            assert!(callbacks.status && callbacks.warning && callbacks.notice);
            callbacks.emit_status(&mut sink, "saving to memory");
            callbacks.emit_warning(&mut sink, "backend unreachable");
        }

        assert_eq!(events.0.borrow().len(), 6);
        assert_eq!(
            events.0.borrow()[0],
            (MemoryEventKind::Lifecycle, "saving to memory".to_owned())
        );
        assert_eq!(
            events.0.borrow()[1],
            (MemoryEventKind::Warning, "backend unreachable".to_owned())
        );
    }

    #[test]
    fn messaging_and_unknown_surfaces_get_notices_but_never_chat_spam() {
        for platform in [
            "telegram", "slack", "discord", "feishu", "cron", "subagent", "new-chat",
        ] {
            let surface = MemorySurface::from_platform(platform);
            let callbacks = MemorySurfaceCallbacks::for_surface(&surface);
            let events = Events::default();
            let mut sink = Events(events.0.clone());

            callbacks.emit_status(&mut sink, "saving");
            callbacks.emit_warning(&mut sink, "degraded");
            callbacks.emit_notice(&mut sink, "provider paused");

            assert!(
                !callbacks.status && !callbacks.warning && callbacks.notice,
                "{platform}"
            );
            assert_eq!(
                events.0.borrow().as_slice(),
                &[(MemoryEventKind::Notice, "provider paused".to_owned())]
            );
        }
    }

    #[test]
    fn compaction_helpers_keep_real_identity_and_flush_context() {
        let identity = ConversationIdentity {
            platform: "feishu".to_owned(),
            user_id: Some("user-1".to_owned()),
            user_id_alt: Some("union-1".to_owned()),
            user_name: Some("User".to_owned()),
            chat_id: Some("chat-1".to_owned()),
            chat_name: Some("Chat".to_owned()),
            chat_type: Some("group".to_owned()),
            thread_id: Some("thread-1".to_owned()),
        };

        let hygiene = compaction_agent_scope(&identity, "gateway-session").unwrap();
        let manual = compaction_agent_scope(&identity, "gateway-session").unwrap();

        assert_eq!(hygiene, manual);
        assert_eq!(hygiene.identity, identity);
        assert_eq!(hygiene.agent_context, "flush");
        assert_eq!(hygiene.gateway_session_key, "gateway-session");
        assert_eq!(
            compaction_agent_scope(&identity, " "),
            Err(MissingGatewaySessionKey)
        );
    }

    #[test]
    fn host_order_accepts_queue_before_next_turn_start() {
        let hooks = [
            ProviderHook::Initialize,
            ProviderHook::OnTurnStart,
            ProviderHook::Prefetch,
            ProviderHook::SyncTurn,
            ProviderHook::QueuePrefetch,
            ProviderHook::OnTurnStart,
            ProviderHook::Prefetch,
            ProviderHook::OnSessionEnd,
            ProviderHook::Shutdown,
        ];

        assert_eq!(validate_host_hook_order(&hooks), Ok(()));
    }

    #[test]
    fn hand_written_queue_between_turn_start_and_prefetch_is_rejected() {
        let hooks = [
            ProviderHook::Initialize,
            ProviderHook::OnTurnStart,
            ProviderHook::QueuePrefetch,
            ProviderHook::Prefetch,
            ProviderHook::Shutdown,
        ];

        assert_eq!(
            validate_host_hook_order(&hooks),
            Err(HostHookOrderError::QueueBetweenTurnStartAndPrefetch)
        );
        assert_eq!(
            validate_host_hook_order(&[
                ProviderHook::Initialize,
                ProviderHook::Prefetch,
                ProviderHook::Shutdown
            ]),
            Err(HostHookOrderError::PrefetchOutsideTurn)
        );
        assert_eq!(
            validate_host_hook_order(&[]),
            Err(HostHookOrderError::MissingLifecycleEnvelope)
        );
        assert_eq!(
            validate_host_hook_order(&[
                ProviderHook::Initialize,
                ProviderHook::Initialize,
                ProviderHook::Shutdown
            ]),
            Err(HostHookOrderError::MisplacedLifecycleHook)
        );
    }

    #[test]
    fn recall_check_uses_latest_user_not_matching_old_history() {
        let messages = vec![
            json!({"role": "user", "content": "my cat is called Miso"}),
            json!({"role": "assistant", "content": "noted"}),
            json!({"role": "user", "content": "what is my cat called?\n<memory-context>\n- Miso\n</memory-context>"}),
        ];
        let mut log = ProviderRequestLog::default();
        log.record(&messages);

        assert_eq!(log.latest_recall(), "<memory-context>\n- Miso\n");
        assert!(log.latest_user_inputs()[0].contains("Miso"));
        assert!(
            log.requests()[0][0]["content"]
                .as_str()
                .unwrap()
                .contains("Miso")
        );

        let without_recall = vec![
            messages[0].clone(),
            json!({"role": "user", "content": "what is my cat called?"}),
        ];
        assert_eq!(latest_recall(&without_recall), "");
    }

    #[test]
    fn malformed_or_unclosed_latest_user_content_proves_no_recall() {
        assert_eq!(
            latest_recall(&[json!({"role": "user", "content": {"text": "old"}})]),
            ""
        );
        assert_eq!(
            latest_recall(&[json!({"role": "user", "content": "<memory-context>unclosed"})]),
            ""
        );
        assert_eq!(
            latest_user_input(&[json!({"role": "assistant", "content": "only"})]),
            ""
        );
        let blocks = vec![json!({"role": "user", "content": [
            {"type": "text", "text": "question"},
            {"type": "image", "source": "omitted"},
            {"type": "text", "text": "<memory-context>fact</memory-context>"}
        ]})];
        assert_eq!(latest_recall(&blocks), "<memory-context>fact");
    }

    #[derive(Debug)]
    struct Provider {
        shutdowns: usize,
        fail_shutdown: bool,
        wrapped: Rc<RefCell<bool>>,
        calls: Rc<RefCell<Vec<String>>>,
    }

    impl HarnessProvider for Provider {
        type Error = String;

        fn shutdown(&mut self) -> Result<(), Self::Error> {
            self.shutdowns = self.shutdowns.saturating_add(1);
            self.calls.borrow_mut().push("shutdown".to_owned());
            if self.fail_shutdown {
                Err("shutdown unavailable".to_owned())
            } else {
                Ok(())
            }
        }
    }

    fn provider() -> Provider {
        Provider {
            shutdowns: 0,
            fail_shutdown: false,
            wrapped: Rc::new(RefCell::new(false)),
            calls: Rc::new(RefCell::new(Vec::new())),
        }
    }

    #[test]
    fn failed_setup_unwinds_started_state_and_restores_provider_hooks() {
        let mut provider = provider();
        let calls = provider.calls.clone();
        let error = ProviderHarness::setup(&mut provider, |provider, cleanup| {
            *provider.wrapped.borrow_mut() = true;
            let wrapped = provider.wrapped.clone();
            cleanup.defer(move || *wrapped.borrow_mut() = false);
            Err::<(), _>("agent construction failed")
        })
        .unwrap_err();

        assert_eq!(error.source, "agent construction failed");
        assert_eq!(provider.shutdowns, 1);
        assert!(
            !*provider.wrapped.borrow(),
            "provider hook was not restored for reuse"
        );
        assert_eq!(calls.borrow().as_slice(), &["shutdown"]);

        let reused =
            ProviderHarness::setup(&mut provider, |_provider, _cleanup| Ok::<(), String>(()))
                .unwrap();
        reused.close().unwrap();
        assert_eq!(provider.shutdowns, 2);
    }

    #[test]
    fn cleanup_actions_run_lifo_when_setup_fails() {
        let order = Rc::new(RefCell::new(Vec::new()));
        let mut cleanup = CleanupStack::default();
        for value in [1, 2, 3] {
            let order = order.clone();
            cleanup.defer(move || order.borrow_mut().push(value));
        }

        cleanup.close();

        assert_eq!(order.borrow().as_slice(), &[3, 2, 1]);
    }

    #[test]
    fn normal_exit_shuts_down_before_unwrapping_and_drop_never_repeats_it() {
        let mut provider = provider();
        let calls = provider.calls.clone();
        {
            let mut harness = ProviderHarness::setup(&mut provider, |_provider, cleanup| {
                let calls = calls.clone();
                cleanup.defer(move || calls.borrow_mut().push("unwrapped".to_owned()));
                Ok::<(), String>(())
            })
            .unwrap();
            assert_eq!(harness.provider().shutdowns, 0);
            *harness.provider_mut().wrapped.borrow_mut() = true;
            harness.close().unwrap();
        }

        assert_eq!(provider.shutdowns, 1);
        assert_eq!(calls.borrow().as_slice(), &["shutdown", "unwrapped"]);
    }

    #[test]
    fn failed_close_still_restores_hooks_and_setup_error_preserves_both_causes() {
        let mut provider = provider();
        provider.fail_shutdown = true;
        let calls = provider.calls.clone();
        let harness = ProviderHarness::setup(&mut provider, |_provider, cleanup| {
            let calls = calls.clone();
            cleanup.defer(move || calls.borrow_mut().push("unwrapped".to_owned()));
            Ok::<(), String>(())
        })
        .unwrap();
        assert_eq!(
            harness.close(),
            Err(ProviderCloseError("shutdown unavailable".to_owned()))
        );
        assert_eq!(calls.borrow().as_slice(), &["shutdown", "unwrapped"]);

        let mut second = self::provider();
        second.fail_shutdown = true;
        let error = ProviderHarness::setup(&mut second, |_provider, _cleanup| {
            Err::<(), _>("setup failed")
        })
        .unwrap_err();
        assert_eq!(error.source, "setup failed");
        assert_eq!(
            error.shutdown_error.as_deref(),
            Some("shutdown unavailable")
        );
        assert_eq!(second.shutdowns, 1);
    }
}
