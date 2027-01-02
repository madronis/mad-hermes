//! Prepared context compaction and matching-pass request deferral.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use hermes_core::{Message, Role, SessionId};
use hermes_providers::types::ChatRequest;
use tokio::sync::{Notify, Semaphore};
use tokio::task::AbortHandle;
use url::Url;

use crate::compaction::{CompactionSpan, RouteCompactionPlan};
use crate::compressor::CompressionOutcome;
use crate::deferred_send::{DeferredSendDecision, deferred_request_fits};

/// Fraction of the compression threshold below which prepare-ahead remains idle.
pub const PREPARE_BAND_REMAINDER: usize = 88;

/// Maximum number of background prepared compactions across the process.
pub(crate) const MAX_PREPARED_COMPACTIONS: usize = 2;

/// Process-wide admission limit for background prepared compactions.
pub(crate) static PREPARED_COMPACTION_SLOTS: Semaphore =
    Semaphore::const_new(MAX_PREPARED_COMPACTIONS);

/// Maximum time a foreground preflight waits for a prepared pass.
pub(crate) const PREPARED_WAIT_TIMEOUT: Duration = Duration::from_secs(90);

/// Maximum number of sessions retaining prepared-compaction state.
pub(crate) const MAX_PREPARED_COMPACTION_SESSIONS: usize = 64;

/// Idle lifetime of per-session prepared-compaction state.
pub(crate) const PREPARED_SESSION_TTL: Duration = Duration::from_mins(30);

/// Whether a chat route uses one local GPU for its model requests.
///
/// A non-empty hosted base URL takes precedence over local-sounding provider
/// aliases. With no alias, conventional local inference ports identify a route.
#[must_use]
pub fn endpoint_is_local_single_gpu(
    provider: &str,
    base_url: &str,
    requested_provider: &str,
) -> bool {
    let provider = provider.trim().to_ascii_lowercase();
    let requested_provider = requested_provider.trim().to_ascii_lowercase();
    let base_url = base_url.trim();
    let local_endpoint = if base_url.is_empty() {
        None
    } else {
        let Some(endpoint) = parse_local_endpoint(base_url) else {
            return false;
        };
        Some(endpoint)
    };

    if is_local_single_gpu_provider(&provider) || is_local_single_gpu_provider(&requested_provider)
    {
        return true;
    }
    let Some((host, port)) = local_endpoint else {
        return false;
    };
    if port == Some(11_434) {
        return true;
    }
    matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1")
        && matches!(port, Some(1_234 | 8_080 | 9_931 | 18_434))
}

fn is_local_single_gpu_provider(provider: &str) -> bool {
    matches!(
        provider,
        "ollama"
            | "ollama-launch"
            | "lmstudio"
            | "lm-studio"
            | "lm_studio"
            | "llamacpp"
            | "llama-cpp"
            | "llama.cpp"
            | "llama_cpp"
    )
}

fn parse_local_endpoint(base_url: &str) -> Option<(String, Option<u16>)> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Local provider settings are often written scheme-less (`host:port`,
    // `host:port/v1`); assume HTTP instead of dropping the whole endpoint.
    let candidate = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    };
    let url = Url::parse(&candidate).ok()?;
    let host = url.host_str()?.trim_end_matches('.').to_ascii_lowercase();
    let host = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
        .unwrap_or(&host);
    if !is_local_endpoint_host(host) {
        return None;
    }
    Some((host.to_owned(), url.port()))
}

/// Whether `host` names a local, LAN, or container-network destination.
///
/// Loopback, private, link-local, unspecified, and Tailscale CGNAT addresses
/// are local, as are IPv6 unique-local and link-local ranges, unqualified
/// single-label container names, and the `.local`, `.lan`, `.internal`, and
/// `.localhost` TLDs (which include `host.docker.internal`).
fn is_local_endpoint_host(host: &str) -> bool {
    if matches!(host, "localhost" | "127.0.0.1" | "::1" | "0.0.0.0" | "::") {
        return true;
    }
    if let Ok(address) = host.parse::<Ipv4Addr>() {
        let octets = address.octets();
        return address.is_private()
            || address.is_loopback()
            || address.is_link_local()
            || address.is_unspecified()
            // Tailscale hands out CGNAT addresses from 100.64.0.0/10.
            || (octets[0] == 100 && (64..=127).contains(&octets[1]));
    }
    if let Ok(address) = host.parse::<Ipv6Addr>() {
        let segments = address.segments();
        return address.is_loopback()
            || address.is_unspecified()
            // Unique-local (fc00::/7) and link-local (fe80::/10) ranges.
            || (segments[0] & 0xfe00) == 0xfc00
            || (segments[0] & 0xffc0) == 0xfe80;
    }
    if !host.is_empty() && !host.contains('.') && !host.contains(':') {
        return true;
    }
    host.rsplit_once('.').is_some_and(|(_, tld)| {
        ["local", "lan", "internal", "localhost"]
            .iter()
            .copied()
            .any(|known| tld.eq_ignore_ascii_case(known))
    })
}

/// Whether summary generation shares the chat route's local GPU.
#[must_use]
pub fn summary_shares_local_gpu(
    chat_provider: &str,
    chat_base_url: &str,
    chat_requested_provider: &str,
    summary_provider: &str,
    summary_base_url: &str,
) -> bool {
    if !endpoint_is_local_single_gpu(chat_provider, chat_base_url, chat_requested_provider) {
        return false;
    }
    if summary_base_url.trim().is_empty()
        && matches!(
            summary_provider.trim().to_ascii_lowercase().as_str(),
            "" | "auto" | "main" | "custom"
        )
    {
        return true;
    }
    endpoint_is_local_single_gpu(summary_provider, summary_base_url, "")
}

/// Whether a speculative prepared pass must wait until the tool batch ends.
#[must_use]
pub fn should_defer_mid_turn_prepared_pass(
    origin: &str,
    chat_provider: &str,
    chat_base_url: &str,
    chat_requested_provider: &str,
    summary_provider: &str,
    summary_base_url: &str,
) -> bool {
    origin.trim() == "tool-batch"
        && summary_shares_local_gpu(
            chat_provider,
            chat_base_url,
            chat_requested_provider,
            summary_provider,
            summary_base_url,
        )
}

/// One configured fallback route whose output cap can apply after failover.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OutputCapFallbackRoute {
    /// Canonical fallback provider identifier.
    pub provider: String,
    /// Optional fallback endpoint override.
    pub base_url: Option<String>,
    /// API wire dialect the fallback route uses.
    pub api_mode: String,
    /// Model the fallback sends: its override, or the request model when unset.
    pub model: String,
}

impl OutputCapFallbackRoute {
    /// Build one fallback route identity used by output-reserve planning.
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        base_url: Option<String>,
        api_mode: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            provider: provider.into(),
            base_url,
            api_mode: api_mode.into(),
            model: model.into(),
        }
    }
}

/// Route, model, and cap settings that decide one request's output reserve.
///
/// Any change to one of these settings invalidates a remembered reserve: the
/// next request may carry a different cap even when the transcript is stable.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OutputCapInputs {
    /// Provider identifier.
    pub provider: String,
    /// Optional endpoint override.
    pub base_url: Option<String>,
    /// Provider-specific model identifier.
    pub model: String,
    /// Configured API wire dialect.
    pub api_mode: Option<String>,
    /// Provider context window examined when clamping output caps.
    pub context_window: usize,
    /// Configured completion-token ceiling before route defaults.
    pub max_tokens: Option<u32>,
    /// Configured reasoning effort.
    pub reasoning_effort: Option<String>,
    /// Configured extended-thinking budget.
    pub thinking_budget: Option<u32>,
    /// Configured service tier.
    pub service_tier: Option<String>,
    /// Ordered fallback routes that can serve this request after failover.
    pub fallback_routes: Vec<OutputCapFallbackRoute>,
}

impl OutputCapInputs {
    /// Build the identity for one request configuration.
    ///
    /// Route-aware fields default to an unknown API mode, a zero context
    /// window, and no fallback routes. Callers that plan real requests populate
    /// all three before noting or looking up a reserve.
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        base_url: Option<String>,
        model: impl Into<String>,
        max_tokens: Option<u32>,
        reasoning_effort: Option<String>,
        thinking_budget: Option<u32>,
        service_tier: Option<String>,
    ) -> Self {
        Self {
            provider: provider.into(),
            base_url,
            model: model.into(),
            api_mode: None,
            context_window: 0,
            max_tokens,
            reasoning_effort,
            thinking_budget,
            service_tier,
            fallback_routes: Vec::new(),
        }
    }
}

/// Reserve remembered from a main-turn request built with exact settings.
#[derive(Debug, Clone, PartialEq, Eq)]
struct NotedOutputReserve {
    inputs: OutputCapInputs,
    reserve: usize,
}

/// Per-session output reserve and one-shot cap bookkeeping.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutputCapState {
    /// Cap the next request must use exactly once, when one is pending.
    pub ephemeral_max_output_tokens: Option<u32>,
    noted: Option<NotedOutputReserve>,
}

impl OutputCapState {
    /// Create empty per-session output-cap bookkeeping.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Remember the reserve carried by a main-turn request built with `inputs`.
    ///
    /// Callers pass the larger of the planned and sent caps, so middleware that
    /// lowers one request never shrinks the reserve remembered for the next.
    pub fn note_output_reserve(&mut self, inputs: OutputCapInputs, reserve: usize) {
        self.noted = Some(NotedOutputReserve { inputs, reserve });
    }

    /// Return the remembered reserve for exactly `inputs`.
    ///
    /// `None` means the next request's output cap is unknown: no request has
    /// been built with these settings, or a one-shot cap is waiting for it.
    #[must_use]
    pub fn next_output_reserve(&self, inputs: &OutputCapInputs) -> Option<usize> {
        if self.ephemeral_max_output_tokens.is_some() {
            return None;
        }
        self.noted
            .as_ref()
            .filter(|noted| noted.inputs == *inputs)
            .map(|noted| noted.reserve)
    }

    /// Replace the pending one-shot output cap.
    pub fn set_ephemeral_max_output_tokens(&mut self, cap: Option<u32>) {
        self.ephemeral_max_output_tokens = cap;
    }

    /// Consume and return the pending one-shot output cap, if any.
    #[must_use]
    pub fn take_ephemeral_max_output_tokens(&mut self) -> Option<u32> {
        self.ephemeral_max_output_tokens.take()
    }
}

/// Stable identity of the transcript covered by one prepared pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedWindow {
    /// Session whose transcript owns this window.
    pub session_id: SessionId,
    /// Stable head offset, after the pinned system prompt when one exists.
    pub compress_start: usize,
    /// Exclusive end of the snapshot; later messages stay in the live tail.
    pub compress_end: usize,
    identities: Vec<MessageIdentity>,
}

impl PreparedWindow {
    fn plan(messages: &[Message], session_id: &SessionId) -> Option<Self> {
        if session_id.as_str().is_empty() || messages.len() <= 2 {
            return None;
        }
        let compress_start = usize::from(
            messages
                .first()
                .is_some_and(|message| message.role == Role::System),
        );
        let compress_end = messages.len();
        CompactionSpan::new(compress_start, compress_end, messages.len())?;
        Some(Self {
            session_id: session_id.clone(),
            compress_start,
            compress_end,
            identities: messages.iter().map(MessageIdentity::new).collect(),
        })
    }

    fn matches(&self, messages: &[Message], session_id: &SessionId, compress_start: usize) -> bool {
        if self.session_id != *session_id
            || self.compress_start != compress_start
            || self.compress_end > messages.len()
            || self.identities.len() != self.compress_end
        {
            return false;
        }
        self.identities
            .iter()
            .zip(messages)
            .all(|(expected, current)| expected.matches(current))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MessageIdentity {
    role: Role,
    tool_calls: Vec<(String, String)>,
    tool_call_id: Option<String>,
    tool_name: Option<String>,
    uid: Option<String>,
    text: String,
}

impl MessageIdentity {
    fn new(message: &Message) -> Self {
        let text = if message.role == Role::Tool {
            String::new()
        } else {
            message.content.trim().to_owned()
        };
        Self {
            role: message.role,
            tool_calls: message
                .tool_calls
                .iter()
                .map(|call| (call.id.clone(), call.name.clone()))
                .collect(),
            tool_call_id: message.tool_call_id.clone(),
            tool_name: message.name.clone(),
            uid: message.uid.clone().filter(|uid| !uid.is_empty()),
            text,
        }
    }

    fn matches(&self, current: &Message) -> bool {
        let current = Self::new(current);
        if self.role != current.role
            || self.tool_calls != current.tool_calls
            || self.tool_call_id != current.tool_call_id
            || self.tool_name != current.tool_name
        {
            return false;
        }
        match (self.uid.as_deref(), current.uid.as_deref()) {
            (Some(expected), Some(actual)) => expected == actual,
            _ => self.text == current.text,
        }
    }
}

/// One concrete background prepared-compaction pass.
pub struct PendingPass {
    pass_id: u64,
    window: PreparedWindow,
    state: Mutex<PassState>,
    abort_handle: Mutex<Option<AbortHandle>>,
    done: Notify,
    started_at: Instant,
    wait_timeout: Duration,
}

#[derive(Debug, Default)]
struct PassState {
    finished: bool,
    cancelled: bool,
}

impl PendingPass {
    fn new(window: PreparedWindow, wait_timeout: Duration, pass_id: u64) -> Self {
        Self {
            pass_id,
            window,
            state: Mutex::new(PassState::default()),
            abort_handle: Mutex::new(None),
            done: Notify::new(),
            started_at: Instant::now(),
            wait_timeout,
        }
    }

    /// Unique identity of this pass, independent of its transcript window.
    #[must_use]
    pub const fn pass_id(&self) -> u64 {
        self.pass_id
    }

    /// Borrow the exact window this pass is summarizing.
    #[must_use]
    pub fn window(&self) -> &PreparedWindow {
        &self.window
    }

    /// Whether this pass finished or was cancelled.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        let state = lock(&self.state);
        state.finished || state.cancelled
    }

    /// Whether this pass was superseded or explicitly cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        lock(&self.state).cancelled
    }

    /// Attach the worker's abort handle without losing a concurrent cancellation.
    pub(crate) fn attach_abort_handle(&self, handle: AbortHandle) {
        let mut slot = lock(&self.abort_handle);
        if self.is_finished() {
            let cancelled = self.is_cancelled();
            drop(slot);
            if cancelled {
                handle.abort();
            }
            return;
        }
        *slot = Some(handle);
    }

    /// Abort the worker and wake every waiter without disturbing a newer pass.
    pub fn cancel(&self) {
        let mut state = lock(&self.state);
        if state.finished || state.cancelled {
            return;
        }
        state.cancelled = true;
        drop(state);
        let handle = lock(&self.abort_handle).as_ref().cloned();
        self.done.notify_waiters();
        if let Some(handle) = handle {
            handle.abort();
        }
    }

    fn try_finish_locked(&self) -> bool {
        let mut state = lock(&self.state);
        if state.cancelled || state.finished {
            return false;
        }
        state.finished = true;
        true
    }

    /// Remaining foreground wait budget measured from pass creation.
    #[must_use]
    pub(crate) fn wait_remaining(&self) -> Duration {
        self.wait_timeout.saturating_sub(self.started_at.elapsed())
    }

    /// Wait until this pass finishes or is cancelled.
    pub async fn wait(&self) {
        loop {
            let notified = self.done.notified();
            tokio::pin!(notified);
            let _enabled = notified.as_mut().enable();
            if self.is_finished() {
                return;
            }
            notified.await;
        }
    }
}

impl fmt::Debug for PendingPass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PendingPass")
            .field("window", &self.window)
            .field("finished", &self.is_finished())
            .field("cancelled", &self.is_cancelled())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
struct PreparedSummary {
    pass_id: u64,
    window: PreparedWindow,
    outcome: CompressionOutcome,
}

impl PreparedSummary {
    fn splice(
        &self,
        messages: &[Message],
        session_id: &SessionId,
        canonical: Option<&[Message]>,
    ) -> Option<CompressionOutcome> {
        let planned = PreparedWindow::plan(messages, session_id)?;
        if !self
            .window
            .matches(messages, session_id, planned.compress_start)
            || !self.outcome.compressed
        {
            return None;
        }
        let baseline = canonical
            .filter(|rows| rows.len() == messages.len())
            .unwrap_or(messages);
        let replaced = baseline.get(self.window.compress_start..self.window.compress_end)?;
        if crate::compressor::transcript_tokens(&self.outcome.messages)
            >= crate::compressor::transcript_tokens(replaced)
        {
            return None;
        }
        let mut spliced = self.outcome.messages.clone();
        spliced.extend_from_slice(messages.get(self.window.compress_end..)?);
        Some(CompressionOutcome {
            before_messages: messages.len(),
            after_messages: spliced.len(),
            messages: spliced,
            compressed: true,
            note: self.outcome.note.clone(),
        })
    }
}

#[derive(Debug, Default)]
struct PreparedState {
    entry: Option<PreparedSummary>,
    pending: Option<Arc<PendingPass>>,
    needs_provider_context: bool,
    /// The held candidate is not yet checked against the live transcript: it
    /// was restored from durable state or held across a rewind on this agent
    /// ([`PreparedCompaction::revalidate`]). One pass hook consumes it.
    unchecked: bool,
    /// Incremented on every rewind so a pass planned against an older view is
    /// never installed after the transcript was cut back.
    rewind_epoch: u64,
    /// Monotonic source of [`PendingPass::pass_id`] values.
    next_pass_id: u64,
}

/// Prepared-summary state shared by foreground preflights and one background pass.
#[derive(Debug, Clone, Default)]
pub struct PreparedCompaction {
    state: Arc<Mutex<PreparedState>>,
}

impl PreparedCompaction {
    /// Create empty prepared state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Fast read-only liveness check, before any compaction-window planning.
    ///
    /// A completed candidate takes precedence over deferral, and provider-context
    /// compaction always requires a fresh summary.
    #[must_use]
    pub fn has_running_pass(&self) -> bool {
        let state = lock(&self.state);
        if state.needs_provider_context || state.entry.is_some() {
            return false;
        }
        state
            .pending
            .as_ref()
            .is_some_and(|pending| !pending.is_finished())
    }

    /// Return the concrete running pass only when its exact snapshot still matches.
    /// This peeks without consuming an entry or cancelling the worker.
    #[must_use]
    pub fn matching_running_pass(
        &self,
        messages: &[Message],
        session_id: &SessionId,
    ) -> Option<Arc<PendingPass>> {
        if session_id.as_str().is_empty() {
            return None;
        }
        let planned = PreparedWindow::plan(messages, session_id)?;
        let state = lock(&self.state);
        if state.needs_provider_context || state.entry.is_some() {
            return None;
        }
        let pending = state.pending.as_ref()?.clone();
        if pending.is_finished()
            || !pending
                .window
                .matches(messages, session_id, planned.compress_start)
        {
            return None;
        }
        Some(pending)
    }

    /// The pass id of a ready result whose snapshot still matches this transcript.
    ///
    /// A fast deterministic pass can finish and publish its result before the
    /// caller re-queries the state; the id lets a post-tool deferral recognize
    /// the completed pass instead of treating the empty running slot as "no
    /// prepared work" and repeating the compression in the foreground. The
    /// ready entry must belong to the exact `(messages, session_id)` snapshot,
    /// the same identity check [`PreparedCompaction::matching_running_pass`]
    /// applies to a running pass, so a ready result published for another
    /// session or an older transcript view is never recognized.
    #[must_use]
    pub fn matching_ready_pass(&self, messages: &[Message], session_id: &SessionId) -> Option<u64> {
        if session_id.as_str().is_empty() {
            return None;
        }
        let planned = PreparedWindow::plan(messages, session_id)?;
        let state = lock(&self.state);
        if state.needs_provider_context {
            return None;
        }
        if state
            .pending
            .as_ref()
            .is_some_and(|pending| !pending.is_finished())
        {
            return None;
        }
        let entry = state.entry.as_ref()?;
        if !entry
            .window
            .matches(messages, session_id, planned.compress_start)
        {
            return None;
        }
        Some(entry.pass_id)
    }

    /// Whether `pending` is still this state's active, unfinished pass.
    #[must_use]
    pub fn is_pass_running(&self, pending: &Arc<PendingPass>) -> bool {
        let state = lock(&self.state);
        state
            .pending
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, pending))
            && !pending.is_finished()
    }

    /// The live transcript was cut back on this agent (`/undo`, `/retry`,
    /// `/rewind`): check the held candidate against it at the next pass hook,
    /// as a restored one is. Plans nothing until then.
    pub fn revalidate(&self) {
        let mut state = lock(&self.state);
        state.unchecked = true;
        state.rewind_epoch = state.rewind_epoch.saturating_add(1);
    }

    /// Drop the held candidate only while it is still the exact pass `expired`.
    ///
    /// Authorizing by the unique pass id, never by window value, means a pass
    /// that replaced same-window work between the check and this call is newer
    /// work and is never cancelled by a stale decision.
    fn discard_stale_held(&self, expired: u64) {
        let pending = {
            let mut state = lock(&self.state);
            if state
                .entry
                .as_ref()
                .is_some_and(|entry| entry.pass_id == expired)
            {
                state.entry = None;
                None
            } else if state
                .pending
                .as_ref()
                .is_some_and(|pending| pending.pass_id == expired)
            {
                state.pending.take()
            } else {
                return;
            }
        };
        if let Some(pending) = pending {
            pending.cancel();
        }
    }

    /// Reserve one concrete pass over a transcript snapshot.
    /// Existing ready or running work is retained, preventing duplicate billing.
    #[must_use]
    pub fn begin_pass(
        &self,
        messages: &[Message],
        session_id: &SessionId,
    ) -> Option<Arc<PendingPass>> {
        self.begin_pass_with_wait_timeout(messages, session_id, PREPARED_WAIT_TIMEOUT)
    }

    fn begin_pass_with_wait_timeout(
        &self,
        messages: &[Message],
        session_id: &SessionId,
        wait_timeout: Duration,
    ) -> Option<Arc<PendingPass>> {
        self.begin_pass_with_plan(messages, session_id, wait_timeout, PreparedWindow::plan)
    }

    fn begin_pass_with_plan(
        &self,
        messages: &[Message],
        session_id: &SessionId,
        wait_timeout: Duration,
        plan: fn(&[Message], &SessionId) -> Option<PreparedWindow>,
    ) -> Option<Arc<PendingPass>> {
        // One lock settles the rewind epoch, the one-shot unchecked marker, and
        // any candidate already in hand. A matching held window returns without
        // planning; a stale one is dropped before the only planning attempt.
        let (start_epoch, held) = {
            let mut state = lock(&self.state);
            let start_epoch = state.rewind_epoch;
            if state.unchecked {
                state.unchecked = false;
                let held = state
                    .entry
                    .as_ref()
                    .map(|entry| (entry.window.clone(), entry.pass_id))
                    .or_else(|| {
                        state
                            .pending
                            .as_ref()
                            .filter(|pending| !pending.is_finished())
                            .map(|pending| (pending.window.clone(), pending.pass_id))
                    });
                (start_epoch, held)
            } else {
                if state.needs_provider_context
                    || state.entry.is_some()
                    || state
                        .pending
                        .as_ref()
                        .is_some_and(|pending| !pending.is_finished())
                {
                    return None;
                }
                (start_epoch, None)
            }
        };
        if let Some((window, pass_id)) = held {
            if window.matches(messages, session_id, window.compress_start) {
                return None;
            }
            self.discard_stale_held(pass_id);
        }
        let window = plan(messages, session_id)?;
        self.admit_planned_pass(window, start_epoch, wait_timeout)
    }

    /// Install a planned window only if no rewind or newer work landed while it
    /// was being planned.
    fn admit_planned_pass(
        &self,
        window: PreparedWindow,
        start_epoch: u64,
        wait_timeout: Duration,
    ) -> Option<Arc<PendingPass>> {
        let mut state = lock(&self.state);
        // A rewind cut the transcript after this plan started: the caller's
        // snapshot may already be stale, so refuse and let the next pass hook
        // plan again from the live transcript.
        if state.rewind_epoch != start_epoch {
            return None;
        }
        if state.needs_provider_context
            || state.entry.is_some()
            || state
                .pending
                .as_ref()
                .is_some_and(|pending| !pending.is_finished())
        {
            return None;
        }
        let pass_id = state.next_pass_id.saturating_add(1);
        state.next_pass_id = pass_id;
        let pending = Arc::new(PendingPass::new(window, wait_timeout, pass_id));
        state.pending = Some(Arc::clone(&pending));
        Some(pending)
    }

    /// Publish a finished pass only if it has not been superseded.
    pub fn finish_pass(&self, pending: &Arc<PendingPass>, outcome: CompressionOutcome) {
        let window = pending.window.clone();
        let pass_id = pending.pass_id;
        let mut state = lock(&self.state);
        let won = pending.try_finish_locked();
        let is_current = state
            .pending
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, pending));
        if is_current {
            state.pending = None;
            if outcome.compressed && won {
                state.entry = Some(PreparedSummary {
                    pass_id,
                    window,
                    outcome,
                });
            }
        }
        drop(state);
        if won {
            pending.done.notify_waiters();
        }
    }

    fn cancel_pass(&self, pending: &Arc<PendingPass>) {
        {
            let mut state = lock(&self.state);
            let is_current = state
                .pending
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, pending));
            if is_current {
                state.pending = None;
            }
        }
        pending.cancel();
    }

    /// Consume a ready result and splice it into the current transcript tail.
    /// A running pass is superseded because foreground compaction is proceeding.
    #[must_use]
    pub fn take(&self, messages: &[Message], session_id: &SessionId) -> Option<CompressionOutcome> {
        self.take_inner(messages, session_id, None)
    }

    /// Consume a ready result only when it is smaller than the canonical,
    /// unpruned window it replaces. A missing or non-aligned canonical copy
    /// falls back to the current messages for identity matching and sizing.
    #[must_use]
    pub fn take_with_canonical(
        &self,
        messages: &[Message],
        session_id: &SessionId,
        canonical: &[Message],
    ) -> Option<CompressionOutcome> {
        self.take_inner(messages, session_id, Some(canonical))
    }

    fn take_inner(
        &self,
        messages: &[Message],
        session_id: &SessionId,
        canonical: Option<&[Message]>,
    ) -> Option<CompressionOutcome> {
        let (entry, pending) = {
            let mut state = lock(&self.state);
            (state.entry.take(), state.pending.take())
        };
        if let Some(pending) = pending {
            pending.cancel();
        }
        entry.and_then(|entry| entry.splice(messages, session_id, canonical))
    }

    /// Drop ready work and cancel the current pass at a session boundary.
    pub fn discard(&self) {
        let pending = {
            let mut state = lock(&self.state);
            state.entry = None;
            state.pending.take()
        };
        if let Some(pending) = pending {
            pending.cancel();
        }
    }

    /// Disable future prepared passes when provider-supplied context is required.
    pub fn stop_for_provider_context(&self) {
        lock(&self.state).needs_provider_context = true;
    }

    /// Whether no ready or running prepared result exists.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        let state = lock(&self.state);
        state.entry.is_none() && state.pending.is_none()
    }
}

/// Clears a prepared pass if its worker exits before publishing an outcome.
pub(crate) struct FinishPassGuard {
    prepared: PreparedCompaction,
    pending: Arc<PendingPass>,
    finished: bool,
}

impl FinishPassGuard {
    /// Guard one worker's exact prepared state and pending pass.
    pub(crate) fn new(prepared: PreparedCompaction, pending: Arc<PendingPass>) -> Self {
        Self {
            prepared,
            pending,
            finished: false,
        }
    }

    /// Publish an outcome and disarm the abnormal-exit cleanup.
    pub(crate) fn finish(mut self, outcome: CompressionOutcome) {
        self.prepared.finish_pass(&self.pending, outcome);
        self.finished = true;
    }
}

impl Drop for FinishPassGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.prepared.cancel_pass(&self.pending);
        }
    }
}

#[derive(Debug)]
struct PreparedSessionEntry {
    prepared: PreparedCompaction,
    last_touched: Instant,
}

/// Bounded, idle-expiring prepared-compaction states keyed by session.
#[derive(Debug)]
pub(crate) struct PreparedCompactionSessions {
    entries: HashMap<SessionId, PreparedSessionEntry>,
    capacity: usize,
    idle_ttl: Duration,
}

impl PreparedCompactionSessions {
    fn new(capacity: usize, idle_ttl: Duration) -> Self {
        Self {
            entries: HashMap::new(),
            capacity,
            idle_ttl,
        }
    }

    #[cfg(test)]
    fn with_limits(capacity: usize, idle_ttl: Duration) -> Self {
        Self::new(capacity, idle_ttl)
    }

    /// Look up or insert a session, expiring idle states and evicting the oldest at capacity.
    pub(crate) fn get_or_default(&mut self, session_id: &SessionId) -> PreparedCompaction {
        self.get_or_default_at(session_id, Instant::now())
    }

    /// Look up a session without inserting one, refreshing its idle deadline.
    pub(crate) fn existing(&mut self, session_id: &SessionId) -> Option<PreparedCompaction> {
        let now = Instant::now();
        self.sweep_expired(now);
        let entry = self.entries.get_mut(session_id)?;
        entry.last_touched = now;
        Some(entry.prepared.clone())
    }

    /// Look up a session's state read-only: never inserts, evicts, or touches
    /// an existing entry. The returned handle stays shared with the engine, so
    /// liveness observed through it is live.
    pub(crate) fn get(&self, session_id: &SessionId) -> Option<PreparedCompaction> {
        self.entries
            .get(session_id)
            .map(|entry| entry.prepared.clone())
    }

    fn get_or_default_at(&mut self, session_id: &SessionId, now: Instant) -> PreparedCompaction {
        self.sweep_expired(now);
        if self.capacity == 0 {
            return PreparedCompaction::new();
        }
        if let Some(entry) = self.entries.get_mut(session_id) {
            entry.last_touched = now;
            return entry.prepared.clone();
        }
        while self.entries.len() >= self.capacity {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_touched)
                .map(|(oldest_id, _)| oldest_id.clone());
            let Some(oldest) = oldest else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest) {
                evicted.prepared.discard();
            }
        }
        let prepared = PreparedCompaction::new();
        self.entries.insert(
            session_id.clone(),
            PreparedSessionEntry {
                prepared: prepared.clone(),
                last_touched: now,
            },
        );
        prepared
    }

    fn sweep_expired(&mut self, now: Instant) {
        let expired: Vec<SessionId> = self
            .entries
            .iter()
            .filter(|(_, entry)| now.saturating_duration_since(entry.last_touched) >= self.idle_ttl)
            .map(|(session_id, _)| session_id.clone())
            .collect();
        for session_id in expired {
            if let Some(expired) = self.entries.remove(&session_id) {
                expired.prepared.discard();
            }
        }
    }

    /// Remove a session so its owner can cancel the state outside the map lock.
    pub(crate) fn remove(&mut self, session_id: &SessionId) -> Option<PreparedCompaction> {
        self.entries.remove(session_id).map(|entry| entry.prepared)
    }
}

impl Default for PreparedCompactionSessions {
    fn default() -> Self {
        Self::new(MAX_PREPARED_COMPACTION_SESSIONS, PREPARED_SESSION_TTL)
    }
}

/// Session binding for one preflight decision that deferred to a concrete pass.
#[derive(Clone)]
pub struct PreparedDeferral {
    session_id: SessionId,
    prepared: PreparedCompaction,
    binding: DeferralBinding,
}

/// The concrete prepared work one deferral is bound to.
#[derive(Debug, Clone)]
enum DeferralBinding {
    /// A concrete pass that was still running when the deferral armed.
    Running(Arc<PendingPass>),
    /// The pass finished and published a ready result whose snapshot still
    /// matches the deferral's transcript before the deferral armed. A fast
    /// deterministic pass can complete between `start_pass` and the re-query,
    /// so the caller still defers to the ready result instead of repeating
    /// the compression in the foreground.
    Ready,
}

impl PreparedDeferral {
    /// Whether the exact pass that justified this deferral is still running.
    /// This query never consumes the retry-cycle wire-fit obligation.
    #[must_use]
    pub fn is_active(&self) -> bool {
        match &self.binding {
            DeferralBinding::Running(pending) => self.prepared.is_pass_running(pending),
            DeferralBinding::Ready => false,
        }
    }

    fn matches_session(&self, session_id: &SessionId) -> bool {
        self.session_id == *session_id
    }
}

impl fmt::Debug for PreparedDeferral {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedDeferral")
            .field("session_id", &self.session_id)
            .field("binding", &self.binding)
            .field("active", &self.is_active())
            .finish_non_exhaustive()
    }
}

/// Why a prepared compaction pass was requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrepareOrigin {
    /// Turn-end or tool-batch preparation inside the preparation band.
    Regular,
    /// On-demand preparation after a tool-result jump that missed the band.
    PostTool,
}

/// Inputs deciding whether a post-tool jump may start a prepared pass.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolJumpPolicy {
    /// Whether compression checkpoints require an inline pass.
    pub checkpoint_required: bool,
    /// Whether the turn was interrupted.
    pub interrupt_requested: bool,
    /// Whether an undispatched steering row is already staged.
    pub steer_staged: bool,
    /// Anchored request pressure in tokens.
    pub pressure_tokens: usize,
    /// Compression trigger threshold in tokens.
    pub threshold_tokens: usize,
    /// Last provider prompt count used by compaction.
    pub last_prompt_tokens: u64,
    /// Prompt count reported with the last provider response.
    pub last_response_prompt_tokens: u64,
    /// Cache-read tokens reported with the last provider response.
    pub last_cache_read_tokens: u64,
    /// The retired `post_tool_compaction` mode selector, still recorded by the
    /// engine. Post-tool preparation is automatic: the cost-aware cache gate below
    /// always applies and this field is never consulted.
    pub latency_first: bool,
    /// Whether the live prompt-cache window is certainly warm.
    pub cache_certainly_warm: bool,
}

/// Whether a tool-result jump may start a prepared pass and overlap the request.
///
/// The last accepted prompt predates the tool result, so a cache clock alone
/// cannot prove coverage. The gate is automatic: it requires a reported cache
/// read covering at least three quarters of the estimated next request and a
/// certainly warm cache route. The retired `latency-first` mode no longer
/// bypasses it. The gate never bypasses the model window or the other turn
/// guards.
#[must_use]
pub fn allow_tool_jump(policy: &ToolJumpPolicy) -> bool {
    allow_tool_jump_at_threshold(policy, Some(policy.threshold_tokens), true)
}

/// Whether a resolved route plan admits a prepared pass for a tool-result jump.
#[must_use]
pub fn allow_tool_jump_with_plan(policy: &ToolJumpPolicy, plan: &RouteCompactionPlan) -> bool {
    allow_tool_jump_at_threshold(policy, plan.threshold_tokens(), plan.prepared_enabled())
}

fn allow_tool_jump_at_threshold(
    policy: &ToolJumpPolicy,
    threshold_tokens: Option<usize>,
    prepared_enabled: bool,
) -> bool {
    if policy.checkpoint_required
        || policy.interrupt_requested
        || policy.steer_staged
        || !prepared_enabled
        || threshold_tokens.is_none_or(|threshold| policy.pressure_tokens < threshold)
    {
        return false;
    }
    if policy.last_response_prompt_tokens != policy.last_prompt_tokens {
        return false;
    }
    let read = u128::from(policy.last_cache_read_tokens);
    let prompt = u128::from(policy.last_prompt_tokens);
    let pressure = u128::try_from(policy.pressure_tokens).unwrap_or(u128::MAX);
    // Conservative proxy for prefill cost, not a price guarantee: require an
    // observed cache read covering at least three quarters of the next request
    // and a still-warm route.
    if read == 0 || read > prompt || read.saturating_mul(4) < pressure.saturating_mul(3) {
        return false;
    }
    policy.cache_certainly_warm
}

fn deferral_window_fits(
    request_tokens: Option<usize>,
    output_reserve: Option<usize>,
    context_window: usize,
) -> bool {
    let (Some(request_tokens), Some(output_reserve)) = (request_tokens, output_reserve) else {
        return false;
    };
    context_window > 0 && request_tokens.saturating_add(output_reserve) < context_window
}

/// Defer only for concrete prepared state, a matching live pass, and a fitting request.
///
/// `output_reserve` must be the cap the next request will really carry. An
/// unknown reserve waits for the running pass instead of admitting a request
/// whose send-time wire check may later refuse it, and a reserve that leaves no
/// room is likewise not admitted.
#[must_use]
pub fn defer_for_running_prepared(
    prepared: Option<&PreparedCompaction>,
    messages: &[Message],
    session_id: &SessionId,
    request_tokens: Option<usize>,
    output_reserve: Option<usize>,
    context_window: usize,
    provider_overflow: bool,
) -> Option<PreparedDeferral> {
    if provider_overflow {
        return None;
    }
    let prepared = prepared?;
    if session_id.as_str().is_empty() || !prepared.has_running_pass() {
        return None;
    }
    if !deferral_window_fits(request_tokens, output_reserve, context_window) {
        return None;
    }
    let pending = prepared.matching_running_pass(messages, session_id)?;
    if !prepared.is_pass_running(&pending) {
        return None;
    }
    Some(PreparedDeferral {
        session_id: session_id.clone(),
        prepared: prepared.clone(),
        binding: DeferralBinding::Running(pending),
    })
}

/// Defer synchronous post-tool compression when a jump can start a prepared pass.
///
/// The window and output-reserve checks run before `start_pass`, so a request
/// that cannot fit never launches background work. `start_pass` reports whether
/// a pass was actually admitted. The resolved `plan` is authoritative for the
/// trigger and prepared-pass eligibility, exactly as it is for the rest of the
/// route. A matching running pass arms the deferral; a fast deterministic pass
/// that already finished and published its ready result before the re-query
/// arms it too, but only when that ready result still matches this
/// `(messages, session_id)` snapshot, so the caller defers to the ready result
/// instead of repeating the compression in the foreground.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn defer_after_tool_jump(
    prepared: Option<&PreparedCompaction>,
    messages: &[Message],
    session_id: &SessionId,
    request_tokens: Option<usize>,
    output_reserve: Option<usize>,
    context_window: usize,
    policy: &ToolJumpPolicy,
    plan: &RouteCompactionPlan,
    start_pass: impl FnOnce() -> bool,
) -> Option<PreparedDeferral> {
    let prepared = prepared?;
    if session_id.as_str().is_empty() {
        return None;
    }
    if !deferral_window_fits(request_tokens, output_reserve, context_window) {
        return None;
    }
    if !allow_tool_jump_with_plan(policy, plan) || !start_pass() {
        return None;
    }
    if let Some(pending) = prepared.matching_running_pass(messages, session_id)
        && prepared.is_pass_running(&pending)
    {
        return Some(PreparedDeferral {
            session_id: session_id.clone(),
            prepared: prepared.clone(),
            binding: DeferralBinding::Running(pending),
        });
    }
    // The admitted pass may have finished between `start_pass` and this
    // re-query. Recognize the published ready result only when its snapshot
    // still matches this transcript, so a ready result published for another
    // session or an older view never arms the deferral.
    if prepared.matching_ready_pass(messages, session_id).is_some() {
        return Some(PreparedDeferral {
            session_id: session_id.clone(),
            prepared: prepared.clone(),
            binding: DeferralBinding::Ready,
        });
    }
    None
}

tokio::task_local! {
    static CURRENT_PREPARED_DEFERRAL: Option<PreparedDeferral>;
}

/// Scope one completion attempt cycle to its prepared-deferral wire-fit guard.
/// `None` is an explicit next-preflight clear, including inside an older scope.
pub async fn scope_prepared_deferral<F>(marker: Option<PreparedDeferral>, future: F) -> F::Output
where
    F: Future,
{
    CURRENT_PREPARED_DEFERRAL.scope(marker, future).await
}

fn current_guard(session_id: &SessionId) -> Option<PreparedDeferral> {
    CURRENT_PREPARED_DEFERRAL
        .try_with(Clone::clone)
        .ok()
        .flatten()
        .filter(|marker| marker.matches_session(session_id))
}

/// Whether this attempt cycle still owes its final full-wire fit check.
/// Worker liveness deliberately does not affect this query.
#[must_use]
pub fn has_deferred_prepared_guard(session_id: &SessionId) -> bool {
    current_guard(session_id).is_some()
}

/// Apply the retained prepared-deferral guard to the exact assembled request.
///
/// `output_reserve` is the effective cap of the final payload, including a
/// provider or route default the request itself leaves implicit.
#[must_use]
pub fn deferred_prepared_send_decision(
    session_id: &SessionId,
    request: &ChatRequest,
    context_window: usize,
    pressure_tokens: usize,
    output_reserve: Option<usize>,
) -> DeferredSendDecision {
    if current_guard(session_id).is_some()
        && !deferred_request_fits(request, context_window, pressure_tokens, output_reserve)
    {
        return DeferredSendDecision::Defer;
    }
    DeferredSendDecision::Send
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use async_trait::async_trait;
    use hermes_core::SecretScope;
    use hermes_core::{
        CompressionConfig, HermesConfig, HermesError, HermesHome, HermesResult,
        TerminalBackendKind, TokenUsage, ToolCall,
    };
    use hermes_providers::types::{ChatResponse, ChunkSender, LlmProvider};
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{BackgroundProcessRegistry, ExecOutput, ExecRequest, TerminalBackend};
    use hermes_tools::registry::ToolRegistry;
    use hermes_tools::trait_def::{Tool, ToolContext, ToolResult};
    use serde_json::Value;
    use tempfile::{TempDir, tempdir};
    use tokio::sync::watch;
    use tokio::time::timeout;

    use super::*;
    use crate::capture_usage_anchor;
    use crate::compaction::{
        CompactionPolicy, RouteCompactionFacts, resolve_route_compaction_plan,
    };
    use crate::compressor::{ContextCompressor, transcript_tokens};
    use crate::engine::{AIAgent, AgentConfig, TurnOutcome, TurnUsageState};
    use crate::interceptor::AllowAllApprovalHandler;
    use crate::turn_compaction_guard::TurnCompactionGuard;

    fn session(name: &str) -> SessionId {
        SessionId(name.to_owned())
    }

    fn identified(mut message: Message, index: usize) -> Message {
        message.uid = Some(format!("message-{index}"));
        message
    }

    fn messages(turns: usize) -> Vec<Message> {
        let mut messages = vec![identified(Message::system("You are helpful."), 0)];
        for index in 0..turns {
            messages.push(identified(
                Message::user(format!(
                    "history question {index} {}",
                    "alpha beta gamma delta ".repeat(35)
                )),
                index.saturating_mul(2).saturating_add(1),
            ));
            messages.push(identified(
                Message::assistant(
                    format!(
                        "history answer {index} {}",
                        "epsilon zeta eta theta ".repeat(35)
                    ),
                    None,
                    Vec::new(),
                ),
                index.saturating_mul(2).saturating_add(2),
            ));
        }
        messages
    }

    fn request(text: &str, max_tokens: Option<u32>) -> ChatRequest {
        ChatRequest {
            model: "test-model".to_owned(),
            messages: vec![Message::user(text)],
            tools: Vec::new(),
            max_tokens,
            temperature: None,
            stream: false,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
            service_tier: None,
            response_format: None,
            extra_body: std::collections::BTreeMap::new(),
            auxiliary_metadata: None,
            watched_turn_fast_retry: None,
        }
    }

    fn output_inputs() -> OutputCapInputs {
        let mut inputs = OutputCapInputs::new(
            "provider-a",
            Some("https://route.invalid".to_owned()),
            "test-model",
            Some(1_024),
            None,
            None,
            None,
        );
        inputs.api_mode = Some("chat_completions".to_owned());
        inputs.context_window = 32_768;
        inputs.fallback_routes = vec![OutputCapFallbackRoute::new(
            "openai",
            None,
            "chat_completions",
            "fallback-model",
        )];
        inputs
    }

    #[test]
    fn local_single_gpu_provider_aliases_cover_ollama_lm_studio_and_llama_cpp() {
        for provider in [
            "ollama",
            "ollama-launch",
            "lmstudio",
            "lm-studio",
            "lm_studio",
            "llamacpp",
            "llama-cpp",
            "llama.cpp",
            "llama_cpp",
        ] {
            assert!(endpoint_is_local_single_gpu(provider, "", ""), "{provider}");
            assert!(
                endpoint_is_local_single_gpu("", "", provider),
                "requested provider {provider}"
            );
        }
        assert!(endpoint_is_local_single_gpu(
            " OLLAMA ",
            " http://localhost:11434 ",
            ""
        ));
        assert!(!endpoint_is_local_single_gpu("openai", "", ""));
    }

    #[test]
    fn local_single_gpu_urls_cover_private_lans_and_conventional_ports() {
        for base_url in [
            "http://127.0.0.1:11434",
            "http://localhost:1234",
            "http://[::1]:8080",
            "http://localhost:9931",
            "http://127.0.0.1:18434",
            "http://0.0.0.0:11434",
            "http://10.0.0.8:11434",
            "http://172.16.0.2:11434",
            "http://172.31.255.255:11434",
            "http://192.168.1.2:11434",
            "http://gpu.local:11434",
            "http://inference.lan:11434",
        ] {
            assert!(
                endpoint_is_local_single_gpu("custom", base_url, ""),
                "{base_url}"
            );
        }
        for base_url in [
            "http://10.0.0.8:1234",
            "http://172.15.0.1:11434",
            "http://172.32.0.1:11434",
            "http://localhost:9000",
        ] {
            assert!(
                !endpoint_is_local_single_gpu("custom", base_url, ""),
                "{base_url}"
            );
        }
    }

    #[test]
    fn local_endpoint_detection_accepts_schemeless_cgnat_ula_and_lan_names() {
        // Scheme-less `host:port` and `host:port/v1` settings parse as HTTP.
        for base_url in [
            "127.0.0.1:11434",
            "127.0.0.1:11434/v1",
            "host.docker.internal:8000",
            "100.100.1.2:11434",
            "[fd00::1]:11434",
            "inference:8080",
            "gpu.internal:8000",
            "router.localhost:9000",
        ] {
            assert!(parse_local_endpoint(base_url).is_some(), "{base_url}");
        }
        // Public endpoints stay remote, scheme-less or not.
        for base_url in [
            "https://api.openai.com/v1",
            "https://openrouter.ai/api/v1",
            "api.openai.com",
            "openrouter.ai/api/v1",
        ] {
            assert!(parse_local_endpoint(base_url).is_none(), "{base_url}");
            assert!(
                !endpoint_is_local_single_gpu("custom", base_url, ""),
                "{base_url}"
            );
        }
        // Tailscale CGNAT and IPv6 ULA endpoints are shared-GPU routes on the
        // conventional local port. A container/LAN name on another port is a
        // local endpoint, but not one this heuristic calls a single shared GPU.
        assert!(endpoint_is_local_single_gpu(
            "custom",
            "100.100.1.2:11434",
            ""
        ));
        assert!(endpoint_is_local_single_gpu(
            "custom",
            "[fd00::1]:11434",
            ""
        ));
        assert!(!endpoint_is_local_single_gpu(
            "custom",
            "host.docker.internal:8000",
            ""
        ));
        for host in [
            "localhost",
            "127.0.0.1",
            "127.5.5.5",
            "::1",
            "0.0.0.0",
            "::",
            "10.1.2.3",
            "172.16.4.5",
            "192.168.0.9",
            "169.254.10.10",
            "100.64.0.1",
            "100.127.255.254",
            "fd00::1",
            "fe80::1",
            "inference",
            "host.docker.internal",
            "gpu.internal",
            "nas.lan",
            "box.local",
        ] {
            assert!(is_local_endpoint_host(host), "{host}");
        }
        for host in [
            "api.openai.com",
            "openrouter.ai",
            "100.63.0.1",
            "100.128.0.1",
            "8.8.8.8",
            "172.15.0.1",
            "",
        ] {
            assert!(!is_local_endpoint_host(host), "{host}");
        }
    }

    #[test]
    fn hosted_base_urls_override_local_sounding_provider_names() {
        for base_url in ["https://ollama.com", "https://api.openai.com"] {
            assert!(!endpoint_is_local_single_gpu("ollama", base_url, ""));
            assert!(!endpoint_is_local_single_gpu("", base_url, "lm-studio"));
        }
    }

    #[test]
    fn local_summary_inherits_chat_unless_an_auxiliary_route_uses_cloud() {
        for summary_provider in ["", "auto", "main", "custom", " AUTO "] {
            assert!(
                summary_shares_local_gpu("ollama", "", "", summary_provider, ""),
                "{summary_provider}"
            );
        }
        assert!(summary_shares_local_gpu(
            "custom",
            "http://localhost:1234",
            "",
            "ollama",
            "http://localhost:11434"
        ));
        assert!(!summary_shares_local_gpu(
            "ollama",
            "",
            "",
            "openrouter",
            "https://openrouter.ai/api/v1"
        ));
        assert!(!summary_shares_local_gpu(
            "openai",
            "https://api.openai.com",
            "",
            "ollama",
            ""
        ));
    }

    #[test]
    fn only_tool_batch_prepared_passes_defer_for_a_shared_local_gpu() {
        assert!(should_defer_mid_turn_prepared_pass(
            " tool-batch ",
            "ollama",
            "",
            "",
            "auto",
            ""
        ));
        assert!(!should_defer_mid_turn_prepared_pass(
            "turn-end", "ollama", "", "", "auto", ""
        ));
        assert!(!should_defer_mid_turn_prepared_pass(
            "tool-batch",
            "ollama",
            "",
            "",
            "openrouter",
            "https://openrouter.ai/api/v1"
        ));
    }

    #[test]
    fn output_reserve_is_unknown_before_a_request_changes_settings_or_waits_for_one_shot() {
        let inputs = output_inputs();
        let mut state = OutputCapState::default();
        assert_eq!(state.next_output_reserve(&inputs), None);
        state.note_output_reserve(inputs.clone(), 1_024);
        assert_eq!(state.next_output_reserve(&inputs), Some(1_024));

        let mut changed_model = inputs.clone();
        changed_model.model = "another/model".to_owned();
        assert_eq!(state.next_output_reserve(&changed_model), None);

        let mut changed_provider = inputs.clone();
        changed_provider.provider = "provider-b".to_owned();
        assert_eq!(state.next_output_reserve(&changed_provider), None);

        let mut changed_base_url = inputs.clone();
        changed_base_url.base_url = None;
        assert_eq!(state.next_output_reserve(&changed_base_url), None);

        let mut changed_cap = inputs.clone();
        changed_cap.max_tokens = None;
        assert_eq!(state.next_output_reserve(&changed_cap), None);

        let mut changed_effort = inputs.clone();
        changed_effort.reasoning_effort = Some("high".to_owned());
        assert_eq!(state.next_output_reserve(&changed_effort), None);

        let mut changed_budget = inputs.clone();
        changed_budget.thinking_budget = Some(2_048);
        assert_eq!(state.next_output_reserve(&changed_budget), None);

        let mut changed_tier = inputs.clone();
        changed_tier.service_tier = Some("priority".to_owned());
        assert_eq!(state.next_output_reserve(&changed_tier), None);

        let mut changed_api_mode = inputs.clone();
        changed_api_mode.api_mode = Some("anthropic_messages".to_owned());
        assert_eq!(state.next_output_reserve(&changed_api_mode), None);

        let mut changed_context = inputs.clone();
        changed_context.context_window = changed_context.context_window.saturating_add(1);
        assert_eq!(state.next_output_reserve(&changed_context), None);

        let mut changed_fallbacks = inputs.clone();
        changed_fallbacks.fallback_routes.clear();
        assert_eq!(state.next_output_reserve(&changed_fallbacks), None);

        let mut changed_fallback_model = inputs.clone();
        changed_fallback_model.fallback_routes[0].model = "another/fallback".to_owned();
        assert_eq!(state.next_output_reserve(&changed_fallback_model), None);

        state.set_ephemeral_max_output_tokens(Some(16));
        assert_eq!(state.next_output_reserve(&inputs), None);

        assert_eq!(state.take_ephemeral_max_output_tokens(), Some(16));
        assert_eq!(state.next_output_reserve(&inputs), Some(1_024));
    }

    #[test]
    fn lowered_or_one_shot_request_caps_do_not_shrink_the_noted_reserve() {
        let inputs = output_inputs();
        let mut state = OutputCapState::default();
        let planned_reserve = 8_192;
        let sent_reserve = 16;
        state.note_output_reserve(inputs.clone(), planned_reserve.max(sent_reserve));
        assert_eq!(state.next_output_reserve(&inputs), Some(8_192));

        state.set_ephemeral_max_output_tokens(Some(16));
        assert_eq!(state.next_output_reserve(&inputs), None);
        assert_eq!(state.take_ephemeral_max_output_tokens(), Some(16));
        assert_eq!(state.next_output_reserve(&inputs), Some(8_192));
    }

    fn compressed_outcome(messages: &[Message]) -> CompressionOutcome {
        let compressor = ContextCompressor::new(CompressionConfig {
            enabled: true,
            prepare_ahead: true,
            threshold_pct: 10,
            keep_recent_turns: 1,
            model: None,
            post_tool_compaction: "cost-aware".to_owned(),
        });
        let outcome = compressor.compress_deterministic(messages, 1);
        assert!(outcome.compressed);
        outcome
    }

    fn held_summary_outcome(before_messages: usize) -> CompressionOutcome {
        CompressionOutcome {
            messages: vec![Message::system("prepared summary")],
            compressed: true,
            before_messages,
            after_messages: 1,
            note: "prepared summary".to_owned(),
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn concrete_matching_pending_pass_is_required_for_every_deferral() {
        let session_id = session("session-a");
        let messages = messages(12);
        let prepared = PreparedCompaction::new();
        let tokens = transcript_tokens(&messages);
        assert!(
            defer_for_running_prepared(
                None,
                &messages,
                &session_id,
                Some(tokens),
                Some(0),
                30_000,
                false
            )
            .is_none()
        );
        assert!(
            defer_for_running_prepared(
                Some(&prepared),
                &messages,
                &session_id,
                Some(tokens),
                Some(0),
                30_000,
                false,
            )
            .is_none()
        );

        let pending = prepared
            .begin_pass(&messages, &session_id)
            .expect("pending");
        assert!(
            defer_for_running_prepared(
                Some(&prepared),
                &messages,
                &session_id,
                Some(tokens),
                None,
                30_000,
                false,
            )
            .is_none(),
            "an unknown output reserve waits for the running pass"
        );
        let marker = defer_for_running_prepared(
            Some(&prepared),
            &messages,
            &session_id,
            Some(tokens),
            Some(0),
            30_000,
            false,
        )
        .expect("matching fitting pass");
        assert!(marker.is_active());
        assert!(prepared.is_pass_running(&pending));

        let mut shifted = vec![messages[0].clone(), Message::user("new head")];
        shifted.extend_from_slice(&messages[1..]);
        assert!(
            prepared
                .matching_running_pass(&shifted, &session_id)
                .is_none()
        );
        assert!(
            defer_for_running_prepared(
                Some(&prepared),
                &messages,
                &session("session-b"),
                Some(tokens),
                Some(0),
                30_000,
                false,
            )
            .is_none()
        );
        assert!(
            defer_for_running_prepared(
                Some(&prepared),
                &messages,
                &session_id,
                None,
                Some(0),
                30_000,
                false,
            )
            .is_none()
        );
        assert!(
            defer_for_running_prepared(
                Some(&prepared),
                &messages,
                &session_id,
                Some(tokens),
                Some(0),
                0,
                false,
            )
            .is_none()
        );
        assert!(
            defer_for_running_prepared(
                Some(&prepared),
                &messages,
                &session_id,
                Some(tokens),
                Some(0),
                30_000,
                true,
            )
            .is_none()
        );
        assert!(
            defer_for_running_prepared(
                Some(&prepared),
                &messages,
                &session_id,
                Some(tokens),
                Some(30_000),
                30_000,
                false,
            )
            .is_none(),
            "a reserve that leaves no room waits instead of deferring"
        );
        assert!(prepared.is_pass_running(&pending));

        pending.cancel();
        assert!(
            prepared
                .matching_running_pass(&messages, &session_id)
                .is_none()
        );
        prepared.discard();
        assert!(prepared.is_idle());
        assert!(
            defer_for_running_prepared(
                Some(&prepared),
                &messages,
                &session_id,
                Some(tokens),
                Some(0),
                30_000,
                false,
            )
            .is_none()
        );
    }

    #[test]
    fn durable_identity_rules_and_provider_context_fail_closed() {
        let session_id = session("identity");
        let messages = messages(8);
        let prepared = PreparedCompaction::new();
        let pending = prepared
            .begin_pass(&messages, &session_id)
            .expect("pending");
        let mut rewritten = messages.clone();
        rewritten[1].content = "plugin-rewritten text".to_owned();
        assert!(
            prepared
                .matching_running_pass(&rewritten, &session_id)
                .is_some()
        );

        rewritten[1].uid = Some("replacement-row".to_owned());
        assert!(
            prepared
                .matching_running_pass(&rewritten, &session_id)
                .is_none()
        );
        let mut anonymous = messages.clone();
        anonymous[1].uid = None;
        anonymous[1].content = "different anonymous text".to_owned();
        assert!(
            prepared
                .matching_running_pass(&anonymous, &session_id)
                .is_none()
        );

        prepared.stop_for_provider_context();
        assert!(!prepared.has_running_pass());
        assert!(
            prepared
                .matching_running_pass(&messages, &session_id)
                .is_none()
        );
        prepared.discard();
        assert!(prepared.begin_pass(&messages, &session_id).is_none());
        assert!(pending.is_cancelled());
    }

    #[test]
    fn ready_summary_adopts_once_and_preserves_the_new_live_tail() {
        let session_id = session("adopt");
        let snapshot = messages(12);
        let prepared = PreparedCompaction::new();
        let pending = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("pending");
        prepared.finish_pass(&pending, compressed_outcome(&snapshot));
        assert!(!prepared.has_running_pass());
        assert!(
            defer_for_running_prepared(
                Some(&prepared),
                &snapshot,
                &session_id,
                Some(transcript_tokens(&snapshot)),
                Some(0),
                30_000,
                false,
            )
            .is_none()
        );

        let mut current = snapshot.clone();
        current.push(identified(Message::user("new live tail"), 100));
        let adopted = prepared.take(&current, &session_id).expect("adopted");
        assert!(adopted.compressed);
        assert_eq!(adopted.messages.last(), current.last());
        assert!(adopted.messages.len() < current.len());
        assert!(prepared.take(&current, &session_id).is_none());
    }

    #[test]
    fn canonical_unpruned_rows_size_the_prepared_shrink_guard() {
        let session_id = session("canonical-baseline");
        let canonical = messages(12);
        let mut pruned = canonical.clone();
        for message in &mut pruned[1..] {
            message.content = "stub".to_owned();
        }
        let prepared = PreparedCompaction::new();
        let pending = prepared
            .begin_pass(&canonical, &session_id)
            .expect("pending");
        prepared.finish_pass(&pending, compressed_outcome(&canonical));
        assert!(
            prepared
                .take_with_canonical(&pruned, &session_id, &canonical)
                .is_some_and(|outcome| outcome.compressed)
        );

        let prepared = PreparedCompaction::new();
        let pending = prepared
            .begin_pass(&canonical, &session_id)
            .expect("pending");
        prepared.finish_pass(
            &pending,
            CompressionOutcome {
                messages: canonical.clone(),
                before_messages: canonical.len(),
                after_messages: canonical.len(),
                compressed: true,
                note: "no reduction".to_owned(),
            },
        );
        assert!(
            prepared
                .take_with_canonical(&pruned, &session_id, &canonical)
                .is_none()
        );
    }

    #[test]
    fn direct_cancellation_does_not_block_a_subsequent_pass() {
        let session_id = session("direct-cancel");
        let snapshot = messages(12);
        let prepared = PreparedCompaction::new();
        let cancelled = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("pending");
        cancelled.cancel();

        let next = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("direct cancellation must release admission");
        assert!(cancelled.is_cancelled());
        assert!(!next.is_finished());
        assert!(prepared.is_pass_running(&next));
        prepared.discard();
        assert!(prepared.is_idle());
    }

    #[test]
    fn cancelled_pass_cannot_publish_a_summary() {
        let session_id = session("cancelled-publish");
        let snapshot = messages(12);
        let prepared = PreparedCompaction::new();
        let pending = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("pending");
        pending.cancel();

        prepared.finish_pass(&pending, compressed_outcome(&snapshot));

        assert!(pending.is_finished());
        assert!(pending.is_cancelled());
        assert!(prepared.take(&snapshot, &session_id).is_none());
        assert!(prepared.is_idle());
    }

    #[test]
    fn rewind_replaces_a_completed_summary_that_covers_cut_messages() {
        let session_id = session("rewind-completed");
        let snapshot = messages(12);
        let prepared = PreparedCompaction::new();
        let pending = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("pending");
        prepared.finish_pass(&pending, compressed_outcome(&snapshot));
        let cut = snapshot[..snapshot.len().saturating_sub(4)].to_vec();

        prepared.revalidate();
        let fresh = prepared
            .begin_pass(&cut, &session_id)
            .expect("the cut transcript can be prepared");

        assert!(prepared.is_pass_running(&fresh));
        assert!(lock(&prepared.state).entry.is_none());
    }

    #[test]
    fn rewind_cancels_a_running_pass_that_covers_cut_messages() {
        let session_id = session("rewind-running");
        let snapshot = messages(12);
        let prepared = PreparedCompaction::new();
        let stale = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("pending");
        let cut = snapshot[..snapshot.len().saturating_sub(4)].to_vec();

        prepared.revalidate();
        assert!(!stale.is_cancelled(), "revalidate plans nothing by itself");
        let fresh = prepared
            .begin_pass(&cut, &session_id)
            .expect("the cut transcript can be prepared");

        assert!(stale.is_cancelled());
        assert!(prepared.is_pass_running(&fresh));
    }

    #[test]
    fn rewind_that_cuts_only_the_tail_keeps_the_candidate_without_replanning() {
        static PLAN_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn counted_plan(messages: &[Message], session_id: &SessionId) -> Option<PreparedWindow> {
            PLAN_CALLS.fetch_add(1, Ordering::Relaxed);
            PreparedWindow::plan(messages, session_id)
        }

        PLAN_CALLS.store(0, Ordering::Relaxed);
        let session_id = session("rewind-tail");
        let candidate = messages(12);
        let prepared = PreparedCompaction::new();
        let pending = prepared
            .begin_pass(&candidate, &session_id)
            .expect("pending");
        prepared.finish_pass(&pending, compressed_outcome(&candidate));

        let mut live = candidate.clone();
        live.push(identified(Message::user("tail prompt"), 200));
        live.push(identified(
            Message::assistant("tail reply", None, Vec::new()),
            201,
        ));
        live.truncate(candidate.len());

        prepared.revalidate();
        assert!(
            prepared
                .begin_pass_with_plan(&live, &session_id, PREPARED_WAIT_TIMEOUT, counted_plan)
                .is_none(),
            "a matching held candidate returns without planning"
        );
        assert_eq!(PLAN_CALLS.load(Ordering::Relaxed), 0);
        let state = lock(&prepared.state);
        assert!(state.entry.is_some(), "an untouched candidate is kept");
        assert!(!state.unchecked);
        assert!(state.pending.is_none());
        drop(state);
        assert!(
            prepared
                .begin_pass_with_plan(&live, &session_id, PREPARED_WAIT_TIMEOUT, counted_plan)
                .is_none(),
            "later pass hooks neither replan nor re-check"
        );
        assert_eq!(PLAN_CALLS.load(Ordering::Relaxed), 0);
        assert!(lock(&prepared.state).entry.is_some());
    }

    #[test]
    fn revalidate_during_planning_is_never_lost() {
        static PLAN_CALLS: AtomicUsize = AtomicUsize::new(0);
        fn counted_plan(messages: &[Message], session_id: &SessionId) -> Option<PreparedWindow> {
            PLAN_CALLS.fetch_add(1, Ordering::Relaxed);
            PreparedWindow::plan(messages, session_id)
        }

        PLAN_CALLS.store(0, Ordering::Relaxed);
        let session_id = session("rewind-plan-race");
        let candidate = messages(12);
        let prepared = PreparedCompaction::new();

        // Plant a genuinely held candidate over the whole candidate window.
        let held = prepared
            .begin_pass(&candidate, &session_id)
            .expect("held pass");
        prepared.finish_pass(&held, compressed_outcome(&candidate));
        assert!(
            lock(&prepared.state)
                .entry
                .as_ref()
                .is_some_and(|entry| entry.window == *held.window()),
            "a compressed candidate is held"
        );

        // A rewind bumps the epoch and marks the held candidate unchecked, but
        // a candidate that still matches the live transcript keeps the next
        // pass hook from replanning.
        prepared.revalidate();
        assert_eq!(lock(&prepared.state).rewind_epoch, 1);
        assert!(
            prepared
                .begin_pass_with_plan(&candidate, &session_id, PREPARED_WAIT_TIMEOUT, counted_plan)
                .is_none(),
            "a valid held candidate prevents replanning"
        );
        assert_eq!(PLAN_CALLS.load(Ordering::Relaxed), 0);
        let state = lock(&prepared.state);
        assert!(state.entry.is_some(), "the untouched candidate is kept");
        assert!(!state.unchecked);
        assert!(state.pending.is_none());
        drop(state);

        // Model a rewind that lands between planning and admission: the
        // epoch captured before planning is invalidated, so admission of the
        // freshly planned window is refused.
        let start_epoch = lock(&prepared.state).rewind_epoch;
        let window = PreparedWindow::plan(&candidate, &session_id).expect("window");
        prepared.revalidate();
        assert!(
            prepared
                .admit_planned_pass(window, start_epoch, PREPARED_WAIT_TIMEOUT)
                .is_none(),
            "an invalidated epoch refuses admission"
        );
        let state = lock(&prepared.state);
        assert!(
            state.unchecked,
            "the revalidation survives the refused admission"
        );
        assert!(state.pending.is_none());
        assert!(state.entry.is_some(), "the held candidate survives refusal");
        drop(state);

        // A rewound transcript no longer matches the held window: the next
        // hook discards the stale candidate and plans from the live transcript.
        let rewound = candidate[..candidate.len().saturating_sub(2)].to_vec();
        let next = prepared
            .begin_pass_with_plan(&rewound, &session_id, PREPARED_WAIT_TIMEOUT, counted_plan)
            .expect("the next hook plans from the live transcript");
        assert_eq!(PLAN_CALLS.load(Ordering::Relaxed), 1);
        let state = lock(&prepared.state);
        assert!(state.entry.is_none(), "the stale candidate is discarded");
        assert!(state.pending.is_some());
        drop(state);
        prepared.discard();
        assert!(next.is_cancelled());
    }

    #[test]
    fn a_newer_held_window_is_never_discarded_by_an_older_stale_decision() {
        let session_id = session("rewind-race");
        let snapshot = messages(12);
        let prepared = PreparedCompaction::new();
        let first = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("first pass");
        let stale_pass_id = first.pass_id();
        prepared.finish_pass(&first, compressed_outcome(&snapshot));
        let newer_snapshot = snapshot[..snapshot.len().saturating_sub(2)].to_vec();
        prepared.discard();
        let newer = prepared
            .begin_pass(&newer_snapshot, &session_id)
            .expect("newer pass");
        let newer_window = newer.window().clone();
        prepared.finish_pass(&newer, compressed_outcome(&newer_snapshot));

        prepared.discard_stale_held(stale_pass_id);

        let state = lock(&prepared.state);
        assert!(
            state
                .entry
                .as_ref()
                .is_some_and(|entry| entry.window == newer_window)
        );
    }

    #[test]
    fn same_window_replacement_is_never_cancelled_by_an_older_stale_decision() {
        let session_id = session("rewind-same-window-race");
        let snapshot = messages(12);
        let prepared = PreparedCompaction::new();
        let older = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("older pass");
        let stale_pass_id = older.pass_id();
        prepared.finish_pass(&older, compressed_outcome(&snapshot));
        prepared.discard();

        let newer = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("same-window replacement");
        assert!(newer.pass_id() > stale_pass_id);
        let newer_pass_id = newer.pass_id();

        prepared.discard_stale_held(stale_pass_id);

        assert!(prepared.is_pass_running(&newer));
        assert!(!newer.is_cancelled());
        assert_eq!(
            lock(&prepared.state)
                .pending
                .as_ref()
                .map(|pending| pending.pass_id),
            Some(newer_pass_id)
        );
        prepared.discard();
    }

    #[tokio::test]
    async fn rewind_to_turn_marks_the_held_summary_for_one_recheck() {
        let fixture = AgentFixture::new(30_000, 25, None, Vec::new(), None);
        let session_id = fixture.seed_session();
        let prepared = fixture.agent.prepared_compaction_for(&session_id);
        let snapshot = fixture.current_messages(&session_id);
        let pending = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("pending");
        prepared.finish_pass(&pending, held_summary_outcome(snapshot.len()));

        let removed = fixture
            .agent
            .rewind_to_turn(&session_id, 20, None)
            .await
            .expect("rewind");
        assert!(removed > 0);

        let cut = fixture.current_messages(&session_id);
        assert!(cut.len() < snapshot.len());
        let fresh = prepared
            .begin_pass(&cut, &session_id)
            .expect("the cut transcript can be prepared");
        assert!(prepared.is_pass_running(&fresh));
        assert!(lock(&prepared.state).entry.is_none());
        prepared.discard();
    }

    #[test]
    fn retry_takeback_marks_the_held_summary_for_one_recheck() {
        let fixture = AgentFixture::new(30_000, 25, None, Vec::new(), None);
        let session_id = fixture.seed_session();
        let prepared = fixture.agent.prepared_compaction_for(&session_id);
        let snapshot = fixture.current_messages(&session_id);
        let pending = prepared
            .begin_pass(&snapshot, &session_id)
            .expect("pending");
        prepared.finish_pass(&pending, held_summary_outcome(snapshot.len()));

        let takeback = fixture
            .agent
            .take_back_last_user_turn(&session_id)
            .expect("takeback")
            .expect("user exchange");
        assert!(takeback.removed_rows > 0);

        let cut = fixture.current_messages(&session_id);
        assert!(cut.len() < snapshot.len());
        let fresh = prepared
            .begin_pass(&cut, &session_id)
            .expect("the cut transcript can be prepared");
        assert!(prepared.is_pass_running(&fresh));
        assert!(lock(&prepared.state).entry.is_none());
        prepared.discard();
    }

    #[tokio::test]
    async fn completed_pass_retains_retry_guard_until_the_next_scope() {
        let session_id = session("retry-guard");
        let messages = messages(12);
        let prepared = PreparedCompaction::new();
        let pending = prepared
            .begin_pass(&messages, &session_id)
            .expect("pending");
        let marker = defer_for_running_prepared(
            Some(&prepared),
            &messages,
            &session_id,
            Some(transcript_tokens(&messages)),
            Some(0),
            30_000,
            false,
        )
        .expect("marker");
        prepared.finish_pass(&pending, compressed_outcome(&messages));
        assert!(!marker.is_active());

        scope_prepared_deferral(Some(marker), async {
            assert!(has_deferred_prepared_guard(&session_id));
            assert!(has_deferred_prepared_guard(&session_id));
            assert_eq!(
                deferred_prepared_send_decision(
                    &session_id,
                    &request("small", None),
                    1_024,
                    0,
                    None,
                ),
                DeferredSendDecision::Send
            );
            assert_eq!(
                deferred_prepared_send_decision(
                    &session_id,
                    &request(&"x".repeat(2_000), None),
                    128,
                    0,
                    None,
                ),
                DeferredSendDecision::Defer
            );
            scope_prepared_deferral(None, async {
                assert!(!has_deferred_prepared_guard(&session_id));
                assert_eq!(
                    deferred_prepared_send_decision(
                        &session_id,
                        &request(&"x".repeat(2_000), None),
                        128,
                        0,
                        None,
                    ),
                    DeferredSendDecision::Send
                );
            })
            .await;
        })
        .await;
        assert!(!has_deferred_prepared_guard(&session_id));
    }

    struct QueueProvider {
        name: &'static str,
        responses: Mutex<VecDeque<HermesResult<ChatResponse>>>,
        requests: Mutex<Vec<ChatRequest>>,
        calls: AtomicUsize,
        started: Notify,
        release: Option<Arc<Notify>>,
    }

    impl QueueProvider {
        fn new(
            name: &'static str,
            responses: Vec<HermesResult<ChatResponse>>,
            release: Option<Arc<Notify>>,
        ) -> Arc<Self> {
            Arc::new(Self {
                name,
                responses: Mutex::new(responses.into()),
                requests: Mutex::new(Vec::new()),
                calls: AtomicUsize::new(0),
                started: Notify::new(),
                release,
            })
        }

        fn push(&self, response: HermesResult<ChatResponse>) {
            lock(&self.responses).push_back(response);
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }

        fn requests(&self) -> Vec<ChatRequest> {
            lock(&self.requests).clone()
        }

        async fn wait_started(&self) {
            loop {
                let notified = self.started.notified();
                tokio::pin!(notified);
                let _enabled = notified.as_mut().enable();
                if self.calls() > 0 {
                    return;
                }
                notified.await;
            }
        }
    }

    #[async_trait]
    impl LlmProvider for QueueProvider {
        fn name(&self) -> &'static str {
            self.name
        }

        async fn complete(
            &self,
            req: &ChatRequest,
            _stream_tx: Option<ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            lock(&self.requests).push(req.clone());
            self.started.notify_waiters();
            if let Some(release) = &self.release {
                release.notified().await;
            }
            lock(&self.responses).pop_front().unwrap_or_else(|| {
                Err(HermesError::Provider(
                    "scripted provider has no queued response".to_owned(),
                ))
            })
        }
    }

    struct TestTerminal;

    #[async_trait]
    impl TerminalBackend for TestTerminal {
        fn kind(&self) -> TerminalBackendKind {
            TerminalBackendKind::Local
        }

        async fn execute(&self, _request: &ExecRequest) -> HermesResult<ExecOutput> {
            Ok(ExecOutput {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
                duration_ms: 0,
            })
        }
    }

    struct EchoTool {
        description: String,
    }

    #[async_trait]
    impl Tool for EchoTool {
        #[allow(clippy::unnecessary_literal_bound)]
        fn name(&self) -> &str {
            "echo"
        }

        fn description(&self) -> &str {
            &self.description
        }

        #[allow(clippy::unnecessary_literal_bound)]
        fn toolset(&self) -> &str {
            "test"
        }

        fn parameters_schema(&self) -> Value {
            serde_json::json!({"type": "object", "additionalProperties": true})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            Ok(ToolResult::ok("tool-ok"))
        }
    }

    static PREPARED_TEST_GATE: Mutex<()> = Mutex::new(());

    struct AgentFixture {
        _dir: TempDir,
        agent: AIAgent,
        store: Arc<StateStore>,
        main: Arc<QueueProvider>,
        summary: Arc<QueueProvider>,
        _test_gate: MutexGuard<'static, ()>,
    }

    impl AgentFixture {
        fn new(
            context_window: usize,
            threshold_pct: u8,
            tool_description: Option<&str>,
            responses: Vec<HermesResult<ChatResponse>>,
            release_summary: Option<Arc<Notify>>,
        ) -> Self {
            Self::new_with_mode(
                context_window,
                threshold_pct,
                None,
                tool_description,
                responses,
                release_summary,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn new_with_mode(
            context_window: usize,
            threshold_pct: u8,
            post_tool_compaction: Option<&str>,
            tool_description: Option<&str>,
            responses: Vec<HermesResult<ChatResponse>>,
            release_summary: Option<Arc<Notify>>,
        ) -> Self {
            let test_gate = lock(&PREPARED_TEST_GATE);
            let dir = tempdir().expect("tempdir");
            let home = HermesHome::new(dir.path().join("home"), "default").expect("home");
            home.ensure_layout().expect("layout");
            let workspace = dir.path().join("workspace");
            fs::create_dir_all(&workspace).expect("workspace");
            let store = Arc::new(StateStore::open_in_memory().expect("store"));
            let main = QueueProvider::new("main-test", responses, None);
            let summary = QueueProvider::new(
                "summary-test",
                vec![Ok(response("prepared compact summary", 0))],
                release_summary,
            );
            let mut registry = ToolRegistry::new();
            if let Some(description) = tool_description {
                registry.register(Arc::new(EchoTool {
                    description: description.to_owned(),
                }));
            }
            let skills = Arc::new(SkillManager::new(&home, Vec::new()));
            let background = Arc::new(BackgroundProcessRegistry::new(&workspace));
            let compression = CompressionConfig {
                enabled: true,
                prepare_ahead: true,
                threshold_pct,
                keep_recent_turns: 2,
                model: None,
                post_tool_compaction: post_tool_compaction.unwrap_or("cost-aware").to_owned(),
            };
            let mut config = HermesConfig {
                model: "test-model".to_owned(),
                max_tokens: Some(1_024),
                max_iterations: 6,
                compression,
                ..HermesConfig::default()
            };
            if tool_description.is_some() {
                config.toolsets.enabled.push("test".to_owned());
            }
            let agent = AIAgent::new(
                AgentConfig {
                    config,
                    context_window,
                    workspace_root: workspace,
                    home,
                },
                main.clone(),
                Arc::new(registry),
                Arc::clone(&store),
                skills,
                Arc::new(SecretScope::in_memory()),
                Arc::new(AllowAllApprovalHandler),
                Arc::new(TestTerminal),
                background,
                Vec::new(),
            )
            .expect("agent")
            .with_compression_provider(summary.clone(), "summary-model");
            Self {
                _dir: dir,
                agent,
                store,
                main,
                summary,
                _test_gate: test_gate,
            }
        }

        fn seed_session(&self) -> SessionId {
            let session = self
                .agent
                .new_session("prepared test", "test")
                .expect("session");
            for message in messages(12).into_iter().skip(1) {
                self.store
                    .append_message(&session.id, &message)
                    .expect("append");
            }
            session.id
        }

        fn current_messages(&self, session_id: &SessionId) -> Vec<Message> {
            self.store.load_messages(session_id).expect("messages")
        }
    }

    fn response(content: &str, input_tokens: u64) -> ChatResponse {
        ChatResponse {
            message: Message::assistant(content, None, Vec::new()),
            usage: TokenUsage {
                input_tokens,
                output_tokens: 20,
                ..TokenUsage::default()
            },
            finish_reason: "stop".to_owned(),
            model: "test-model".to_owned(),
        }
    }

    fn tool_response(id: &str, input_tokens: u64) -> ChatResponse {
        ChatResponse {
            message: Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: id.to_owned(),
                    name: "echo".to_owned(),
                    arguments: serde_json::json!({"text": "hello"}),
                }],
            ),
            usage: TokenUsage {
                input_tokens,
                output_tokens: 20,
                ..TokenUsage::default()
            },
            finish_reason: "tool_calls".to_owned(),
            model: "test-model".to_owned(),
        }
    }

    async fn run_turn(
        agent: &AIAgent,
        session_id: &SessionId,
        prompt: &str,
    ) -> HermesResult<TurnOutcome> {
        let (_sender, cancel) = watch::channel(false);
        timeout(
            Duration::from_secs(10),
            agent.run_turn(session_id, prompt, cancel),
        )
        .await
        .expect("turn timeout")
    }

    async fn wait_for_calls(provider: &QueueProvider, expected: usize) {
        timeout(Duration::from_secs(5), async {
            while provider.calls() < expected {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("provider call timeout");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn real_agent_defers_a_fitting_turn_and_adopts_next_turn_without_duplicate_billing() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(
            30_000,
            25,
            None,
            vec![Ok(response("turn0-done", 6_800))],
            Some(Arc::clone(&release)),
        );
        let session_id = fixture.seed_session();
        assert!(
            run_turn(&fixture.agent, &session_id, "turn 0 seed")
                .await
                .is_ok()
        );
        fixture.summary.wait_started().await;
        let output_inputs = fixture
            .agent
            .output_cap_inputs(&fixture.agent.current_model());
        assert_eq!(
            fixture
                .agent
                .next_output_reserve(&session_id, &output_inputs),
            Some(1_024),
            "the seed turn noted the configured output cap"
        );
        let prepared = fixture.agent.prepared_compaction_for(&session_id);
        let snapshot = fixture.current_messages(&session_id);
        let pending = prepared
            .matching_running_pass(&snapshot, &session_id)
            .expect("running prepared pass");

        fixture.main.push(Ok(response("turn1-done", 10_000)));
        let outcome = run_turn(
            &fixture.agent,
            &session_id,
            &format!("turn 1 fits {}", "payload ".repeat(5_000)),
        )
        .await
        .expect("deferred fitting turn");
        assert!(!outcome.compressed);
        assert!(!pending.is_finished());
        let first = fixture.main.requests();
        assert_eq!(first.len(), 2);
        assert!(
            !first[1]
                .messages
                .iter()
                .any(|message| message.content.contains("prepared compact summary"))
        );

        release.notify_one();
        timeout(Duration::from_secs(5), pending.wait())
            .await
            .expect("prepared pass completion");
        assert!(!prepared.has_running_pass());
        fixture.main.push(Ok(response("turn2-done", 100)));
        assert!(
            run_turn(&fixture.agent, &session_id, "turn 2 adopt")
                .await
                .is_ok()
        );
        let requests = fixture.main.requests();
        let adopted = requests.last().expect("next-turn request");
        assert!(
            adopted
                .messages
                .iter()
                .any(|message| message.content.contains("prepared compact summary"))
        );
        assert!(
            adopted
                .messages
                .iter()
                .any(|message| message.content.contains("turn 2 adopt"))
        );
        assert_eq!(fixture.summary.calls(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn real_agent_wire_unfit_is_refused_before_second_provider_send() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(
            18_000,
            50,
            Some(&"large tool declaration ".repeat(3_000)),
            vec![Ok(response("turn0-done", 8_100))],
            Some(Arc::clone(&release)),
        );
        let session_id = fixture.seed_session();
        assert!(
            run_turn(&fixture.agent, &session_id, "turn 0 seed")
                .await
                .is_ok()
        );
        fixture.summary.wait_started().await;
        let error = run_turn(
            &fixture.agent,
            &session_id,
            &format!("turn 1 wire unfit {}", "payload ".repeat(2_000)),
        )
        .await
        .expect_err("wire guard refusal");
        assert!(crate::deferred_send::is_request_deferred_error(&error));
        assert_eq!(fixture.main.calls(), 1);
        release.notify_one();
        let prepared = fixture.agent.prepared_compaction_for(&session_id);
        let pending =
            prepared.matching_running_pass(&fixture.current_messages(&session_id), &session_id);
        if let Some(pending) = pending {
            timeout(Duration::from_secs(5), pending.wait())
                .await
                .expect("worker cleanup");
        }
        wait_for_calls(&fixture.summary, 1).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn real_agent_retry_keeps_guard_after_worker_finishes() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(
            30_000,
            25,
            None,
            vec![Ok(response("turn0-done", 6_800))],
            Some(Arc::clone(&release)),
        );
        let session_id = fixture.seed_session();
        assert!(
            run_turn(&fixture.agent, &session_id, "turn 0 seed")
                .await
                .is_ok()
        );
        fixture.summary.wait_started().await;
        let prepared = fixture.agent.prepared_compaction_for(&session_id);
        let snapshot = fixture.current_messages(&session_id);
        let pending = prepared
            .matching_running_pass(&snapshot, &session_id)
            .expect("pending");
        let marker = defer_for_running_prepared(
            Some(&prepared),
            &snapshot,
            &session_id,
            Some(transcript_tokens(&snapshot)),
            Some(1_024),
            30_000,
            false,
        )
        .expect("deferral");
        fixture.main.push(Err(HermesError::Provider(
            "HTTP 503: transient network failure".to_owned(),
        )));
        scope_prepared_deferral(Some(marker), async {
            let error = run_turn(&fixture.agent, &session_id, "retry guard")
                .await
                .expect_err("transient first attempt");
            assert!(matches!(error, HermesError::Provider(_)));
            release.notify_one();
            timeout(Duration::from_secs(5), pending.wait())
                .await
                .expect("pass completion");
            assert!(has_deferred_prepared_guard(&session_id));
            assert!(has_deferred_prepared_guard(&session_id));
            let oversized = request("small", Some(30_000));
            let deferred =
                fixture
                    .agent
                    .ensure_request_sendable(&session_id, &oversized, Some(30_000));
            assert!(
                deferred.is_err_and(|error| {
                    crate::deferred_send::is_request_deferred_error(&error)
                })
            );
            scope_prepared_deferral(None, async {
                assert!(!has_deferred_prepared_guard(&session_id));
                assert!(
                    fixture
                        .agent
                        .ensure_request_sendable(&session_id, &oversized, Some(30_000))
                        .is_ok()
                );
            })
            .await;
        })
        .await;
        assert_eq!(fixture.main.calls(), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn real_agent_413_error_stays_provider_error_with_prepared_waiting() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(
            30_000,
            25,
            None,
            vec![Ok(response("turn0-done", 6_800))],
            Some(Arc::clone(&release)),
        );
        let session_id = fixture.seed_session();
        assert!(
            run_turn(&fixture.agent, &session_id, "turn 0 seed")
                .await
                .is_ok()
        );
        fixture.summary.wait_started().await;
        fixture.main.push(Err(HermesError::Provider(
            "HTTP 413: prompt is too long".to_owned(),
        )));
        let error = run_turn(
            &fixture.agent,
            &session_id,
            &format!("provider overflow {}", "payload ".repeat(5_000)),
        )
        .await
        .expect_err("provider overflow");
        assert!(matches!(error, HermesError::Provider(_)));
        assert!(!crate::deferred_send::is_request_deferred_error(&error));
        let prepared = fixture.agent.prepared_compaction_for(&session_id);
        let pending = prepared
            .matching_running_pass(&fixture.current_messages(&session_id), &session_id)
            .expect("overflow leaves the concrete pass running");
        assert!(prepared.is_pass_running(&pending));
        release.notify_one();
        timeout(Duration::from_secs(5), pending.wait())
            .await
            .expect("worker cleanup");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn real_agent_post_tool_defer_returns_before_pruning_or_compression() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(
            30_000,
            25,
            None,
            vec![Ok(response("turn0-done", 6_800))],
            Some(Arc::clone(&release)),
        );
        let session_id = fixture.seed_session();
        assert!(
            run_turn(&fixture.agent, &session_id, "turn 0 seed")
                .await
                .is_ok()
        );
        fixture.summary.wait_started().await;
        let _prepared = fixture.agent.prepared_compaction_for(&session_id);
        let mut current = fixture.current_messages(&session_id);
        current.push(identified(
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: "large-result".to_owned(),
                    name: "echo".to_owned(),
                    arguments: serde_json::json!({}),
                }],
            ),
            200,
        ));
        current.push(identified(
            Message::tool_result("large-result", "echo", "obsolete payload ".repeat(100_000)),
            201,
        ));
        let before = current.clone();
        let (_sender, mut cancel) = watch::channel(false);
        let mut compressed = false;
        let mut deferred = None;
        fixture
            .agent
            .maybe_compress_with_reading(
                &session_id,
                &mut current,
                &mut compressed,
                &mut cancel,
                Some(7_600),
                &mut deferred,
            )
            .await
            .expect("post-tool defer");
        assert!(deferred.as_ref().is_some_and(PreparedDeferral::is_active));
        assert!(!compressed);
        assert_eq!(current, before);
        assert_eq!(fixture.summary.calls(), 1);
        release.notify_one();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn real_agent_no_fit_waits_without_bypassing_or_adding_a_provider_send() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(
            30_000,
            25,
            None,
            vec![Ok(response("turn0-done", 6_800))],
            Some(Arc::clone(&release)),
        );
        let session_id = fixture.seed_session();
        assert!(
            run_turn(&fixture.agent, &session_id, "turn 0 seed")
                .await
                .is_ok()
        );
        fixture.summary.wait_started().await;
        let output_inputs = fixture
            .agent
            .output_cap_inputs(&fixture.agent.current_model());
        assert_eq!(
            fixture
                .agent
                .next_output_reserve(&session_id, &output_inputs),
            Some(1_024)
        );
        let mut current = fixture.current_messages(&session_id);
        let prepared = fixture.agent.prepared_compaction_for(&session_id);
        let pending = prepared
            .matching_running_pass(&current, &session_id)
            .expect("pending");
        release.notify_one();
        let (_sender, mut cancel) = watch::channel(false);
        let mut compressed = false;
        let mut deferred = None;
        fixture
            .agent
            .maybe_compress_with_reading(
                &session_id,
                &mut current,
                &mut compressed,
                &mut cancel,
                Some(30_000),
                &mut deferred,
            )
            .await
            .expect("foreground prepared result");
        assert!(deferred.is_none());
        assert!(pending.is_finished());
        assert_eq!(fixture.main.calls(), 1);
        assert_eq!(fixture.summary.calls(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn real_agent_below_threshold_clears_stale_guard_without_arming_another() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(
            30_000,
            25,
            None,
            vec![Ok(response("turn0-done", 6_800))],
            Some(Arc::clone(&release)),
        );
        let session_id = fixture.seed_session();
        assert!(
            run_turn(&fixture.agent, &session_id, "turn 0 seed")
                .await
                .is_ok()
        );
        fixture.summary.wait_started().await;
        let mut current = fixture.current_messages(&session_id);
        let prepared = fixture.agent.prepared_compaction_for(&session_id);
        let pending = prepared.begin_pass(&current, &session_id);
        assert!(pending.is_none(), "the real worker already owns the pass");
        let stale = defer_for_running_prepared(
            Some(&prepared),
            &current,
            &session_id,
            Some(transcript_tokens(&current)),
            Some(1_024),
            30_000,
            false,
        )
        .expect("stale marker");
        let (_sender, mut cancel) = watch::channel(false);
        let mut compressed = false;
        let mut deferred = Some(stale);
        fixture
            .agent
            .maybe_compress_with_reading(
                &session_id,
                &mut current,
                &mut compressed,
                &mut cancel,
                Some(1),
                &mut deferred,
            )
            .await
            .expect("below-threshold preflight");
        assert!(deferred.is_none());
        scope_prepared_deferral(deferred, async {
            let oversized = request("small", Some(30_000));
            assert!(
                fixture
                    .agent
                    .ensure_request_sendable(&session_id, &oversized, Some(30_000))
                    .is_ok()
            );
        })
        .await;
        release.notify_one();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn real_agent_prepare_control_starts_no_duplicate_pass() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(30_000, 25, None, Vec::new(), Some(Arc::clone(&release)));
        let session_id = fixture.seed_session();
        let current = fixture.current_messages(&session_id);
        assert!(
            fixture
                .agent
                .maybe_prepare_compaction(&session_id, &current, 6_800, 0)
        );
        assert!(
            !fixture
                .agent
                .maybe_prepare_compaction(&session_id, &current, 6_800, 0)
        );
        fixture.summary.wait_started().await;
        let prepared = fixture.agent.prepared_compaction_for(&session_id);
        let pending = prepared
            .matching_running_pass(&current, &session_id)
            .expect("one running pass");
        assert!(
            defer_for_running_prepared(
                Some(&prepared),
                &current,
                &session_id,
                Some(7_500),
                Some(1_024),
                30_000,
                false,
            )
            .is_some()
        );
        release.notify_one();
        timeout(Duration::from_secs(5), pending.wait())
            .await
            .expect("prepared completion");
        assert_eq!(fixture.summary.calls(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn real_agent_tool_loop_defers_again_after_tool_results() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(
            30_000,
            25,
            Some(" Echo a bounded test value. "),
            vec![Ok(response("turn0-done", 6_800))],
            Some(Arc::clone(&release)),
        );
        let session_id = fixture.seed_session();
        assert!(
            run_turn(&fixture.agent, &session_id, "turn 0 seed")
                .await
                .is_ok()
        );
        fixture.summary.wait_started().await;
        fixture
            .main
            .push(Ok(tool_response("call-after-defer", 7_600)));
        fixture.main.push(Ok(response("tool-loop-done", 100)));
        let outcome = run_turn(
            &fixture.agent,
            &session_id,
            &format!("run the tool {}", "payload ".repeat(5_000)),
        )
        .await
        .expect("post-tool deferred loop");
        assert_eq!(outcome.final_response, "tool-loop-done");
        assert_eq!(fixture.main.calls(), 3);
        assert!(!outcome.compressed);
        assert_eq!(fixture.summary.calls(), 1);
        release.notify_one();
    }

    fn start_prepared_pass(fixture: &AgentFixture, session_id: &SessionId) -> bool {
        let current = fixture.current_messages(session_id);
        fixture
            .agent
            .maybe_prepare_compaction(session_id, &current, 6_800, 0)
    }

    fn running_prepared_pass(
        fixture: &AgentFixture,
        session_id: &SessionId,
    ) -> (PreparedCompaction, Arc<PendingPass>) {
        let current = fixture.current_messages(session_id);
        let prepared = fixture.agent.prepared_compaction_for(session_id);
        let pending = prepared
            .matching_running_pass(&current, session_id)
            .expect("running prepared pass");
        (prepared, pending)
    }

    async fn wait_for_process_slots() {
        timeout(Duration::from_secs(5), async {
            while PREPARED_COMPACTION_SLOTS.available_permits() < MAX_PREPARED_COMPACTIONS {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("process prepared slots");
    }

    async fn wait_for_worker_exit(pending: &PendingPass) {
        timeout(Duration::from_secs(5), pending.wait())
            .await
            .expect("pass waiter notification");
        let handle = lock(&pending.abort_handle)
            .as_ref()
            .cloned()
            .expect("attached worker abort handle");
        timeout(Duration::from_secs(5), async move {
            while !handle.is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("worker task exit");
    }

    fn spawn_pass_waiter(pending: &Arc<PendingPass>) -> tokio::task::JoinHandle<()> {
        let pending = Arc::clone(pending);
        tokio::spawn(async move { pending.wait().await })
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn discard_eviction_and_worker_abort_never_leave_waiters_or_pending_state() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(30_000, 25, None, Vec::new(), Some(Arc::clone(&release)));
        wait_for_process_slots().await;

        let first = fixture.seed_session();
        assert!(start_prepared_pass(&fixture, &first));
        fixture.summary.wait_started().await;
        let (first_prepared, first_pending) = running_prepared_pass(&fixture, &first);
        let first_waiter = spawn_pass_waiter(&first_pending);
        first_prepared.discard();
        timeout(Duration::from_secs(5), first_waiter)
            .await
            .expect("discard waiter deadline")
            .expect("discard waiter task");
        wait_for_worker_exit(&first_pending).await;
        assert!(first_pending.is_cancelled());
        assert!(first_prepared.is_idle());

        let second = fixture.seed_session();
        assert!(start_prepared_pass(&fixture, &second));
        wait_for_calls(&fixture.summary, 2).await;
        let (second_prepared, second_pending) = running_prepared_pass(&fixture, &second);
        let second_waiter = spawn_pass_waiter(&second_pending);
        fixture.agent.evict_session_state(&second);
        timeout(Duration::from_secs(5), second_waiter)
            .await
            .expect("eviction waiter deadline")
            .expect("eviction waiter task");
        wait_for_worker_exit(&second_pending).await;
        assert!(second_pending.is_cancelled());
        assert!(second_prepared.is_idle());

        let third = fixture.seed_session();
        assert!(start_prepared_pass(&fixture, &third));
        wait_for_calls(&fixture.summary, 3).await;
        let (third_prepared, third_pending) = running_prepared_pass(&fixture, &third);
        let third_waiter = spawn_pass_waiter(&third_pending);
        let handle = lock(&third_pending.abort_handle)
            .as_ref()
            .cloned()
            .expect("third worker abort handle");
        handle.abort();
        timeout(Duration::from_secs(5), third_waiter)
            .await
            .expect("guard waiter deadline")
            .expect("guard waiter task");
        wait_for_worker_exit(&third_pending).await;
        assert!(third_pending.is_cancelled());
        assert!(third_prepared.is_idle());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[allow(clippy::too_many_lines)]
    async fn global_cap_refuses_third_and_recovers_after_abort_and_finish() {
        let release = Arc::new(Notify::new());
        let fixture = AgentFixture::new(30_000, 25, None, Vec::new(), Some(Arc::clone(&release)));
        wait_for_process_slots().await;
        let first = fixture.seed_session();
        let second = fixture.seed_session();
        let third = fixture.seed_session();
        let fourth = fixture.seed_session();
        let fifth = fixture.seed_session();
        let sixth = fixture.seed_session();

        assert!(start_prepared_pass(&fixture, &first));
        fixture.summary.wait_started().await;
        assert!(start_prepared_pass(&fixture, &second));
        wait_for_calls(&fixture.summary, 2).await;
        assert!(!start_prepared_pass(&fixture, &third));
        assert!(fixture.agent.prepared_compaction_for(&third).is_idle());

        let (first_prepared, first_pending) = running_prepared_pass(&fixture, &first);
        let (second_prepared, second_pending) = running_prepared_pass(&fixture, &second);
        first_prepared.discard();
        wait_for_worker_exit(&first_pending).await;
        assert!(start_prepared_pass(&fixture, &third));
        wait_for_calls(&fixture.summary, 3).await;
        assert!(!start_prepared_pass(&fixture, &fourth));

        let (third_prepared, third_pending) = running_prepared_pass(&fixture, &third);
        second_prepared.discard();
        third_prepared.discard();
        wait_for_worker_exit(&second_pending).await;
        wait_for_worker_exit(&third_pending).await;

        assert!(start_prepared_pass(&fixture, &fourth));
        wait_for_calls(&fixture.summary, 4).await;
        let (fourth_prepared, fourth_pending) = running_prepared_pass(&fixture, &fourth);
        release.notify_one();
        wait_for_worker_exit(&fourth_pending).await;
        assert!(fourth_pending.is_finished());
        assert!(!fourth_pending.is_cancelled());
        drop(fourth_prepared);

        assert!(start_prepared_pass(&fixture, &fifth));
        wait_for_calls(&fixture.summary, 5).await;
        assert!(start_prepared_pass(&fixture, &sixth));
        wait_for_calls(&fixture.summary, 6).await;
        let (fifth_prepared, fifth_pending) = running_prepared_pass(&fixture, &fifth);
        let (sixth_prepared, sixth_pending) = running_prepared_pass(&fixture, &sixth);
        fifth_prepared.discard();
        sixth_prepared.discard();
        wait_for_worker_exit(&fifth_pending).await;
        wait_for_worker_exit(&sixth_pending).await;
        wait_for_process_slots().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn expired_wait_discards_stalled_pass_and_runs_foreground_compression() {
        let fixture = AgentFixture::new(10_000, 25, None, Vec::new(), None);
        let session_id = fixture.seed_session();
        let mut current = fixture.current_messages(&session_id);
        let prepared = fixture.agent.prepared_compaction_for(&session_id);
        let pending = prepared
            .begin_pass_with_wait_timeout(&current, &session_id, Duration::ZERO)
            .expect("stalled prepared pass");
        let (_sender, mut cancel) = watch::channel(false);
        let mut compressed = false;
        let mut deferred = None;
        timeout(
            Duration::from_secs(5),
            fixture.agent.maybe_compress_with_reading(
                &session_id,
                &mut current,
                &mut compressed,
                &mut cancel,
                Some(10_000),
                &mut deferred,
            ),
        )
        .await
        .expect("bounded prepared wait")
        .expect("foreground compression");
        assert!(pending.is_cancelled());
        assert!(prepared.is_idle());
        assert!(deferred.is_none());
        assert!(compressed);
        assert_eq!(fixture.summary.calls(), 1);
    }

    #[test]
    fn session_cap_and_idle_expiry_discard_oldest_states_cleanly() {
        let mut states = PreparedCompactionSessions::with_limits(2, Duration::from_secs(30));
        let messages = messages(4);
        let first_id = session("bounded-first");
        let second_id = session("bounded-second");
        let third_id = session("bounded-third");
        let fourth_id = session("bounded-fourth");
        let started = Instant::now();

        let first = states.get_or_default_at(&first_id, started);
        let first_pending = first.begin_pass(&messages, &first_id).expect("first pass");
        let second = states.get_or_default_at(&second_id, started + Duration::from_secs(1));
        let second_pending = second
            .begin_pass(&messages, &second_id)
            .expect("second pass");
        let touched_first = states.get_or_default_at(&first_id, started + Duration::from_secs(2));
        assert!(!touched_first.is_idle());
        let third = states.get_or_default_at(&third_id, started + Duration::from_secs(3));
        let third_pending = third.begin_pass(&messages, &third_id).expect("third pass");

        assert_eq!(states.entries.len(), 2);
        assert!(!states.entries.contains_key(&second_id));
        assert!(second_pending.is_cancelled());
        assert!(second.is_idle());
        assert!(!first_pending.is_cancelled());

        let _fourth = states.get_or_default_at(&fourth_id, started + Duration::from_secs(34));
        assert_eq!(states.entries.len(), 1);
        assert!(states.entries.contains_key(&fourth_id));
        assert!(first_pending.is_cancelled());
        assert!(third_pending.is_cancelled());
        assert!(first.is_idle());
        assert!(third.is_idle());
    }

    #[test]
    fn a_transcript_too_short_for_a_middle_plans_no_prepared_pass() {
        let prepared = PreparedCompaction::new();
        let session_id = session("short-transcript");
        for messages in [
            Vec::new(),
            vec![Message::system("sys")],
            vec![Message::system("sys"), Message::user("ask")],
        ] {
            assert!(prepared.begin_pass(&messages, &session_id).is_none());
            assert!(prepared.is_idle());
        }
    }

    fn jump_policy() -> ToolJumpPolicy {
        ToolJumpPolicy {
            checkpoint_required: false,
            interrupt_requested: false,
            steer_staged: false,
            pressure_tokens: 10_500,
            threshold_tokens: 10_200,
            last_prompt_tokens: 8_400,
            last_response_prompt_tokens: 8_400,
            last_cache_read_tokens: 8_000,
            latency_first: false,
            cache_certainly_warm: true,
        }
    }

    fn jump_plan() -> RouteCompactionPlan {
        resolve_route_compaction_plan(
            &CompactionPolicy {
                enabled: true,
                context_length: 30_000,
                threshold: 10_200,
                tail_budget: 7_500,
                protect_first_n: 3,
                protect_last_n: 20,
                max_attempts: 3,
                abort_on_failure: false,
                input_window: 30_000,
                image_cost: 1_500,
            },
            &RouteCompactionFacts {
                prepare_ahead: true,
                ..RouteCompactionFacts::default()
            },
        )
    }

    fn with_jump_guard(mutate: impl FnOnce(&mut ToolJumpPolicy)) -> bool {
        let mut policy = jump_policy();
        mutate(&mut policy);
        allow_tool_jump(&policy)
    }

    #[test]
    fn allow_tool_jump_guards_cost_aware_headroom_and_warm_cache() {
        assert!(allow_tool_jump(&jump_policy()));
        assert!(with_jump_guard(
            |policy| policy.pressure_tokens = policy.threshold_tokens
        ));
        assert!(!with_jump_guard(
            |policy| policy.pressure_tokens = policy.threshold_tokens - 1
        ));
        let guards: [fn(&mut ToolJumpPolicy); 3] = [
            |policy| policy.checkpoint_required = true,
            |policy| policy.interrupt_requested = true,
            |policy| policy.steer_staged = true,
        ];
        for mutate in guards {
            assert!(!with_jump_guard(mutate));
        }
        assert!(!with_jump_guard(|policy| policy
            .last_response_prompt_tokens =
            8_200));
        assert!(!with_jump_guard(|policy| policy.last_cache_read_tokens = 0));
        assert!(!with_jump_guard(
            |policy| policy.last_cache_read_tokens = 8_401
        ));
        assert!(!with_jump_guard(
            |policy| policy.last_cache_read_tokens = 7_000
        ));
        assert!(with_jump_guard(
            |policy| policy.last_cache_read_tokens = 8_400
        ));
        assert!(!with_jump_guard(
            |policy| policy.cache_certainly_warm = false
        ));
        assert!(!with_jump_guard(|policy| {
            policy.latency_first = false;
            policy.cache_certainly_warm = false;
        }));
        // The retired latency-first mode no longer bypasses the automatic cache gate.
        assert!(!with_jump_guard(|policy| {
            policy.latency_first = true;
            policy.cache_certainly_warm = false;
            policy.last_cache_read_tokens = 0;
            policy.last_response_prompt_tokens = 0;
        }));
        assert!(!with_jump_guard(|policy| policy.pressure_tokens = 1));
    }

    #[test]
    fn post_tool_deferral_checks_window_before_starting_a_pass() {
        let session_id = session("jump-window");
        let messages = messages(12);
        let prepared = PreparedCompaction::new();
        let policy = jump_policy();
        let plan = jump_plan();

        let mut started = false;
        let deferral = defer_after_tool_jump(
            Some(&prepared),
            &messages,
            &session_id,
            Some(10_500),
            Some(20_000),
            30_000,
            &policy,
            &plan,
            || {
                started = true;
                true
            },
        );
        assert!(deferral.is_none());
        assert!(!started, "an unfit window must not start a pass");

        let mut started = false;
        let deferral = defer_after_tool_jump(
            Some(&prepared),
            &messages,
            &session_id,
            Some(10_500),
            None,
            30_000,
            &policy,
            &plan,
            || {
                started = true;
                true
            },
        );
        assert!(deferral.is_none());
        assert!(!started, "an unknown reserve must not start a pass");

        let mut denied = policy;
        denied.pressure_tokens = 1;
        let mut started = false;
        let deferral = defer_after_tool_jump(
            Some(&prepared),
            &messages,
            &session_id,
            Some(10_500),
            Some(1_024),
            30_000,
            &denied,
            &plan,
            || {
                started = true;
                true
            },
        );
        assert!(deferral.is_none());
        assert!(!started, "a policy denial must not start a pass");

        let deferral = defer_after_tool_jump(
            Some(&prepared),
            &messages,
            &session_id,
            Some(10_500),
            Some(1_024),
            30_000,
            &policy,
            &plan,
            || prepared.begin_pass(&messages, &session_id).is_some(),
        )
        .expect("matching running pass defers");
        assert!(deferral.is_active());
        prepared.discard();
        assert!(prepared.is_idle());
    }

    #[tokio::test]
    async fn post_tool_jump_defers_to_a_pass_that_completed_before_the_requery() {
        let session_id = session("jump-completed");
        let messages = messages(12);
        let prepared = PreparedCompaction::new();
        let policy = jump_policy();
        let plan = jump_plan();

        // `start_pass` admits a pass and finishes it synchronously, so the
        // ready result is published before `defer_after_tool_jump` re-queries
        // the state. The deferral must recognize the completed pass instead of
        // reporting no deferral and duplicating the foreground compression.
        let deferral = defer_after_tool_jump(
            Some(&prepared),
            &messages,
            &session_id,
            Some(10_500),
            Some(1_024),
            30_000,
            &policy,
            &plan,
            || {
                let pending = prepared
                    .begin_pass(&messages, &session_id)
                    .expect("the jump admits a prepared pass");
                prepared.finish_pass(&pending, compressed_outcome(&messages));
                true
            },
        );
        let deferral = deferral.expect("a completed pass still arms the deferral");
        assert!(
            !deferral.is_active(),
            "the finished pass is no longer running"
        );
        assert!(
            prepared
                .matching_ready_pass(&messages, &session_id)
                .is_some(),
            "the ready result is held for the next preflight"
        );

        // The deferral guard still covers the attempt cycle's wire-fit check.
        scope_prepared_deferral(Some(deferral), async {
            assert!(has_deferred_prepared_guard(&session_id));
            assert_eq!(
                deferred_prepared_send_decision(
                    &session_id,
                    &request("small", None),
                    1_024,
                    0,
                    None,
                ),
                DeferredSendDecision::Send
            );
        })
        .await;

        // The ready result is consumed exactly once by the normal prepared
        // flow, so no foreground pass repeats the work.
        let outcome = prepared
            .take(&messages, &session_id)
            .expect("the ready result is still spliced");
        assert!(outcome.compressed);
        assert!(
            prepared.take(&messages, &session_id).is_none(),
            "the ready result is consumed exactly once"
        );
        assert!(prepared.is_idle());
    }

    #[test]
    fn post_tool_jump_ignores_a_ready_result_from_another_snapshot() {
        let prepared = PreparedCompaction::new();
        let policy = jump_policy();
        let plan = jump_plan();
        let owner_session = session("jump-ready-owner");
        let owner_messages = messages(12);

        // Publish a ready result over the owner session's transcript window.
        let pending = prepared
            .begin_pass(&owner_messages, &owner_session)
            .expect("the owner session admits a pass");
        prepared.finish_pass(&pending, compressed_outcome(&owner_messages));

        // A jump for another session must not recognize that ready result,
        // even though the same prepared state is queried.
        let deferral = defer_after_tool_jump(
            Some(&prepared),
            &owner_messages,
            &session("jump-ready-other"),
            Some(10_500),
            Some(1_024),
            30_000,
            &policy,
            &plan,
            || true,
        );
        assert!(
            deferral.is_none(),
            "a ready result owned by another session never arms the deferral"
        );

        // Neither does a jump whose transcript no longer matches the ready
        // window: the owner's tail changed after the result was published.
        let mut changed = owner_messages.clone();
        let last = changed
            .last_mut()
            .expect("the fixture transcript has messages");
        last.uid = Some("rewritten-tail".to_owned());
        let deferral = defer_after_tool_jump(
            Some(&prepared),
            &changed,
            &owner_session,
            Some(10_500),
            Some(1_024),
            30_000,
            &policy,
            &plan,
            || true,
        );
        assert!(
            deferral.is_none(),
            "a ready result planned against an older transcript never arms the deferral"
        );

        // The matching snapshot still arms it, and the guard reports the
        // finished pass as no longer running.
        let deferral = defer_after_tool_jump(
            Some(&prepared),
            &owner_messages,
            &owner_session,
            Some(10_500),
            Some(1_024),
            30_000,
            &policy,
            &plan,
            || true,
        )
        .expect("the matching ready result still arms the deferral");
        assert!(!deferral.is_active());
    }

    #[derive(Clone, Copy, Debug)]
    enum ToolJumpGuard {
        None,
        Window,
        Staged,
        Projection,
    }

    struct ToolJumpCase {
        mode: Option<&'static str>,
        warm: bool,
        read: u64,
        guard: ToolJumpGuard,
        expect_deferral: bool,
    }

    fn post_tool_jump_messages(projection: bool) -> (Vec<Message>, usize, u64) {
        let mut rows = vec![identified(Message::system("You are helpful."), 0)];
        let mut next_uid = 1_usize;
        if projection {
            rows.push(identified(Message::user("read the old results"), next_uid));
            next_uid += 1;
            for index in 0..7 {
                let call_id = format!("old-{index}");
                rows.push(identified(
                    Message::assistant(
                        "",
                        None,
                        vec![ToolCall {
                            id: call_id.clone(),
                            name: "read_file".to_owned(),
                            arguments: serde_json::json!({"path": format!("old-{index}.txt")}),
                        }],
                    ),
                    next_uid,
                ));
                next_uid += 1;
                rows.push(identified(
                    Message::tool_result(
                        &call_id,
                        "read_file",
                        format!("OLD{index} {}", "x".repeat(12_000)),
                    ),
                    next_uid,
                ));
                next_uid += 1;
            }
            rows.push(identified(Message::user("continue"), next_uid));
            let turn_start = rows.len() - 1;
            let pressure = u64::try_from(transcript_tokens(&rows)).unwrap_or(u64::MAX);
            return (rows, turn_start, pressure);
        }
        for index in 0..36 {
            let content = format!(
                "history-msg-{index}-{}",
                "alpha beta gamma delta ".repeat(35)
            );
            let message = if index % 2 == 0 {
                Message::user(content)
            } else {
                Message::assistant(content, None, Vec::new())
            };
            rows.push(identified(message, next_uid));
            next_uid += 1;
        }
        let last_user_idx = rows.len() - 2;
        (rows, last_user_idx, 10_500)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[allow(clippy::too_many_lines)]
    async fn tool_jump_prepares_only_after_local_relief_and_with_headroom() {
        let cases = [
            ToolJumpCase {
                mode: None,
                warm: true,
                read: 8_000,
                guard: ToolJumpGuard::None,
                expect_deferral: true,
            },
            ToolJumpCase {
                mode: Some("cost-aware"),
                warm: true,
                read: 7_000,
                guard: ToolJumpGuard::None,
                expect_deferral: false,
            },
            ToolJumpCase {
                mode: None,
                warm: false,
                read: 8_000,
                guard: ToolJumpGuard::None,
                expect_deferral: false,
            },
            ToolJumpCase {
                mode: Some("invalid"),
                warm: false,
                read: 0,
                guard: ToolJumpGuard::None,
                expect_deferral: false,
            },
            ToolJumpCase {
                mode: Some("latency-first"),
                warm: false,
                read: 0,
                guard: ToolJumpGuard::None,
                // The retired mode no longer bypasses the automatic cache gate.
                expect_deferral: false,
            },
            ToolJumpCase {
                mode: Some("latency-first"),
                warm: false,
                read: 0,
                guard: ToolJumpGuard::Window,
                expect_deferral: false,
            },
            ToolJumpCase {
                mode: Some("latency-first"),
                warm: false,
                read: 0,
                guard: ToolJumpGuard::Staged,
                expect_deferral: false,
            },
            ToolJumpCase {
                mode: Some("latency-first"),
                warm: false,
                read: 0,
                guard: ToolJumpGuard::Projection,
                expect_deferral: false,
            },
        ];
        for case in cases {
            wait_for_process_slots().await;
            let release = Arc::new(Notify::new());
            let release_summary = case.expect_deferral.then(|| Arc::clone(&release));
            let fixture = AgentFixture::new_with_mode(
                30_000,
                34,
                case.mode,
                None,
                Vec::new(),
                release_summary,
            );
            let session_id = fixture
                .agent
                .new_session("post-tool jump", "test")
                .expect("session")
                .id;
            let projection = matches!(case.guard, ToolJumpGuard::Projection);
            let (seed, turn_start, pressure) = post_tool_jump_messages(projection);
            fixture
                .store
                .replace_messages_compressed(&session_id, &seed, "post-tool jump fixture")
                .expect("seed transcript");
            let mut messages = fixture
                .store
                .load_messages(&session_id)
                .expect("stored transcript");
            let anchor = capture_usage_anchor(
                &messages,
                TokenUsage {
                    input_tokens: pressure,
                    output_tokens: 0,
                    ..TokenUsage::default()
                },
            )
            .expect("usage anchor");
            let output_inputs = fixture
                .agent
                .output_cap_inputs(&fixture.agent.current_model());
            let reserve = if matches!(case.guard, ToolJumpGuard::Window) {
                20_000
            } else {
                1_024
            };
            fixture
                .agent
                .note_output_reserve(&session_id, &output_inputs, reserve);
            fixture
                .agent
                .set_prompt_cache_certainly_warm(&session_id, case.warm);
            if matches!(case.guard, ToolJumpGuard::Staged) {
                fixture.agent.stage_undispatched_steer_for_test(&session_id);
            }
            let mut usage =
                TurnUsageState::for_post_tool_jump_test(Some(anchor), 8_400, 8_400, case.read);
            let before = messages.clone();
            let mut compressed = false;
            let mut deferred = None;
            let mut projection_commit = false;
            let mut guard = TurnCompactionGuard::new();
            let (_sender, mut cancel) = watch::channel(false);
            fixture
                .agent
                .maybe_compress_in_turn(
                    &session_id,
                    &mut messages,
                    &mut compressed,
                    &mut cancel,
                    None,
                    &mut deferred,
                    &mut guard,
                    Some(turn_start),
                    None,
                    &mut usage,
                    &mut projection_commit,
                    true,
                    0,
                )
                .await
                .expect("post-tool compression decision");
            let label = format!(
                "mode={:?} warm={} read={} guard={:?}",
                case.mode, case.warm, case.read, case.guard
            );
            assert_eq!(
                deferred.as_ref().is_some_and(PreparedDeferral::is_active),
                case.expect_deferral,
                "{label}"
            );
            if case.expect_deferral {
                fixture.summary.wait_started().await;
                assert_eq!(fixture.summary.calls(), 1, "{label}");
                assert!(!compressed, "{label}");
                assert!(!projection_commit, "{label}");
                assert_eq!(messages, before, "{label}");
                let prepared = fixture.agent.prepared_compaction_for(&session_id);
                let pending = prepared
                    .matching_running_pass(&messages, &session_id)
                    .expect("running prepared pass");
                release.notify_one();
                wait_for_worker_exit(&pending).await;
                wait_for_process_slots().await;
            } else if projection {
                assert!(projection_commit, "{label}");
                assert_eq!(fixture.summary.calls(), 0, "{label}");
                assert_ne!(messages, before, "{label}");
                assert!(!compressed, "{label}");
            } else {
                assert!(!projection_commit, "{label}");
                assert_eq!(fixture.summary.calls(), 1, "{label}");
                assert!(compressed, "{label}");
            }
        }
    }
}
