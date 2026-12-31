//! Single-writer stream delivery fencing for callback mutation safety.
//!
//! Ports the upstream `agent/stream_delivery.py` single-writer guard and the
//! superseded callback fencing fix from commit
//! `43bc3bc3834cae559cf666d419f370f170282974`: monotonic writer tokens,
//! per-attempt reasoning and first-output flags, and fenced content,
//! reasoning, Codex commentary, and tool-generation decisions.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::ThreadId;

/// Maximum total superseded-writer callback drops counted per turn.
pub const MAX_DROPPED_CALLBACK_COUNT: u64 = 65_535;
/// Maximum number of dropped-callback audit entries retained per turn.
pub const MAX_DROPPED_CALLBACK_AUDIT: usize = 16;
/// Maximum number of normalized Codex commentary texts remembered per turn.
pub const MAX_DELIVERED_COMMENTARY_TEXTS: usize = 64;

/// Monotonic generation token assigned to one stream attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamWriterToken(u64);

impl StreamWriterToken {
    /// Largest representable writer token.
    pub const MAX: Self = Self(u64::MAX);

    /// Construct a token from its raw generation value.
    ///
    /// Kept public because the crate's integration contract tests construct
    /// tokens while replaying recorded steps; production callers obtain tokens
    /// from [`StreamDeliveryFence::claim_writer`].
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Return the raw generation value.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }
}

/// Kind of the first visible output emitted by an active stream attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StreamOutputKind {
    /// Assistant content delta.
    Content,
    /// Native or inline `<think>` reasoning delta.
    Reasoning,
    /// Completed Codex commentary message.
    Commentary,
    /// Tool-call generation start.
    Tool,
}

impl StreamOutputKind {
    /// Stable wire label for the first-output kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Content => "content",
            Self::Reasoning => "reasoning",
            Self::Commentary => "commentary",
            Self::Tool => "tool",
        }
    }
}

/// Stream callback seams that may be fenced when a writer is superseded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StreamCallback {
    /// `_fire_stream_delta` content-delta seam.
    ContentDelta,
    /// `_fire_reasoning_delta` reasoning-delta seam.
    ReasoningDelta,
    /// `_fire_streamed_codex_commentary` commentary seam.
    CodexCommentary,
    /// `_fire_tool_gen_started` tool-generation seam.
    ToolGenStarted,
}

impl StreamCallback {
    const fn index(self) -> usize {
        match self {
            Self::ContentDelta => 0,
            Self::ReasoningDelta => 1,
            Self::CodexCommentary => 2,
            Self::ToolGenStarted => 3,
        }
    }

    /// Upstream callback seam name recorded in the dropped-writer audit.
    #[must_use]
    pub const fn upstream_name(self) -> &'static str {
        match self {
            Self::ContentDelta => "_fire_stream_delta",
            Self::ReasoningDelta => "_fire_reasoning_delta",
            Self::CodexCommentary => "_fire_streamed_codex_commentary",
            Self::ToolGenStarted => "_fire_tool_gen_started",
        }
    }

    /// Stable snake-case identifier for this callback seam.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContentDelta => "content_delta",
            Self::ReasoningDelta => "reasoning_delta",
            Self::CodexCommentary => "codex_commentary",
            Self::ToolGenStarted => "tool_gen_started",
        }
    }
}

/// Decision returned by a fenced stream-delivery seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEmitDecision {
    /// The active writer is allowed to invoke its callback.
    Deliver,
    /// A superseded writer was fenced and audited; the callback must not run.
    DroppedSuperseded,
    /// The active writer had no eligible payload or callback for this seam.
    Suppressed,
}

impl StreamEmitDecision {
    /// Stable wire label for the delivery decision.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Deliver => "deliver",
            Self::DroppedSuperseded => "dropped_superseded",
            Self::Suppressed => "suppressed",
        }
    }

    /// Return whether the callback may be invoked.
    #[must_use]
    pub const fn allows_emission(self) -> bool {
        matches!(self, Self::Deliver)
    }
}

/// One entry in the bounded dropped-writer diagnostic audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DroppedCallbackEntry {
    /// Callback seam that was fenced.
    pub callback: StreamCallback,
    /// Superseded writer token that attempted the callback.
    pub writer_token: StreamWriterToken,
    /// One-based drop sequence number within the turn, capped at
    /// [`MAX_DROPPED_CALLBACK_COUNT`].
    pub drop_number: u64,
    /// Whether upstream's sparse warning rule would log this drop (powers of
    /// two, including the first drop).
    pub should_log: bool,
}

/// One commentary delivery authorized but not yet confirmed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct InFlightCommentary {
    /// Normalized dedup key reserved by the pending callback.
    key: String,
    /// Writer that reserved the key.
    writer: StreamWriterToken,
    /// Thread running the callback; a same-thread repeat is a failed retry.
    thread: ThreadId,
}

/// Owned snapshot of the mutable stream-delivery fence state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamFenceSnapshot {
    /// Last issued writer generation.
    pub generation: u64,
    /// Active writer token, if any writer currently owns the sink.
    pub active_writer: Option<StreamWriterToken>,
    /// Whether a native reasoning delta already streamed this attempt.
    pub native_reasoning_streamed: bool,
    /// First visible output recorded for this attempt, if any.
    pub first_output_kind: Option<StreamOutputKind>,
    /// Capped count of superseded-writer callbacks dropped this turn.
    pub dropped_callbacks: u64,
    /// Number of retained dropped-callback audit entries.
    pub dropped_audit_len: usize,
    /// Most recently dropped callback seam, if any.
    pub last_dropped_callback: Option<StreamCallback>,
}

/// Single-writer stream delivery fence with monotonic attempt ownership.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamDeliveryFence {
    generation: u64,
    active_writer: Option<StreamWriterToken>,
    native_reasoning_streamed: bool,
    first_output_kind: Option<StreamOutputKind>,
    delivered_commentary: VecDeque<String>,
    in_flight_commentary: VecDeque<InFlightCommentary>,
    dropped_callbacks: u64,
    dropped_by_callback: [u64; 4],
    dropped_audit: Vec<DroppedCallbackEntry>,
    last_dropped_callback: Option<StreamCallback>,
}

impl StreamDeliveryFence {
    /// Create an empty fence with no active writer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Claim exclusive ownership of the stream callback sink for a new attempt.
    ///
    /// The token generation increases monotonically across claims and across
    /// [`Self::reset_turn`], so a stale token can never become current again.
    /// Claiming resets per-attempt delivery flags (`native_reasoning_streamed`
    /// and `first_output_kind`) and clears pending commentary reservations while
    /// retaining turn-scoped commentary dedup and dropped-writer diagnostics.
    /// When the generation counter is exhausted, the claim fails closed: no
    /// writer becomes active and the saturated [`StreamWriterToken::MAX`] token
    /// is immediately superseded.
    pub fn claim_writer(&mut self) -> StreamWriterToken {
        self.native_reasoning_streamed = false;
        self.first_output_kind = None;
        self.in_flight_commentary.clear();
        if let Some(next) = self.generation.checked_add(1) {
            let token = StreamWriterToken(next);
            self.generation = next;
            self.active_writer = Some(token);
            token
        } else {
            self.active_writer = None;
            StreamWriterToken::MAX
        }
    }

    /// Return whether `token` is no longer the active writer.
    ///
    /// Any token is superseded while no writer is active.
    #[must_use]
    pub fn is_superseded(&self, token: StreamWriterToken) -> bool {
        self.active_writer != Some(token)
    }

    /// Return the active writer token, if any.
    #[must_use]
    pub fn active_writer(&self) -> Option<StreamWriterToken> {
        self.active_writer
    }

    /// Return the last issued writer generation.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Return whether a native reasoning delta already streamed this attempt.
    #[must_use]
    pub fn native_reasoning_streamed(&self) -> bool {
        self.native_reasoning_streamed
    }

    /// Return the first visible output recorded for this attempt.
    #[must_use]
    pub fn first_output_kind(&self) -> Option<StreamOutputKind> {
        self.first_output_kind
    }

    /// Return the capped count of superseded-writer drops this turn.
    #[must_use]
    pub fn dropped_callbacks(&self) -> u64 {
        self.dropped_callbacks
    }

    /// Return the bounded dropped-callback audit for this turn.
    #[must_use]
    pub fn dropped_callback_audit(&self) -> &[DroppedCallbackEntry] {
        &self.dropped_audit
    }

    /// Return the capped dropped count for one callback seam this turn.
    #[must_use]
    pub fn dropped_callback_count(&self, callback: StreamCallback) -> u64 {
        self.dropped_by_callback[callback.index()]
    }

    /// Return the most recently fenced callback seam, if any.
    #[must_use]
    pub fn last_dropped_callback(&self) -> Option<StreamCallback> {
        self.last_dropped_callback
    }

    /// Return the delivery decision for an assistant content delta.
    ///
    /// Superseded writers are fenced and audited before inspecting the payload.
    /// The active writer suppresses empty text and otherwise records `content`
    /// as first output (first stamp wins) and allows emission.
    pub fn try_emit_content_delta(
        &mut self,
        token: StreamWriterToken,
        text: &str,
    ) -> StreamEmitDecision {
        if self.is_superseded(token) {
            self.note_dropped(StreamCallback::ContentDelta, token);
            return StreamEmitDecision::DroppedSuperseded;
        }
        if text.is_empty() {
            return StreamEmitDecision::Suppressed;
        }
        self.record_first_output(StreamOutputKind::Content);
        StreamEmitDecision::Deliver
    }

    /// Return the delivery decision for a reasoning delta.
    ///
    /// Supersession is checked before any state mutation: a late native
    /// reasoning delta from a superseded attempt must never set
    /// `native_reasoning_streamed` and silence the active writer's inline
    /// `<think>` forwarding. For the active writer, an empty delta is no output at
    /// all and is suppressed before any state changes; a non-inline delta sets
    /// `native_reasoning_streamed`; an inline delta is suppressed once native
    /// reasoning has streamed. First output is recorded for native deltas and
    /// for inline deltas only when a reasoning callback is present.
    pub fn try_emit_reasoning_delta(
        &mut self,
        token: StreamWriterToken,
        text: &str,
        inline: bool,
        has_reasoning_callback: bool,
    ) -> StreamEmitDecision {
        if self.is_superseded(token) {
            self.note_dropped(StreamCallback::ReasoningDelta, token);
            return StreamEmitDecision::DroppedSuperseded;
        }
        if text.is_empty() {
            return StreamEmitDecision::Suppressed;
        }
        if inline && self.native_reasoning_streamed {
            return StreamEmitDecision::Suppressed;
        }
        if !inline {
            self.native_reasoning_streamed = true;
        }
        if !inline || has_reasoning_callback {
            self.record_first_output(StreamOutputKind::Reasoning);
        }
        StreamEmitDecision::Deliver
    }

    /// Return the delivery decision for a completed live Codex commentary message.
    ///
    /// Supersession is checked first so a stale attempt cannot poison active
    /// commentary dedup or first-output state. The active writer requires an
    /// interim callback, visible trimmed commentary text, and a normalized text
    /// not already confirmed as delivered this turn.
    ///
    /// This only authorizes callback delivery; it does not record commentary or
    /// stamp first output. The normalized key is reserved as in flight so a
    /// concurrent duplicate from another thread is suppressed. After the
    /// callback succeeds, the caller MUST invoke
    /// [`Self::confirm_codex_commentary_delivered`] with the same token and text.
    /// A failed delivery must invoke [`Self::cancel_codex_commentary_delivery`]
    /// so the text is eligible for a later retry; a same-thread repeat is
    /// treated as that retry and replaces the stale reservation.
    pub fn try_emit_codex_commentary(
        &mut self,
        token: StreamWriterToken,
        text: &str,
        has_interim_callback: bool,
    ) -> StreamEmitDecision {
        if self.is_superseded(token) {
            self.note_dropped(StreamCallback::CodexCommentary, token);
            return StreamEmitDecision::DroppedSuperseded;
        }
        if !has_interim_callback {
            return StreamEmitDecision::Suppressed;
        }
        let Some(visible) = visible_commentary(text) else {
            return StreamEmitDecision::Suppressed;
        };
        let normalized = commentary_dedup_key(visible);
        if self.delivered_commentary.contains(&normalized) {
            return StreamEmitDecision::Suppressed;
        }
        let current_thread = std::thread::current().id();
        if let Some(position) = self
            .in_flight_commentary
            .iter()
            .position(|entry| entry.key == normalized)
        {
            let same_thread = self
                .in_flight_commentary
                .get(position)
                .is_some_and(|entry| entry.thread == current_thread);
            if !same_thread {
                return StreamEmitDecision::Suppressed;
            }
            let _ = self.in_flight_commentary.remove(position);
        }
        if self.in_flight_commentary.len() >= MAX_DELIVERED_COMMENTARY_TEXTS {
            return StreamEmitDecision::Suppressed;
        }
        self.in_flight_commentary.push_back(InFlightCommentary {
            key: normalized,
            writer: token,
            thread: current_thread,
        });
        StreamEmitDecision::Deliver
    }

    /// Record live Codex commentary after its interim callback succeeds.
    ///
    /// Returns `false` without changing delivery state when `token` is superseded
    /// or `text` has no visible commentary. Otherwise, clears any matching
    /// in-flight reservation, records the normalized text in the turn-scoped
    /// bounded 64-entry FIFO dedup set, stamps commentary as first output when
    /// unset, and returns `true`. Repeated confirmation of the same normalized
    /// text is idempotent.
    pub fn confirm_codex_commentary_delivered(
        &mut self,
        token: StreamWriterToken,
        text: &str,
    ) -> bool {
        let Some(visible) = visible_commentary(text) else {
            return false;
        };
        let normalized = commentary_dedup_key(visible);
        let _ = self.remove_in_flight_commentary(token, &normalized);
        if self.is_superseded(token) {
            return false;
        }
        self.remember_commentary(normalized);
        self.record_first_output(StreamOutputKind::Commentary);
        true
    }

    /// Atomically authorize and record one Codex commentary delivery.
    ///
    /// [`Self::try_emit_codex_commentary`] reserves a delivery and
    /// [`Self::confirm_codex_commentary_delivered`] records it, so a caller that
    /// does not own the fence between the two leaves a window in which another
    /// caller can observe the text as neither reserved nor delivered. This
    /// entry point closes that window: supersession, the visibility gate, the
    /// in-flight reservation, and the turn-scoped dedup record all commit in one
    /// call, so exactly one caller is told to deliver each normalized text per
    /// turn.
    ///
    /// A successful callback must still call
    /// [`Self::confirm_codex_commentary_delivered`] (which clears the
    /// reservation and stamps first output), and a failed one must call
    /// [`Self::cancel_codex_commentary_delivery`], which withdraws both the
    /// reservation and the recorded text so a later attempt can retry.
    pub fn claim_codex_commentary_delivery(
        &mut self,
        token: StreamWriterToken,
        text: &str,
        has_interim_callback: bool,
    ) -> StreamEmitDecision {
        let decision = self.try_emit_codex_commentary(token, text, has_interim_callback);
        if !decision.allows_emission() {
            return decision;
        }
        if let Some(visible) = visible_commentary(text) {
            self.remember_commentary(commentary_dedup_key(visible));
        }
        decision
    }

    /// Release an unconfirmed commentary reservation after a failed callback.
    ///
    /// Returns whether a matching reservation owned by `token` was cleared.
    /// Failure to deliver must call this so the same normalized commentary can
    /// be retried instead of staying suppressed as if it were concurrent. A
    /// reservation taken by [`Self::claim_codex_commentary_delivery`] also
    /// recorded the text, so releasing it withdraws that record as well;
    /// withdrawing a reservation never touched by this token leaves a
    /// confirmed record alone.
    pub fn cancel_codex_commentary_delivery(
        &mut self,
        token: StreamWriterToken,
        text: &str,
    ) -> bool {
        let Some(visible) = visible_commentary(text) else {
            return false;
        };
        let normalized = commentary_dedup_key(visible);
        let released = self.remove_in_flight_commentary(token, &normalized);
        if released {
            self.forget_commentary(&normalized);
        }
        released
    }

    /// Return the delivery decision for a tool-generation start notification.
    ///
    /// Supersession is checked first so a stale attempt cannot stamp first
    /// output; the active writer records `tool` and allows emission.
    pub fn try_emit_tool_gen_started(
        &mut self,
        token: StreamWriterToken,
        _tool_name: &str,
    ) -> StreamEmitDecision {
        if self.is_superseded(token) {
            self.note_dropped(StreamCallback::ToolGenStarted, token);
            return StreamEmitDecision::DroppedSuperseded;
        }
        self.record_first_output(StreamOutputKind::Tool);
        StreamEmitDecision::Deliver
    }

    /// Reset all turn-scoped delivery state while preserving monotonic tokens.
    ///
    /// Clears the active writer, per-attempt flags, commentary dedup, pending
    /// commentary reservations, and dropped-writer diagnostics. The generation
    /// counter is retained so stale tokens from the finished turn remain
    /// superseded.
    pub fn reset_turn(&mut self) {
        self.active_writer = None;
        self.native_reasoning_streamed = false;
        self.first_output_kind = None;
        self.delivered_commentary.clear();
        self.in_flight_commentary.clear();
        self.dropped_callbacks = 0;
        self.dropped_by_callback = [0; 4];
        self.dropped_audit.clear();
        self.last_dropped_callback = None;
    }

    /// Capture the current fence state.
    #[must_use]
    pub fn snapshot(&self) -> StreamFenceSnapshot {
        StreamFenceSnapshot {
            generation: self.generation,
            active_writer: self.active_writer,
            native_reasoning_streamed: self.native_reasoning_streamed,
            first_output_kind: self.first_output_kind,
            dropped_callbacks: self.dropped_callbacks,
            dropped_audit_len: self.dropped_audit.len(),
            last_dropped_callback: self.last_dropped_callback,
        }
    }

    fn remove_in_flight_commentary(&mut self, token: StreamWriterToken, key: &str) -> bool {
        let Some(position) = self
            .in_flight_commentary
            .iter()
            .position(|entry| entry.writer == token && entry.key == key)
        else {
            return false;
        };
        self.in_flight_commentary.remove(position).is_some()
    }

    /// Record one normalized key in the bounded turn-scoped commentary dedup set.
    ///
    /// Idempotent: recording an already-recorded key neither duplicates it nor
    /// evicts an older entry.
    fn remember_commentary(&mut self, normalized: String) {
        if self.delivered_commentary.contains(&normalized) {
            return;
        }
        if self.delivered_commentary.len() >= MAX_DELIVERED_COMMENTARY_TEXTS {
            let _ = self.delivered_commentary.pop_front();
        }
        self.delivered_commentary.push_back(normalized);
    }

    /// Withdraw one normalized key from the commentary dedup set.
    fn forget_commentary(&mut self, key: &str) {
        self.delivered_commentary.retain(|entry| entry != key);
    }

    fn record_first_output(&mut self, kind: StreamOutputKind) {
        if self.first_output_kind.is_none() {
            self.first_output_kind = Some(kind);
        }
    }

    fn note_dropped(&mut self, callback: StreamCallback, token: StreamWriterToken) {
        self.last_dropped_callback = Some(callback);
        if self.dropped_callbacks >= MAX_DROPPED_CALLBACK_COUNT {
            return;
        }
        self.dropped_callbacks += 1;
        let index = callback.index();
        let count = self.dropped_by_callback[index].saturating_add(1);
        self.dropped_by_callback[index] = count;
        let drop_number = self.dropped_callbacks;
        let should_log = drop_number.is_power_of_two();
        if self.dropped_audit.len() < MAX_DROPPED_CALLBACK_AUDIT {
            self.dropped_audit.push(DroppedCallbackEntry {
                callback,
                writer_token: token,
                drop_number,
                should_log,
            });
        }
    }
}

/// Return trimmed visible commentary text, or `None` when nothing visible remains.
///
/// Mirrors the upstream commentary gate that suppresses whitespace-only text
/// and the `(empty)` sentinel before delivery or dedup recording. Upstream
/// think-stripping, memory-fence filtering, and secret redaction remain caller
/// responsibilities and must happen before invoking the fence.
#[must_use]
pub fn visible_commentary(text: &str) -> Option<&str> {
    let visible = text.trim();
    (!visible.is_empty() && visible != "(empty)").then_some(visible)
}

/// Thread-safe stream-delivery fence for concurrent multi-task stream races.
#[derive(Debug, Clone, Default)]
pub struct SharedStreamDeliveryFence {
    inner: Arc<Mutex<StreamDeliveryFence>>,
}

impl SharedStreamDeliveryFence {
    /// Create an empty thread-safe fence.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, StreamDeliveryFence> {
        match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Claim exclusive stream ownership for a new attempt.
    pub fn claim_writer(&self) -> StreamWriterToken {
        let mut fence = self.lock();
        fence.claim_writer()
    }

    /// Return whether `token` is no longer the active writer.
    #[must_use]
    pub fn is_superseded(&self, token: StreamWriterToken) -> bool {
        let fence = self.lock();
        fence.is_superseded(token)
    }

    /// Return the active writer token, if any.
    #[must_use]
    pub fn active_writer(&self) -> Option<StreamWriterToken> {
        let fence = self.lock();
        fence.active_writer()
    }

    /// Return the last issued writer generation.
    #[must_use]
    pub fn generation(&self) -> u64 {
        let fence = self.lock();
        fence.generation()
    }

    /// Return whether a native reasoning delta already streamed this attempt.
    #[must_use]
    pub fn native_reasoning_streamed(&self) -> bool {
        let fence = self.lock();
        fence.native_reasoning_streamed()
    }

    /// Return the first visible output recorded for this attempt.
    #[must_use]
    pub fn first_output_kind(&self) -> Option<StreamOutputKind> {
        let fence = self.lock();
        fence.first_output_kind()
    }

    /// Return the capped count of superseded-writer drops this turn.
    #[must_use]
    pub fn dropped_callbacks(&self) -> u64 {
        let fence = self.lock();
        fence.dropped_callbacks()
    }

    /// Return a copy of the bounded dropped-callback audit for this turn.
    #[must_use]
    pub fn dropped_callback_audit(&self) -> Vec<DroppedCallbackEntry> {
        let fence = self.lock();
        fence.dropped_callback_audit().to_vec()
    }

    /// Return the capped dropped count for one callback seam this turn.
    #[must_use]
    pub fn dropped_callback_count(&self, callback: StreamCallback) -> u64 {
        let fence = self.lock();
        fence.dropped_callback_count(callback)
    }

    /// Return the most recently fenced callback seam, if any.
    #[must_use]
    pub fn last_dropped_callback(&self) -> Option<StreamCallback> {
        let fence = self.lock();
        fence.last_dropped_callback()
    }

    /// Return the delivery decision for an assistant content delta.
    pub fn try_emit_content_delta(
        &self,
        token: StreamWriterToken,
        text: &str,
    ) -> StreamEmitDecision {
        let mut fence = self.lock();
        fence.try_emit_content_delta(token, text)
    }

    /// Return the delivery decision for a reasoning delta.
    pub fn try_emit_reasoning_delta(
        &self,
        token: StreamWriterToken,
        text: &str,
        inline: bool,
        has_reasoning_callback: bool,
    ) -> StreamEmitDecision {
        let mut fence = self.lock();
        fence.try_emit_reasoning_delta(token, text, inline, has_reasoning_callback)
    }

    /// Return the delivery decision for a completed live Codex commentary message.
    ///
    /// A permitted callback must be followed by
    /// [`Self::confirm_codex_commentary_delivered`] only after it succeeds.
    pub fn try_emit_codex_commentary(
        &self,
        token: StreamWriterToken,
        text: &str,
        has_interim_callback: bool,
    ) -> StreamEmitDecision {
        let mut fence = self.lock();
        fence.try_emit_codex_commentary(token, text, has_interim_callback)
    }

    /// Atomically authorize and record one completed Codex commentary delivery.
    ///
    /// The dedup check, the in-flight reservation, and the recorded delivery
    /// all commit inside one mutex hold, so two threads can never both observe
    /// the same normalized text as undelivered and then both insert it. See
    /// [`StreamDeliveryFence::claim_codex_commentary_delivery`] for the
    /// confirm/cancel obligations that follow a permitted callback.
    pub fn claim_codex_commentary_delivery(
        &self,
        token: StreamWriterToken,
        text: &str,
        has_interim_callback: bool,
    ) -> StreamEmitDecision {
        let mut fence = self.lock();
        fence.claim_codex_commentary_delivery(token, text, has_interim_callback)
    }

    /// Record live Codex commentary after its interim callback succeeds.
    ///
    /// Returns `false` without recording when the writer is now superseded or the
    /// text is not visible commentary.
    pub fn confirm_codex_commentary_delivered(&self, token: StreamWriterToken, text: &str) -> bool {
        let mut fence = self.lock();
        fence.confirm_codex_commentary_delivered(token, text)
    }

    /// Release an unconfirmed commentary reservation after a failed callback.
    pub fn cancel_codex_commentary_delivery(&self, token: StreamWriterToken, text: &str) -> bool {
        let mut fence = self.lock();
        fence.cancel_codex_commentary_delivery(token, text)
    }

    /// Return the delivery decision for a tool-generation start notification.
    pub fn try_emit_tool_gen_started(
        &self,
        token: StreamWriterToken,
        tool_name: &str,
    ) -> StreamEmitDecision {
        let mut fence = self.lock();
        fence.try_emit_tool_gen_started(token, tool_name)
    }

    /// Reset all turn-scoped delivery state while preserving monotonic tokens.
    pub fn reset_turn(&self) {
        let mut fence = self.lock();
        fence.reset_turn();
    }

    /// Capture the current fence state.
    #[must_use]
    pub fn snapshot(&self) -> StreamFenceSnapshot {
        let fence = self.lock();
        fence.snapshot()
    }
}

/// Maximum bytes of one normalized commentary dedup key.
///
/// Bounds both the per-entry allocation of the turn-scoped commentary queue
/// and the cost of comparing against it; two commentaries that agree up to
/// the cap dedup together, which at worst suppresses a repeat of the same
/// opening text.
const MAX_DELIVERED_COMMENTARY_KEY_BYTES: usize = 4 * 1024;

/// Bounded normalized key for turn-scoped commentary dedup.
///
/// Collapses whitespace while appending only bytes that fit under the cap, so
/// one hostile oversized commentary cannot grow the dedup queue's per-entry
/// allocation or comparison cost without bound. Normalizing before the cap
/// means a run of leading or interleaved whitespace does not consume the whole
/// key budget and hide meaningful text.
fn commentary_dedup_key(text: &str) -> String {
    let mut normalized = String::with_capacity(text.len().min(MAX_DELIVERED_COMMENTARY_KEY_BYTES));
    let mut pending_space = false;
    for character in text.chars() {
        if character.is_whitespace() {
            pending_space = !normalized.is_empty();
            continue;
        }
        let separator = usize::from(pending_space && !normalized.is_empty());
        let next_len = normalized
            .len()
            .saturating_add(separator)
            .saturating_add(character.len_utf8());
        if next_len > MAX_DELIVERED_COMMENTARY_KEY_BYTES {
            break;
        }
        if separator == 1 {
            normalized.push(' ');
        }
        normalized.push(character);
        pending_space = false;
    }
    normalized
}

/// Answer text of one turn that no display showed.
///
/// A held reply is withheld on purpose until its transform, and a webhook run
/// has no display at all; the text it streamed is kept here so a turn whose
/// retries then fail can still post what the model wrote.
#[derive(Debug, Default)]
pub struct UnshownAnswers {
    parts: Vec<String>,
    dropped: Option<(String, String)>,
}

impl UnshownAnswers {
    /// Record a streamed part that no display showed.
    pub fn record(&mut self, text: &str) {
        if !text.is_empty() {
            self.parts.push(text.to_owned());
        }
    }

    /// An attempt ended: keep the longest answer text of this turn's attempts
    /// that no display showed, and start the next attempt with no parts.
    pub fn retire(&mut self, turn_id: &str) {
        let text = self.parts.concat();
        if text.chars().count()
            > self
                .dropped_text(turn_id)
                .map_or(0, |text| text.chars().count())
        {
            self.dropped = Some((turn_id.to_owned(), text));
        }
        self.parts.clear();
    }

    /// This turn's retired answer text; an earlier turn's never counts.
    #[must_use]
    pub fn dropped_text(&self, turn_id: &str) -> Option<&str> {
        self.dropped
            .as_ref()
            .filter(|(owner, _)| owner == turn_id)
            .map(|(_, text)| text.as_str())
    }

    /// Start a new turn: an interrupted turn leaves its own text behind.
    pub fn reset_for_turn(&mut self) {
        self.parts.clear();
        self.dropped = None;
    }

    /// The provider answered: its text supersedes any attempt that died.
    pub fn note_provider_response(&mut self) {
        self.parts.clear();
        self.dropped = None;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier, mpsc};
    use std::thread;
    use std::time::Duration;

    use super::{
        DroppedCallbackEntry, MAX_DELIVERED_COMMENTARY_KEY_BYTES, MAX_DROPPED_CALLBACK_AUDIT,
        MAX_DROPPED_CALLBACK_COUNT, SharedStreamDeliveryFence, StreamCallback, StreamDeliveryFence,
        StreamEmitDecision, StreamOutputKind, StreamWriterToken, UnshownAnswers,
        commentary_dedup_key, visible_commentary,
    };

    fn claimed_fence() -> (StreamDeliveryFence, StreamWriterToken) {
        let mut fence = StreamDeliveryFence::new();
        let token = fence.claim_writer();
        (fence, token)
    }

    fn deliver_commentary(
        fence: &mut StreamDeliveryFence,
        token: StreamWriterToken,
        text: &str,
        has_interim_callback: bool,
    ) -> StreamEmitDecision {
        let decision = fence.try_emit_codex_commentary(token, text, has_interim_callback);
        if decision.allows_emission() {
            assert!(fence.confirm_codex_commentary_delivered(token, text));
        }
        decision
    }

    #[test]
    fn claim_writer_assigns_monotonic_tokens_and_marks_latest_active() {
        let mut fence = StreamDeliveryFence::new();
        assert!(fence.is_superseded(StreamWriterToken::new(1)));

        let first = fence.claim_writer();
        assert_eq!(first.value(), 1);
        assert!(!fence.is_superseded(first));
        assert_eq!(fence.active_writer(), Some(first));
        assert_eq!(fence.generation(), 1);

        let second = fence.claim_writer();
        assert_eq!(second.value(), 2);
        assert!(fence.is_superseded(first));
        assert!(!fence.is_superseded(second));
        assert_eq!(fence.active_writer(), Some(second));
        assert_eq!(fence.generation(), 2);
        assert!(fence.is_superseded(StreamWriterToken::new(999)));
    }

    #[test]
    fn claim_writer_resets_per_attempt_delivery_flags() {
        let mut fence = StreamDeliveryFence::new();
        let first = fence.claim_writer();
        assert_eq!(
            fence.try_emit_reasoning_delta(first, "native", false, true),
            StreamEmitDecision::Deliver
        );
        assert!(fence.native_reasoning_streamed());
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Reasoning));

        let second = fence.claim_writer();
        assert!(!fence.native_reasoning_streamed());
        assert_eq!(fence.first_output_kind(), None);
        assert!(fence.is_superseded(first));
        assert_eq!(
            fence.try_emit_content_delta(second, "fresh"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Content));
    }

    #[test]
    fn superseded_content_delta_is_fenced_and_audited() {
        let mut fence = StreamDeliveryFence::new();
        let first = fence.claim_writer();
        let second = fence.claim_writer();

        assert_eq!(
            fence.try_emit_content_delta(first, "stale"),
            StreamEmitDecision::DroppedSuperseded
        );
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(fence.dropped_callbacks(), 1);
        assert_eq!(
            fence.dropped_callback_count(StreamCallback::ContentDelta),
            1
        );
        assert_eq!(
            fence.last_dropped_callback(),
            Some(StreamCallback::ContentDelta)
        );
        assert_eq!(
            fence.dropped_callback_audit(),
            &[DroppedCallbackEntry {
                callback: StreamCallback::ContentDelta,
                writer_token: first,
                drop_number: 1,
                should_log: true,
            }]
        );

        assert_eq!(
            fence.try_emit_content_delta(second, "live"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Content));
        assert_eq!(fence.dropped_callbacks(), 1);
    }

    #[test]
    fn empty_content_is_suppressed_for_active_writer_but_audited_when_superseded() {
        let mut fence = StreamDeliveryFence::new();
        let first = fence.claim_writer();
        let second = fence.claim_writer();

        assert_eq!(
            fence.try_emit_content_delta(first, ""),
            StreamEmitDecision::DroppedSuperseded
        );
        assert_eq!(
            fence.try_emit_content_delta(second, ""),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(fence.dropped_callbacks(), 1);
    }

    #[test]
    fn empty_reasoning_deltas_never_mutate_delivery_state() {
        let (mut fence, token) = claimed_fence();
        for inline in [false, true] {
            assert_eq!(
                fence.try_emit_reasoning_delta(token, "", inline, true),
                StreamEmitDecision::Suppressed
            );
            assert!(!fence.native_reasoning_streamed());
            assert_eq!(fence.first_output_kind(), None);
        }
        // An empty native delta must not silence later inline reasoning.
        assert_eq!(
            fence.try_emit_reasoning_delta(token, "inline", true, true),
            StreamEmitDecision::Deliver
        );
        assert!(!fence.native_reasoning_streamed());
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Reasoning));
        assert_eq!(fence.dropped_callbacks(), 0);

        // An empty delta does not consume the first-output stamp.
        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.try_emit_reasoning_delta(token, "", false, true),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(
            fence.try_emit_content_delta(token, "answer"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Content));
    }

    #[test]
    fn active_native_reasoning_suppresses_inline_think_and_records_first_output() {
        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.try_emit_reasoning_delta(token, "native", false, false),
            StreamEmitDecision::Deliver
        );
        assert!(fence.native_reasoning_streamed());
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Reasoning));

        assert_eq!(
            fence.try_emit_reasoning_delta(token, "inline duplicate", true, true),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(
            fence.try_emit_reasoning_delta(token, "native again", false, true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_content_delta(token, "answer"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Reasoning));
        assert_eq!(fence.dropped_callbacks(), 0);
    }

    #[test]
    fn inline_reasoning_without_callback_returns_deliver_without_first_output() {
        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.try_emit_reasoning_delta(token, "inline hidden", true, false),
            StreamEmitDecision::Deliver
        );
        assert!(!fence.native_reasoning_streamed());
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(fence.dropped_callbacks(), 0);

        assert_eq!(
            fence.try_emit_reasoning_delta(token, "inline shown", true, true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Reasoning));
        assert_eq!(
            fence.try_emit_reasoning_delta(token, "inline follow-up", true, true),
            StreamEmitDecision::Deliver
        );
    }

    #[test]
    fn superseded_reasoning_delta_does_not_silence_active_inline_think() {
        let fence = Arc::new(SharedStreamDeliveryFence::new());
        let (a_claimed_tx, a_claimed_rx) = mpsc::channel();
        let (b_claimed_tx, b_claimed_rx) = mpsc::channel();
        let writer_a = {
            let fence = Arc::clone(&fence);
            thread::spawn(move || {
                let token = fence.claim_writer();
                let _ = a_claimed_tx.send(());
                let _ = b_claimed_rx.recv_timeout(Duration::from_secs(2));
                fence.try_emit_reasoning_delta(token, "stale A reasoning", false, true)
            })
        };

        let Ok(()) = a_claimed_rx.recv_timeout(Duration::from_secs(2)) else {
            let _ = b_claimed_tx.send(());
            panic!("attempt A did not claim before timeout");
        };
        let token_b = fence.claim_writer();
        let _ = b_claimed_tx.send(());
        let Ok(decision_a) = writer_a.join() else {
            panic!("attempt A thread panicked");
        };

        assert_eq!(decision_a, StreamEmitDecision::DroppedSuperseded);
        assert!(!fence.native_reasoning_streamed());
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(fence.dropped_callbacks(), 1);
        assert_eq!(
            fence.try_emit_reasoning_delta(token_b, "B thought", true, true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Reasoning));
        assert_eq!(
            fence.try_emit_content_delta(token_b, "B reply"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Reasoning));
    }

    #[test]
    fn superseded_tool_gen_started_is_fenced_and_preserves_first_output() {
        let fence = Arc::new(SharedStreamDeliveryFence::new());
        let (a_claimed_tx, a_claimed_rx) = mpsc::channel();
        let (b_claimed_tx, b_claimed_rx) = mpsc::channel();
        let writer_a = {
            let fence = Arc::clone(&fence);
            thread::spawn(move || {
                let token = fence.claim_writer();
                let _ = a_claimed_tx.send(());
                let _ = b_claimed_rx.recv_timeout(Duration::from_secs(2));
                fence.try_emit_tool_gen_started(token, "stale_tool")
            })
        };

        let Ok(()) = a_claimed_rx.recv_timeout(Duration::from_secs(2)) else {
            let _ = b_claimed_tx.send(());
            panic!("attempt A did not claim before timeout");
        };
        let token_b = fence.claim_writer();
        let _ = b_claimed_tx.send(());
        let Ok(decision_a) = writer_a.join() else {
            panic!("attempt A thread panicked");
        };

        assert_eq!(decision_a, StreamEmitDecision::DroppedSuperseded);
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(fence.dropped_callbacks(), 1);
        assert_eq!(
            fence.last_dropped_callback(),
            Some(StreamCallback::ToolGenStarted)
        );
        assert_eq!(
            fence.try_emit_tool_gen_started(token_b, "active_tool"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Tool));
    }

    #[test]
    fn superseded_codex_commentary_is_fenced_and_does_not_dedup_active_attempt() {
        let fence = Arc::new(SharedStreamDeliveryFence::new());
        let (a_claimed_tx, a_claimed_rx) = mpsc::channel();
        let (b_claimed_tx, b_claimed_rx) = mpsc::channel();
        let writer_a = {
            let fence = Arc::clone(&fence);
            thread::spawn(move || {
                let token = fence.claim_writer();
                let _ = a_claimed_tx.send(());
                let _ = b_claimed_rx.recv_timeout(Duration::from_secs(2));
                fence.try_emit_codex_commentary(token, "Checking tests now.", true)
            })
        };

        let Ok(()) = a_claimed_rx.recv_timeout(Duration::from_secs(2)) else {
            let _ = b_claimed_tx.send(());
            panic!("attempt A did not claim before timeout");
        };
        let token_b = fence.claim_writer();
        let _ = b_claimed_tx.send(());
        let Ok(decision_a) = writer_a.join() else {
            panic!("attempt A thread panicked");
        };

        assert_eq!(decision_a, StreamEmitDecision::DroppedSuperseded);
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(fence.dropped_callbacks(), 1);
        assert_eq!(
            fence.try_emit_codex_commentary(token_b, "Checking tests now.", true),
            StreamEmitDecision::Deliver
        );
        assert!(fence.confirm_codex_commentary_delivered(token_b, "Checking tests now."));
        assert_eq!(
            fence.first_output_kind(),
            Some(StreamOutputKind::Commentary)
        );
        assert_eq!(
            fence.try_emit_codex_commentary(token_b, "Checking tests now.", true),
            StreamEmitDecision::Suppressed
        );
    }

    #[test]
    fn superseded_writer_cannot_poison_any_callback_mutation() {
        let mut fence = StreamDeliveryFence::new();
        let first = fence.claim_writer();
        let second = fence.claim_writer();

        assert_eq!(
            fence.try_emit_reasoning_delta(first, "stale", false, true),
            StreamEmitDecision::DroppedSuperseded
        );
        assert_eq!(
            fence.try_emit_codex_commentary(first, "Checking tests now.", true),
            StreamEmitDecision::DroppedSuperseded
        );
        assert_eq!(
            fence.try_emit_tool_gen_started(first, "stale_tool"),
            StreamEmitDecision::DroppedSuperseded
        );
        assert_eq!(
            fence.try_emit_content_delta(first, "stale content"),
            StreamEmitDecision::DroppedSuperseded
        );
        assert!(!fence.native_reasoning_streamed());
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(fence.dropped_callbacks(), 4);
        assert_eq!(
            fence.dropped_callback_count(StreamCallback::ContentDelta),
            1
        );
        assert_eq!(
            fence.dropped_callback_count(StreamCallback::ReasoningDelta),
            1
        );
        assert_eq!(
            fence.dropped_callback_count(StreamCallback::CodexCommentary),
            1
        );
        assert_eq!(
            fence.dropped_callback_count(StreamCallback::ToolGenStarted),
            1
        );

        assert_eq!(
            fence.try_emit_reasoning_delta(second, "B thought", true, true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            deliver_commentary(&mut fence, second, "Checking tests now.", true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_tool_gen_started(second, "active_tool"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Reasoning));
        assert_eq!(fence.dropped_callbacks(), 4);
    }

    #[test]
    fn codex_commentary_visibility_gate_and_normalized_dedup() {
        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.try_emit_codex_commentary(token, "Visible commentary.", false),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(
            fence.try_emit_codex_commentary(token, "  \n\t ", true),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(
            fence.try_emit_codex_commentary(token, "(empty)", true),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(
            fence.try_emit_codex_commentary(token, " (empty) ", true),
            StreamEmitDecision::Suppressed
        );
        assert!(!fence.confirm_codex_commentary_delivered(token, "(empty)"));
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(fence.dropped_callbacks(), 0);

        assert_eq!(
            deliver_commentary(&mut fence, token, "Visible commentary.", true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.first_output_kind(),
            Some(StreamOutputKind::Commentary)
        );
        assert_eq!(
            fence.try_emit_codex_commentary(token, "  Visible   commentary.\n", true),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(
            deliver_commentary(&mut fence, token, "  Checking\t\ntests   now.", true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_codex_commentary(token, "Checking tests now.", true),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(fence.dropped_callbacks(), 0);
    }

    #[test]
    fn commentary_dedup_keys_are_bounded_prefixes() {
        assert_eq!(
            commentary_dedup_key("  Checking\t\ntests   now.  "),
            "Checking tests now."
        );
        let oversized = format!(
            "{} tail",
            "w".repeat(MAX_DELIVERED_COMMENTARY_KEY_BYTES * 2)
        );
        let key = commentary_dedup_key(&oversized);
        assert_eq!(key.len(), MAX_DELIVERED_COMMENTARY_KEY_BYTES);
        assert!(key.chars().all(|character| character == 'w'));
        // The byte cap lands on a UTF-8 character boundary, never mid-char.
        let unicode = "€".repeat(MAX_DELIVERED_COMMENTARY_KEY_BYTES);
        let key = commentary_dedup_key(&unicode);
        assert!(key.len() <= MAX_DELIVERED_COMMENTARY_KEY_BYTES);
        assert_eq!(key.chars().count(), MAX_DELIVERED_COMMENTARY_KEY_BYTES / 3);
    }

    #[test]
    fn commentary_dedup_key_normalizes_whitespace_before_capping() {
        let padded = format!(
            "{}meaningful text",
            " ".repeat(MAX_DELIVERED_COMMENTARY_KEY_BYTES * 2)
        );
        assert_eq!(commentary_dedup_key(&padded), "meaningful text");

        let interleaved = format!(
            "alpha{}beta",
            " \t\n".repeat(MAX_DELIVERED_COMMENTARY_KEY_BYTES)
        );
        assert_eq!(commentary_dedup_key(&interleaved), "alpha beta");

        let long_words = "word ".repeat(MAX_DELIVERED_COMMENTARY_KEY_BYTES);
        let key = commentary_dedup_key(&long_words);
        assert_ne!(key, "");
        assert!(key.len() <= MAX_DELIVERED_COMMENTARY_KEY_BYTES);
    }

    #[test]
    fn oversized_commentary_dedups_by_its_bounded_key() {
        let (mut fence, token) = claimed_fence();
        // Past the key cap the texts differ, but their bounded keys agree, so
        // the repeat is suppressed instead of buffering the full text.
        let first = format!(
            "{} tail one",
            "x".repeat(MAX_DELIVERED_COMMENTARY_KEY_BYTES + 64)
        );
        let second = format!(
            "{} tail two",
            "x".repeat(MAX_DELIVERED_COMMENTARY_KEY_BYTES + 64)
        );
        assert_eq!(
            deliver_commentary(&mut fence, token, &first, true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_codex_commentary(token, &second, true),
            StreamEmitDecision::Suppressed
        );
    }

    #[test]
    fn unconfirmed_commentary_does_not_suppress_retry_or_stamp_first_output() {
        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.try_emit_codex_commentary(token, "Retry this note.", true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), None);

        assert_eq!(
            fence.try_emit_codex_commentary(token, "  Retry   this note.\n", true),
            StreamEmitDecision::Deliver
        );
        assert!(fence.confirm_codex_commentary_delivered(token, "  Retry   this note.\n"));
        assert_eq!(
            fence.first_output_kind(),
            Some(StreamOutputKind::Commentary)
        );
        assert_eq!(
            fence.try_emit_codex_commentary(token, "Retry this note.", true),
            StreamEmitDecision::Suppressed
        );
    }

    #[test]
    fn cancelled_commentary_delivery_can_be_retried_cleanly() {
        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.try_emit_codex_commentary(token, "Retry after failure.", true),
            StreamEmitDecision::Deliver
        );
        assert!(fence.cancel_codex_commentary_delivery(token, "  Retry after failure.\n"));
        assert!(!fence.cancel_codex_commentary_delivery(token, "Retry after failure."));
        assert_eq!(
            fence.try_emit_codex_commentary(token, "Retry after failure.", true),
            StreamEmitDecision::Deliver
        );
        assert!(fence.confirm_codex_commentary_delivered(token, "Retry after failure."));
        assert_eq!(
            fence.try_emit_codex_commentary(token, "Retry after failure.", true),
            StreamEmitDecision::Suppressed
        );
    }

    #[test]
    fn concurrent_commentary_duplicate_is_suppressed_until_confirmed() {
        let fence = Arc::new(SharedStreamDeliveryFence::new());
        let token = fence.claim_writer();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let writer = {
            let fence = Arc::clone(&fence);
            thread::spawn(move || {
                let decision = fence.try_emit_codex_commentary(token, "Checking tests now.", true);
                let _ = entered_tx.send(());
                let _ = release_rx.recv_timeout(Duration::from_secs(2));
                let confirmed =
                    fence.confirm_codex_commentary_delivered(token, "Checking tests now.");
                (decision, confirmed)
            })
        };

        let Ok(()) = entered_rx.recv_timeout(Duration::from_secs(2)) else {
            let _ = release_tx.send(());
            panic!("first commentary attempt did not reserve before timeout");
        };
        assert_eq!(
            fence.try_emit_codex_commentary(token, "  Checking   tests now.\n", true),
            StreamEmitDecision::Suppressed
        );
        let _ = release_tx.send(());
        let Ok((decision, confirmed)) = writer.join() else {
            panic!("commentary writer thread panicked");
        };
        assert_eq!(decision, StreamEmitDecision::Deliver);
        assert!(confirmed);
        assert_eq!(
            fence.try_emit_codex_commentary(token, "Checking tests now.", true),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(
            fence.first_output_kind(),
            Some(StreamOutputKind::Commentary)
        );
    }

    #[test]
    fn superseded_commentary_confirmation_does_not_mutate_active_attempt() {
        let mut fence = StreamDeliveryFence::new();
        let first = fence.claim_writer();
        assert_eq!(
            fence.try_emit_codex_commentary(first, "Checking tests now.", true),
            StreamEmitDecision::Deliver
        );

        let second = fence.claim_writer();
        assert!(!fence.confirm_codex_commentary_delivered(first, "Checking tests now."));
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(
            deliver_commentary(&mut fence, second, "Checking tests now.", true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.first_output_kind(),
            Some(StreamOutputKind::Commentary)
        );
        assert_eq!(
            fence.try_emit_codex_commentary(second, "Checking tests now.", true),
            StreamEmitDecision::Suppressed
        );
    }

    #[test]
    fn reset_turn_clears_commentary_dedup_and_preserves_generation() {
        let mut fence = StreamDeliveryFence::new();
        let first = fence.claim_writer();
        assert_eq!(
            deliver_commentary(&mut fence, first, "Same note.", true),
            StreamEmitDecision::Deliver
        );

        fence.reset_turn();
        assert_eq!(fence.active_writer(), None);
        assert_eq!(fence.first_output_kind(), None);
        assert!(fence.is_superseded(first));

        let second = fence.claim_writer();
        assert_eq!(second.value(), 2);
        assert_eq!(
            deliver_commentary(&mut fence, second, "Same note.", true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.first_output_kind(),
            Some(StreamOutputKind::Commentary)
        );
    }

    #[test]
    fn reset_turn_clears_turn_state_without_rewinding_generation() {
        let mut fence = StreamDeliveryFence::new();
        let first = fence.claim_writer();
        let second = fence.claim_writer();
        assert_eq!(
            fence.try_emit_content_delta(first, "stale"),
            StreamEmitDecision::DroppedSuperseded
        );
        assert_eq!(
            fence.try_emit_reasoning_delta(second, "native", false, true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.dropped_callbacks(), 1);
        assert!(fence.native_reasoning_streamed());
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Reasoning));

        fence.reset_turn();
        assert_eq!(fence.active_writer(), None);
        assert!(!fence.native_reasoning_streamed());
        assert_eq!(fence.first_output_kind(), None);
        assert_eq!(fence.dropped_callbacks(), 0);
        assert_eq!(fence.dropped_callback_audit(), []);
        assert_eq!(fence.last_dropped_callback(), None);
        assert_eq!(
            fence.dropped_callback_count(StreamCallback::ContentDelta),
            0
        );
        assert!(fence.is_superseded(first));
        assert!(fence.is_superseded(second));
        assert_eq!(fence.generation(), 2);

        let third = fence.claim_writer();
        assert_eq!(third.value(), 3);
        assert!(!fence.is_superseded(third));
        assert!(fence.is_superseded(second));
        assert_eq!(fence.snapshot().generation, 3);
        assert_eq!(fence.snapshot().active_writer, Some(third));
    }

    #[test]
    fn first_output_precedence_is_first_stamp_wins() {
        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.try_emit_content_delta(token, "content"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_reasoning_delta(token, "native", false, true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_tool_gen_started(token, "tool"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            deliver_commentary(&mut fence, token, "commentary", true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Content));

        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.try_emit_reasoning_delta(token, "inline", true, true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_content_delta(token, "content"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_tool_gen_started(token, "tool"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            deliver_commentary(&mut fence, token, "commentary", true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Reasoning));

        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.try_emit_tool_gen_started(token, "tool"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_content_delta(token, "content"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_reasoning_delta(token, "native", false, true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            deliver_commentary(&mut fence, token, "commentary", true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Tool));

        let (mut fence, token) = claimed_fence();
        assert_eq!(
            deliver_commentary(&mut fence, token, "commentary", true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_content_delta(token, "content"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_reasoning_delta(token, "inline", true, true),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.try_emit_tool_gen_started(token, "tool"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(
            fence.first_output_kind(),
            Some(StreamOutputKind::Commentary)
        );
    }

    #[test]
    fn dropped_callback_audit_is_bounded_and_sparse_logged() {
        let mut fence = StreamDeliveryFence::new();
        let first = fence.claim_writer();
        let _second = fence.claim_writer();
        for _ in 0..40 {
            assert_eq!(
                fence.try_emit_content_delta(first, "stale"),
                StreamEmitDecision::DroppedSuperseded
            );
        }

        assert_eq!(fence.dropped_callbacks(), 40);
        assert_eq!(
            fence.dropped_callback_count(StreamCallback::ContentDelta),
            40
        );
        let audit = fence.dropped_callback_audit();
        assert_eq!(audit.len(), MAX_DROPPED_CALLBACK_AUDIT);
        for (index, entry) in audit.iter().enumerate() {
            let drop_number = u64::try_from(index + 1).unwrap_or(u64::MAX);
            assert_eq!(entry.callback, StreamCallback::ContentDelta);
            assert_eq!(entry.writer_token, first);
            assert_eq!(entry.drop_number, drop_number);
            assert_eq!(entry.should_log, drop_number.is_power_of_two());
        }
        assert_eq!(
            fence.last_dropped_callback(),
            Some(StreamCallback::ContentDelta)
        );
    }

    #[test]
    fn dropped_callback_counter_caps_under_hostile_flood() {
        let mut fence = StreamDeliveryFence::new();
        let first = fence.claim_writer();
        let _second = fence.claim_writer();
        let calls = usize::try_from(MAX_DROPPED_CALLBACK_COUNT)
            .unwrap_or(usize::MAX)
            .saturating_add(10);
        for _ in 0..calls {
            let _ = fence.try_emit_content_delta(first, "stale");
        }

        assert_eq!(fence.dropped_callbacks(), MAX_DROPPED_CALLBACK_COUNT);
        assert_eq!(
            fence.dropped_callback_count(StreamCallback::ContentDelta),
            MAX_DROPPED_CALLBACK_COUNT
        );
        assert_eq!(
            fence.dropped_callback_audit().len(),
            MAX_DROPPED_CALLBACK_AUDIT
        );
    }

    #[test]
    fn claim_writer_fails_closed_at_generation_exhaustion() {
        let mut fence = StreamDeliveryFence {
            generation: u64::MAX,
            ..StreamDeliveryFence::default()
        };
        let token = fence.claim_writer();
        assert_eq!(token, StreamWriterToken::MAX);
        assert_eq!(fence.generation(), u64::MAX);
        assert_eq!(fence.active_writer(), None);
        assert!(fence.is_superseded(token));
        assert_eq!(
            fence.try_emit_content_delta(token, "blocked"),
            StreamEmitDecision::DroppedSuperseded
        );
        assert_eq!(fence.first_output_kind(), None);
    }

    #[test]
    fn shared_fence_recovers_from_poisoned_mutex() {
        let fence = Arc::new(SharedStreamDeliveryFence::new());
        let worker = Arc::clone(&fence);
        let join_result = thread::spawn(move || {
            let _guard = match worker.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            panic!("intentional mutex poisoning");
        })
        .join();
        assert!(join_result.is_err());

        let token = fence.claim_writer();
        assert_eq!(token.value(), 1);
        assert!(!fence.is_superseded(token));
        assert_eq!(
            fence.try_emit_content_delta(token, "after poison"),
            StreamEmitDecision::Deliver
        );
        assert_eq!(fence.first_output_kind(), Some(StreamOutputKind::Content));
    }

    #[test]
    fn wire_labels_match_the_fencing_contract() {
        assert_eq!(StreamOutputKind::Content.as_str(), "content");
        assert_eq!(StreamOutputKind::Reasoning.as_str(), "reasoning");
        assert_eq!(StreamOutputKind::Commentary.as_str(), "commentary");
        assert_eq!(StreamOutputKind::Tool.as_str(), "tool");
        assert_eq!(
            StreamCallback::ContentDelta.upstream_name(),
            "_fire_stream_delta"
        );
        assert_eq!(
            StreamCallback::ReasoningDelta.upstream_name(),
            "_fire_reasoning_delta"
        );
        assert_eq!(
            StreamCallback::CodexCommentary.upstream_name(),
            "_fire_streamed_codex_commentary"
        );
        assert_eq!(
            StreamCallback::ToolGenStarted.upstream_name(),
            "_fire_tool_gen_started"
        );
        assert_eq!(StreamCallback::ContentDelta.as_str(), "content_delta");
        assert_eq!(StreamCallback::ReasoningDelta.as_str(), "reasoning_delta");
        assert_eq!(StreamCallback::CodexCommentary.as_str(), "codex_commentary");
        assert_eq!(StreamCallback::ToolGenStarted.as_str(), "tool_gen_started");
        assert_eq!(StreamEmitDecision::Deliver.as_str(), "deliver");
        assert_eq!(
            StreamEmitDecision::DroppedSuperseded.as_str(),
            "dropped_superseded"
        );
        assert_eq!(StreamEmitDecision::Suppressed.as_str(), "suppressed");
        assert!(StreamEmitDecision::Deliver.allows_emission());
        assert!(!StreamEmitDecision::Suppressed.allows_emission());
        assert_eq!(visible_commentary("  trimmed note  "), Some("trimmed note"));
        assert_eq!(visible_commentary("   "), None);
        assert_eq!(visible_commentary(" (empty) "), None);
    }

    #[test]
    fn claimed_commentary_delivery_records_before_the_callback_runs() {
        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.claim_codex_commentary_delivery(token, "Checking tests now.", true),
            StreamEmitDecision::Deliver
        );
        // The record is already committed, so neither a normalized repeat nor a
        // second claim can authorize the same text twice.
        assert_eq!(
            fence.claim_codex_commentary_delivery(token, "  Checking   tests now.\n", true),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(
            fence.try_emit_codex_commentary(token, "Checking tests now.", true),
            StreamEmitDecision::Suppressed
        );
        // Claiming alone never stamps first output; the callback outcome does.
        assert_eq!(fence.first_output_kind(), None);
        assert!(fence.confirm_codex_commentary_delivered(token, "Checking tests now."));
        assert_eq!(
            fence.first_output_kind(),
            Some(StreamOutputKind::Commentary)
        );
        assert_eq!(
            fence.claim_codex_commentary_delivery(token, "Checking tests now.", true),
            StreamEmitDecision::Suppressed
        );

        // The same gates as the two-step path still apply.
        assert_eq!(
            fence.claim_codex_commentary_delivery(token, "Another note.", false),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(
            fence.claim_codex_commentary_delivery(token, "  \n\t ", true),
            StreamEmitDecision::Suppressed
        );
        assert_eq!(
            fence.claim_codex_commentary_delivery(token, "Another note.", true),
            StreamEmitDecision::Deliver
        );
    }

    #[test]
    fn withdrawn_claim_can_be_retried_but_a_confirmed_one_cannot() {
        let (mut fence, token) = claimed_fence();
        assert_eq!(
            fence.claim_codex_commentary_delivery(token, "Retry this note.", true),
            StreamEmitDecision::Deliver
        );
        // A failed callback withdraws both the reservation and the record.
        assert!(fence.cancel_codex_commentary_delivery(token, " Retry   this note. "));
        assert!(!fence.cancel_codex_commentary_delivery(token, "Retry this note."));
        assert_eq!(
            fence.claim_codex_commentary_delivery(token, "Retry this note.", true),
            StreamEmitDecision::Deliver
        );
        assert!(fence.confirm_codex_commentary_delivered(token, "Retry this note."));

        // A stale cancel from another token never erases a confirmed record,
        // because it owns no matching reservation.
        let second = fence.claim_writer();
        assert!(!fence.cancel_codex_commentary_delivery(second, "Retry this note."));
        assert_eq!(
            fence.claim_codex_commentary_delivery(second, "Retry this note.", true),
            StreamEmitDecision::Suppressed
        );
    }

    #[test]
    fn concurrent_claimed_commentary_delivery_authorizes_exactly_one_writer() {
        const ATTEMPTS: usize = 8;
        let fence = Arc::new(SharedStreamDeliveryFence::new());
        let token = fence.claim_writer();
        let barrier = Arc::new(Barrier::new(ATTEMPTS));
        let mut attempts = Vec::with_capacity(ATTEMPTS);
        for _ in 0..ATTEMPTS {
            let fence = Arc::clone(&fence);
            let barrier = Arc::clone(&barrier);
            attempts.push(thread::spawn(move || {
                let _ = barrier.wait();
                fence.claim_codex_commentary_delivery(token, "Checking tests now.", true)
            }));
        }
        // Check and insert share one mutex hold, so exactly one attempt may
        // deliver while the others observe the recorded text.
        let decisions: Vec<StreamEmitDecision> = attempts
            .into_iter()
            .filter_map(|attempt| attempt.join().ok())
            .collect();
        assert_eq!(decisions.len(), ATTEMPTS);
        assert_eq!(
            decisions
                .iter()
                .filter(|decision| decision.allows_emission())
                .count(),
            1,
            "{decisions:?}"
        );
        assert!(
            decisions.iter().all(|decision| matches!(
                decision,
                StreamEmitDecision::Deliver | StreamEmitDecision::Suppressed
            )),
            "{decisions:?}"
        );
        assert!(fence.confirm_codex_commentary_delivered(token, "Checking tests now."));
        assert_eq!(
            fence.first_output_kind(),
            Some(StreamOutputKind::Commentary)
        );
    }

    #[test]
    fn superseded_claim_never_records_commentary() {
        let mut fence = StreamDeliveryFence::new();
        let first = fence.claim_writer();
        let second = fence.claim_writer();
        assert_eq!(
            fence.claim_codex_commentary_delivery(first, "Stale note.", true),
            StreamEmitDecision::DroppedSuperseded
        );
        assert_eq!(fence.dropped_callbacks(), 1);
        assert!(!fence.cancel_codex_commentary_delivery(first, "Stale note."));
        // A stale attempt never poisons the active writer's dedup set.
        assert_eq!(
            fence.claim_codex_commentary_delivery(second, "Stale note.", true),
            StreamEmitDecision::Deliver
        );
    }

    #[test]
    fn unshown_answer_keeps_the_longest_text_of_the_turn_only() {
        let mut answers = UnshownAnswers::default();
        answers.record("first attem");
        answers.retire("turn-1");
        assert_eq!(answers.dropped_text("turn-1"), Some("first attem"));
        assert_eq!(
            answers.dropped_text("turn-2"),
            None,
            "an earlier turn never counts"
        );
        // A shorter second attempt does not replace the first; a longer one does.
        answers.record("second");
        answers.retire("turn-1");
        assert_eq!(answers.dropped_text("turn-1"), Some("first attem"));
        answers.record("second attempt, longer");
        answers.retire("turn-1");
        assert_eq!(
            answers.dropped_text("turn-1"),
            Some("second attempt, longer")
        );
        // Parts join without a separator, and blank parts add nothing.
        answers.record("a");
        answers.record("");
        answers.record("b");
        answers.retire("turn-3");
        assert_eq!(answers.dropped_text("turn-3"), Some("ab"));
        // A new turn starts with nothing; a provider answer clears the text too.
        answers.record("mid");
        answers.note_provider_response();
        answers.retire("turn-3");
        assert_eq!(answers.dropped_text("turn-3"), None);
        answers.reset_for_turn();
        assert_eq!(answers.dropped_text("turn-1"), None);
        answers.retire("turn-2");
        assert_eq!(answers.dropped_text("turn-2"), None);
    }
}
