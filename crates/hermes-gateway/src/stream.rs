#![forbid(unsafe_code)]

//! Prefix-stable streaming delivery for chat platforms.
//!
//! [`PrefixStableStreamer`] accepts arbitrary UTF-8 model deltas and emits
//! bounded chunks.  Every emitted chunk is an exact continuation of the text
//! emitted before it: chunks never overlap, never rewrite earlier text, and
//! never split a Unicode scalar value.  Consequently the concatenation of all
//! emitted chunks is always a prefix of all deltas received so far.
//!
//! Chunks are normally released once the buffer reaches the configured platform
//! limit, preferring a nearby newline or whitespace boundary without exceeding
//! that limit.  [`PrefixStableStreamer::flush`] drains the final partial chunk
//! at end of turn.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tokio::sync::Notify;

/// Telegram's per-message character limit.
pub const TELEGRAM_MAX_CHARS: usize = 4_096;

/// Discord's per-message character limit.
pub const DISCORD_MAX_CHARS: usize = 2_000;

/// Slack's per-message character limit.
pub const SLACK_MAX_CHARS: usize = 3_000;

/// Default interval between stream-drain polls.
pub const STREAM_DRAIN_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Upper bound on queued drain entries before chunks coalesce into the tail.
const MAX_DRAIN_QUEUE_ITEMS: usize = 4_096;

/// Hard upper bound on bytes buffered by the drain queue.
const MAX_DRAIN_QUEUE_BYTES: usize = 4 * 1024 * 1024;

/// One ordered drain of queued stream chunks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamDrainBatch {
    /// Chunks drained in producer order.
    pub chunks: Vec<String>,
    /// Whether this drain reached the completion sentinel.
    pub finished: bool,
}

/// Queue and wake state shared by a stream's producer and drain loop.
#[derive(Debug, Default)]
struct StreamDrainState {
    items: VecDeque<StreamDrainItem>,
    done_queued: bool,
    queued_bytes: usize,
}

/// A queued stream chunk or the turn's completion sentinel.
#[derive(Debug)]
enum StreamDrainItem {
    Chunk(String),
    Finish,
}

/// Coordinates a producer's streamed chunks with an async drain loop.
///
/// Appending a chunk leaves the drain loop on its normal poll cadence.
/// [`Self::finish`] publishes the completion sentinel and wakes the loop
/// immediately, so the turn's terminal frame never waits out a full
/// [`Self::poll_interval`].  The wake is consumed by the next tick; a loop that
/// had to keep polling for another queued item sleeps again rather than
/// spinning.
#[derive(Debug)]
pub struct StreamDrainController {
    state: Mutex<StreamDrainState>,
    wake_pending: AtomicBool,
    wake: Notify,
    poll_interval: Duration,
}

impl StreamDrainController {
    /// Creates a controller using [`STREAM_DRAIN_POLL_INTERVAL`].
    pub fn new() -> Self {
        Self::with_poll_interval(STREAM_DRAIN_POLL_INTERVAL)
    }

    /// Creates a controller with a custom poll interval.
    pub fn with_poll_interval(poll_interval: Duration) -> Self {
        Self {
            state: Mutex::new(StreamDrainState::default()),
            wake_pending: AtomicBool::new(false),
            wake: Notify::new(),
            poll_interval,
        }
    }

    /// Poll interval between drains when no completion wake is pending.
    pub fn poll_interval(&self) -> Duration {
        self.poll_interval
    }

    /// Queues a producer chunk without waking the drain loop.
    ///
    /// Empty chunks are ignored, matching the agent callback's own empty-delta
    /// suppression.
    pub fn push(&self, chunk: impl Into<String>) {
        let mut chunk = chunk.into();
        if chunk.is_empty() {
            return;
        }

        let mut state = self.lock_state();
        let available = MAX_DRAIN_QUEUE_BYTES.saturating_sub(state.queued_bytes);
        if available == 0 {
            return;
        }
        if chunk.len() > available {
            chunk.truncate(floor_char_boundary(&chunk, available));
            if chunk.is_empty() {
                return;
            }
        }

        let chunk_limit = MAX_DRAIN_QUEUE_ITEMS.saturating_sub(1);
        if state.items.len() >= chunk_limit {
            if let Some(StreamDrainItem::Chunk(tail)) = state.items.back_mut() {
                tail.push_str(&chunk);
                state.queued_bytes = state.queued_bytes.saturating_add(chunk.len());
            }
            return;
        }

        state.queued_bytes = state.queued_bytes.saturating_add(chunk.len());
        state.items.push_back(StreamDrainItem::Chunk(chunk));
    }

    /// Queues the completion sentinel and wakes a waiting drain tick.
    ///
    /// The sentinel is marked queued before it becomes visible to the drain
    /// loop.  Repeated calls are idempotent until the sentinel is drained.
    pub fn finish(&self) {
        let mut state = self.lock_state();
        if state.done_queued {
            return;
        }
        state.done_queued = true;
        state.items.push_back(StreamDrainItem::Finish);
        self.wake_pending.store(true, Ordering::Release);
        self.wake.notify_one();
    }

    /// Drains queued chunks in order until the completion sentinel or empty.
    ///
    /// The batch reports `finished` only when the sentinel itself was reached;
    /// items queued behind a sentinel are left for a later turn.
    pub fn drain(&self) -> StreamDrainBatch {
        let mut state = self.lock_state();
        let mut batch = StreamDrainBatch::default();
        while let Some(item) = state.items.pop_front() {
            match item {
                StreamDrainItem::Chunk(chunk) => {
                    state.queued_bytes = state.queued_bytes.saturating_sub(chunk.len());
                    batch.chunks.push(chunk);
                }
                StreamDrainItem::Finish => {
                    state.done_queued = false;
                    batch.finished = true;
                    break;
                }
            }
        }
        self.wake_pending.store(false, Ordering::Release);
        self.clear_stored_wake();
        batch
    }

    /// Waits for the next drain tick, or returns immediately when work is due.
    ///
    /// `finish()` cuts the sleep short exactly once.  The pending wake is
    /// consumed here, so a polling loop that cannot terminate this pass sleeps
    /// for [`Self::poll_interval`] on its next tick instead of spinning.
    pub async fn wait_for_tick(&self) {
        let notified = self.wake.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        if self.wake_pending.swap(false, Ordering::AcqRel) {
            tokio::task::yield_now().await;
            return;
        }

        tokio::select! {
            () = &mut notified => {}
            () = tokio::time::sleep(self.poll_interval) => {}
        }
        self.wake_pending.store(false, Ordering::Release);
    }

    /// Clears all queued items and wake state for a reused turn.
    pub fn reset(&self) {
        let mut state = self.lock_state();
        state.items.clear();
        state.done_queued = false;
        state.queued_bytes = 0;
        self.wake_pending.store(false, Ordering::Release);
        self.clear_stored_wake();
    }

    /// Consumes a notification permit left by a completion wake.
    fn clear_stored_wake(&self) {
        let notified = self.wake.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
    }

    /// Locks the queue, recovering its state after a producer panic.
    fn lock_state(&self) -> MutexGuard<'_, StreamDrainState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Default for StreamDrainController {
    fn default() -> Self {
        Self::new()
    }
}

/// Streaming chunker with a monotonic, append-only delivery contract.
#[derive(Debug, Clone)]
pub struct PrefixStableStreamer {
    /// Maximum number of Unicode scalar values in one emitted chunk.
    max_chunk_chars: usize,

    /// Buffered text, including any consumed prefix not yet compacted away.
    pending: String,

    /// Byte offset of the first not-yet-emitted byte in `pending`.
    pending_offset: usize,

    /// Number of Unicode scalar values in the not-yet-emitted tail.
    pending_chars: usize,

    /// Total number of Unicode scalar values emitted over the stream's life.
    emitted_chars: usize,
}

impl PrefixStableStreamer {
    /// Create a streamer with a custom character limit.
    ///
    /// A zero limit is clamped to one so a chunk can always make progress.
    pub fn new(max_chunk_chars: usize) -> Self {
        Self {
            max_chunk_chars: max_chunk_chars.max(1),
            pending: String::new(),
            pending_offset: 0,
            pending_chars: 0,
            emitted_chars: 0,
        }
    }

    /// Create a streamer sized for Telegram text messages (4096 characters).
    pub fn for_telegram() -> Self {
        Self::new(TELEGRAM_MAX_CHARS)
    }

    /// Create a streamer sized for Discord messages (2000 characters).
    pub fn for_discord() -> Self {
        Self::new(DISCORD_MAX_CHARS)
    }

    /// Create a streamer sized for Slack messages (3000 characters).
    pub fn for_slack() -> Self {
        Self::new(SLACK_MAX_CHARS)
    }

    /// Alias for [`PrefixStableStreamer::for_telegram`].
    pub fn telegram() -> Self {
        Self::for_telegram()
    }

    /// Alias for [`PrefixStableStreamer::for_discord`].
    pub fn discord() -> Self {
        Self::for_discord()
    }

    /// Alias for [`PrefixStableStreamer::for_slack`].
    pub fn slack() -> Self {
        Self::for_slack()
    }

    /// Configured maximum chunk size in Unicode scalar values.
    pub fn max_chunk_chars(&self) -> usize {
        self.max_chunk_chars
    }

    /// Text received but not yet emitted.
    pub fn pending(&self) -> &str {
        &self.pending[self.pending_offset..]
    }

    /// Number of Unicode scalar values awaiting emission.
    pub fn pending_chars(&self) -> usize {
        self.pending_chars
    }

    /// Total number of Unicode scalar values emitted so far.
    pub fn emitted_chars(&self) -> usize {
        self.emitted_chars
    }

    /// Whether no text is currently buffered.
    pub fn is_empty(&self) -> bool {
        self.pending_offset >= self.pending.len()
    }

    /// Append a model delta and return one ready chunk, if any.
    ///
    /// A chunk becomes ready when the buffered text reaches
    /// [`Self::max_chunk_chars`].  Text shorter than the limit remains buffered
    /// until more deltas arrive or [`Self::flush`] is called.  The returned
    /// chunk is always a suffix of the newly accumulated, not-yet-emitted text,
    /// preserving the append-only prefix contract.
    pub fn push_delta(&mut self, delta: &str) -> Option<String> {
        if delta.is_empty() {
            return None;
        }

        self.pending.push_str(delta);
        self.pending_chars = self.pending_chars.saturating_add(delta.chars().count());

        if self.pending_chars >= self.max_chunk_chars {
            self.take_chunk()
        } else {
            None
        }
    }

    /// Drain every remaining buffered character into bounded chunks.
    ///
    /// The returned chunks are ordered from oldest to newest.  The final chunk
    /// may be shorter than the configured limit and may be empty to indicate
    /// that nothing remained.
    pub fn flush(&mut self) -> Vec<String> {
        let mut chunks = Vec::new();
        let mut remaining = self.pending_chars;
        while remaining > 0 && self.pending_offset < self.pending.len() {
            let end = self.chunk_boundary_from(self.pending_offset, remaining);
            if end <= self.pending_offset {
                break;
            }
            let chunk = self.pending[self.pending_offset..end].to_owned();
            let chunk_chars = chunk.chars().count();
            remaining = remaining.saturating_sub(chunk_chars);
            self.emitted_chars = self.emitted_chars.saturating_add(chunk_chars);
            chunks.push(chunk);
            self.pending_offset = end;
        }

        self.pending_chars = remaining;
        self.compact();
        chunks
    }

    /// Remove and return the next bounded chunk from the pending buffer.
    fn take_chunk(&mut self) -> Option<String> {
        if self.pending_offset >= self.pending.len() {
            return None;
        }

        let boundary = self.chunk_boundary_from(self.pending_offset, self.pending_chars);
        let chunk = self.pending[self.pending_offset..boundary].to_owned();
        self.pending_offset = boundary;
        let chunk_chars = chunk.chars().count();

        self.pending_chars = self.pending_chars.saturating_sub(chunk_chars);
        self.emitted_chars = self.emitted_chars.saturating_add(chunk_chars);
        self.compact();
        Some(chunk)
    }

    /// Choose a UTF-8 safe chunk boundary no larger than the configured limit.
    ///
    /// Newlines are preferred, then any whitespace character, but only when the
    /// candidate boundary is at least halfway through the allowed window.  This
    /// avoids pathological one-character chunks while keeping prose readable.
    /// If no suitable boundary exists, the exact character limit is used.
    fn chunk_boundary_from(&self, start: usize, remaining_chars: usize) -> usize {
        if remaining_chars <= self.max_chunk_chars {
            return self.pending.len();
        }
        let tail = &self.pending[start..];
        let max_chars = self.max_chunk_chars.min(remaining_chars).max(1);
        let max_relative = byte_index_at_char(tail, max_chars);
        let max_byte = start + max_relative;
        let minimum_chars = (max_chars / 2).max(1);
        let minimum_relative = byte_index_at_char(tail, minimum_chars.min(max_chars));
        let minimum_byte = start + minimum_relative;
        let candidate = &tail[..max_relative];

        let newline_boundary = candidate.rfind('\n').map(|index| start + index + 1);
        let whitespace_boundary = candidate.rfind(char::is_whitespace).and_then(|index| {
            candidate[index..]
                .chars()
                .next()
                .map(|character| start + index + character.len_utf8())
        });
        let preferred = newline_boundary
            .filter(|&boundary| boundary >= minimum_byte && boundary <= max_byte)
            .or_else(|| {
                whitespace_boundary
                    .filter(|&boundary| boundary >= minimum_byte && boundary <= max_byte)
            });

        preferred.unwrap_or(max_byte).max(start + 1)
    }

    /// Releases consumed prefix bytes once the offset is worth reclaiming.
    fn compact(&mut self) {
        if self.pending_offset >= self.pending.len() {
            self.pending.clear();
            self.pending
                .shrink_to(self.max_chunk_chars.saturating_mul(4));
            self.pending_offset = 0;
        } else if self.pending_offset >= 4096 && self.pending_offset >= self.pending.len() / 2 {
            self.pending.drain(..self.pending_offset);
            self.pending_offset = 0;
        }
    }
}

impl Default for PrefixStableStreamer {
    /// Create a Telegram-sized streamer.
    fn default() -> Self {
        Self::for_telegram()
    }
}

/// Return the byte index of the `target`-th character boundary in `text`.
///
/// An index at or beyond the text length returns `text.len()`.
fn byte_index_at_char(text: &str, target: usize) -> usize {
    text.char_indices()
        .nth(target)
        .map_or(text.len(), |(index, _)| index)
}

/// Clamp `index` down to the nearest UTF-8 character boundary in `text`.
fn floor_char_boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// One streamed text delta with stable reply-segment coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamedReplyDelta<'a> {
    /// One-based reply segment identifier.
    pub segment: u64,
    /// Character offset within this reply segment.
    pub offset: usize,
    /// Delta borrowed from the source event.
    pub delta: &'a str,
}

/// Result of sealing a streamed reply before its follow-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealedReplySegment {
    /// Reply segment that was open and has now been sealed.
    pub sealed_segment: u64,
    /// Fresh reply segment allocated to the follow-up.
    pub next_segment: u64,
}

/// Tracks open streamed reply segments independently of transport framing.
#[derive(Debug, Clone)]
pub struct ReplySegmentTracker {
    segment: u64,
    offset: usize,
    open: bool,
}

impl Default for ReplySegmentTracker {
    fn default() -> Self {
        Self {
            segment: 1,
            offset: 0,
            open: false,
        }
    }
}

impl ReplySegmentTracker {
    /// Record a text delta and return its segment and character offset.
    pub fn record_delta<'a>(&mut self, delta: &'a str) -> StreamedReplyDelta<'a> {
        let recorded = StreamedReplyDelta {
            segment: self.segment,
            offset: self.offset,
            delta,
        };
        self.offset = self.offset.saturating_add(delta.chars().count());
        if !delta.is_empty() {
            self.open = true;
        }
        recorded
    }

    /// Seal the open segment immediately before an in-band follow-up. Empty or
    /// already-sealed replies emit no duplicate completion, but the next-segment
    /// pointer still advances so late deltas never join the previous answer.
    pub fn seal_before_follow_up(&mut self, next_segment: u64) -> Option<SealedReplySegment> {
        let next_segment = next_segment.max(self.segment.saturating_add(1));
        let was_open = self.open;
        let sealed_segment = self.segment;
        self.segment = next_segment;
        self.offset = 0;
        self.open = false;
        was_open.then_some(SealedReplySegment {
            sealed_segment,
            next_segment,
        })
    }

    /// Currently active one-based reply segment.
    pub fn current_segment(&self) -> u64 {
        self.segment
    }

    /// Whether text has been streamed in the current unsealed segment.
    pub fn is_open(&self) -> bool {
        self.open
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follow_up_seals_open_reply_and_restarts_offsets() {
        let mut stream = ReplySegmentTracker::default();
        assert_eq!(stream.record_delta("Part one.").offset, 0);
        let tail = stream.record_delta(" Part two.");
        assert_eq!(tail.segment, 1);
        assert_eq!(tail.offset, 9);

        let sealed = stream.seal_before_follow_up(2);
        assert_eq!(
            sealed,
            Some(SealedReplySegment {
                sealed_segment: 1,
                next_segment: 2,
            })
        );
        assert!(!stream.is_open());
        let follow_up = stream.record_delta("answer");
        assert_eq!(follow_up.segment, 2);
        assert_eq!(follow_up.offset, 0);
        assert!(stream.seal_before_follow_up(3).is_some());
        assert_eq!(stream.seal_before_follow_up(4), None);
        assert_eq!(stream.current_segment(), 4);
    }

    #[test]
    fn drain_preserves_order_and_stops_at_the_completion_sentinel() {
        let controller = StreamDrainController::new();
        controller.push("first");
        controller.push("second");
        controller.finish();
        controller.push("next turn");

        let batch = controller.drain();
        assert_eq!(
            batch,
            StreamDrainBatch {
                chunks: vec!["first".to_owned(), "second".to_owned()],
                finished: true,
            }
        );

        let trailing = controller.drain();
        assert_eq!(trailing.chunks, vec!["next turn".to_owned()]);
        assert!(!trailing.finished);
    }

    #[tokio::test]
    async fn finish_wakes_a_registered_tick_without_timer_progress() {
        let controller =
            StreamDrainController::with_poll_interval(STREAM_DRAIN_POLL_INTERVAL * 10_000);
        let mut tick = std::pin::pin!(controller.wait_for_tick());
        assert!(matches!(
            futures_util::poll!(tick.as_mut()),
            std::task::Poll::Pending
        ));

        controller.finish();
        assert!(matches!(
            futures_util::poll!(tick.as_mut()),
            std::task::Poll::Ready(())
        ));
    }

    #[tokio::test]
    async fn a_consumed_finish_wake_does_not_spin_the_next_tick() {
        let controller =
            StreamDrainController::with_poll_interval(STREAM_DRAIN_POLL_INTERVAL * 10_000);
        controller.finish();
        let batch = controller.drain();
        assert!(batch.finished);

        let mut woken = std::pin::pin!(controller.wait_for_tick());
        assert!(matches!(
            futures_util::poll!(woken.as_mut()),
            std::task::Poll::Pending
        ));

        let mut next = std::pin::pin!(controller.wait_for_tick());
        assert!(matches!(
            futures_util::poll!(next.as_mut()),
            std::task::Poll::Pending
        ));
    }

    #[tokio::test]
    async fn queued_finish_without_drain_wakes_once_then_sleeps() {
        let controller =
            StreamDrainController::with_poll_interval(STREAM_DRAIN_POLL_INTERVAL * 10_000);
        controller.finish();

        let mut first = std::pin::pin!(controller.wait_for_tick());
        assert!(matches!(
            futures_util::poll!(first.as_mut()),
            std::task::Poll::Pending
        ));
        assert!(matches!(
            futures_util::poll!(first.as_mut()),
            std::task::Poll::Ready(())
        ));

        let mut second = std::pin::pin!(controller.wait_for_tick());
        assert!(matches!(
            futures_util::poll!(second.as_mut()),
            std::task::Poll::Pending
        ));
        assert!(matches!(
            futures_util::poll!(second.as_mut()),
            std::task::Poll::Pending
        ));
    }

    #[test]
    fn chunk_boundary_prefers_whitespace_over_a_too_early_newline() {
        let mut streamer = PrefixStableStreamer::new(20);
        let first = streamer.push_delta("hi\nalpha beta gammadelta");
        assert_eq!(first.as_deref(), Some("hi\nalpha beta "));

        let remaining = streamer.flush();
        assert_eq!(remaining, vec!["gammadelta".to_owned()]);
        assert!(streamer.is_empty());
    }

    #[test]
    fn empty_delta_does_not_open_reply_segment() {
        let mut stream = ReplySegmentTracker::default();
        let recorded = stream.record_delta("");
        assert_eq!(recorded.segment, 1);
        assert_eq!(recorded.offset, 0);
        assert!(!stream.is_open());
        assert_eq!(stream.seal_before_follow_up(2), None);
    }

    #[test]
    fn draining_a_large_pending_buffer_compacts_and_shrinks_capacity() {
        let mut streamer = PrefixStableStreamer::new(16);
        let large = "word ".repeat(10_000);
        let mut emitted = Vec::new();
        if let Some(chunk) = streamer.push_delta(&large) {
            emitted.push(chunk);
        }
        emitted.extend(streamer.flush());

        assert!(streamer.is_empty());
        assert_eq!(streamer.pending(), "");
        assert_eq!(streamer.pending_chars(), 0);
        assert_eq!(streamer.pending_offset, 0);
        assert!(
            streamer.pending.capacity() <= streamer.max_chunk_chars.saturating_mul(4),
            "capacity {} was not reclaimed",
            streamer.pending.capacity()
        );
        assert_eq!(emitted.concat(), large);
    }

    #[test]
    fn drain_queue_enforces_item_and_byte_bounds_after_finish() {
        let controller = StreamDrainController::new();
        for _ in 0..(MAX_DRAIN_QUEUE_ITEMS + 64) {
            controller.push("x");
        }
        controller.finish();
        controller.push("post-finish");
        {
            let state = controller.lock_state();
            assert!(state.items.len() <= MAX_DRAIN_QUEUE_ITEMS);
            assert_eq!(state.queued_bytes, MAX_DRAIN_QUEUE_ITEMS + 64);
        }
        controller.reset();

        controller.finish();
        let big = "a".repeat(MAX_DRAIN_QUEUE_BYTES + 64);
        controller.push(big);
        controller.push("overflow");
        {
            let state = controller.lock_state();
            assert!(state.items.len() <= MAX_DRAIN_QUEUE_ITEMS);
            assert_eq!(state.queued_bytes, MAX_DRAIN_QUEUE_BYTES);
        }

        let sentinel = controller.drain();
        assert!(sentinel.finished);
        assert_eq!(sentinel.chunks, Vec::<String>::new());

        let trailing = controller.drain();
        let drained_bytes: usize = trailing.chunks.iter().map(String::len).sum();
        assert_eq!(drained_bytes, MAX_DRAIN_QUEUE_BYTES);
        assert!(trailing.chunks.iter().all(|chunk| chunk != "overflow"));
    }

    #[tokio::test]
    async fn sentinel_queued_behind_work_yields_then_returns_to_the_drain() {
        let controller =
            StreamDrainController::with_poll_interval(STREAM_DRAIN_POLL_INTERVAL * 10_000);
        controller.push("first");
        controller.finish();

        let mut tick = std::pin::pin!(controller.wait_for_tick());
        assert!(matches!(
            futures_util::poll!(tick.as_mut()),
            std::task::Poll::Pending
        ));
        assert!(matches!(
            futures_util::poll!(tick.as_mut()),
            std::task::Poll::Ready(())
        ));

        let batch = controller.drain();
        assert_eq!(batch.chunks, vec!["first".to_owned()]);
        assert!(batch.finished);
    }

    #[tokio::test]
    async fn a_stale_done_flag_without_a_sentinel_waits_instead_of_spinning() {
        let controller =
            StreamDrainController::with_poll_interval(STREAM_DRAIN_POLL_INTERVAL * 10_000);
        controller.lock_state().done_queued = true;

        let mut tick = std::pin::pin!(controller.wait_for_tick());
        assert!(matches!(
            futures_util::poll!(tick.as_mut()),
            std::task::Poll::Pending
        ));
        assert!(matches!(
            futures_util::poll!(tick.as_mut()),
            std::task::Poll::Pending
        ));
    }

    #[tokio::test]
    async fn reset_clears_reused_turn_state_and_wake() {
        let controller =
            StreamDrainController::with_poll_interval(STREAM_DRAIN_POLL_INTERVAL * 10_000);
        controller.push("old");
        controller.finish();
        controller.reset();

        let batch = controller.drain();
        assert_eq!(batch.chunks, Vec::<String>::new());
        assert!(!batch.finished);

        {
            let mut idle = std::pin::pin!(controller.wait_for_tick());
            assert!(matches!(
                futures_util::poll!(idle.as_mut()),
                std::task::Poll::Pending
            ));
        }

        controller.push("new");
        controller.finish();
        let batch = controller.drain();
        assert_eq!(batch.chunks, vec!["new".to_owned()]);
        assert!(batch.finished);
    }
}
