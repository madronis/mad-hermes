//! Reply-anchor replay budgets and reconnect-safe manual compression.
//!
//! Compaction restores a closing answer without spending the savings it just
//! made. A manual compression also belongs to its session rather than to the
//! requesting connection: disconnecting during summarization leaves the work
//! running, and an exact retry joins it or replays its committed receipt.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::time::Duration;

/// A transcript role carried to the conversation endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptRole {
    /// A user-authored message, including a compacted summary.
    User,
    /// An assistant-authored message, optionally carrying tool calls.
    Assistant,
    /// The result of one previously declared tool call.
    Tool,
}

/// One function invocation attached to an assistant message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptToolCall {
    /// Provider-unique invocation identifier.
    pub id: String,
    /// Function name.
    pub name: String,
    /// Serialized function arguments.
    pub arguments: String,
}

impl TranscriptToolCall {
    /// Construct a tool call from its wire fields.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }
}

/// One provider-bound transcript message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptMessage {
    /// Message role.
    pub role: TranscriptRole,
    /// Text content, empty when a message only declares tool calls.
    pub content: String,
    /// Calls declared by an assistant message.
    pub tool_calls: Vec<TranscriptToolCall>,
    /// Invocation answered by a tool message.
    pub tool_call_id: Option<String>,
}

impl TranscriptMessage {
    /// Construct a user or assistant text message.
    #[must_use]
    pub fn new(role: TranscriptRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// Attach tool calls to an assistant message.
    #[must_use]
    pub fn with_tool_calls(mut self, tool_calls: Vec<TranscriptToolCall>) -> Self {
        self.tool_calls = tool_calls;
        self
    }

    /// Construct the result associated with one tool call.
    #[must_use]
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: TranscriptRole::Tool,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

/// Estimate provider tokens with stable per-message overhead and four bytes
/// per content token. Saturating arithmetic keeps adversarial lengths bounded.
#[must_use]
pub fn estimate_transcript_tokens(messages: &[TranscriptMessage]) -> usize {
    messages.iter().fold(0_usize, |total, message| {
        let content = message.content.len().saturating_add(3) / 4;
        let call_id = message
            .tool_call_id
            .as_ref()
            .map_or(0, |id| id.len().saturating_add(3) / 4);
        let calls = message.tool_calls.iter().fold(0_usize, |sum, call| {
            let fields = call
                .id
                .len()
                .saturating_add(call.name.len())
                .saturating_add(call.arguments.len());
            sum.saturating_add(fields.saturating_add(3) / 4)
                .saturating_add(2)
        });
        total
            .saturating_add(4)
            .saturating_add(content)
            .saturating_add(call_id)
            .saturating_add(calls)
    })
}

/// Check role alternation and tool-call pairing on provider-bound messages.
#[must_use]
pub fn transcript_wire_is_valid(messages: &[TranscriptMessage]) -> bool {
    let mut pending = BTreeSet::new();
    let mut previous_role = None;
    for message in messages {
        if message.role != TranscriptRole::Tool && !pending.is_empty() {
            return false;
        }
        match message.role {
            TranscriptRole::Tool => {
                let Some(id) = message.tool_call_id.as_deref() else {
                    return false;
                };
                if !pending.remove(id) {
                    return false;
                }
            }
            TranscriptRole::Assistant => {
                if previous_role == Some(TranscriptRole::Assistant) {
                    return false;
                }
                for call in &message.tool_calls {
                    if call.id.is_empty() || !pending.insert(call.id.as_str()) {
                        return false;
                    }
                }
            }
            TranscriptRole::User => {}
        }
        previous_role = Some(message.role);
    }
    pending.is_empty()
}

/// Compacted transcript plus only the rows restored by the reply-anchor guard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchoredCompaction {
    /// Complete compacted transcript after guarded replay.
    pub messages: Vec<TranscriptMessage>,
    /// Newly restored rows, in their original order.
    pub added: Vec<TranscriptMessage>,
    /// Tokens removed by the compaction engine before guarded replay.
    pub saved_tokens: usize,
    /// Maximum replay cost, including the closing answer when it fits.
    pub replay_budget: usize,
}

fn unchanged_compaction(
    messages: Vec<TranscriptMessage>,
    saved_tokens: usize,
) -> AnchoredCompaction {
    AnchoredCompaction {
        messages,
        added: Vec::new(),
        saved_tokens,
        replay_budget: saved_tokens / 2,
    }
}

fn previous_turn_groups(messages: &[TranscriptMessage]) -> Vec<Vec<TranscriptMessage>> {
    let mut groups = Vec::new();
    let mut current = Vec::new();
    for message in messages {
        if message.role == TranscriptRole::Assistant && !current.is_empty() {
            groups.push(std::mem::take(&mut current));
        }
        current.push(message.clone());
    }
    if !current.is_empty() {
        groups.push(current);
    }
    groups
}

/// Restore the last non-empty assistant answer before the current request.
///
/// The answer is exempt when it alone exceeds the replay budget. Any preceding
/// context is restored as a contiguous suffix of whole tool groups, and only
/// while the full restored set remains within half of the engine's savings.
#[must_use]
pub fn ensure_compaction_keeps_reply_anchor(
    original: &[TranscriptMessage],
    compacted: &[TranscriptMessage],
) -> AnchoredCompaction {
    let saved_tokens =
        estimate_transcript_tokens(original).saturating_sub(estimate_transcript_tokens(compacted));
    let Some(anchor_index) = original.iter().rposition(|message| {
        message.role == TranscriptRole::Assistant && !message.content.trim().is_empty()
    }) else {
        return unchanged_compaction(compacted.to_vec(), saved_tokens);
    };
    let Some(anchor) = original.get(anchor_index) else {
        return unchanged_compaction(compacted.to_vec(), saved_tokens);
    };
    if compacted.iter().any(|message| {
        message.role == TranscriptRole::Assistant && message.content == anchor.content
    }) {
        return unchanged_compaction(compacted.to_vec(), saved_tokens);
    }

    let replay_budget = saved_tokens / 2;
    let previous_user = original
        .get(..anchor_index)
        .and_then(|prefix| {
            prefix
                .iter()
                .rposition(|message| message.role == TranscriptRole::User)
        })
        .map_or(0, |index| index.saturating_add(1));
    let context = original.get(previous_user..anchor_index).unwrap_or(&[]);
    let groups = previous_turn_groups(context);
    let mut first_selected = groups.len();
    let mut replay_cost = estimate_transcript_tokens(std::slice::from_ref(anchor));
    for index in (0..groups.len()).rev() {
        let Some(group) = groups.get(index) else {
            continue;
        };
        let Some(next_cost) = replay_cost.checked_add(estimate_transcript_tokens(group)) else {
            break;
        };
        if next_cost > replay_budget {
            break;
        }
        replay_cost = next_cost;
        first_selected = index;
    }

    let mut added: Vec<_> = groups.into_iter().skip(first_selected).flatten().collect();
    added.push(anchor.clone());
    let follow_up = original
        .get(anchor_index.saturating_add(1)..)
        .and_then(|tail| {
            tail.iter()
                .find(|message| message.role == TranscriptRole::User)
        });
    let insertion = follow_up.map_or(compacted.len(), |follow_up| {
        compacted
            .iter()
            .position(|message| {
                message.role == TranscriptRole::User && message.content == follow_up.content
            })
            .unwrap_or(compacted.len())
    });
    let mut messages = compacted.to_vec();
    messages.splice(insertion..insertion, added.iter().cloned());
    AnchoredCompaction {
        messages,
        added,
        saved_tokens,
        replay_budget,
    }
}

/// Manual compression request identified for exact retry handling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManualCompressionRequest {
    /// Session whose transcript will be replaced on commit.
    pub session_id: String,
    /// Idempotency key supplied by the requester.
    pub request_id: String,
    /// Session revision observed before summarization started.
    pub expected_revision: u64,
}

impl ManualCompressionRequest {
    /// Construct a compression request.
    #[must_use]
    pub fn new(
        session_id: impl Into<String>,
        request_id: impl Into<String>,
        expected_revision: u64,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            request_id: request_id.into(),
            expected_revision,
        }
    }
}

/// Stable result of one committed manual compression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManualCompressionReceipt {
    /// Operation name carried by mutation receipts.
    pub operation: String,
    /// Idempotency key of the accepted request.
    pub request_id: String,
    /// Source session identifier.
    pub session_id: String,
    /// Session containing the compacted transcript.
    pub target_session_id: String,
    /// Revision produced by the commit.
    pub revision: u64,
}

/// Admission result for a manual compression request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManualCompressionStart {
    /// A fresh summary call started; no transcript mutation is visible yet.
    Started,
    /// An exact retry joined the running summary and must wait for its result.
    Joined,
    /// A compression with this request already committed; replay its receipt.
    Replayed(ManualCompressionReceipt),
}

/// Rejected compression admission or completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManualCompressionError {
    /// The request names another session.
    WrongSession,
    /// A request identifier was reused with different request fields.
    RequestConflict,
    /// The expected revision no longer matches the session.
    RevisionConflict {
        /// Revision supplied by the requester.
        expected: u64,
        /// Current committed revision.
        actual: u64,
    },
    /// A different compression request is still summarizing.
    SummaryInProgress,
    /// No matching in-flight summary can be completed.
    NoPendingSummary,
    /// A revision or event sequence cannot be advanced.
    ArithmeticOverflow,
}

#[derive(Debug, Clone)]
struct PendingCompression {
    request: ManualCompressionRequest,
    prepared_messages: Vec<TranscriptMessage>,
    before_messages: usize,
    before_tokens: usize,
    after_tokens: usize,
    started: Duration,
}

/// One committed session update available to live and replaying subscribers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressionSessionUpdated {
    /// Monotonically increasing session event sequence.
    pub sequence: u64,
    /// Receipt carried as the update payload.
    pub receipt: ManualCompressionReceipt,
}

/// Event replay from a pre-compression cursor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressionEventReplay {
    /// Whether the client needs a fresh snapshot instead of this event suffix.
    pub snapshot_required: bool,
    /// Updates after the requested sequence, in commit order.
    pub events: Vec<CompressionSessionUpdated>,
}

/// Read-only session state returned on reconnect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressionSessionView<'a> {
    /// Last committed revision.
    pub revision: u64,
    /// Last committed event sequence.
    pub last_sequence: u64,
    /// Current uncorrupted transcript.
    pub messages: &'a [TranscriptMessage],
}

/// Receipt, event, and single completion log emitted by a clean commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManualCompressionCommit {
    /// Stable mutation receipt.
    pub receipt: ManualCompressionReceipt,
    /// Live and replayable session update.
    pub update: CompressionSessionUpdated,
    /// Message count before compression committed.
    pub before_messages: usize,
    /// Message count after compression committed.
    pub after_messages: usize,
    /// Estimated token count before compression committed.
    pub before_tokens: usize,
    /// Estimated token count after compression committed.
    pub after_tokens: usize,
    /// One operational completion line matching upstream format.
    pub log: String,
}

/// Pure state machine for a reconnect-safe manual `/compress` mutation.
#[derive(Debug, Clone)]
pub struct ManualCompressionSession {
    session_id: String,
    revision: u64,
    last_sequence: u64,
    messages: Vec<TranscriptMessage>,
    pending: Option<PendingCompression>,
    committed: Option<(ManualCompressionRequest, ManualCompressionReceipt)>,
    updates: Vec<CompressionSessionUpdated>,
    completion_logs: Vec<String>,
    summary_calls: usize,
    requester_attached: bool,
}

impl ManualCompressionSession {
    /// Construct a session at revision zero with its current transcript.
    #[must_use]
    pub fn new(session_id: impl Into<String>, messages: Vec<TranscriptMessage>) -> Self {
        Self {
            session_id: session_id.into(),
            revision: 0,
            last_sequence: 0,
            messages,
            pending: None,
            committed: None,
            updates: Vec::new(),
            completion_logs: Vec::new(),
            summary_calls: 0,
            requester_attached: true,
        }
    }

    /// Start or join a summary without changing the visible transcript.
    pub fn begin(
        &mut self,
        request: &ManualCompressionRequest,
        prepared_messages: &[TranscriptMessage],
        now: Duration,
    ) -> Result<ManualCompressionStart, ManualCompressionError> {
        if request.session_id != self.session_id {
            return Err(ManualCompressionError::WrongSession);
        }
        if let Some((committed_request, receipt)) = &self.committed {
            if committed_request == request {
                self.requester_attached = true;
                return Ok(ManualCompressionStart::Replayed(receipt.clone()));
            }
            if committed_request.request_id == request.request_id {
                return Err(ManualCompressionError::RequestConflict);
            }
        }
        if let Some(pending) = &self.pending {
            if pending.request == *request {
                self.requester_attached = true;
                return Ok(ManualCompressionStart::Joined);
            }
            if pending.request.request_id == request.request_id {
                return Err(ManualCompressionError::RequestConflict);
            }
            return Err(ManualCompressionError::SummaryInProgress);
        }
        if request.expected_revision != self.revision {
            return Err(ManualCompressionError::RevisionConflict {
                expected: request.expected_revision,
                actual: self.revision,
            });
        }
        self.pending = Some(PendingCompression {
            request: request.clone(),
            prepared_messages: prepared_messages.to_vec(),
            before_messages: self.messages.len(),
            before_tokens: estimate_transcript_tokens(&self.messages),
            after_tokens: estimate_transcript_tokens(prepared_messages),
            started: now,
        });
        self.summary_calls = self.summary_calls.saturating_add(1);
        self.requester_attached = true;
        Ok(ManualCompressionStart::Started)
    }

    /// Mark the requesting connection as dropped without cancelling its work.
    pub fn disconnect_requester(&mut self, request_id: &str) {
        if self
            .pending
            .as_ref()
            .is_some_and(|pending| pending.request.request_id == request_id)
        {
            self.requester_attached = false;
        }
    }

    /// Attach a replacement connection to the same session.
    pub fn reconnect_requester(&mut self) {
        self.requester_attached = true;
    }

    /// Finish the matching summary and atomically publish transcript, receipt,
    /// event, and completion log. A dropped requester has no effect here.
    pub fn finish(
        &mut self,
        request_id: &str,
        now: Duration,
    ) -> Result<ManualCompressionCommit, ManualCompressionError> {
        if self
            .pending
            .as_ref()
            .is_none_or(|pending| pending.request.request_id != request_id)
        {
            return Err(ManualCompressionError::NoPendingSummary);
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(ManualCompressionError::ArithmeticOverflow)?;
        let sequence = self
            .last_sequence
            .checked_add(1)
            .ok_or(ManualCompressionError::ArithmeticOverflow)?;
        let Some(pending) = self.pending.take() else {
            return Err(ManualCompressionError::NoPendingSummary);
        };
        let receipt = ManualCompressionReceipt {
            operation: "compress".to_owned(),
            request_id: pending.request.request_id.clone(),
            session_id: self.session_id.clone(),
            target_session_id: self.session_id.clone(),
            revision,
        };
        let after_messages = pending.prepared_messages.len();
        let elapsed = now.saturating_sub(pending.started);
        let log = format!(
            "context compression done: session={} target={} revision={} messages={} in {:.1}s",
            self.session_id,
            receipt.target_session_id,
            revision,
            after_messages,
            elapsed.as_secs_f64(),
        );
        let update = CompressionSessionUpdated {
            sequence,
            receipt: receipt.clone(),
        };
        self.messages = pending.prepared_messages;
        self.revision = revision;
        self.last_sequence = sequence;
        self.committed = Some((pending.request, receipt.clone()));
        self.updates.push(update.clone());
        self.completion_logs.push(log.clone());
        Ok(ManualCompressionCommit {
            receipt,
            update,
            before_messages: pending.before_messages,
            after_messages,
            before_tokens: pending.before_tokens,
            after_tokens: pending.after_tokens,
            log,
        })
    }

    /// Read current session state after a reconnect.
    #[must_use]
    pub fn resume(&self) -> CompressionSessionView<'_> {
        CompressionSessionView {
            revision: self.revision,
            last_sequence: self.last_sequence,
            messages: &self.messages,
        }
    }

    /// Replay committed updates after a cursor without requiring a snapshot.
    #[must_use]
    pub fn events_since(&self, last_sequence: u64) -> CompressionEventReplay {
        CompressionEventReplay {
            snapshot_required: false,
            events: self
                .updates
                .iter()
                .filter(|update| update.sequence > last_sequence)
                .cloned()
                .collect(),
        }
    }

    /// Number of fresh summary calls started, excluding joined and replayed retries.
    #[must_use]
    pub fn summary_calls(&self) -> usize {
        self.summary_calls
    }

    /// Completion lines emitted by clean, non-replayed commits.
    #[must_use]
    pub fn completion_logs(&self) -> &[String] {
        &self.completion_logs
    }

    /// Whether a requester is currently attached; summary progress is independent.
    #[must_use]
    pub fn requester_is_attached(&self) -> bool {
        self.requester_attached
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLOSER: &str = "All batches handled. Report complete.";
    const FOLLOW_UP: &str = "Now sweep for leftovers.";

    fn transcript_round(call_id: &str, text: String, payload: String) -> [TranscriptMessage; 2] {
        let call = TranscriptToolCall::new(
            call_id,
            "memory_delete",
            format!("{{\"id\":\"{call_id}\"}}"),
        );
        [
            TranscriptMessage::new(TranscriptRole::Assistant, text).with_tool_calls(vec![call]),
            TranscriptMessage::tool_result(call_id, payload),
        ]
    }

    fn transcript(
        rounds: &[(bool, usize)],
        mid_turn: bool,
    ) -> (Vec<TranscriptMessage>, Vec<TranscriptMessage>) {
        let mut original = vec![
            TranscriptMessage::new(TranscriptRole::User, "Old task: tidy up."),
            TranscriptMessage::new(TranscriptRole::Assistant, "Tidied."),
            TranscriptMessage::new(TranscriptRole::User, "Delete stale record batches."),
        ];
        for (index, (has_text, size)) in rounds.iter().copied().enumerate() {
            let text = if has_text {
                format!("Deleting batch {index}.")
            } else {
                String::new()
            };
            original.extend(transcript_round(
                &format!("prev_{index}"),
                text,
                format!("batch {index} {}", "u".repeat(size)),
            ));
        }
        original.push(TranscriptMessage::new(TranscriptRole::Assistant, CLOSER));
        original.push(TranscriptMessage::new(TranscriptRole::User, FOLLOW_UP));
        let current = if mid_turn {
            transcript_round("cur_0", String::new(), "leftover scan: none".to_owned()).to_vec()
        } else {
            Vec::new()
        };
        original.extend(current.iter().cloned());
        let mut compacted = vec![
            TranscriptMessage::new(TranscriptRole::User, "Summary: deleted batches."),
            TranscriptMessage::new(TranscriptRole::User, FOLLOW_UP),
        ];
        compacted.extend(current);
        (original, compacted)
    }

    fn next_byte(state: &mut u8) -> u8 {
        *state = state.wrapping_mul(167).wrapping_add(13);
        *state
    }

    fn generated_rounds(
        seed: u8,
        max_rounds: usize,
        min_size: usize,
        max_size: usize,
        always_text: bool,
    ) -> Vec<(bool, usize)> {
        let mut state = seed;
        let count = 1 + usize::from(next_byte(&mut state)) % max_rounds;
        (0..count)
            .map(|_| {
                let flags = next_byte(&mut state);
                let size =
                    min_size + usize::from(next_byte(&mut state)) % (max_size - min_size + 1);
                (always_text || flags & 1 == 0, size)
            })
            .collect()
    }

    #[test]
    fn replay_budget_and_anchor_coherence_hold_for_deterministic_combinations() {
        for seed in 0_u8..150 {
            let rounds = generated_rounds(seed, 24, 50, 8_000, false);
            for mid_turn in [false, true] {
                let (original, compacted) = transcript(&rounds, mid_turn);
                let output = ensure_compaction_keeps_reply_anchor(&original, &compacted);
                let closer_cost = estimate_transcript_tokens(&[TranscriptMessage::new(
                    TranscriptRole::Assistant,
                    CLOSER,
                )]);
                let spent = estimate_transcript_tokens(&output.added);
                assert!(
                    spent <= (output.saved_tokens / 2).max(closer_cost),
                    "seed={seed} mid_turn={mid_turn} spent={spent} saved={} added={:?}",
                    output.saved_tokens,
                    output.added,
                );
                assert_eq!(
                    output
                        .messages
                        .iter()
                        .filter(|message| message.content == CLOSER)
                        .count(),
                    1,
                );
                assert_eq!(
                    output
                        .messages
                        .iter()
                        .filter(|message| message.content == FOLLOW_UP)
                        .count(),
                    1,
                );
                assert!(
                    transcript_wire_is_valid(&output.messages),
                    "seed={seed} mid_turn={mid_turn}: {:?}",
                    output.messages,
                );
            }
        }
    }

    #[test]
    fn a_small_previous_turn_is_restored_whole() {
        for seed in 0_u8..80 {
            let rounds = generated_rounds(seed, 4, 10, 40, true);
            for mid_turn in [false, true] {
                let (mut original, compacted) = transcript(&rounds, mid_turn);
                original.insert(
                    0,
                    TranscriptMessage::new(TranscriptRole::User, "x".repeat(40_000)),
                );
                let output = ensure_compaction_keeps_reply_anchor(&original, &compacted);
                let restored: Vec<_> = output
                    .messages
                    .iter()
                    .filter(|message| message.role == TranscriptRole::Tool)
                    .filter_map(|message| message.tool_call_id.as_deref())
                    .filter(|id| id.starts_with("prev_"))
                    .collect();
                let expected: Vec<_> = (0..rounds.len())
                    .map(|index| format!("prev_{index}"))
                    .collect();
                assert_eq!(
                    restored,
                    expected.iter().map(String::as_str).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn twenty_round_mid_turn_replay_preserves_most_compaction_savings() {
        let rounds = vec![(true, 6_000); 20];
        for mid_turn in [false, true] {
            let (original, compacted) = transcript(&rounds, mid_turn);
            let before = estimate_transcript_tokens(&original);
            let output = ensure_compaction_keeps_reply_anchor(&original, &compacted);
            let after = estimate_transcript_tokens(&output.messages);
            assert!(after < before / 2, "before={before} after={after}");
            assert!(output.added.len() < 39);
            let closer = output
                .messages
                .iter()
                .position(|message| message.content == CLOSER);
            assert!(closer.is_some_and(|index| {
                output
                    .messages
                    .get(index.saturating_add(1))
                    .is_some_and(|message| message.content == FOLLOW_UP)
            }));
        }
    }

    fn compression_fixture() -> (
        ManualCompressionSession,
        ManualCompressionRequest,
        Vec<TranscriptMessage>,
    ) {
        let history: Vec<_> = (0..6)
            .flat_map(|index| {
                [
                    TranscriptMessage::new(TranscriptRole::User, format!("history {index}")),
                    TranscriptMessage::new(TranscriptRole::Assistant, format!("answer {index}")),
                ]
            })
            .collect();
        let prepared = vec![
            TranscriptMessage::new(TranscriptRole::User, "Summary: history is compacted."),
            TranscriptMessage::new(TranscriptRole::User, FOLLOW_UP),
            TranscriptMessage::new(TranscriptRole::Assistant, CLOSER),
        ];
        let session = ManualCompressionSession::new("session-reconnect", history);
        let request = ManualCompressionRequest::new("session-reconnect", "compress-1", 0);
        (session, request, prepared)
    }

    fn run_reconnect_schedule(early_retry: bool) {
        let (mut session, request, prepared) = compression_fixture();
        let before_messages = session.resume().messages.len();
        let before_tokens = estimate_transcript_tokens(session.resume().messages);
        assert_eq!(
            session.begin(&request, &prepared, Duration::from_secs(10)),
            Ok(ManualCompressionStart::Started)
        );
        session.disconnect_requester(&request.request_id);
        assert!(!session.requester_is_attached());
        assert_eq!(session.resume().revision, request.expected_revision);
        assert_eq!(session.resume().messages.len(), before_messages);
        assert_eq!(session.events_since(0).events, Vec::new());
        assert_eq!(session.completion_logs(), Vec::<String>::new());

        session.reconnect_requester();
        if early_retry {
            assert_eq!(
                session.begin(&request, &prepared, Duration::from_secs(11)),
                Ok(ManualCompressionStart::Joined)
            );
            assert_eq!(session.summary_calls(), 1);
            assert_eq!(session.events_since(0).events, Vec::new());
        }
        let commit = match session.finish(&request.request_id, Duration::from_millis(12_500)) {
            Ok(commit) => commit,
            Err(error) => panic!("compression commit failed: {error:?}"),
        };
        assert_eq!(commit.receipt.operation, "compress");
        assert_eq!(commit.receipt.revision, request.expected_revision + 1);
        assert_eq!(commit.receipt.target_session_id, request.session_id);
        assert_eq!(session.resume().revision, commit.receipt.revision);
        assert_eq!(session.resume().messages, prepared);
        assert_eq!(session.summary_calls(), 1);

        let replay = session.events_since(0);
        assert!(!replay.snapshot_required);
        assert_eq!(replay.events, vec![commit.update]);
        match session.begin(&request, &prepared, Duration::from_secs(13)) {
            Ok(ManualCompressionStart::Replayed(receipt)) => {
                assert_eq!(receipt, commit.receipt);
            }
            other => panic!("exact retry did not replay the receipt: {other:?}"),
        }
        assert_eq!(session.resume().messages, prepared);
        assert_eq!(session.summary_calls(), 1);
        assert_eq!(session.completion_logs(), std::slice::from_ref(&commit.log));
        assert_eq!(
            commit.log,
            format!(
                "context compression done: session=session-reconnect target=session-reconnect revision=1 messages={} in 2.5s",
                prepared.len(),
            )
        );
        assert_eq!(commit.before_messages, before_messages);
        assert_eq!(commit.after_messages, prepared.len());
        assert_eq!(commit.before_tokens, before_tokens);
        assert_eq!(commit.after_tokens, estimate_transcript_tokens(&prepared));
    }

    #[test]
    fn requester_drop_reconnects_before_summary_release() {
        run_reconnect_schedule(false);
    }

    #[test]
    fn exact_retry_joins_before_summary_release_then_replays_silently() {
        run_reconnect_schedule(true);
    }
}
