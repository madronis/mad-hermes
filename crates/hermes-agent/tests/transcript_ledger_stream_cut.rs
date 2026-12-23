#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Transcript-ledger bookkeeping for a reply cut mid-stream.
//!
//! A streamed reply can be cut mid-stream: it delivers partial text to the
//! session, the stream then breaks, and the reply is continued by a second
//! request. The transcript ledger must keep both sides of that split honest:
//!
//! * the cut reply is one request the transport served — it delivered output,
//!   so it counts as a call — yet its usage never arrived, so it books as a
//!   call with no tokens: nothing is fabricated for usage that was never
//!   reported. An empty interruption-classified row records the cut without
//!   storing partial reply text, and the continuation replays the same prefix;
//! * the continuation's served usage reaches the durable session ledger
//!   exactly once: no drop, and no double count of the cut reply;
//! * a request that fails before any output (a scripted 500, a hang) counts
//!   for nothing: no tokens, no partial output, and no interruption row.
//!
//! Ports the usage rule of the upstream end-to-end transcript-ledger suite
//! (`tests/e2e/core/history/test_transcript_ledger.py`): the durable session
//! usage equals what the provider served for answered requests, where a reply
//! cut mid-stream counts as a call.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use hermes_agent::{AIAgent, AgentConfig, AllowAllApprovalHandler};
use hermes_core::{
    AgentEvent, HermesConfig, HermesError, HermesHome, HermesResult,
    INTERRUPTED_STREAM_DISPLAY_KIND, Message, Role, SecretScope, TerminalBackendKind, TokenUsage,
    ToolCall,
};
use hermes_providers::types::{ChatRequest, ChatResponse, ChunkSender, LlmProvider, StreamChunk};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{BackgroundProcessRegistry, ExecOutput, ExecRequest, TerminalBackend};
use hermes_tools::registry::ToolRegistry;
use tempfile::{TempDir, tempdir};
use tokio::sync::{mpsc, watch};

/// Usage a served reply reports to the ledger.
fn served_usage() -> TokenUsage {
    TokenUsage {
        input_tokens: 9,
        output_tokens: 2,
        cache_read_tokens: 3,
        ..TokenUsage::default()
    }
}

/// What the scripted transport does with one completion request.
#[derive(Debug, Clone)]
enum ScriptedStep {
    /// Stream partial reply text, then break the stream mid-reply.
    CutMidStream {
        /// Text deltas delivered before the stream breaks.
        deltas: Vec<&'static str>,
    },
    /// Fail before any reply output arrives (a scripted 500 or a hang).
    FailBeforeOutput,
    /// Emit an empty incremental call fragment, then fail the request.
    FailAfterEmptyToolCallDelta,
    /// Answer with a completed reply and the usage it reports.
    Served {
        /// Final assistant reply text.
        content: &'static str,
        /// Usage reported for the served reply.
        usage: TokenUsage,
    },
    /// Answer with one call to execute and the usage reported for this step.
    ServedWithToolCall {
        /// Call to execute before requesting the next completion.
        call: ToolCall,
        /// Usage reported for the completed step.
        usage: TokenUsage,
    },
}

/// One request the scripted transport handled, as the provider side sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedCall {
    /// Transcript supplied with this request.
    request_messages: Vec<Message>,
    /// Text deltas delivered to the session before the request ended.
    delivered_deltas: usize,
    /// Usage the transport reported for the reply, when it answered.
    served_usage: Option<TokenUsage>,
}

/// Scripted transport that replays fixed steps and records every request.
#[derive(Debug, Default)]
struct LedgerScriptProvider {
    steps: Mutex<VecDeque<ScriptedStep>>,
    calls: Mutex<Vec<RecordedCall>>,
}

impl LedgerScriptProvider {
    /// Create a transport that replays `steps` in order.
    fn new(steps: Vec<ScriptedStep>) -> Self {
        Self {
            steps: Mutex::new(VecDeque::from(steps)),
            calls: Mutex::new(Vec::new()),
        }
    }

    /// Return every handled request so far, in completion order.
    fn recorded_calls(&self) -> Vec<RecordedCall> {
        match self.calls.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn next_step(&self) -> Option<ScriptedStep> {
        match self.steps.lock() {
            Ok(mut guard) => guard.pop_front(),
            Err(poisoned) => poisoned.into_inner().pop_front(),
        }
    }

    fn record(
        &self,
        request: &ChatRequest,
        delivered_deltas: usize,
        served_usage: Option<TokenUsage>,
    ) {
        let call = RecordedCall {
            request_messages: request.messages.clone(),
            delivered_deltas,
            served_usage,
        };
        match self.calls.lock() {
            Ok(mut guard) => guard.push(call),
            Err(poisoned) => poisoned.into_inner().push(call),
        }
    }

    async fn run_step(
        &self,
        request: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        match self.next_step() {
            Some(ScriptedStep::CutMidStream { deltas }) => {
                let delivered = deltas.len();
                if let Some(sender) = stream_tx.as_ref() {
                    for delta in deltas {
                        let _ = sender.send(StreamChunk::TextDelta(delta.to_owned())).await;
                    }
                }
                self.record(request, delivered, None);
                Err(HermesError::Provider(
                    "stream connection dropped mid-reply".to_owned(),
                ))
            }
            Some(ScriptedStep::FailBeforeOutput) => {
                self.record(request, 0, None);
                Err(HermesError::Provider(
                    "HTTP 500: provider failed before any reply output".to_owned(),
                ))
            }
            Some(ScriptedStep::FailAfterEmptyToolCallDelta) => {
                if let Some(sender) = stream_tx.as_ref() {
                    let _ = sender
                        .send(StreamChunk::ToolCallDelta {
                            index: 0,
                            id: None,
                            name: None,
                            arguments_delta: String::new(),
                        })
                        .await;
                }
                self.record(request, 0, None);
                Err(HermesError::Provider(
                    "stream connection dropped after an empty fragment".to_owned(),
                ))
            }
            Some(ScriptedStep::Served { content, usage }) => {
                self.record(request, 0, Some(usage));
                Ok(ChatResponse {
                    message: Message::assistant(content, None, Vec::new()),
                    usage,
                    finish_reason: "stop".to_owned(),
                    model: "ledger-script-model".to_owned(),
                })
            }
            Some(ScriptedStep::ServedWithToolCall { call, usage }) => {
                self.record(request, 0, Some(usage));
                Ok(ChatResponse {
                    message: Message::assistant("", None, vec![call]),
                    usage,
                    finish_reason: "tool_calls".to_owned(),
                    model: "ledger-script-model".to_owned(),
                })
            }
            None => Err(HermesError::Protocol(
                "ledger script ran out of steps".to_owned(),
            )),
        }
    }
}

#[async_trait::async_trait]
impl LlmProvider for LedgerScriptProvider {
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "ledger-script-test"
    }

    async fn complete(
        &self,
        request: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.run_step(request, stream_tx).await
    }
}

/// Local no-op terminal backend for deterministic harnesses.
struct NullTerminal;

#[async_trait::async_trait]
impl TerminalBackend for NullTerminal {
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

/// An agent bound to a scripted transport and an inspectable store.
struct LedgerHarness {
    agent: AIAgent,
    store: Arc<StateStore>,
    provider: Arc<LedgerScriptProvider>,
    _dir: TempDir,
}

fn ledger_harness(steps: Vec<ScriptedStep>) -> LedgerHarness {
    let dir = tempdir().unwrap();
    let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
    home.ensure_layout().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let store = Arc::new(StateStore::open_in_memory().unwrap());
    let provider = Arc::new(LedgerScriptProvider::new(steps));
    let provider_clone = Arc::clone(&provider);
    let provider_dyn: Arc<dyn LlmProvider> = provider_clone;
    let skills = Arc::new(SkillManager::new(&home, Vec::new()));
    let background = Arc::new(BackgroundProcessRegistry::new(&workspace));
    let agent = AIAgent::new(
        AgentConfig {
            config: HermesConfig::default(),
            context_window: 32_768,
            workspace_root: workspace,
            home,
        },
        provider_dyn,
        Arc::new(ToolRegistry::new()),
        Arc::clone(&store),
        skills,
        Arc::new(SecretScope::in_memory()),
        Arc::new(AllowAllApprovalHandler),
        Arc::new(NullTerminal),
        background,
        Vec::new(),
    )
    .unwrap();
    LedgerHarness {
        agent,
        store,
        provider,
        _dir: dir,
    }
}

/// Collect every text delta already delivered to the session's live events.
///
/// All emissions happen before `run_turn` resolves, so draining with
/// `try_recv` is deterministic.
fn drain_deltas(events: &mut mpsc::Receiver<AgentEvent>) -> Vec<String> {
    let mut deltas = Vec::new();
    while let Ok(event) = events.try_recv() {
        if let AgentEvent::TextDelta { delta } = event {
            deltas.push(delta);
        }
    }
    deltas
}

fn interrupted_stream_count(messages: &[Message]) -> usize {
    messages
        .iter()
        .filter(|message| message.display_kind.as_deref() == Some(INTERRUPTED_STREAM_DISPLAY_KIND))
        .count()
}

#[tokio::test]
async fn reply_cut_mid_stream_is_counted_as_a_call_with_no_tokens() {
    let steps = vec![
        ScriptedStep::CutMidStream {
            deltas: vec!["partial answer that never "],
        },
        ScriptedStep::Served {
            content: "the full answer after the continuation",
            usage: served_usage(),
        },
    ];
    let harness = ledger_harness(steps);
    let session = harness.agent.new_session("cut mid-stream", "cli").unwrap();
    let mut events = harness.agent.subscribe_session(session.id.clone());

    let error = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Provider(_)), "{error}");

    // The cut reply counts on the provider side: the request was served far
    // enough to deliver partial output before the stream broke.
    let calls = harness.provider.recorded_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].delivered_deltas, 1);
    assert_eq!(calls[0].served_usage, None);
    assert_eq!(
        drain_deltas(&mut events),
        vec!["partial answer that never ".to_owned()]
    );

    // Its usage never arrived, so the durable ledger fabricates no tokens and
    // stores no partial reply text. An empty classified row records the cut.
    let stored = harness.store.get_session(&session.id).unwrap().unwrap();
    assert_eq!(stored.usage, TokenUsage::default());
    let messages = harness.store.load_messages(&session.id).unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0].role, Role::System);
    assert_eq!(messages[1].role, Role::User);
    assert_eq!(messages[2].role, Role::Assistant);
    assert_eq!(messages[2].content, "");
    assert_eq!(interrupted_stream_count(&messages), 1);

    // The reply is continued by a second request, and the ledger then holds
    // two calls where usage was reported for one: exactly the served usage,
    // with no double count of the cut reply. The marker stays out of the
    // request prefix even though it remains in durable storage.
    let outcome = harness
        .agent
        .run_turn(&session.id, "try again", watch::channel(false).1)
        .await
        .unwrap();
    assert_eq!(outcome.iterations, 1);
    let calls = harness.provider.recorded_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[1].request_messages.len(), 3);
    assert_eq!(interrupted_stream_count(&calls[1].request_messages), 0);
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.served_usage.is_some())
            .count(),
        1
    );
    let stored = harness.store.get_session(&session.id).unwrap().unwrap();
    assert_eq!(stored.usage, served_usage());
    let messages = harness.store.load_messages(&session.id).unwrap();
    assert_eq!(messages.len(), 5);
    assert_eq!(interrupted_stream_count(&messages), 1);
    assert_eq!(messages[4].role, Role::Assistant);
    assert_eq!(
        messages[4].content,
        "the full answer after the continuation"
    );
}

#[tokio::test]
async fn request_that_fails_before_any_output_counts_for_nothing() {
    let steps = vec![
        ScriptedStep::FailBeforeOutput,
        ScriptedStep::Served {
            content: "the answer after the failed request",
            usage: served_usage(),
        },
    ];
    let harness = ledger_harness(steps);
    let session = harness
        .agent
        .new_session("failed before output", "cli")
        .unwrap();
    let mut events = harness.agent.subscribe_session(session.id.clone());

    let error = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Provider(_)), "{error}");

    // A request that failed before any output counts for nothing: it
    // delivered no partial text and booked no tokens.
    let calls = harness.provider.recorded_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].delivered_deltas, 0);
    assert_eq!(calls[0].served_usage, None);
    assert_eq!(drain_deltas(&mut events).len(), 0);
    let stored = harness.store.get_session(&session.id).unwrap().unwrap();
    assert_eq!(stored.usage, TokenUsage::default());
    let messages = harness.store.load_messages(&session.id).unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, Role::System);
    assert_eq!(messages[1].role, Role::User);
    assert_eq!(interrupted_stream_count(&messages), 0);

    // The follow-up request books its own served usage, exactly once.
    harness
        .agent
        .run_turn(&session.id, "try again", watch::channel(false).1)
        .await
        .unwrap();
    let calls = harness.provider.recorded_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.served_usage.is_some())
            .count(),
        1
    );
    let stored = harness.store.get_session(&session.id).unwrap().unwrap();
    assert_eq!(stored.usage, served_usage());
    let messages = harness.store.load_messages(&session.id).unwrap();
    // No interrupted-stream marker was recorded on the pre-output failure, so
    // the retry merges into the pending user turn (`[System, User, Assistant]`).
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0].role, Role::System);
    assert_eq!(messages[1].role, Role::User);
    assert_eq!(messages[2].role, Role::Assistant);
    assert_eq!(interrupted_stream_count(&messages), 0);
}

#[tokio::test]
async fn late_stream_cut_preserves_the_completed_steps_usage() {
    let call = ToolCall {
        id: "ledger-call-1".to_owned(),
        name: "missing_tool".to_owned(),
        arguments: serde_json::json!({}),
    };
    let steps = vec![
        ScriptedStep::ServedWithToolCall {
            call,
            usage: served_usage(),
        },
        ScriptedStep::CutMidStream {
            deltas: vec!["late partial reply"],
        },
    ];
    let harness = ledger_harness(steps);
    let session = harness.agent.new_session("late stream cut", "cli").unwrap();

    let error = harness
        .agent
        .run_turn(&session.id, "run both steps", watch::channel(false).1)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Provider(_)), "{error}");

    let recorded = harness.provider.recorded_calls();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].served_usage, Some(served_usage()));
    assert_eq!(recorded[0].delivered_deltas, 0);
    assert_eq!(recorded[1].served_usage, None);
    assert_eq!(recorded[1].delivered_deltas, 1);
    assert_eq!(recorded[1].request_messages.len(), 4);
    assert_eq!(interrupted_stream_count(&recorded[1].request_messages), 0);

    let stored = harness.store.get_session(&session.id).unwrap().unwrap();
    assert_eq!(stored.usage, served_usage());
    let messages = harness.store.load_messages(&session.id).unwrap();
    assert_eq!(stored.message_count, messages.len());
    assert_eq!(messages.len(), 5);
    assert_eq!(messages[0].role, Role::System);
    assert_eq!(messages[1].role, Role::User);
    assert_eq!(messages[2].role, Role::Assistant);
    assert_eq!(messages[2].tool_calls.len(), 1);
    assert_eq!(messages[3].role, Role::Tool);
    assert_eq!(messages[4].role, Role::Assistant);
    assert_eq!(messages[4].content, "");
    assert_eq!(interrupted_stream_count(&messages), 1);
}

#[tokio::test]
async fn empty_tool_call_delta_does_not_record_an_interrupted_stream() {
    let harness = ledger_harness(vec![ScriptedStep::FailAfterEmptyToolCallDelta]);
    let session = harness
        .agent
        .new_session("empty incremental fragment", "cli")
        .unwrap();

    let error = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Provider(_)), "{error}");

    let calls = harness.provider.recorded_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].delivered_deltas, 0);
    let messages = harness.store.load_messages(&session.id).unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(interrupted_stream_count(&messages), 0);
}
