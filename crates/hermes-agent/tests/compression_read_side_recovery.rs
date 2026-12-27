//! Read-side recovery for legacy child-rotating compression sessions.

#![forbid(unsafe_code)]

use std::error::Error;
use std::sync::Arc;
use std::time::Duration;

use hermes_agent::{AIAgent, AgentConfig, RotatedSessionRecovery};
use hermes_core::{
    ApprovalAudience, HermesConfig, HermesError, HermesHome, HermesResult, Message, SessionId,
    SessionMetadata, TokenUsage,
};
use hermes_providers::{ChatRequest, ChatResponse, ChunkSender, LlmProvider, MockProvider};
use hermes_storage::StateStore;
use hermes_tools::shared_routine_offer_ledger;
use tempfile::{TempDir, tempdir};
use time::OffsetDateTime;
use tokio::sync::{Notify, watch};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

struct Fixture {
    directory: TempDir,
    store: Arc<StateStore>,
    agent: AIAgent,
    provider: Arc<MockProvider>,
}

impl Fixture {
    fn new(response_count: usize) -> TestResult<Self> {
        Self::with_window(response_count, 16_384)
    }

    fn with_window(response_count: usize, context_window: usize) -> TestResult<Self> {
        Self::build(response_count, context_window, None)
    }

    fn with_restricted_approvers(response_count: usize) -> TestResult<Self> {
        Self::build(
            response_count,
            16_384,
            Some(vec!["allowed-approver".to_owned()]),
        )
    }

    fn build(
        response_count: usize,
        context_window: usize,
        approvers: Option<Vec<String>>,
    ) -> TestResult<Self> {
        let directory = tempdir()?;
        let home = HermesHome::new(directory.path().join("home"), "default")?;
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace)?;
        let mut config = HermesConfig {
            model: "recovery-test-model".to_owned(),
            ..HermesConfig::default()
        };
        if let Some(approvers) = approvers {
            config.approval.approvers = approvers;
        }
        config.compression.enabled = true;
        config.compression.prepare_ahead = false;
        config.compression.threshold_pct = 10;
        let store = Arc::new(StateStore::open_in_memory()?);
        let responses = (0..response_count)
            .map(|index| ChatResponse {
                message: Message::assistant(format!("recovery response {index}"), None, Vec::new()),
                usage: TokenUsage::default(),
                finish_reason: "stop".to_owned(),
                model: "recovery-test-model".to_owned(),
            })
            .collect();
        let provider = Arc::new(MockProvider::new(responses));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let agent = AIAgent::new_scripted_with_provider(
            AgentConfig {
                config,
                context_window,
                workspace_root: workspace,
                home,
            },
            Arc::clone(&store),
            backend,
        )?
        .with_compression_provider(provider.clone(), "recovery-summary-model");
        Ok(Self {
            directory,
            store,
            agent,
            provider,
        })
    }

    fn seed_session(
        &self,
        id: &str,
        parent: Option<&SessionId>,
        message_count: usize,
    ) -> TestResult<SessionId> {
        let session_id = SessionId(id.to_owned());
        self.store.create_session(&SessionMetadata {
            id: session_id.clone(),
            title: format!("session {id}"),
            platform: "cli".to_owned(),
            provider: "fixture".to_owned(),
            model: "recovery-test-model".to_owned(),
            cwd: "/host/workspace".to_owned(),
            parent_session_id: parent.cloned(),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: OffsetDateTime::UNIX_EPOCH,
            updated_at: OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        })?;
        for index in 0..message_count {
            let content = format!("seed {id} {index} {}", "context ".repeat(16));
            let message = match index % 3 {
                0 => Message::system(content),
                1 => Message::user(content),
                _ => Message::assistant(content, None, Vec::new()),
            };
            self.store.append_message(&session_id, &message)?;
        }
        Ok(session_id)
    }

    fn rotated_pair(&self, prefix: &str) -> TestResult<(SessionId, SessionId)> {
        let parent = self.seed_session(&format!("{prefix}-parent"), None, 8)?;
        let child = self.seed_session(&format!("{prefix}-child"), Some(&parent), 4)?;
        self.store.stop_session(&parent, "compression")?;
        Ok((parent, child))
    }
}

async fn assert_turn_adopts_lineage(ids: &[&str]) -> TestResult {
    let fixture = Fixture::new(1)?;
    let mut sessions = Vec::new();
    let mut parent = None;
    for (index, id) in ids.iter().enumerate() {
        let session = fixture.seed_session(id, parent.as_ref(), 3 + index * 3)?;
        sessions.push(session.clone());
        parent = Some(session);
    }
    let root = sessions[0].clone();
    let tip = sessions[sessions.len() - 1].clone();
    let mut parent_messages = Vec::new();
    for session in &sessions[..sessions.len() - 1] {
        parent_messages.push((session.clone(), fixture.store.load_messages(session)?));
        fixture.store.stop_session(session, "compression")?;
    }

    let _ = fixture.agent.enable_preapproved(&root, false);
    let ledger = shared_routine_offer_ledger();
    ledger.forget(root.as_str());
    ledger.forget(tip.as_str());
    ledger.record_offer(root.as_str());
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let outcome = fixture
        .agent
        .run_turn(&root, "continue on the live tip", cancel_rx)
        .await?;

    assert_eq!(outcome.session_id, tip);
    assert!(fixture.agent.is_preapproved_active(&tip));
    assert!(!fixture.agent.is_preapproved_active(&root));
    assert!(!ledger.should_offer(tip.as_str()));
    assert!(ledger.should_offer(root.as_str()));
    assert_eq!(fixture.provider.recorded_requests().len(), 1);
    for (parent, before) in parent_messages {
        assert_eq!(fixture.store.load_messages(&parent)?, before);
        assert!(fixture.store.is_session_stopped_by_compression(&parent)?);
    }
    let child_messages = fixture.store.load_messages(&tip)?;
    assert!(
        child_messages
            .iter()
            .any(|message| message.content == "continue on the live tip")
    );
    ledger.forget(root.as_str());
    ledger.forget(tip.as_str());
    Ok(())
}

#[tokio::test]
async fn turn_start_adopts_single_and_multi_hop_continuations() -> TestResult {
    assert_turn_adopts_lineage(&["single-root", "single-tip"]).await?;
    assert_turn_adopts_lineage(&["multi-root", "multi-mid", "multi-tip"]).await
}

#[tokio::test]
async fn manual_and_in_turn_compaction_adopt_without_a_summarizer() -> TestResult {
    let fixture = Fixture::with_window(0, 1_024)?;
    let (parent, child) = fixture.rotated_pair("manual-adopt")?;
    let parent_before = fixture.store.load_messages(&parent)?;
    let child_messages = fixture.store.load_messages(&child)?;
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let (effective, outcome) = fixture
        .agent
        .compact_session_resolving(&parent, cancel_rx)
        .await?;
    assert_eq!(effective, child);
    assert!(!outcome.compressed);
    assert_eq!(outcome.messages, child_messages);
    assert_eq!(outcome.before_messages, outcome.after_messages);
    assert_eq!(fixture.provider.recorded_requests().len(), 0);
    assert_eq!(fixture.store.load_messages(&parent)?, parent_before);
    assert_eq!(fixture.store.compression_lock_holder(&parent)?, None);
    assert!(fixture.store.is_session_stopped_by_compression(&parent)?);

    let mut held = parent_before.clone();
    let mut compressed = false;
    let (_compress_cancel_tx, mut compress_cancel_rx) = watch::channel(false);
    fixture
        .agent
        .maybe_compress(&parent, &mut held, &mut compressed, &mut compress_cancel_rx)
        .await?;
    assert!(!compressed);
    assert_eq!(held, child_messages);
    assert_eq!(fixture.provider.recorded_requests().len(), 0);
    assert_eq!(fixture.store.load_messages(&parent)?, parent_before);
    assert_eq!(fixture.store.compression_lock_holder(&parent)?, None);
    Ok(())
}

#[tokio::test]
async fn closed_parent_without_continuation_sits_out_manual_compaction() -> TestResult {
    let fixture = Fixture::new(0)?;
    let parent = fixture.seed_session("manual-orphan", None, 8)?;
    fixture.store.stop_session(&parent, "compression")?;
    let before = fixture.store.load_messages(&parent)?;
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let (effective, outcome) = fixture
        .agent
        .compact_session_resolving(&parent, cancel_rx)
        .await?;
    assert_eq!(effective, parent);
    assert!(!outcome.compressed);
    assert_eq!(outcome.messages, before);
    assert_eq!(outcome.before_messages, before.len());
    assert_eq!(outcome.after_messages, before.len());
    assert_eq!(fixture.provider.recorded_requests().len(), 0);
    assert_eq!(fixture.store.load_messages(&parent)?, before);
    assert!(fixture.store.is_session_stopped_by_compression(&parent)?);
    assert_eq!(fixture.store.compression_lock_holder(&parent)?, None);
    Ok(())
}

#[tokio::test]
async fn turn_start_reopens_an_orphan_and_persists_the_turn() -> TestResult {
    let fixture = Fixture::new(1)?;
    let parent = fixture.seed_session("turn-orphan", None, 4)?;
    fixture.store.stop_session(&parent, "compression")?;
    let before = fixture.store.load_messages(&parent)?;
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let outcome = fixture
        .agent
        .run_turn(&parent, "continue the orphan", cancel_rx)
        .await?;
    assert_eq!(outcome.session_id, parent);
    assert!(!fixture.store.is_session_stopped_by_compression(&parent)?);
    let after = fixture.store.load_messages(&parent)?;
    assert_eq!(after.len(), before.len() + 2);
    assert!(
        after
            .iter()
            .any(|message| message.content == "continue the orphan")
    );
    assert_eq!(fixture.provider.recorded_requests().len(), 1);
    Ok(())
}

#[tokio::test]
async fn turn_start_fails_closed_while_a_live_lease_is_held() -> TestResult {
    let fixture = Fixture::new(0)?;
    let parent = fixture.seed_session("leased-parent", None, 4)?;
    fixture.store.stop_session(&parent, "compression")?;
    assert!(
        fixture
            .store
            .try_acquire_compression_lock(&parent, "test-holder", 60)?
    );
    let before = fixture.store.load_messages(&parent)?;
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let result = fixture
        .agent
        .run_turn(&parent, "must not persist", cancel_rx)
        .await;
    assert!(matches!(result, Err(HermesError::Conflict(_))));
    assert_eq!(fixture.store.load_messages(&parent)?, before);
    assert!(fixture.store.is_session_stopped_by_compression(&parent)?);
    assert!(matches!(
        fixture
            .store
            .append_message(&parent, &Message::user("still fenced")),
        Err(HermesError::Conflict(_))
    ));
    assert_eq!(fixture.provider.recorded_requests().len(), 0);
    assert!(
        fixture
            .store
            .release_compression_lock(&parent, "test-holder")?
    );
    Ok(())
}

#[tokio::test]
async fn turn_start_fails_closed_when_only_an_empty_continuation_exists() -> TestResult {
    let fixture = Fixture::new(0)?;
    let parent = fixture.seed_session("empty-parent", None, 4)?;
    let _child = fixture.seed_session("empty-child", Some(&parent), 0)?;
    fixture.store.stop_session(&parent, "compression")?;
    let before = fixture.store.load_messages(&parent)?;
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let result = fixture
        .agent
        .run_turn(&parent, "must not persist", cancel_rx)
        .await;
    assert!(matches!(result, Err(HermesError::Conflict(_))));
    assert_eq!(fixture.store.load_messages(&parent)?, before);
    assert!(fixture.store.is_session_stopped_by_compression(&parent)?);
    assert!(matches!(
        fixture
            .store
            .append_message(&parent, &Message::user("still fenced")),
        Err(HermesError::Conflict(_))
    ));
    assert_eq!(fixture.provider.recorded_requests().len(), 0);
    Ok(())
}

#[tokio::test]
async fn open_session_is_not_rotated() -> TestResult {
    let fixture = Fixture::new(0)?;
    let open = fixture.seed_session("open-session", None, 4)?;
    let delegated = fixture.seed_session("delegated-child", Some(&open), 4)?;

    let recovery = fixture
        .agent
        .recover_rotated_compression_session_with_polls(&open, 1, Duration::from_millis(5))
        .await?;
    assert_eq!(recovery, RotatedSessionRecovery::NotRotated);
    assert_eq!(
        fixture
            .store
            .get_session(&delegated)?
            .map(|session| session.parent_session_id),
        Some(Some(open))
    );
    Ok(())
}

#[tokio::test]
async fn recovery_transfers_shared_chat_audience_to_adopted_child() -> TestResult {
    let fixture = Fixture::with_restricted_approvers(0)?;
    let (parent, child) = fixture.rotated_pair("audience-transfer")?;
    fixture
        .agent
        .set_approval_audience(parent.clone(), ApprovalAudience::for_chat_type("group"));
    let parent_audience = fixture.agent.approval_audience_for_test(&parent);
    assert_eq!(parent_audience.chat_type.as_deref(), Some("group"));
    assert!(parent_audience.declares_approver_restriction());

    let recovery = fixture
        .agent
        .recover_rotated_compression_session_with_polls(&parent, 1, Duration::from_millis(5))
        .await?;
    assert!(matches!(
        recovery,
        RotatedSessionRecovery::Adopted {
            ref parent_session_id,
            ref session_id,
            ..
        } if parent_session_id == &parent && session_id == &child
    ));

    let child_audience = fixture.agent.approval_audience_for_test(&child);
    assert_eq!(child_audience.chat_type.as_deref(), Some("group"));
    assert!(child_audience.is_shared_chat());
    assert!(child_audience.declares_approver_restriction());
    assert!(child_audience.actor_allowed(Some("allowed-approver")));
    assert!(!child_audience.actor_allowed(Some("intruder")));
    let pinned = fixture
        .agent
        .pinned_approval_audience_for_test(&child)
        .ok_or("adopted child has no pinned approval audience")?;
    assert_eq!(pinned.chat_type.as_deref(), Some("group"));
    assert!(
        fixture
            .agent
            .pinned_approval_audience_for_test(&parent)
            .is_none(),
        "the shared-chat audience must move off the retired parent"
    );
    Ok(())
}

#[tokio::test]
async fn completed_recovered_turn_clears_adopted_child_audience() -> TestResult {
    let fixture = Fixture::with_restricted_approvers(2)?;
    let (parent, child) = fixture.rotated_pair("complete-audience")?;
    fixture
        .agent
        .set_approval_audience(parent.clone(), ApprovalAudience::for_chat_type("group"));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let outcome = fixture
        .agent
        .run_turn(&parent, "finish the recovered turn", cancel_rx)
        .await?;
    assert_eq!(outcome.session_id, child);
    assert!(
        fixture
            .agent
            .pinned_approval_audience_for_test(&parent)
            .is_none(),
        "the compression parent keeps a pinned approval audience after a completed turn"
    );
    assert!(
        fixture
            .agent
            .pinned_approval_audience_for_test(&child)
            .is_none(),
        "the adopted child keeps a pinned approval audience after a completed turn"
    );
    assert!(
        fixture
            .agent
            .approval_audience_for_test(&child)
            .is_unknown_chat()
    );

    let (_later_cancel_tx, later_cancel_rx) = watch::channel(false);
    let later = fixture
        .agent
        .run_turn(&child, "later turn without a pin", later_cancel_rx)
        .await?;
    assert_eq!(later.session_id, child);
    assert!(
        fixture
            .agent
            .pinned_approval_audience_for_test(&parent)
            .is_none()
    );
    assert!(
        fixture
            .agent
            .pinned_approval_audience_for_test(&child)
            .is_none()
    );
    let later_audience = fixture.agent.approval_audience_for_test(&child);
    assert!(later_audience.is_unknown_chat());
    assert!(!later_audience.is_shared_chat());
    Ok(())
}

#[tokio::test]
async fn failed_recovered_turn_clears_adopted_child_audience() -> TestResult {
    let fixture = Fixture::with_restricted_approvers(0)?;
    let (parent, child) = fixture.rotated_pair("failed-audience")?;
    fixture
        .agent
        .set_approval_audience(parent.clone(), ApprovalAudience::for_chat_type("group"));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let result = fixture
        .agent
        .run_turn(&parent, "fail after adoption", cancel_rx)
        .await;
    assert!(result.is_err(), "the scripted provider must fail the turn");
    let child_messages = fixture.store.load_messages(&child)?;
    assert!(
        child_messages
            .iter()
            .any(|message| message.content == "fail after adoption")
    );
    assert!(
        fixture
            .agent
            .pinned_approval_audience_for_test(&parent)
            .is_none(),
        "the compression parent keeps a pinned approval audience after a failed turn"
    );
    assert!(
        fixture
            .agent
            .pinned_approval_audience_for_test(&child)
            .is_none(),
        "the adopted child keeps a pinned approval audience after a failed turn"
    );
    let audience = fixture.agent.approval_audience_for_test(&child);
    assert!(audience.is_unknown_chat());
    assert!(!audience.is_shared_chat());
    Ok(())
}

struct PendingProvider {
    started: Arc<Notify>,
}

#[async_trait::async_trait]
impl LlmProvider for PendingProvider {
    fn name(&self) -> &'static str {
        "recovery-pending-provider"
    }

    async fn complete(
        &self,
        _request: &ChatRequest,
        _stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.started.notify_one();
        std::future::pending().await
    }
}

#[tokio::test]
async fn dropped_recovered_turn_clears_parent_and_adopted_child_audience() -> TestResult {
    let fixture = Fixture::new(0)?;
    let (parent, child) = fixture.rotated_pair("dropped-audience")?;
    let directory = fixture.directory.path();
    let home = HermesHome::new(directory.join("home"), "default")?;
    let workspace = directory.join("workspace");
    let mut config = HermesConfig {
        model: "recovery-test-model".to_owned(),
        ..HermesConfig::default()
    };
    config.compression.enabled = true;
    config.compression.prepare_ahead = false;
    config.compression.threshold_pct = 10;
    let started = Arc::new(Notify::new());
    let provider = Arc::new(PendingProvider {
        started: Arc::clone(&started),
    });
    let backend: Arc<dyn LlmProvider> = provider.clone();
    let agent = AIAgent::new_scripted_with_provider(
        AgentConfig {
            config,
            context_window: 16_384,
            workspace_root: workspace,
            home,
        },
        Arc::clone(&fixture.store),
        backend,
    )?
    .with_compression_provider(provider, "recovery-summary-model");
    agent.set_approval_audience(parent.clone(), ApprovalAudience::for_chat_type("group"));

    {
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let run_turn = agent.run_turn(&parent, "drop after adoption", cancel_rx);
        tokio::pin!(run_turn);
        let outcome = tokio::select! {
            outcome = &mut run_turn => Some(outcome),
            () = started.notified() => None,
        };
        assert!(
            outcome.is_none(),
            "pending provider turn unexpectedly finished: {outcome:?}"
        );
        assert!(
            agent.pinned_approval_audience_for_test(&parent).is_none(),
            "the parent audience must move off the compression-closed parent during adoption"
        );
        assert!(
            agent.pinned_approval_audience_for_test(&child).is_some(),
            "the adopted child must hold the parent audience while the turn is live"
        );
    }
    assert!(
        agent.pinned_approval_audience_for_test(&parent).is_none(),
        "the parent keeps a pinned approval audience after a dropped recovered turn"
    );
    assert!(
        agent.pinned_approval_audience_for_test(&child).is_none(),
        "the adopted child keeps a pinned approval audience after a dropped recovered turn"
    );
    Ok(())
}
