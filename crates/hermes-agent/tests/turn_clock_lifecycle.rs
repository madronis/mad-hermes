//! Durable turn clock lifecycle across admitted agent turns.
//!
//! These tests drive the real [`AIAgent`] turn engine against a deterministic
//! in-memory provider with zero network and zero real providers. They prove
//! that an admitted turn stamps the session's `turn_started_at` clock, that
//! success, provider failure, and cancellation all clear exactly that lease,
//! that a turn which never acquires a lease cannot touch an active clock, and
//! that a producer-claimed start is adopted exactly and cleared on finish.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use hermes_agent::{AIAgent, AgentConfig, TurnExecutionContext};
use hermes_core::{
    HermesConfig, HermesError, HermesHome, HermesResult, Message, SessionId, TokenUsage,
};
use hermes_providers::{ChatRequest, ChatResponse, ChunkSender, LlmProvider, StreamChunk};
use hermes_storage::StateStore;
use tempfile::{TempDir, tempdir};
use tokio::sync::{mpsc, watch};
use tokio::time::timeout;

/// Observation window for the provider's mid-turn clock read.
const OBSERVATION_TIMEOUT: Duration = Duration::from_secs(30);

/// What the mock provider does when a turn reaches a model request.
#[derive(Clone, Copy)]
enum Behavior {
    /// Record the observed clock, then reply with a canned response.
    Reply,
    /// Record the observed clock, then fail with a deterministic error.
    Fail,
    /// Record the observed clock, then block until the turn's cancel fires.
    BlockUntilCancelled,
    /// Record the observed clock, then block until the test releases it.
    BlockUntilReleased,
}

/// Deterministic provider that reads the session's durable turn clock from
/// inside a model request. It has no network access and no real provider.
struct LifecycleProvider {
    store: Arc<StateStore>,
    session: Mutex<Option<SessionId>>,
    behavior: Mutex<Behavior>,
    observed_tx: Mutex<Option<mpsc::UnboundedSender<Option<f64>>>>,
    release_rx: Mutex<Option<mpsc::Receiver<()>>>,
}

impl LifecycleProvider {
    /// Read the session's turn clock and publish it to the test observer.
    fn observe(&self) -> HermesResult<()> {
        let Some(session) = lock(&self.session).clone() else {
            return Ok(());
        };
        let observed = self.store.session_turn_started_at(&session)?;
        if let Some(tx) = lock(&self.observed_tx).clone() {
            let _ = tx.send(observed);
        }
        Ok(())
    }

    /// Reply with a canned final response, emitting stream frames the way a
    /// real transport would.
    async fn respond(&self, stream_tx: Option<ChunkSender>) -> HermesResult<ChatResponse> {
        let response = ChatResponse {
            message: Message::assistant("turn clock lifecycle response", None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "lifecycle-mock-model".to_owned(),
        };
        if let Some(tx) = stream_tx {
            tx.send(StreamChunk::TextDelta(response.message.content.clone()))
                .await
                .map_err(|_| HermesError::Provider("stream receiver disconnected".to_owned()))?;
            tx.send(StreamChunk::Done {
                finish_reason: response.finish_reason.clone(),
            })
            .await
            .map_err(|_| HermesError::Provider("stream receiver disconnected".to_owned()))?;
        }
        Ok(response)
    }

    /// Wait until the turn's cancel watch fires or every sender is dropped.
    async fn wait_for_cancel(cancel: &mut watch::Receiver<bool>) {
        while !*cancel.borrow() {
            if cancel.changed().await.is_err() {
                break;
            }
        }
    }
}

#[async_trait]
impl LlmProvider for LifecycleProvider {
    fn name(&self) -> &'static str {
        "turn-clock-lifecycle-mock"
    }

    async fn complete(
        &self,
        _req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.observe()?;
        self.respond(stream_tx).await
    }

    async fn complete_with_cancellation(
        &self,
        _req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        mut cancel: watch::Receiver<bool>,
    ) -> HermesResult<ChatResponse> {
        self.observe()?;
        let behavior = *lock(&self.behavior);
        match behavior {
            Behavior::Reply => self.respond(stream_tx).await,
            Behavior::Fail => Err(HermesError::Validation(
                "mock provider refused this request".to_owned(),
            )),
            Behavior::BlockUntilCancelled => {
                Self::wait_for_cancel(&mut cancel).await;
                // Whether the engine's cancel race or this provider wins the
                // race, the turn must end cancelled: surface the same error
                // shape the engine produces.
                Err(HermesError::Cancelled(
                    "turn cancelled by the test watch".to_owned(),
                ))
            }
            Behavior::BlockUntilReleased => {
                let release_rx = lock(&self.release_rx).take();
                if let Some(mut rx) = release_rx {
                    let _ = rx.recv().await;
                }
                self.respond(stream_tx).await
            }
        }
    }
}

/// Test fixture wiring a deterministic provider into a real agent.
struct Fixture {
    _directory: TempDir,
    store: Arc<StateStore>,
    agent: Arc<AIAgent>,
    provider: Arc<LifecycleProvider>,
}

impl Fixture {
    /// Build an agent around the given provider behavior.
    fn new(behavior: Behavior) -> HermesResult<Self> {
        let directory = tempdir()?;
        let home = HermesHome::new(directory.path().join("home"), "default")?;
        let workspace_root = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace_root)?;
        let store = Arc::new(StateStore::open_in_memory()?);
        let provider = Arc::new(LifecycleProvider {
            store: Arc::clone(&store),
            session: Mutex::new(None),
            behavior: Mutex::new(behavior),
            observed_tx: Mutex::new(None),
            release_rx: Mutex::new(None),
        });
        let cloned_provider = Arc::clone(&provider);
        let provider_dyn: Arc<dyn LlmProvider> = cloned_provider;
        let agent = AIAgent::new_scripted_with_provider(
            AgentConfig {
                config: HermesConfig {
                    model: "lifecycle-mock-model".to_owned(),
                    ..HermesConfig::default()
                },
                context_window: 32_768,
                workspace_root,
                home,
            },
            Arc::clone(&store),
            provider_dyn,
        )?;
        Ok(Self {
            _directory: directory,
            store,
            agent: Arc::new(agent),
            provider,
        })
    }

    /// Bind the provider to a session and arm the clock observation channel.
    fn arm(&self, session_id: &SessionId) -> mpsc::UnboundedReceiver<Option<f64>> {
        *lock(&self.provider.session) = Some(session_id.clone());
        let (tx, rx) = mpsc::unbounded_channel();
        *lock(&self.provider.observed_tx) = Some(tx);
        rx
    }
}

/// Lock a test mutex, recovering the data if a previous assertion panicked.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Convert a test harness failure into a [`HermesError`].
fn test_error(error: impl std::fmt::Debug) -> HermesError {
    HermesError::Io(std::io::Error::other(format!("{error:?}")))
}

/// Await the provider's mid-turn clock observation within the test window.
///
/// `None` means the provider never ran; `Some(None)` means it ran and saw no
/// active clock; `Some(Some(start))` means it saw the live start value.
async fn await_observation(
    observed_rx: &mut mpsc::UnboundedReceiver<Option<f64>>,
) -> Option<Option<f64>> {
    timeout(OBSERVATION_TIMEOUT, observed_rx.recv())
        .await
        .unwrap_or_default()
}

/// Unwrap the observation helper into the value the provider saw.
async fn observed_clock(observed_rx: &mut mpsc::UnboundedReceiver<Option<f64>>) -> Option<f64> {
    match await_observation(observed_rx).await {
        Some(observed) => observed,
        None => panic!("the provider never observed the turn clock"),
    }
}

#[tokio::test]
async fn run_turn_sets_clock_and_clears_on_success() -> HermesResult<()> {
    let fixture = Fixture::new(Behavior::Reply)?;
    let session = fixture.agent.new_session("clock success", "test")?;
    let mut observed_rx = fixture.arm(&session.id);
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let outcome = fixture
        .agent
        .run_turn(&session.id, "start the clock", cancel_rx)
        .await?;
    assert!(outcome.completed);

    // The provider read the clock from inside the model request: the turn
    // owned a live, positive start while it ran.
    let observed = observed_clock(&mut observed_rx).await;
    let Some(observed) = observed else {
        panic!("the turn clock must be set while the turn is running");
    };
    assert!(observed.is_finite() && observed > 0.0);

    // A clean finish cleared exactly the turn's lease.
    assert_eq!(fixture.store.session_turn_started_at(&session.id)?, None);
    Ok(())
}

#[tokio::test]
async fn run_turn_clears_clock_on_provider_error() -> HermesResult<()> {
    let fixture = Fixture::new(Behavior::Fail)?;
    let session = fixture.agent.new_session("clock error", "test")?;
    let mut observed_rx = fixture.arm(&session.id);
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let result = fixture
        .agent
        .run_turn(&session.id, "fail the turn", cancel_rx)
        .await;
    let Err(error) = result else {
        panic!("the mock provider must fail the turn");
    };
    assert!(matches!(error, HermesError::Validation(_)), "{error}");

    // The clock was live mid-turn, and the failed turn's guard cleared it.
    let observed = observed_clock(&mut observed_rx).await;
    assert!(observed.is_some());
    assert_eq!(fixture.store.session_turn_started_at(&session.id)?, None);
    Ok(())
}

#[tokio::test]
async fn run_turn_clears_clock_on_cancellation() -> HermesResult<()> {
    let fixture = Fixture::new(Behavior::BlockUntilCancelled)?;
    let session = fixture.agent.new_session("clock cancel", "test")?;
    let mut observed_rx = fixture.arm(&session.id);
    let (cancel_tx, cancel_rx) = watch::channel(false);

    let handle = tokio::spawn({
        let agent = Arc::clone(&fixture.agent);
        let session_id = session.id.clone();
        async move {
            agent
                .run_turn(&session_id, "cancel the turn", cancel_rx)
                .await
        }
    });

    // The turn is live and owns the clock while the provider blocks.
    let observed = observed_clock(&mut observed_rx).await;
    assert!(observed.is_some());

    let _ = cancel_tx.send(true);
    let result = handle.await.map_err(test_error)?;
    let Err(error) = result else {
        panic!("the cancelled turn must not complete");
    };
    assert!(matches!(error, HermesError::Cancelled(_)), "{error}");

    // The cancelled turn's guard cleared exactly its own lease.
    assert_eq!(fixture.store.session_turn_started_at(&session.id)?, None);
    Ok(())
}

#[tokio::test]
async fn unadmitted_turn_leaves_active_clock_untouched() -> HermesResult<()> {
    let fixture = Fixture::new(Behavior::BlockUntilReleased)?;
    let session = fixture.agent.new_session("clock holder", "test")?;
    let claimed = 1_700_000_500.0;
    let lease = fixture.store.set_turn_started_at(&session.id, claimed)?;
    assert_eq!(lease.started_at(), claimed);

    let mut observed_rx = fixture.arm(&session.id);
    let (release_tx, release_rx) = mpsc::channel(1);
    *lock(&fixture.provider.release_rx) = Some(release_rx);

    // The admitted holder adopts the producer-claimed start exactly.
    let holder_context = TurnExecutionContext {
        turn_started_at: Some(claimed),
        ..TurnExecutionContext::default()
    };
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let holder = tokio::spawn({
        let agent = Arc::clone(&fixture.agent);
        let session_id = session.id.clone();
        async move {
            agent
                .run_turn_with_execution_context(
                    &session_id,
                    "hold the clock",
                    cancel_rx,
                    holder_context,
                )
                .await
        }
    });

    // The admitted holder holds the claimed start mid-turn.
    let observed = observed_clock(&mut observed_rx).await;
    assert_eq!(observed, Some(claimed));
    assert_eq!(
        fixture.store.session_turn_started_at(&session.id)?,
        Some(claimed)
    );

    // A concurrent second turn whose claimed start does not match the stored
    // clock never acquires a lease: it is refused and cannot touch the
    // holder's active clock.
    let (_second_tx, second_rx) = watch::channel(false);
    let refused = fixture
        .agent
        .run_turn_with_execution_context(
            &session.id,
            "unadmitted second turn",
            second_rx,
            TurnExecutionContext {
                turn_started_at: Some(claimed + 5_000.0),
                ..TurnExecutionContext::default()
            },
        )
        .await;
    let Err(error) = refused else {
        panic!("the second turn must be refused without a lease");
    };
    assert!(matches!(error, HermesError::Conflict(_)), "{error}");
    assert_eq!(
        fixture.store.session_turn_started_at(&session.id)?,
        Some(claimed)
    );

    // Releasing the holder lets it finish and clear exactly its own lease.
    release_tx.send(()).await.map_err(test_error)?;
    let result = holder.await.map_err(test_error)?;
    let outcome = match result {
        Ok(outcome) => outcome,
        Err(error) => panic!("the holder turn must complete: {error}"),
    };
    assert!(outcome.completed);
    assert_eq!(fixture.store.session_turn_started_at(&session.id)?, None);
    Ok(())
}

#[tokio::test]
async fn adopted_gateway_turn_started_at_is_preserved_and_cleared() -> HermesResult<()> {
    let fixture = Fixture::new(Behavior::Reply)?;
    let session = fixture.agent.new_session("clock adopt", "test")?;
    let claimed = 1_700_001_000.5;
    let lease = fixture.store.set_turn_started_at(&session.id, claimed)?;
    assert_eq!(lease.started_at(), claimed);

    let mut observed_rx = fixture.arm(&session.id);
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let outcome = fixture
        .agent
        .run_turn_with_execution_context(
            &session.id,
            "adopt the claimed start",
            cancel_rx,
            TurnExecutionContext {
                turn_started_at: Some(claimed),
                ..TurnExecutionContext::default()
            },
        )
        .await?;
    assert!(outcome.completed);

    // Adoption preserved the exact claimed start through the whole turn.
    let observed = observed_clock(&mut observed_rx).await;
    assert_eq!(observed, Some(claimed));

    // The clean finish cleared exactly that lease.
    assert_eq!(fixture.store.session_turn_started_at(&session.id)?, None);
    Ok(())
}
