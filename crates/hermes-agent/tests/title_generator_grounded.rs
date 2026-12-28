#![forbid(unsafe_code)]

//! Grounded behavior tests for automatic session titles, follow-up renaming,
//! provenance, attachment privacy, and turn-loop hooks.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use async_trait::async_trait;
use hermes_agent::title_generator::{
    AutoTitleOptions, TitleCallback, TitleFollowup, TitleFollowupConfig, TitleModel, TitleReply,
    TitleRequestOptions, TitleRuntime, apply_subagent_title, build_title_input, derive_title,
    maybe_auto_title, request_title, settle_title_from_answer, title_settings,
    title_upgrade_must_wait_for_turn, wait_for_title_upgrades,
};
use hermes_agent::{AIAgent, AgentConfig, TurnExecutionContext, TurnOutcome};
use hermes_core::{
    AuxiliaryRouteConfig, HermesConfig, HermesError, HermesHome, HermesResult, Message,
    SecretScope, SessionId, SessionMetadata, TokenUsage, ToolCall,
};
use hermes_providers::types::{ChatRequest, ChatResponse, ChunkSender, LlmProvider};
use hermes_storage::{StateStore, TitleSource};
use tempfile::TempDir;
use tokio::sync::{Notify, mpsc, watch};
use tokio::time::timeout;

const LINK: &str = "https://discord.com/channels/1/100200300400500600";
const OPENER: &str = "investigate this @url:`https://discord.com/channels/1/100200300400500600`\n\n--- Attached Context ---\n\n@url:`https://discord.com/channels/1/100200300400500600` (83 tokens)\nQR code login is now ready";
const PROGRESS: &str = "The thread is about restarting the gateway without dropping work.";
const ANSWER: &str = "The gateway can restart without dropping sessions, and the fix is merged.";
const WAIT: Duration = Duration::from_secs(10);

type ResponseFuture = Pin<Box<dyn Future<Output = HermesResult<ChatResponse>> + Send>>;
type Responder = dyn Fn(ChatRequest) -> ResponseFuture + Send + Sync;

struct TestProvider {
    name: String,
    requests: Mutex<Vec<ChatRequest>>,
    responder: Box<Responder>,
}

impl TestProvider {
    fn new(
        name: &str,
        responder: impl Fn(ChatRequest) -> ResponseFuture + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            name: name.to_owned(),
            requests: Mutex::new(Vec::new()),
            responder: Box::new(responder),
        })
    }

    fn requests(&self) -> Vec<ChatRequest> {
        lock(&self.requests).clone()
    }

    fn request_count(&self) -> usize {
        lock(&self.requests).len()
    }

    fn last_user_content(&self) -> Option<String> {
        self.requests()
            .last()
            .and_then(|request| request.messages.last())
            .map(|message| message.content.clone())
    }
}

#[async_trait]
impl LlmProvider for TestProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        _stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        lock(&self.requests).push(req.clone());
        (self.responder)(req.clone()).await
    }
}

struct Queue {
    responses: Arc<Mutex<VecDeque<ChatResponse>>>,
}

impl Queue {
    fn new(responses: Vec<ChatResponse>) -> Self {
        Self {
            responses: Arc::new(Mutex::new(responses.into())),
        }
    }

    fn provider(self) -> Arc<TestProvider> {
        let responses = self.responses;
        TestProvider::new("queued-test", move |_request| {
            let responses = Arc::clone(&responses);
            Box::pin(async move {
                let next = lock(&responses).pop_front();
                next.ok_or_else(|| {
                    HermesError::Validation("test response queue exhausted".to_owned())
                })
            })
        })
    }
}

fn sync_title_provider(
    responder: impl Fn(&ChatRequest) -> ChatResponse + Send + Sync + 'static,
) -> Arc<TestProvider> {
    TestProvider::new("title-test", move |request| {
        let response = responder(&request);
        Box::pin(async move { Ok(response) })
    })
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn last_content(request: &ChatRequest) -> String {
    request
        .messages
        .last()
        .map_or_default(|message| message.content.clone())
}

fn response_with(content: &str, reasoning: Option<&str>, finish_reason: &str) -> ChatResponse {
    ChatResponse {
        message: Message::assistant(content, reasoning.map(str::to_owned), Vec::new()),
        usage: TokenUsage::default(),
        finish_reason: finish_reason.to_owned(),
        model: "fixture-model".to_owned(),
    }
}

fn text_response(content: &str) -> ChatResponse {
    response_with(content, None, "stop")
}

fn json_response(title: &str, needs_context: bool) -> ChatResponse {
    let content = serde_json::json!({
        "title": title,
        "needs_context": needs_context,
    })
    .to_string();
    text_response(&content)
}

fn tool_call_response(content: &str, id: &str) -> ChatResponse {
    ChatResponse {
        message: Message::assistant(
            content,
            None,
            vec![ToolCall {
                id: id.to_owned(),
                name: "noop".to_owned(),
                arguments: serde_json::json!({}),
            }],
        ),
        usage: TokenUsage::default(),
        finish_reason: "tool_calls".to_owned(),
        model: "fixture-model".to_owned(),
    }
}

fn session_metadata(id: &str, title: &str) -> SessionMetadata {
    let now = time::OffsetDateTime::now_utc();
    SessionMetadata {
        id: SessionId(id.to_owned()),
        title: title.to_owned(),
        platform: "cli".to_owned(),
        provider: "fixture".to_owned(),
        model: "fixture-model".to_owned(),
        cwd: "/".to_owned(),
        parent_session_id: None,
        usage: TokenUsage::default(),
        message_count: 0,
        created_at: now,
        updated_at: now,
        turn_started_at: None,
    }
}

static FIXTURE_COUNTER: AtomicUsize = AtomicUsize::new(1);

fn next_fixture_number() -> usize {
    FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed)
}

struct StoreFixture {
    store: Arc<StateStore>,
    id: SessionId,
    profile_home: String,
}

impl StoreFixture {
    fn new(title: &str) -> HermesResult<Self> {
        let store = Arc::new(StateStore::open_in_memory()?);
        let number = next_fixture_number();
        let id = SessionId(format!("session-{number}"));
        store.create_session(&session_metadata(&id.0, title))?;
        Ok(Self {
            store,
            id,
            profile_home: format!("test-profile-{number}"),
        })
    }

    fn runtime(&self) -> TitleRuntime {
        TitleRuntime {
            model: "model-a".to_owned(),
            provider: "test-provider".to_owned(),
            base_url: String::new(),
            api_key: String::new(),
            api_mode: "chat_completions".to_owned(),
            session_id: Some(self.id.clone()),
            lineage_root: Some(self.id.clone()),
        }
    }

    fn followup(
        &self,
        user_message: &str,
        title_provider: Arc<TestProvider>,
        content_attached: bool,
        upgrade_must_wait_for_turn: bool,
        callback: Option<TitleCallback>,
    ) -> TitleFollowup {
        TitleFollowup::new(TitleFollowupConfig {
            store: Arc::clone(&self.store),
            session_id: self.id.clone(),
            profile_home: self.profile_home.clone(),
            user_message: user_message.to_owned(),
            content_attached,
            title_preview: None,
            title_model: Some(TitleModel::new(title_provider, "title-model")),
            runtime: self.runtime(),
            runtime_validator: Some(Arc::new(|| true)),
            title_callback: callback,
            secrets: None,
            auto_title_enabled: true,
            model_upgrade_enabled: true,
            upgrade_must_wait_for_turn,
        })
    }

    fn auto_options(
        &self,
        followup: TitleFollowup,
        title_provider: Arc<TestProvider>,
        callback: Option<TitleCallback>,
    ) -> AutoTitleOptions {
        AutoTitleOptions {
            followup: Some(followup),
            title_model: Some(TitleModel::new(title_provider, "title-model")),
            runtime: Some(self.runtime()),
            runtime_validator: Some(Arc::new(|| true)),
            title_callback: callback,
            user_message_count: 1,
            ..AutoTitleOptions::default()
        }
    }

    fn title(&self) -> HermesResult<Option<String>> {
        self.store.get_title(&self.id)
    }

    fn source(&self) -> HermesResult<Option<TitleSource>> {
        self.store.get_title_source(&self.id)
    }
}

struct EngineFixture {
    _dir: TempDir,
    store: Arc<StateStore>,
    session_id: SessionId,
    agent: AIAgent,
}

impl EngineFixture {
    fn new(
        config: HermesConfig,
        main_provider: Arc<TestProvider>,
        title_provider: Arc<TestProvider>,
        initial_title: &str,
    ) -> HermesResult<Self> {
        let dir = tempfile::tempdir().map_err(|error| HermesError::Storage(error.to_string()))?;
        let home = HermesHome::new(dir.path().join("home"), "default")?;
        home.ensure_layout()?;
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        let store = Arc::new(StateStore::open_in_memory()?);
        let agent = AIAgent::new_scripted_with_provider(
            AgentConfig {
                config,
                context_window: 32_768,
                workspace_root: workspace,
                home,
            },
            Arc::clone(&store),
            main_provider,
        )?
        .with_title_provider(title_provider, "title-model");
        let session = agent.new_session(initial_title, "cli")?;
        Ok(Self {
            _dir: dir,
            store,
            session_id: session.id,
            agent,
        })
    }

    fn title(&self) -> HermesResult<Option<String>> {
        self.store.get_title(&self.session_id)
    }

    fn source(&self) -> HermesResult<Option<TitleSource>> {
        self.store.get_title_source(&self.session_id)
    }
}

async fn run_turn(
    agent: &AIAgent,
    session_id: &SessionId,
    input: &str,
) -> HermesResult<TurnOutcome> {
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    agent.run_turn(session_id, input, cancel_rx).await
}

#[tokio::test]
async fn request_title_keeps_last_json_object_and_reads_reasoning_field() -> HermesResult<()> {
    let provider = Queue::new(vec![
        text_response(
            "<think>{\"title\": \"Discord thread\", \"needs_context\": false}</think>\n{\"title\": \"Discord thread link\", \"needs_context\": true}",
        ),
        text_response("```json\n{\"title\": \"Fenced title\", \"needs_context\": false}\n```"),
        text_response("\"title\": \"Loose title\""),
        text_response("{\"title\": \"Truncated"),
        response_with(
            "",
            Some("I thought about it. {\"title\": \"Reasoning title\", \"needs_context\": true}"),
            "stop",
        ),
        response_with("", Some("I considered \"needs_context\": true, but no JSON here."), "stop"),
    ])
    .provider();
    let model = TitleModel::new(Arc::clone(&provider) as Arc<dyn LlmProvider>, "title-model");

    let first = request_title(
        &model,
        "fix the flaky auth test",
        TitleRequestOptions::default(),
    )
    .await;
    assert_eq!(
        first,
        TitleReply {
            title: Some("Discord thread link".to_owned()),
            needs_context: true,
            usage: TokenUsage::default(),
        }
    );

    let fenced = request_title(
        &model,
        "fix the flaky auth test",
        TitleRequestOptions::default(),
    )
    .await;
    assert_eq!(fenced.title.as_deref(), Some("Fenced title"));

    let loose = request_title(
        &model,
        "fix the flaky auth test",
        TitleRequestOptions::default(),
    )
    .await;
    assert_eq!(loose.title.as_deref(), Some("Loose title"));
    assert!(!loose.needs_context);

    let truncated = request_title(
        &model,
        "fix the flaky auth test",
        TitleRequestOptions::default(),
    )
    .await;
    assert_eq!(truncated.title, None);

    let reasoning = request_title(
        &model,
        "fix the flaky auth test",
        TitleRequestOptions::default(),
    )
    .await;
    assert_eq!(reasoning.title.as_deref(), Some("Reasoning title"));
    assert!(reasoning.needs_context);

    let prose_reasoning = request_title(
        &model,
        "fix the flaky auth test",
        TitleRequestOptions::default(),
    )
    .await;
    assert_eq!(prose_reasoning.title, None);
    assert!(!prose_reasoning.needs_context);
    Ok(())
}

#[tokio::test]
async fn request_title_rejects_answers_echoes_and_truncates_long_titles() -> HermesResult<()> {
    let long_answer = "I cannot open that link, so please tell me ".repeat(4);
    let provider = Queue::new(vec![
        json_response(&long_answer, true),
        json_response("Code changes", true),
        json_response("Friendly greeting", false),
        text_response("Title: Gateway restart."),
        text_response(&"a".repeat(90)),
        text_response("Gateway restart #42"),
    ])
    .provider();
    let model = TitleModel::new(provider.clone() as Arc<dyn LlmProvider>, "title-model");

    let rejected_answer = request_title(&model, OPENER, TitleRequestOptions::default()).await;
    assert_eq!(rejected_answer.title, None);
    assert!(rejected_answer.needs_context);

    let echoed = request_title(&model, "fix it", TitleRequestOptions::default()).await;
    assert_eq!(echoed.title, None);
    assert!(echoed.needs_context);

    let greeting = request_title(&model, "hi", TitleRequestOptions::default()).await;
    assert_eq!(greeting.title.as_deref(), Some("Friendly greeting"));

    let prefixed = request_title(&model, "restart gateway", TitleRequestOptions::default()).await;
    assert_eq!(prefixed.title.as_deref(), Some("Gateway restart"));

    let truncated = request_title(&model, "long title topic", TitleRequestOptions::default()).await;
    let truncated_title = truncated.title.unwrap_or_default();
    assert_eq!(truncated_title.chars().count(), 80);
    assert!(truncated_title.ends_with("..."));

    let numbered = request_title(&model, "restart gateway", TitleRequestOptions::default()).await;
    assert_eq!(numbered.title.as_deref(), Some("Gateway restart #42"));
    Ok(())
}

#[tokio::test]
async fn title_input_builds_preview_budget_and_strips_attachment_folders() -> HermesResult<()> {
    let pasted = build_title_input(
        "@file:/tmp/composer-pastes/pasted_content_1.txt",
        Some("Quarterly incident analysis for the database migration"),
    );
    assert_eq!(
        pasted,
        "Quarterly incident analysis for the database migration"
    );
    assert!(!pasted.contains("@file:"));

    let instruction = build_title_input(
        "Analyze this",
        Some("Quarterly incident analysis for the database migration"),
    );
    assert!(instruction.contains("Analyze this"));
    assert!(instruction.contains("Quarterly incident analysis"));

    let expanded =
        "@file:/tmp/private/pasted_content.txt\n\n--- Attached Context ---\n\nQuarterly incident analysis"
            .to_owned();
    let expanded_input = build_title_input(&expanded, Some("Quarterly incident analysis"));
    assert_eq!(expanded_input, "Quarterly incident analysis");

    let ref_only = "@file:`/tmp/private/report.pdf`";
    assert!(!hermes_agent::title_generator::is_titleable_user_message(
        ref_only, None
    ));
    assert!(!hermes_agent::title_generator::is_titleable_user_message(
        ref_only,
        Some("@folder:\"my files\":3")
    ));
    assert!(derive_title(ref_only, None).is_none());

    let with_instruction = "Review @file:notes.txt and fix the off-by-one";
    assert!(hermes_agent::title_generator::is_titleable_user_message(
        with_instruction,
        None
    ));
    assert_eq!(
        derive_title(with_instruction, None).as_deref(),
        Some(with_instruction)
    );

    let budget = build_title_input("Describe the release plan", Some(&"p".repeat(1000)));
    assert_eq!(budget.chars().count(), 1000);
    assert!(budget.starts_with("Describe the release plan"));
    assert!(budget.ends_with(&"p".repeat(20)));

    let notes = [
        "[The user attached an image: shot.png]\n[Examine it with the vision_analyze tool using image_url: /tmp/private/shot.png]",
        "[The user attached a video at: /tmp/private/clip.mp4]",
        "[The user attached an audio file at: /tmp/private/rec.mp3]",
        "[User sent audio: /tmp/private/rec.ogg]",
        "[The user sent a voice message: /tmp/private/rec.ogg (duration: 0:12)]",
        "[Shared attachment] file: /tmp/private/a.pdf",
        "[The user sent a video attachment: 'clip.mp4'. It is saved at: /tmp/private/clip.mp4. Its content is not inlined here.]",
        "[The user sent an image~ Here's what I can see:\na bar]\n[If you need a closer look, use vision_analyze with image_url: /tmp/private/shot.png ~]",
    ];
    for note in notes {
        let message = format!("{note}\n\nfix");
        let input = build_title_input(&message, None);
        assert!(
            !input.contains("/tmp/private"),
            "note leaked folder: {note}"
        );
        let basename = note.split("/tmp/private/").nth(1).unwrap_or(note);
        assert!(input.contains(basename), "note lost file name: {note}");
        assert!(input.contains("fix"), "note lost instruction: {note}");
    }

    let windows = "[Audio attached at: C:\\private\\rec.mp3 | 0m40s]\n\nfix";
    let windows_input = build_title_input(windows, None);
    assert!(!windows_input.contains("C:\\private"));
    assert!(windows_input.contains("rec.mp3"));

    let long_line = "x".repeat(70);
    let derived = derive_title(&long_line, None).unwrap_or_default();
    assert!(derived.ends_with('…'));
    assert!(derived.chars().count() <= 49);
    Ok(())
}

#[tokio::test]
async fn request_title_disables_reasoning_respects_enabled_and_validator() -> HermesResult<()> {
    let normal = Queue::new(vec![json_response("Flaky auth test", false)]).provider();
    let model = TitleModel::new(normal.clone() as Arc<dyn LlmProvider>, "title-model");
    let _ = request_title(
        &model,
        "fix the flaky auth test",
        TitleRequestOptions::default(),
    )
    .await;
    let request = normal
        .requests()
        .into_iter()
        .next()
        .ok_or_else(|| HermesError::Validation("missing title request".to_owned()))?;
    assert_eq!(request.reasoning_effort.as_deref(), Some("none"));
    assert_eq!(request.max_tokens, Some(512));
    assert!(!request.stream);
    assert_eq!(
        request.response_format,
        Some(serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "session_title",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string" },
                        "needs_context": { "type": "boolean" }
                    },
                    "required": ["title", "needs_context"],
                    "additionalProperties": false
                }
            }
        }))
    );

    let disabled = Queue::new(vec![json_response("Unused", false)]).provider();
    let disabled_model = TitleModel::new(disabled.clone() as Arc<dyn LlmProvider>, "title-model");
    let reply = request_title(
        &disabled_model,
        "fix it",
        TitleRequestOptions {
            enabled: false,
            ..TitleRequestOptions::default()
        },
    )
    .await;
    assert_eq!(reply, TitleReply::default());
    assert_eq!(disabled.request_count(), 0);

    let stale = Queue::new(vec![json_response("Unused", false)]).provider();
    let stale_model = TitleModel::new(stale.clone() as Arc<dyn LlmProvider>, "title-model");
    let reply = request_title(
        &stale_model,
        "fix it",
        TitleRequestOptions {
            runtime_validator: Some(Arc::new(|| false)),
            ..TitleRequestOptions::default()
        },
    )
    .await;
    assert_eq!(reply, TitleReply::default());
    assert_eq!(stale.request_count(), 0);

    let panicking = Queue::new(vec![json_response("Resilient Title", false)]).provider();
    let panicking_model = TitleModel::new(panicking.clone() as Arc<dyn LlmProvider>, "title-model");
    let reply = request_title(
        &panicking_model,
        "fix it",
        TitleRequestOptions {
            runtime_validator: Some(Arc::new(|| panic!("validator gone"))),
            ..TitleRequestOptions::default()
        },
    )
    .await;
    assert_eq!(reply.title.as_deref(), Some("Resilient Title"));
    assert_eq!(panicking.request_count(), 1);

    let failures: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let failures_clone = Arc::clone(&failures);
    let failing = TestProvider::new("title-test", move |_| {
        Box::pin(async { Err(HermesError::Validation("fixture title failure".to_owned())) })
    });
    let failing_model = TitleModel::new(failing as Arc<dyn LlmProvider>, "title-model");
    let reply = request_title(
        &failing_model,
        "fix it",
        TitleRequestOptions {
            failure_callback: Some(Arc::new(move |_, message| {
                lock(&failures_clone).push(message.to_owned());
            })),
            ..TitleRequestOptions::default()
        },
    )
    .await;
    assert_eq!(reply, TitleReply::default());
    assert_eq!(lock(&failures).len(), 1);
    Ok(())
}

#[tokio::test]
async fn followup_link_opener_names_from_answer_and_redacts_memory_and_secrets() -> HermesResult<()>
{
    let fixture = StoreFixture::new("")?;
    let provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) {
            json_response("Gateway restart without dropping sessions", false)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let seen: Arc<Mutex<Vec<(String, TitleSource)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen);
    let callback: TitleCallback = Arc::new(move |title, source| {
        lock(&seen_clone).push((title.to_owned(), source));
    });
    let followup = fixture.followup(
        OPENER,
        Arc::clone(&provider),
        false,
        false,
        Some(callback.clone()),
    );
    let outcome = maybe_auto_title(
        Arc::clone(&fixture.store),
        &fixture.id,
        OPENER,
        fixture.auto_options(followup.clone(), Arc::clone(&provider), Some(callback)),
    );
    assert!(outcome.upgrade_started);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Discord thread link".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Derived));

    let signed = "https://files.example/log?access_token=fixture-url-token-value";
    let final_answer =
        format!("<memory-context>\nprivate diary\n</memory-context>\n\n{ANSWER} See {signed}");
    followup.answer(&final_answer);
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(
        fixture.title()?,
        Some("Gateway restart without dropping sessions".to_owned())
    );
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    let llm_count = lock(&seen)
        .iter()
        .filter(|(_, source)| *source == TitleSource::Llm)
        .count();
    assert_eq!(llm_count, 1);

    let asked = provider
        .last_user_content()
        .ok_or_else(|| HermesError::Validation("missing follow-up request".to_owned()))?;
    assert!(asked.contains("investigate this"));
    assert!(asked.contains(ANSWER));
    assert!(!asked.contains("QR code login"));
    assert!(!asked.contains("private diary"));
    assert!(!asked.contains("fixture-url-token-value"));
    Ok(())
}

#[tokio::test]
async fn followup_progress_names_early_then_answer_corrects_and_budget_stops() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    let provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) {
            json_response("Gateway restart without dropping sessions", false)
        } else if text.contains(PROGRESS) {
            json_response("Gateway restart", false)
        } else if text.contains("login page") {
            json_response("Discord archive lookup", true)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let followup = fixture.followup(OPENER, Arc::clone(&provider), false, false, None);
    let _ = maybe_auto_title(
        Arc::clone(&fixture.store),
        &fixture.id,
        OPENER,
        fixture.auto_options(followup.clone(), Arc::clone(&provider), None),
    );
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Discord thread link".to_owned()));

    followup.progress("The link only shows a login page, so I will use the archive.");
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Discord thread link".to_owned()));
    assert_eq!(provider.request_count(), 2);

    followup.progress(PROGRESS);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Gateway restart".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Derived));
    assert_eq!(provider.request_count(), 3);

    followup.progress("Now checking the tickets.");
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(provider.request_count(), 3);

    followup.answer(ANSWER);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(
        fixture.title()?,
        Some("Gateway restart without dropping sessions".to_owned())
    );
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    assert_eq!(provider.request_count(), 4);

    let budget_fixture = StoreFixture::new("")?;
    let vague = sync_title_provider(|_request| json_response("Discord thread link", true));
    let budget_followup = budget_fixture.followup(OPENER, Arc::clone(&vague), false, false, None);
    let _ = maybe_auto_title(
        Arc::clone(&budget_fixture.store),
        &budget_fixture.id,
        OPENER,
        budget_fixture.auto_options(budget_followup.clone(), Arc::clone(&vague), None),
    );
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(vague.request_count(), 1);
    for index in 0..6 {
        budget_followup.progress(&format!("Still reading, step {index}."));
        wait_for_title_upgrades(WAIT).await;
    }
    assert_eq!(vague.request_count(), 4);
    Ok(())
}

#[tokio::test]
async fn followup_clear_opener_is_named_once() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    let provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) || text.contains(PROGRESS) {
            json_response("Extra title request", false)
        } else {
            json_response("Flaky auth test", false)
        }
    });
    let followup = fixture.followup(
        "fix the flaky auth test in login",
        Arc::clone(&provider),
        false,
        false,
        None,
    );
    let _ = maybe_auto_title(
        Arc::clone(&fixture.store),
        &fixture.id,
        "fix the flaky auth test in login",
        fixture.auto_options(followup.clone(), Arc::clone(&provider), None),
    );
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Flaky auth test".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    assert_eq!(provider.request_count(), 1);

    followup.progress(PROGRESS);
    followup.answer(ANSWER);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Flaky auth test".to_owned()));
    assert_eq!(provider.request_count(), 1);
    Ok(())
}

#[tokio::test]
async fn followup_user_typed_name_stays() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    let provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) {
            json_response("Model rename", false)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let followup = fixture.followup(OPENER, Arc::clone(&provider), false, false, None);
    let _ = maybe_auto_title(
        Arc::clone(&fixture.store),
        &fixture.id,
        OPENER,
        fixture.auto_options(followup.clone(), Arc::clone(&provider), None),
    );
    wait_for_title_upgrades(WAIT).await;

    assert!(fixture.store.rename_session(&fixture.id, "My name")?);
    followup.progress(PROGRESS);
    followup.answer(ANSWER);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("My name".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::User));
    assert_eq!(provider.request_count(), 1);
    Ok(())
}

#[tokio::test]
async fn followup_update_arriving_during_opener_titling_is_kept() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let release = Arc::new(Notify::new());
    let release_for_provider = Arc::clone(&release);
    let provider = TestProvider::new("title-test", move |request| {
        let text = last_content(&request);
        let started_tx = started_tx.clone();
        let release = Arc::clone(&release_for_provider);
        Box::pin(async move {
            if text.contains(PROGRESS) {
                return Ok(json_response("Gateway restart", false));
            }
            let _ = started_tx.send(());
            release.notified().await;
            Ok(json_response("Discord thread link", true))
        })
    });
    let followup = fixture.followup(OPENER, Arc::clone(&provider), false, false, None);
    let _ = maybe_auto_title(
        Arc::clone(&fixture.store),
        &fixture.id,
        OPENER,
        fixture.auto_options(followup.clone(), Arc::clone(&provider), None),
    );
    let started = timeout(WAIT, started_rx.recv()).await;
    assert!(matches!(started, Ok(Some(()))));
    followup.progress(PROGRESS);
    release.notify_one();
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Gateway restart".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Derived));
    assert_eq!(provider.request_count(), 2);
    Ok(())
}

#[tokio::test]
async fn followup_quick_second_message_waits_for_first_answer() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    let (answer_started_tx, mut answer_started_rx) = mpsc::unbounded_channel();
    let release = Arc::new(Notify::new());
    let release_for_provider = Arc::clone(&release);
    let provider = TestProvider::new("title-test", move |request| {
        let text = last_content(&request);
        let answer_started_tx = answer_started_tx.clone();
        let release = Arc::clone(&release_for_provider);
        Box::pin(async move {
            if text.contains(ANSWER) {
                let _ = answer_started_tx.send(());
                release.notified().await;
                return Ok(json_response(
                    "Gateway restart without dropping sessions",
                    false,
                ));
            }
            if text.contains(LINK) {
                return Ok(json_response("Discord thread link", true));
            }
            if text.contains("now add tests") {
                return Ok(json_response("Add tests", false));
            }
            Ok(json_response("Unexpected title request", false))
        })
    });
    let first_followup = fixture.followup(OPENER, Arc::clone(&provider), false, false, None);
    let _ = maybe_auto_title(
        Arc::clone(&fixture.store),
        &fixture.id,
        OPENER,
        fixture.auto_options(first_followup.clone(), Arc::clone(&provider), None),
    );
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(provider.request_count(), 1);

    first_followup.answer(ANSWER);
    let started = timeout(WAIT, answer_started_rx.recv()).await;
    assert!(matches!(started, Ok(Some(()))));
    assert_eq!(provider.request_count(), 2);

    let second_followup =
        fixture.followup("now add tests", Arc::clone(&provider), false, false, None);
    let mut second_options = fixture.auto_options(second_followup, Arc::clone(&provider), None);
    second_options.user_message_count = 2;
    let _ = maybe_auto_title(
        Arc::clone(&fixture.store),
        &fixture.id,
        "now add tests",
        second_options,
    );
    assert_eq!(provider.request_count(), 2);

    release.notify_one();
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(
        fixture.title()?,
        Some("Gateway restart without dropping sessions".to_owned())
    );
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    assert_eq!(provider.request_count(), 2);
    Ok(())
}

#[tokio::test]
async fn followup_flagged_opener_rejections_and_empty_title_are_named_later() -> HermesResult<()> {
    let long_rejected = "I cannot open that link, so please tell me ".repeat(4);
    let rejected_titles = ["Code changes", "Friendly greeting", long_rejected.as_str()];
    for rejected in rejected_titles {
        let rejected = rejected.to_owned();
        let fixture = StoreFixture::new("")?;
        let provider = sync_title_provider(move |request| {
            let text = last_content(request);
            if text.contains(ANSWER) {
                json_response("Gateway restart", false)
            } else {
                json_response(&rejected, true)
            }
        });
        let followup = fixture.followup(OPENER, Arc::clone(&provider), false, false, None);
        let _ = maybe_auto_title(
            Arc::clone(&fixture.store),
            &fixture.id,
            OPENER,
            fixture.auto_options(followup.clone(), Arc::clone(&provider), None),
        );
        wait_for_title_upgrades(WAIT).await;
        assert_eq!(fixture.source()?, Some(TitleSource::Derived));
        assert!(followup.needed());

        followup.answer(ANSWER);
        wait_for_title_upgrades(WAIT).await;
        assert_eq!(fixture.title()?, Some("Gateway restart".to_owned()));
        assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    }

    for (in_reasoning, flagged) in [
        (
            false,
            "{\"title\": \"\", \"needs_context\": true}".to_owned(),
        ),
        (
            true,
            "{\"title\": \"\", \"needs_context\": true}".to_owned(),
        ),
    ] {
        let fixture = StoreFixture::new("")?;
        let provider = sync_title_provider(move |request| {
            let text = last_content(request);
            if text.contains(ANSWER) {
                json_response("Gateway restart", false)
            } else if in_reasoning {
                response_with("", Some(flagged.as_str()), "stop")
            } else {
                text_response(&flagged)
            }
        });
        let followup = fixture.followup(OPENER, Arc::clone(&provider), false, false, None);
        let _ = maybe_auto_title(
            Arc::clone(&fixture.store),
            &fixture.id,
            OPENER,
            fixture.auto_options(followup.clone(), Arc::clone(&provider), None),
        );
        wait_for_title_upgrades(WAIT).await;
        assert!(followup.needed());
        followup.answer(ANSWER);
        wait_for_title_upgrades(WAIT).await;
        assert_eq!(fixture.title()?, Some("Gateway restart".to_owned()));
        assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    }
    Ok(())
}

#[tokio::test]
async fn followup_repeated_title_keeps_own_number_and_drops_early_number() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    fixture
        .store
        .create_session(&session_metadata("other-chat", "Gateway restart"))?;
    let provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) || text.contains(PROGRESS) {
            json_response("Gateway restart", false)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let followup = fixture.followup(OPENER, Arc::clone(&provider), false, false, None);
    let _ = maybe_auto_title(
        Arc::clone(&fixture.store),
        &fixture.id,
        OPENER,
        fixture.auto_options(followup.clone(), Arc::clone(&provider), None),
    );
    wait_for_title_upgrades(WAIT).await;
    followup.progress(PROGRESS);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Gateway restart #2".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Derived));

    followup.answer(ANSWER);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Gateway restart #2".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));

    let early_fixture = StoreFixture::new("")?;
    let early_provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) {
            json_response("Gateway restart", false)
        } else if text.contains(PROGRESS) {
            json_response("Gateway restart #42", false)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let early_followup =
        early_fixture.followup(OPENER, Arc::clone(&early_provider), false, false, None);
    let _ = maybe_auto_title(
        Arc::clone(&early_fixture.store),
        &early_fixture.id,
        OPENER,
        early_fixture.auto_options(early_followup.clone(), Arc::clone(&early_provider), None),
    );
    wait_for_title_upgrades(WAIT).await;
    early_followup.progress(PROGRESS);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(
        early_fixture.title()?,
        Some("Gateway restart #42".to_owned())
    );
    early_followup.answer(ANSWER);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(early_fixture.title()?, Some("Gateway restart".to_owned()));
    assert_eq!(early_fixture.source()?, Some(TitleSource::Llm));
    Ok(())
}

#[tokio::test]
async fn followup_bare_attachment_never_sends_its_path() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    let provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains("What the assistant found") {
            json_response("Quarterly budget review", false)
        } else {
            json_response("Unexpected title", false)
        }
    });
    let attachment = "@file:`/tmp/private/budget.xlsx`";
    let followup = fixture.followup(attachment, Arc::clone(&provider), false, false, None);
    let outcome = maybe_auto_title(
        Arc::clone(&fixture.store),
        &fixture.id,
        attachment,
        fixture.auto_options(followup.clone(), Arc::clone(&provider), None),
    );
    assert!(outcome.deferred_upgrade.is_none());
    assert_eq!(provider.request_count(), 0);
    assert!(followup.needed());
    assert_eq!(fixture.title()?, Some(String::new()));

    followup.progress("The budget is over by ten percent.");
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Quarterly budget review".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Derived));
    let asked = provider
        .last_user_content()
        .ok_or_else(|| HermesError::Validation("missing title request".to_owned()))?;
    assert!(asked.contains("The budget is over by ten percent."));
    assert!(!asked.contains("/tmp/private"));
    assert!(!asked.contains("budget.xlsx"));
    Ok(())
}

#[tokio::test]
async fn followup_later_screenshot_does_not_rename_the_chat() -> HermesResult<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_for_main = Arc::clone(&calls);
    let main_provider = TestProvider::new("main-test", move |_request| {
        let call = calls_for_main.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if call == 0 {
                Err(HermesError::Cancelled("fixture turn cancelled".to_owned()))
            } else {
                Ok(text_response(ANSWER))
            }
        })
    });
    let title_provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) {
            json_response("Should not rename", false)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let first = run_turn(&fixture.agent, &fixture.session_id, OPENER).await;
    assert!(first.is_err());
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Discord thread link".to_owned()));
    assert_eq!(title_provider.request_count(), 1);

    let screenshot = "[Image attached at: /tmp/private/shot.png]";
    let second = run_turn(&fixture.agent, &fixture.session_id, screenshot).await;
    assert!(second.is_ok());
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Discord thread link".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Derived));
    assert_eq!(title_provider.request_count(), 1);
    Ok(())
}

#[tokio::test]
async fn followup_deferred_upgrade_follows_failover() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    let provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) {
            json_response("Gateway restart", false)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let active_model = Arc::new(Mutex::new("model-a".to_owned()));
    let active_for_validator = Arc::clone(&active_model);
    let followup = TitleFollowup::new(TitleFollowupConfig {
        store: Arc::clone(&fixture.store),
        session_id: fixture.id.clone(),
        profile_home: fixture.profile_home.clone(),
        user_message: OPENER.to_owned(),
        content_attached: false,
        title_preview: None,
        title_model: Some(TitleModel::new(
            Arc::clone(&provider) as Arc<dyn LlmProvider>,
            "title-model",
        )),
        runtime: fixture.runtime(),
        runtime_validator: Some(Arc::new(move || {
            lock(&active_for_validator).as_str() == "model-a"
        })),
        title_callback: None,
        secrets: None,
        auto_title_enabled: true,
        model_upgrade_enabled: true,
        upgrade_must_wait_for_turn: true,
    });
    let mut options = fixture.auto_options(followup.clone(), Arc::clone(&provider), None);
    options.upgrade_must_wait_for_turn = true;
    let outcome = maybe_auto_title(Arc::clone(&fixture.store), &fixture.id, OPENER, options);
    assert!(outcome.deferred_upgrade.is_some());
    assert_eq!(provider.request_count(), 0);

    *lock(&active_model) = "fallback-model".to_owned();
    let active_after = Arc::clone(&active_model);
    let runtime = TitleRuntime {
        model: "fallback-model".to_owned(),
        ..fixture.runtime()
    };
    followup.follow(
        &fixture.id,
        runtime,
        Some(Arc::new(move || {
            lock(&active_after).as_str() == "fallback-model"
        })),
    );
    if let Some(upgrade) = outcome.deferred_upgrade {
        upgrade.start();
    }
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Discord thread link".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Derived));

    followup.answer(ANSWER);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Gateway restart".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    assert_eq!(provider.request_count(), 2);
    Ok(())
}

#[test]
fn subagent_keeps_first_goal() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    assert_eq!(
        apply_subagent_title(&fixture.store, &fixture.id, "Audit the billing module"),
        Some("Subagent: Audit the billing module".to_owned())
    );
    assert_eq!(
        apply_subagent_title(&fixture.store, &fixture.id, "Now check the tests"),
        None
    );
    assert_eq!(
        fixture.title()?,
        Some("Subagent: Audit the billing module".to_owned())
    );
    assert_eq!(fixture.source()?, Some(TitleSource::Derived));
    Ok(())
}

#[test]
fn title_settings_reads_controls_and_wait_policy() -> HermesResult<()> {
    let route: AuxiliaryRouteConfig =
        serde_yaml_ng::from_str("enabled: false\nmodel_upgrade_enabled: false\nlanguage: French\n")
            .map_err(|error| HermesError::Config(error.to_string()))?;
    assert_eq!(
        title_settings(&HermesConfig {
            auxiliary: [("title_generation".to_owned(), route.clone())]
                .into_iter()
                .collect(),
            ..HermesConfig::default()
        }),
        hermes_agent::title_generator::TitleSettings {
            enabled: false,
            model_upgrade_enabled: false,
            language: "French".to_owned(),
        }
    );

    let mut config = HermesConfig {
        provider: "custom".to_owned(),
        base_url: Some("http://127.0.0.1:1234/v1".to_owned()),
        ..HermesConfig::default()
    };
    config.auxiliary.insert(
        "title_generation".to_owned(),
        AuxiliaryRouteConfig::default(),
    );
    assert!(title_upgrade_must_wait_for_turn(&config));

    config.auxiliary.insert(
        "title_generation".to_owned(),
        AuxiliaryRouteConfig {
            provider: Some("openrouter".to_owned()),
            base_url: Some("https://openrouter.example/v1".to_owned()),
            ..AuxiliaryRouteConfig::default()
        },
    );
    assert!(!title_upgrade_must_wait_for_turn(&config));
    Ok(())
}

#[tokio::test]
async fn engine_tool_round_titles_from_progress_and_answer() -> HermesResult<()> {
    let main_provider = Queue::new(vec![
        tool_call_response("I'll open the thread.", "call-1"),
        tool_call_response(PROGRESS, "call-2"),
        text_response(ANSWER),
    ])
    .provider();
    let title_provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) {
            json_response("Gateway restart without dropping sessions", false)
        } else if text.contains(PROGRESS) {
            json_response("Gateway restart", false)
        } else if text.contains("I'll open the thread") {
            json_response("Plan should not be titled", false)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let outcome = run_turn(&fixture.agent, &fixture.session_id, OPENER).await?;
    assert_eq!(outcome.final_response, ANSWER);
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(
        fixture.title()?,
        Some("Gateway restart without dropping sessions".to_owned())
    );
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    let requests = title_provider.requests();
    assert_eq!(requests.len(), 3);
    let asked = requests.iter().map(last_content).collect::<Vec<_>>();
    assert!(
        asked
            .iter()
            .all(|text| !text.contains("I'll open the thread"))
    );
    assert!(asked.iter().any(|text| text.contains(PROGRESS)));
    assert!(asked.iter().any(|text| text.contains(ANSWER)));
    Ok(())
}

#[tokio::test]
async fn engine_media_only_recording_named_from_reply_without_folder() -> HermesResult<()> {
    let main_provider =
        Queue::new(vec![text_response("The recording is Monday's standup.")]).provider();
    let title_provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains("Monday's standup") {
            json_response("Standup recording summary", false)
        } else {
            json_response("Unexpected title", false)
        }
    });
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let audio_opener = "[Audio attached at: /tmp/private/standup.mp3 | 0m40s]";
    let outcome = run_turn(&fixture.agent, &fixture.session_id, audio_opener).await?;
    assert_eq!(outcome.final_response, "The recording is Monday's standup.");
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(
        fixture.title()?,
        Some("Standup recording summary".to_owned())
    );
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    assert_eq!(title_provider.request_count(), 1);
    let asked = title_provider
        .last_user_content()
        .ok_or_else(|| HermesError::Validation("missing recording title request".to_owned()))?;
    assert!(asked.contains("Monday's standup"));
    assert!(!asked.contains("/tmp/private"));
    Ok(())
}

#[tokio::test]
async fn engine_fix_with_file_keeps_folder_private() -> HermesResult<()> {
    let main_provider = Queue::new(vec![text_response("The sidebar is garbled.")]).provider();
    let title_provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains("What the assistant found") && text.contains("sidebar") {
            json_response("Garbled sidebar text", false)
        } else if text.contains("fix") {
            json_response("Fix attached file", true)
        } else {
            json_response("Unexpected title", false)
        }
    });
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let message = "fix\n\n[Image attached at: /tmp/private/shot.png]";
    let _ = run_turn(&fixture.agent, &fixture.session_id, message).await?;
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(fixture.title()?, Some("Garbled sidebar text".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    let requests = title_provider.requests();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        let asked = last_content(request);
        assert!(asked.contains("fix"));
        assert!(asked.contains(" attached at: "));
        assert!(asked.contains("shot.png"));
        assert!(!asked.contains("/tmp/private"));
    }
    Ok(())
}

#[tokio::test]
async fn engine_screenshot_caption_names_from_first_look() -> HermesResult<()> {
    let main_provider = Queue::new(vec![
        tool_call_response("The screenshot shows garbled sidebar text.", "call-1"),
        text_response(ANSWER),
    ])
    .provider();
    let title_provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) {
            json_response("Sidebar text garbled after resume", false)
        } else if text.contains("garbled sidebar") {
            json_response("Garbled sidebar text", false)
        } else {
            json_response("Image content description", true)
        }
    });
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let message = "What do you see in this image?\n\n[Image attached at: /tmp/private/shot.png]";
    let _ = run_turn(&fixture.agent, &fixture.session_id, message).await?;
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(
        fixture.title()?,
        Some("Sidebar text garbled after resume".to_owned())
    );
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    let asked = title_provider
        .requests()
        .iter()
        .map(last_content)
        .collect::<Vec<_>>();
    assert!(asked.iter().any(|text| text.contains("garbled sidebar")));
    assert!(asked.iter().any(|text| text.contains(ANSWER)));
    assert!(asked.iter().all(|text| !text.contains("/tmp/private")));
    Ok(())
}

#[tokio::test]
async fn engine_plugin_held_progress_never_reaches_title() -> HermesResult<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_for_main = Arc::clone(&calls);
    let main_provider = TestProvider::new("main-test", move |_request| {
        let call = calls_for_main.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if call == 0 {
                Ok(tool_call_response(PROGRESS, "call-1"))
            } else {
                Err(HermesError::Cancelled("fixture turn cancelled".to_owned()))
            }
        })
    });
    let title_provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains("What the assistant found") {
            json_response("Leaked update", false)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let result = fixture
        .agent
        .run_turn_with_execution_context(
            &fixture.session_id,
            OPENER,
            cancel_rx,
            TurnExecutionContext {
                hold_stream: true,
                ..TurnExecutionContext::default()
            },
        )
        .await;
    assert!(result.is_err());
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(title_provider.request_count(), 1);
    assert_eq!(fixture.title()?, Some("Discord thread link".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Derived));
    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn overlapping_sessions_keep_stream_holds_isolated() -> HermesResult<()> {
    let (held_started_tx, mut held_started_rx) = mpsc::unbounded_channel();
    let (unheld_started_tx, mut unheld_started_rx) = mpsc::unbounded_channel();
    let release_held = Arc::new(Notify::new());
    let release_unheld = Arc::new(Notify::new());
    let release_held_for_provider = Arc::clone(&release_held);
    let release_unheld_for_provider = Arc::clone(&release_unheld);
    let main_provider = TestProvider::new("main-test", move |request| {
        let text = last_content(&request);
        let held_started_tx = held_started_tx.clone();
        let unheld_started_tx = unheld_started_tx.clone();
        let release_held = Arc::clone(&release_held_for_provider);
        let release_unheld = Arc::clone(&release_unheld_for_provider);
        Box::pin(async move {
            if text.contains("unheld-session") {
                let _ = unheld_started_tx.send(());
                release_unheld.notified().await;
            } else {
                let _ = held_started_tx.send(());
                release_held.notified().await;
            }
            Ok(text_response(ANSWER))
        })
    });
    let title_provider = sync_title_provider(|_| json_response("Isolated sessions", false));
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let held_session = fixture.session_id.clone();
    let unheld_session = fixture.agent.new_session("", "cli")?.id;

    let held_agent = fixture.agent.clone();
    let held_session_for_turn = held_session.clone();
    let held_turn = tokio::spawn(async move {
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        held_agent
            .run_turn_with_execution_context(
                &held_session_for_turn,
                "held-session opener",
                cancel_rx,
                TurnExecutionContext {
                    hold_stream: true,
                    ..TurnExecutionContext::default()
                },
            )
            .await
    });
    let held_started = timeout(WAIT, held_started_rx.recv()).await;
    assert!(matches!(held_started, Ok(Some(()))));
    assert!(fixture.agent.is_session_stream_held(&held_session));
    assert!(!fixture.agent.is_session_stream_held(&unheld_session));

    let unheld_agent = fixture.agent.clone();
    let unheld_session_for_turn = unheld_session.clone();
    let unheld_turn = tokio::spawn(async move {
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        unheld_agent
            .run_turn_with_execution_context(
                &unheld_session_for_turn,
                "unheld-session opener",
                cancel_rx,
                TurnExecutionContext::default(),
            )
            .await
    });
    let unheld_started = timeout(WAIT, unheld_started_rx.recv()).await;
    assert!(matches!(unheld_started, Ok(Some(()))));
    assert!(fixture.agent.is_session_stream_held(&held_session));
    assert!(!fixture.agent.is_session_stream_held(&unheld_session));

    release_unheld.notify_one();
    let unheld_outcome = unheld_turn
        .await
        .map_err(|error| HermesError::Storage(error.to_string()))??;
    assert_eq!(unheld_outcome.final_response, ANSWER);
    assert!(
        fixture.agent.is_session_stream_held(&held_session),
        "the unheld session finishing must not clear the held session's stream hold"
    );
    assert!(!fixture.agent.is_session_stream_held(&unheld_session));

    fixture.agent.set_session_stream_held(&unheld_session, true);
    assert!(fixture.agent.is_session_stream_held(&unheld_session));
    assert!(fixture.agent.is_session_stream_held(&held_session));
    fixture
        .agent
        .set_session_stream_held(&unheld_session, false);
    assert!(!fixture.agent.is_session_stream_held(&unheld_session));
    assert!(fixture.agent.is_session_stream_held(&held_session));

    release_held.notify_one();
    let held_outcome = held_turn
        .await
        .map_err(|error| HermesError::Storage(error.to_string()))??;
    assert_eq!(held_outcome.final_response, ANSWER);
    assert!(!fixture.agent.is_session_stream_held(&held_session));
    assert!(!fixture.agent.is_session_stream_held(&unheld_session));
    wait_for_title_upgrades(WAIT).await;
    Ok(())
}

#[tokio::test]
async fn engine_failed_stopped_and_no_reply_turns_do_not_settle() -> HermesResult<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_for_main = Arc::clone(&calls);
    let main_provider = TestProvider::new("main-test", move |_request| {
        let call = calls_for_main.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if call == 0 {
                Err(HermesError::Cancelled("fixture turn cancelled".to_owned()))
            } else {
                Ok(text_response(ANSWER))
            }
        })
    });
    let title_provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) {
            json_response("Gateway restart without dropping sessions", false)
        } else if text.contains("keep going") {
            json_response("Unclear request", true)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let failed = run_turn(&fixture.agent, &fixture.session_id, OPENER).await;
    assert!(failed.is_err());
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(fixture.title()?, Some("Discord thread link".to_owned()));
    assert_eq!(title_provider.request_count(), 1);

    settle_title_from_answer(&fixture.agent, &fixture.session_id, Some(ANSWER), true);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(title_provider.request_count(), 1);

    settle_title_from_answer(
        &fixture.agent,
        &fixture.session_id,
        Some("Model returned no reply"),
        false,
    );
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(title_provider.request_count(), 1);

    let second = run_turn(&fixture.agent, &fixture.session_id, "keep going").await?;
    assert_eq!(second.final_response, ANSWER);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(
        fixture.title()?,
        Some("Gateway restart without dropping sessions".to_owned())
    );
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    assert_eq!(title_provider.request_count(), 3);

    let empty_main = TestProvider::new("empty-main", |_request| {
        Box::pin(async { Ok(text_response("")) })
    });
    let empty_title = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains("What the assistant found") {
            json_response("Model returned no reply", false)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let empty_fixture = EngineFixture::new(
        HermesConfig::default(),
        empty_main,
        Arc::clone(&empty_title),
        "",
    )?;
    let empty = run_turn(&empty_fixture.agent, &empty_fixture.session_id, OPENER).await;
    assert!(empty.is_err());
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(
        empty_fixture.title()?,
        Some("Discord thread link".to_owned())
    );
    assert_eq!(empty_title.request_count(), 1);
    Ok(())
}

#[tokio::test]
async fn engine_shared_endpoint_defers_title_until_answer() -> HermesResult<()> {
    let mut config = HermesConfig {
        provider: "custom".to_owned(),
        base_url: Some("http://127.0.0.1:1234/v1".to_owned()),
        ..HermesConfig::default()
    };
    config.auxiliary.insert(
        "title_generation".to_owned(),
        AuxiliaryRouteConfig::default(),
    );
    assert!(title_upgrade_must_wait_for_turn(&config));

    let observed_during_turn = Arc::new(AtomicUsize::new(0));
    let title_provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains(ANSWER) {
            json_response("Gateway restart without dropping sessions", false)
        } else {
            json_response("Discord thread link", true)
        }
    });
    let observed_clone = Arc::clone(&observed_during_turn);
    let title_for_main = Arc::clone(&title_provider);
    let main_provider = TestProvider::new("main-test", move |_request| {
        let observed_clone = Arc::clone(&observed_clone);
        let title_for_main = Arc::clone(&title_for_main);
        Box::pin(async move {
            for _ in 0..32 {
                tokio::task::yield_now().await;
            }
            observed_clone.store(title_for_main.request_count(), Ordering::SeqCst);
            Ok(text_response(ANSWER))
        })
    });
    let fixture = EngineFixture::new(config, main_provider, Arc::clone(&title_provider), "")?;
    let outcome = run_turn(&fixture.agent, &fixture.session_id, OPENER).await?;
    assert_eq!(outcome.final_response, ANSWER);
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(observed_during_turn.load(Ordering::SeqCst), 0);
    assert_eq!(
        fixture.title()?,
        Some("Gateway restart without dropping sessions".to_owned())
    );
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    assert_eq!(title_provider.request_count(), 2);
    Ok(())
}

#[tokio::test]
async fn engine_oneshot_agent_skips_title_and_sends_no_title_request() -> HermesResult<()> {
    // The same opener names a chat on an ordinary agent, so the zero below
    // comes from the one-shot marker and not from the fixture.
    let control_title = sync_title_provider(|_request| json_response("Discord thread link", false));
    let control = EngineFixture::new(
        HermesConfig::default(),
        Queue::new(vec![text_response(ANSWER)]).provider(),
        Arc::clone(&control_title),
        "",
    )?;
    let outcome = run_turn(&control.agent, &control.session_id, OPENER).await?;
    assert_eq!(outcome.final_response, ANSWER);
    wait_for_title_upgrades(WAIT).await;
    assert_eq!(control.title()?, Some("Discord thread link".to_owned()));
    assert_eq!(control_title.request_count(), 1);

    let title_provider = sync_title_provider(|_request| {
        json_response("One-shot title must never be requested", false)
    });
    let main_provider = Queue::new(vec![text_response(ANSWER)]).provider();
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        Arc::clone(&main_provider),
        Arc::clone(&title_provider),
        "",
    )?;
    let agent = fixture.agent.clone().with_oneshot(true);
    let outcome = run_turn(&agent, &fixture.session_id, OPENER).await?;
    assert_eq!(outcome.final_response, ANSWER);
    wait_for_title_upgrades(WAIT).await;

    // The one-shot answered from exactly one provider request: no second
    // paid call asked a title model to name a session nobody can see.
    assert_eq!(main_provider.request_count(), 1);
    assert_eq!(title_provider.request_count(), 0);
    assert_eq!(fixture.title()?, Some(String::new()));
    assert_eq!(fixture.source()?, None);
    Ok(())
}

#[tokio::test]
async fn engine_cron_and_oneshot_platforms_are_never_auto_titled() -> HermesResult<()> {
    let title_provider =
        sync_title_provider(|_request| json_response("Untitled platform title", false));
    let main_provider = Queue::new(vec![text_response(ANSWER), text_response(ANSWER)]).provider();
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        Arc::clone(&main_provider),
        Arc::clone(&title_provider),
        "",
    )?;
    let mut sessions = Vec::new();
    for platform in ["cron", "oneshot"] {
        // A scheduled run names its own session; a one-shot session is
        // hidden from every picker. Neither is titled, titled route or not.
        let session = fixture
            .agent
            .new_session("Named by its own run", platform)?;
        let outcome = run_turn(&fixture.agent, &session.id, OPENER).await?;
        assert_eq!(outcome.final_response, ANSWER);
        sessions.push(session.id);
    }
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(main_provider.request_count(), 2);
    assert_eq!(title_provider.request_count(), 0);
    for session_id in &sessions {
        assert_eq!(
            fixture.store.get_title(session_id)?,
            Some("Named by its own run".to_owned())
        );
        assert_eq!(fixture.store.get_title_source(session_id)?, None);
    }
    Ok(())
}

#[tokio::test]
async fn engine_failover_rebinds_answer_title_request() -> HermesResult<()> {
    let (opener_started_tx, mut opener_started_rx) = mpsc::unbounded_channel();
    let title_provider = TestProvider::new("title-test", move |request| {
        let text = last_content(&request);
        let opener_started_tx = opener_started_tx.clone();
        Box::pin(async move {
            if text.contains(ANSWER) {
                Ok(json_response("Gateway restart", false))
            } else {
                let _ = opener_started_tx.send(());
                Ok(json_response("Discord thread link", true))
            }
        })
    });
    let (main_started_tx, mut main_started_rx) = mpsc::unbounded_channel();
    let release = Arc::new(Notify::new());
    let release_for_main = Arc::clone(&release);
    let main_provider = TestProvider::new("main-test", move |_request| {
        let main_started_tx = main_started_tx.clone();
        let release = Arc::clone(&release_for_main);
        Box::pin(async move {
            let _ = main_started_tx.send(());
            release.notified().await;
            Ok(text_response(ANSWER))
        })
    });
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let agent = fixture.agent.clone();
    let session_id = fixture.session_id.clone();
    let turn = tokio::spawn(async move {
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        agent.run_turn(&session_id, OPENER, cancel_rx).await
    });

    let main_started = timeout(WAIT, main_started_rx.recv()).await;
    assert!(matches!(main_started, Ok(Some(()))));
    let opener_started = timeout(WAIT, opener_started_rx.recv()).await;
    assert!(matches!(opener_started, Ok(Some(()))));
    fixture.agent.set_model("fallback-model")?;
    release.notify_one();
    let outcome = turn
        .await
        .map_err(|error| HermesError::Storage(error.to_string()))??;
    assert_eq!(outcome.final_response, ANSWER);
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(fixture.title()?, Some("Gateway restart".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    assert_eq!(title_provider.request_count(), 2);
    Ok(())
}

#[tokio::test]
async fn every_upstream_credential_query_key_is_redacted_before_the_title_model() -> HermesResult<()>
{
    let provider = sync_title_provider(|_| json_response("Gateway restart", false));
    let model = TitleModel::new(Arc::clone(&provider) as Arc<dyn LlmProvider>, "title-model");
    let keys = [
        "access_token",
        "refresh_token",
        "id_token",
        "token",
        "api_key",
        "apikey",
        "client_secret",
        "password",
        "auth",
        "jwt",
        "session",
        "secret",
        "key",
        "code",
        "signature",
        "x-amz-signature",
        "x-goog-signature",
        "sig",
        "usertoken",
        "X-Amz-Signature",
        "UserToken",
    ];
    for (index, key) in keys.into_iter().enumerate() {
        let value = format!("fixture-{index}-{key}-value");
        let opener = format!("investigate https://files.example/log?{key}={value}&ok=1");
        let reply = request_title(&model, &opener, TitleRequestOptions::default()).await;
        assert_eq!(reply.title.as_deref(), Some("Gateway restart"));
        let asked = provider
            .last_user_content()
            .ok_or_else(|| HermesError::Validation("missing title request".to_owned()))?;
        assert!(!asked.contains(&value), "query key {key} leaked: {asked}");
        assert!(asked.contains("ok=1"), "public parameter lost: {asked}");
    }
    Ok(())
}

#[tokio::test]
async fn title_call_usage_is_recorded_and_metadata_carries_session_lineage() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    let usage = TokenUsage {
        input_tokens: 37,
        output_tokens: 9,
        cache_read_tokens: 3,
        cache_write_tokens: 2,
        reasoning_tokens: 1,
    };
    let provider = sync_title_provider(move |_| {
        let mut response = json_response("Discord thread link", true);
        response.usage = usage;
        response
    });
    let followup = fixture.followup(OPENER, Arc::clone(&provider), false, false, None);
    let _ = maybe_auto_title(
        Arc::clone(&fixture.store),
        &fixture.id,
        OPENER,
        fixture.auto_options(followup, Arc::clone(&provider), None),
    );
    wait_for_title_upgrades(WAIT).await;
    let request = provider
        .requests()
        .into_iter()
        .next()
        .ok_or_else(|| HermesError::Validation("missing title request".to_owned()))?;
    let metadata = request
        .auxiliary_metadata
        .ok_or_else(|| HermesError::Validation("missing title metadata".to_owned()))?;
    assert_eq!(metadata["session_id"].as_str(), Some(fixture.id.as_str()));
    assert_eq!(
        metadata["conversation_id"].as_str(),
        Some(fixture.id.as_str())
    );
    assert_eq!(metadata["lineage_root"].as_str(), Some(fixture.id.as_str()));

    let session = fixture
        .store
        .get_session(&fixture.id)?
        .ok_or_else(|| HermesError::NotFound(fixture.id.0.clone()))?;
    assert_eq!(session.usage, usage);
    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn title_call_usage_during_turn_survives_main_usage_flush() -> HermesResult<()> {
    let title_usage = TokenUsage {
        input_tokens: 37,
        output_tokens: 9,
        cache_read_tokens: 3,
        cache_write_tokens: 2,
        reasoning_tokens: 1,
    };
    let main_first_usage = TokenUsage {
        input_tokens: 11,
        output_tokens: 4,
        ..TokenUsage::default()
    };
    let main_second_usage = TokenUsage {
        input_tokens: 19,
        output_tokens: 6,
        ..TokenUsage::default()
    };
    let (progress_title_tx, mut progress_title_rx) = mpsc::unbounded_channel();
    let title_provider = TestProvider::new("title-test", move |request| {
        let text = last_content(&request);
        let progress_title_tx = progress_title_tx.clone();
        Box::pin(async move {
            if text.contains(PROGRESS) {
                let _ = progress_title_tx.send(());
                let mut response = json_response("Gateway restart from title", false);
                response.usage = title_usage;
                Ok(response)
            } else if text.contains(ANSWER) {
                Ok(json_response("Gateway restart from title", false))
            } else {
                Ok(json_response("Discord thread link", true))
            }
        })
    });
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_for_main = Arc::clone(&calls);
    let release_final = Arc::new(Notify::new());
    let release_final_for_provider = Arc::clone(&release_final);
    let main_provider = TestProvider::new("main-test", move |_request| {
        let call = calls_for_main.fetch_add(1, Ordering::SeqCst);
        let release_final = Arc::clone(&release_final_for_provider);
        Box::pin(async move {
            if call == 0 {
                let mut response = tool_call_response(PROGRESS, "call-1");
                response.usage = main_first_usage;
                Ok(response)
            } else {
                release_final.notified().await;
                let mut response = text_response(ANSWER);
                response.usage = main_second_usage;
                Ok(response)
            }
        })
    });
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let agent = fixture.agent.clone();
    let session_id = fixture.session_id.clone();
    let turn = tokio::spawn(async move {
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        agent
            .run_turn(
                &session_id,
                "What do you see in this image?\n\n[Image attached at: /tmp/private/shot.png]",
                cancel_rx,
            )
            .await
    });

    let progress_title = timeout(WAIT, progress_title_rx.recv()).await;
    assert!(matches!(progress_title, Ok(Some(()))));
    let deadline = tokio::time::Instant::now() + WAIT;
    loop {
        let stored = fixture
            .store
            .get_session(&fixture.session_id)?
            .ok_or_else(|| HermesError::NotFound(fixture.session_id.0.clone()))?;
        if stored.usage == title_usage {
            break;
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(HermesError::Validation(
                "title-call usage was not recorded during the turn".to_owned(),
            ));
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    release_final.notify_one();
    let outcome = turn
        .await
        .map_err(|error| HermesError::Storage(error.to_string()))??;
    assert_eq!(outcome.final_response, ANSWER);
    wait_for_title_upgrades(WAIT).await;

    let mut main_usage = main_first_usage;
    main_usage.add_assign(main_second_usage);
    assert_eq!(outcome.usage, main_usage);
    let mut expected = title_usage;
    expected.add_assign(main_usage);
    let stored = fixture
        .store
        .get_session(&fixture.session_id)?
        .ok_or_else(|| HermesError::NotFound(fixture.session_id.0.clone()))?;
    assert_eq!(
        stored.usage, expected,
        "the title-call usage increment must survive the main turn's usage flush"
    );
    Ok(())
}

#[tokio::test]
async fn engine_bare_screenshot_is_named_through_progress_and_answer() -> HermesResult<()> {
    let main_provider = Queue::new(vec![
        tool_call_response("The screenshot shows garbled sidebar text.", "call-1"),
        text_response("The sidebar text is garbled after resume."),
    ])
    .provider();
    let title_provider = sync_title_provider(|request| {
        let text = last_content(request);
        if text.contains("garbled after resume") {
            json_response("Sidebar text garbled after resume", false)
        } else if text.contains("garbled sidebar text") {
            json_response("Garbled sidebar text", false)
        } else {
            json_response("Unexpected title", false)
        }
    });
    let fixture = EngineFixture::new(
        HermesConfig::default(),
        main_provider,
        Arc::clone(&title_provider),
        "",
    )?;
    let screenshot = "[Image attached at: /tmp/private/shot.png]";
    let _ = run_turn(&fixture.agent, &fixture.session_id, screenshot).await?;
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(
        fixture.title()?,
        Some("Sidebar text garbled after resume".to_owned())
    );
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    let requests = title_provider.requests();
    assert_eq!(requests.len(), 2);
    let asked = requests.iter().map(last_content).collect::<Vec<_>>();
    assert!(
        asked
            .iter()
            .any(|text| text.contains("garbled sidebar text"))
    );
    assert!(
        asked
            .iter()
            .any(|text| text.contains("garbled after resume"))
    );
    assert!(asked.iter().all(|text| !text.contains("/tmp/private")));
    Ok(())
}

#[tokio::test]
async fn followup_two_quick_screenshots_are_named_after_the_first() -> HermesResult<()> {
    let fixture = StoreFixture::new("")?;
    let (started_tx, mut started_rx) = mpsc::unbounded_channel();
    let release = Arc::new(Notify::new());
    let release_for_provider = Arc::clone(&release);
    let provider = TestProvider::new("title-test", move |request| {
        let text = last_content(&request);
        let started_tx = started_tx.clone();
        let release = Arc::clone(&release_for_provider);
        Box::pin(async move {
            if text.contains("first answer") {
                let _ = started_tx.send(());
                release.notified().await;
                return Ok(json_response("First screenshot topic", false));
            }
            Ok(json_response("Second screenshot topic", false))
        })
    });
    let screenshot = "[Image attached at: /tmp/private/shot.png]";
    let first_followup = fixture.followup(screenshot, Arc::clone(&provider), false, false, None);
    first_followup.expect_answer();
    first_followup.answer("The first answer.");
    let started = timeout(WAIT, started_rx.recv()).await;
    assert!(matches!(started, Ok(Some(()))));

    let second_followup = fixture.followup(screenshot, Arc::clone(&provider), false, false, None);
    second_followup.expect_answer();
    second_followup.answer("The second one.");
    release.notify_one();
    wait_for_title_upgrades(WAIT).await;

    assert_eq!(fixture.title()?, Some("First screenshot topic".to_owned()));
    assert_eq!(fixture.source()?, Some(TitleSource::Llm));
    assert_eq!(provider.request_count(), 1);
    Ok(())
}

#[tokio::test]
async fn engine_unopenable_file_progression_after_tool_keeps_folder_private() -> HermesResult<()> {
    let notes = [
        "[The user attached an image: shot.png]\n[Examine it with the vision_analyze tool using image_url: /tmp/private/shot.png]",
        "[The user attached a video at: /tmp/private/clip.mp4]",
        "[The user attached an audio file at: /tmp/private/rec.mp3]",
        "[User sent audio: /tmp/private/rec.ogg]",
        "[The user sent a voice message: /tmp/private/rec.ogg (duration: 0:12)]",
        "[Shared attachment] file: /tmp/private/a.pdf",
        "[The user sent a video attachment: 'clip.mp4'. It is saved at: /tmp/private/clip.mp4. Its content is not inlined here.]",
        "[The user sent an image~ Here's what I can see:\na bar]\n[If you need a closer look, use vision_analyze with image_url: /tmp/private/shot.png ~]",
    ];
    for note in notes {
        let main_provider = Queue::new(vec![
            tool_call_response("It shows garbled sidebar text.", "call-1"),
            text_response("The sidebar text is garbled after resume."),
        ])
        .provider();
        let title_provider = sync_title_provider(|request| {
            let text = last_content(request);
            if text.contains("garbled after resume") {
                json_response("Sidebar text garbled after resume", false)
            } else if text.contains("garbled sidebar text") {
                json_response("Garbled sidebar text", false)
            } else if text.contains("fix") {
                json_response("Fix attached file", true)
            } else {
                json_response("Unexpected title", false)
            }
        });
        let fixture = EngineFixture::new(
            HermesConfig::default(),
            main_provider,
            Arc::clone(&title_provider),
            "",
        )?;
        let opener = format!("{note}\n\nfix");
        let _ = run_turn(&fixture.agent, &fixture.session_id, &opener).await?;
        wait_for_title_upgrades(WAIT).await;

        assert_eq!(
            fixture.title()?,
            Some("Sidebar text garbled after resume".to_owned()),
            "note: {note}"
        );
        assert_eq!(fixture.source()?, Some(TitleSource::Llm), "note: {note}");
        for request in title_provider.requests() {
            let asked = last_content(&request);
            assert!(!asked.contains("/tmp/private"), "folder leaked: {asked}");
        }
    }
    Ok(())
}

#[test]
fn redaction_masks_secret_values_and_credentials_in_urls() -> HermesResult<()> {
    let mut scope = SecretScope::in_memory();
    scope.set("TITLE_TEST_SECRET", "fixture-secret-value")?;
    let text = concat!(
        "use fixture-secret-value and ",
        "https://files.example/log?access_token=",
        "fixture-url-token-value&ok=1"
    )
    .to_owned();
    let redacted = hermes_agent::title_generator::redact_for_egress(&text, Some(&scope), true);
    assert!(!redacted.contains("fixture-secret-value"));
    assert!(!redacted.contains("fixture-url-token-value"));
    assert!(redacted.contains("ok=1"));
    Ok(())
}
