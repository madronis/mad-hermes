#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Grounded tests for model honoring on the OpenAI-compatible gateway endpoints.
//!
//! `/v1/chat/completions` and `/v1/responses` used to echo a request's `model`
//! back even when the gateway ran another one, which made clients believe a
//! model pin worked. These tests pin the ported behavior:
//!
//! - a bare `model` is opt-in (`gateway.direct_model_requests`, off by
//!   default): when it is off the value is ignored and the response names the
//!   model that served the turn, never the ignored value;
//! - when it is on, the selected model runs the turn, while the response still
//!   names the model the provider reported as having served it;
//! - asking for the advertised agent model is not a selection;
//! - a selected model the provider rejects is OpenAI's `404 model_not_found`
//!   (param `model`), on every door including a stream, while an ignored model
//!   is never blamed for the default's failure;
//! - a fallback route's `404` is attributed to the fallback model it actually
//!   refused, never to the model the client selected.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::{GatewayConfig, HermesConfig, HermesHome, HermesResult, Message};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{GatewayState, SessionTurnCoordinator, TurnControls, build_router};
use hermes_providers::{
    ChatRequest, ChatResponse, ChunkSender, FallbackEntry, FallbackProvider, LlmProvider,
    ProviderError, StreamChunk,
};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

/// The agent's configured model, the name `GET /v1/models` advertises.
const ADVERTISED: &str = "advertised-model";
/// A bare model a client asks for.
const CHOSEN: &str = "chosen-model";
/// Another bare model a client asks for.
const OTHER: &str = "other-model";
/// The model the scripted provider reports as having served a turn.
const SERVED: &str = "served-by-provider";
/// The model a fallback route asks for instead of the selected one.
const FALLBACK_MODEL: &str = "fallback-model";
/// The model the fallback provider reports as having served the turn.
const FALLBACK_SERVED: &str = "fallback-served-model";
/// Provider failure that classifies as a missing model.
const MISSING_MODEL: &str = "HTTP 404: model not found";
/// A retryable failure that makes a fallback chain try its next route.
const OVERLOADED: &str = "HTTP 500: overloaded";

type ServedModels = Arc<Mutex<Vec<String>>>;

/// Scripted provider that records the model of every request it served and
/// either answers with its configured served model or returns a failure.
struct RecordingProvider {
    failure: Option<&'static str>,
    served_model: &'static str,
    served_models: ServedModels,
}

#[async_trait]
impl LlmProvider for RecordingProvider {
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "recording"
    }

    async fn complete(
        &self,
        request: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.served_models
            .lock()
            .unwrap()
            .push(request.model.clone());
        if let Some(failure) = self.failure {
            return Err(ProviderError::Http(failure.to_owned()).into());
        }
        let response = reply(self.served_model);
        if let Some(tx) = stream_tx {
            let disconnected = || ProviderError::Http("stream receiver disconnected".to_owned());
            tx.send(StreamChunk::TextDelta(response.message.content.clone()))
                .await
                .map_err(|_| disconnected())?;
            tx.send(StreamChunk::Done {
                finish_reason: response.finish_reason.clone(),
            })
            .await
            .map_err(|_| disconnected())?;
        }
        Ok(response)
    }
}

fn reply(served_model: &str) -> ChatResponse {
    ChatResponse {
        message: Message::assistant("ok", None, Vec::new()),
        usage: hermes_core::TokenUsage::default(),
        finish_reason: "stop".to_owned(),
        model: served_model.to_owned(),
    }
}

struct Fixture {
    base: String,
    served_models: ServedModels,
    _directory: TempDir,
    server: JoinHandle<()>,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

/// Serve a gateway whose agent runs on `ADVERTISED`, answering every turn
/// with a plain reply or rejecting the model as missing, under the given
/// bare-model passthrough setting.
async fn serve(direct_model_requests: bool, missing_model: bool) -> Fixture {
    let served_models: ServedModels = Arc::new(Mutex::new(Vec::new()));
    let provider = Arc::new(RecordingProvider {
        failure: missing_model.then_some(MISSING_MODEL),
        served_model: SERVED,
        served_models: Arc::clone(&served_models),
    });
    serve_with_provider(provider, direct_model_requests, served_models).await
}

/// Serve a gateway whose primary route always fails and whose one fallback
/// route either answers as `fallback_served` or fails with `fallback_failure`.
async fn serve_fallback(
    fallback_failure: Option<&'static str>,
    fallback_served: &'static str,
    direct_model_requests: bool,
) -> Fixture {
    let served_models: ServedModels = Arc::new(Mutex::new(Vec::new()));
    let primary = Arc::new(RecordingProvider {
        failure: Some(OVERLOADED),
        served_model: SERVED,
        served_models: Arc::clone(&served_models),
    });
    let fallback = Arc::new(RecordingProvider {
        failure: fallback_failure,
        served_model: fallback_served,
        served_models: Arc::clone(&served_models),
    });
    let provider = Arc::new(FallbackProvider::new(
        primary,
        vec![FallbackEntry::new(
            fallback,
            Some(FALLBACK_MODEL.to_owned()),
        )],
    ));
    serve_with_provider(provider, direct_model_requests, served_models).await
}

/// The second missing model refused by a fallback chain.
const SECOND_FALLBACK_MODEL: &str = "backup-model-b";

/// Serve a chain whose primary fails with `primary_failure` and whose fallback
/// routes each reject their own model as missing.
async fn serve_missing_model_chain(
    primary_failure: &'static str,
    fallback_models: &[&'static str],
) -> Fixture {
    let served_models: ServedModels = Arc::new(Mutex::new(Vec::new()));
    let primary = Arc::new(RecordingProvider {
        failure: Some(primary_failure),
        served_model: SERVED,
        served_models: Arc::clone(&served_models),
    });
    let fallbacks = fallback_models
        .iter()
        .map(|model| {
            let provider: Arc<dyn LlmProvider> = Arc::new(RecordingProvider {
                failure: Some(MISSING_MODEL),
                served_model: FALLBACK_SERVED,
                served_models: Arc::clone(&served_models),
            });
            FallbackEntry::new(provider, Some((*model).to_owned()))
        })
        .collect();
    let provider = Arc::new(FallbackProvider::new(primary, fallbacks));
    serve_with_provider(provider, true, served_models).await
}

async fn serve_with_provider(
    provider: Arc<dyn LlmProvider>,
    direct_model_requests: bool,
    served_models: ServedModels,
) -> Fixture {
    let directory = tempdir().unwrap();
    let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
    let workspace = directory.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let store = Arc::new(StateStore::open_in_memory().unwrap());
    let agent = Arc::new(
        AIAgent::new_scripted_with_provider(
            AgentConfig {
                config: HermesConfig {
                    model: ADVERTISED.to_owned(),
                    ..HermesConfig::default()
                },
                context_window: 32_768,
                workspace_root: workspace,
                home,
            },
            Arc::clone(&store),
            provider,
        )
        .unwrap(),
    );
    let cron =
        Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
    let state = Arc::new(GatewayState {
        agent,
        store,
        cron,
        coordinator: Arc::new(SessionTurnCoordinator::new()),
        controls: Arc::new(TurnControls::default()),
        pairing: Arc::new(Mutex::new(
            PairingGate::new(b"model-honoring-pairing").unwrap(),
        )),
        bearer_token: None,
        webhook_secret: None,
        whatsapp_app_secret: None,
        whatsapp_verify_token: None,
        msgraph_client_state: None,
        matrix_webhook_token: None,
        mattermost_webhook_token: None,
        signal_webhook_token: None,
        google_chat_webhook_token: None,
        line_channel_secret: None,
        bluebubbles_webhook_token: None,
        ntfy_webhook_token: None,
        dingtalk_webhook_token: None,
        feishu_webhook_token: None,
        wecom_webhook_token: None,
        weixin_webhook_token: None,
        qq_webhook_token: None,
        sms_webhook_token: None,
        email_webhook_token: None,
        irc_webhook_token: None,
        simplex_webhook_token: None,
        home_assistant_webhook_token: None,
        approval_broker: None,
        telegram_health: None,
        web_dist_dir: None,
        platform_outbox: None,
        config: GatewayConfig {
            direct_model_requests,
            ..GatewayConfig::default()
        },
    });
    let router = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    Fixture {
        base: format!("http://{address}"),
        served_models,
        _directory: directory,
        server,
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap()
}

async fn post(base: &str, route: &str, body: &Value) -> (reqwest::StatusCode, String) {
    let response = client()
        .post(format!("{base}{route}"))
        .json(body)
        .send()
        .await
        .unwrap();
    let status = response.status();
    (status, response.text().await.unwrap())
}

fn chat(model: &str) -> Value {
    json!({ "model": model, "messages": [{ "role": "user", "content": "hi" }] })
}

fn responses(model: &str) -> Value {
    json!({ "model": model, "input": "hi" })
}

/// Request body for `route` asking for `model`.
fn request_for(route: &str, model: &str) -> Value {
    if route == "/v1/chat/completions" {
        chat(model)
    } else {
        responses(model)
    }
}

const DOORS: [&str; 2] = ["/v1/chat/completions", "/v1/responses"];

fn served_models(fixture: &Fixture) -> Vec<String> {
    fixture.served_models.lock().unwrap().clone()
}

/// Parsed `data:` frames of a chat-completions stream, without `[DONE]`.
fn data_frames(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str(data).ok())
        .collect()
}

#[tokio::test]
async fn bare_model_is_ignored_until_the_opt_in_is_enabled() {
    for route in DOORS {
        let fixture = serve(false, false).await;
        let (status, text) = post(&fixture.base, route, &request_for(route, OTHER)).await;
        assert_eq!(status, reqwest::StatusCode::OK, "{route}: {text}");
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            parsed["model"], SERVED,
            "{route}: the response names the model that served the turn"
        );
        assert_ne!(parsed["model"], OTHER);
        assert_eq!(served_models(&fixture), [ADVERTISED]);

        let fixture = serve(true, false).await;
        let (status, text) = post(&fixture.base, route, &request_for(route, CHOSEN)).await;
        assert_eq!(status, reqwest::StatusCode::OK, "{route}: {text}");
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            parsed["model"], SERVED,
            "{route}: the response reports the served model, not the plan"
        );
        assert_eq!(
            served_models(&fixture),
            [CHOSEN],
            "{route}: the opted-in model ran the turn"
        );
    }
}

#[tokio::test]
async fn asking_for_the_advertised_model_selects_nothing() {
    for route in DOORS {
        let fixture = serve(true, false).await;
        let (status, text) = post(&fixture.base, route, &request_for(route, ADVERTISED)).await;
        assert_eq!(status, reqwest::StatusCode::OK, "{route}: {text}");
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["model"], SERVED);
        assert_eq!(served_models(&fixture), [ADVERTISED]);
    }
}

#[tokio::test]
async fn a_rejected_selected_model_is_404_model_not_found_on_every_door() {
    for route in DOORS {
        let fixture = serve(true, true).await;
        let (status, text) = post(&fixture.base, route, &request_for(route, CHOSEN)).await;
        assert_eq!(status, reqwest::StatusCode::NOT_FOUND, "{route}: {text}");
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["error"]["code"], "model_not_found", "{route}");
        assert_eq!(parsed["error"]["param"], "model", "{route}");
        assert_eq!(parsed["error"]["type"], "invalid_request_error", "{route}");
        assert!(
            parsed["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains(CHOSEN)),
            "{route}: the message names the selected model"
        );
        assert_eq!(served_models(&fixture), [CHOSEN]);
    }
}

#[tokio::test]
async fn an_ignored_model_is_never_blamed_for_the_default_failing() {
    for route in DOORS {
        let fixture = serve(false, true).await;
        let (status, text) = post(&fixture.base, route, &request_for(route, OTHER)).await;
        assert_ne!(status, reqwest::StatusCode::NOT_FOUND, "{route}: {text}");
        assert!(
            !text.contains("model_not_found"),
            "{route}: the ignored ask is not reported as the rejected model"
        );
        assert_eq!(served_models(&fixture), [ADVERTISED]);
    }
}

#[tokio::test]
async fn stream_names_the_planned_model_then_the_served_model() {
    let fixture = serve(true, false).await;
    let mut body = chat(CHOSEN);
    body["stream"] = json!(true);
    let (status, text) = post(&fixture.base, "/v1/chat/completions", &body).await;
    assert_eq!(status, reqwest::StatusCode::OK, "{text}");
    let frames = data_frames(&text);
    assert!(frames.len() > 1, "{text}");
    let (last, earlier) = frames.split_last().expect("frames are not empty");
    assert_eq!(
        last["model"], SERVED,
        "the closing frame names the model that answered: {text}"
    );
    assert!(
        earlier.iter().all(|frame| frame["model"] == CHOSEN),
        "frames before the result name the planned model: {text}"
    );
    assert_eq!(served_models(&fixture), [CHOSEN]);
}

#[tokio::test]
async fn stream_ends_with_model_not_found_for_a_rejected_selected_model() {
    let fixture = serve(true, true).await;
    let mut body = chat(CHOSEN);
    body["stream"] = json!(true);
    let (status, text) = post(&fixture.base, "/v1/chat/completions", &body).await;
    assert_eq!(status, reqwest::StatusCode::OK, "{text}");
    let frames = data_frames(&text);
    let last = frames.last().expect("the stream ends with an error frame");
    assert_eq!(last["error"]["code"], "model_not_found", "{text}");
    assert_eq!(last["error"]["param"], "model", "{text}");
    assert_eq!(served_models(&fixture), [CHOSEN]);
}

#[tokio::test]
async fn an_ignored_model_streams_the_generic_failure_not_model_not_found() {
    let fixture = serve(false, true).await;
    let mut body = chat(OTHER);
    body["stream"] = json!(true);
    let (status, text) = post(&fixture.base, "/v1/chat/completions", &body).await;
    assert_eq!(status, reqwest::StatusCode::OK, "{text}");
    assert!(!text.contains("model_not_found"), "{text}");
    assert!(
        text.contains(ADVERTISED),
        "frames name the model that served the turn: {text}"
    );
    assert!(!text.contains(OTHER), "{text}");
    assert_eq!(served_models(&fixture), [ADVERTISED]);
}

#[tokio::test]
async fn fallback_response_reports_the_model_that_served_it() {
    for route in DOORS {
        let fixture = serve_fallback(None, FALLBACK_SERVED, true).await;
        let (status, text) = post(&fixture.base, route, &request_for(route, CHOSEN)).await;
        assert_eq!(status, reqwest::StatusCode::OK, "{route}: {text}");
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            parsed["model"], FALLBACK_SERVED,
            "{route}: the response names the fallback model that answered"
        );
        assert_ne!(parsed["model"], CHOSEN);
        assert_eq!(
            served_models(&fixture),
            [CHOSEN, FALLBACK_MODEL],
            "{route}: the primary ran the selected model, the fallback its own"
        );
    }
}

#[tokio::test]
async fn a_fallback_models_404_is_attributed_to_that_model() {
    for route in DOORS {
        let fixture = serve_fallback(Some(MISSING_MODEL), FALLBACK_SERVED, true).await;
        let (status, text) = post(&fixture.base, route, &request_for(route, CHOSEN)).await;
        assert_eq!(status, reqwest::StatusCode::NOT_FOUND, "{route}: {text}");
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["error"]["code"], "model_not_found", "{route}");
        assert_eq!(parsed["error"]["param"], "model", "{route}");
        let message = parsed["error"]["message"]
            .as_str()
            .expect("the error message is text");
        assert!(
            message.contains(FALLBACK_MODEL),
            "{route}: the fallback model is blamed: {message}"
        );
        assert!(
            !message.contains(CHOSEN),
            "{route}: the selected model is not blamed for the fallback's 404: {message}"
        );
        assert_eq!(served_models(&fixture), [CHOSEN, FALLBACK_MODEL]);
    }
}

#[tokio::test]
async fn a_fallback_models_stream_404_is_attributed_to_that_model() {
    let fixture = serve_fallback(Some(MISSING_MODEL), FALLBACK_SERVED, true).await;
    let mut body = chat(CHOSEN);
    body["stream"] = json!(true);
    let (status, text) = post(&fixture.base, "/v1/chat/completions", &body).await;
    assert_eq!(status, reqwest::StatusCode::OK, "{text}");
    let frames = data_frames(&text);
    let last = frames.last().expect("the stream ends with an error frame");
    assert_eq!(last["error"]["code"], "model_not_found", "{text}");
    let message = last["error"]["message"]
        .as_str()
        .expect("the error message is text");
    assert!(message.contains(FALLBACK_MODEL), "{text}");
    assert!(!message.contains(CHOSEN), "{text}");
    assert_eq!(served_models(&fixture), [CHOSEN, FALLBACK_MODEL]);
}

fn assert_terminal_rejection_message(
    message: &str,
    terminal_model: &str,
    earlier_models: &[&str],
    context: &str,
) {
    assert!(
        message.contains(terminal_model),
        "{context}: the terminal route's model is blamed: {message}"
    );
    for model in earlier_models {
        assert!(
            !message.contains(model),
            "{context}: an earlier route's model is not blamed: {message}"
        );
    }
}

async fn assert_terminal_fallback_rejection(
    primary_failure: &'static str,
    fallback_models: &[&'static str],
    terminal_model: &str,
    earlier_models: &[&str],
    expected_requests: &[&str],
) {
    for route in DOORS {
        let fixture = serve_missing_model_chain(primary_failure, fallback_models).await;
        let (status, text) = post(&fixture.base, route, &request_for(route, CHOSEN)).await;
        assert_eq!(status, reqwest::StatusCode::NOT_FOUND, "{route}: {text}");
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["error"]["code"], "model_not_found", "{route}");
        assert_eq!(parsed["error"]["param"], "model", "{route}");
        let message = parsed["error"]["message"]
            .as_str()
            .expect("the error message is text");
        assert_terminal_rejection_message(message, terminal_model, earlier_models, route);
        assert_eq!(served_models(&fixture), expected_requests, "{route}");
    }

    let fixture = serve_missing_model_chain(primary_failure, fallback_models).await;
    let mut body = chat(CHOSEN);
    body["stream"] = json!(true);
    let (status, text) = post(&fixture.base, "/v1/chat/completions", &body).await;
    assert_eq!(status, reqwest::StatusCode::OK, "{text}");
    let frames = data_frames(&text);
    let last = frames.last().expect("the stream ends with an error frame");
    assert_eq!(last["error"]["code"], "model_not_found", "{text}");
    let message = last["error"]["message"]
        .as_str()
        .expect("the error message is text");
    assert_terminal_rejection_message(message, terminal_model, earlier_models, "stream");
    assert_eq!(served_models(&fixture), expected_requests, "stream");
}

#[tokio::test]
async fn a_terminal_fallback_404_wins_over_the_selected_models_404() {
    assert_terminal_fallback_rejection(
        MISSING_MODEL,
        &[FALLBACK_MODEL],
        FALLBACK_MODEL,
        &[CHOSEN],
        &[CHOSEN, FALLBACK_MODEL],
    )
    .await;
}

#[tokio::test]
async fn two_fallback_404s_are_attributed_to_the_second_fallback() {
    assert_terminal_fallback_rejection(
        OVERLOADED,
        &[FALLBACK_MODEL, SECOND_FALLBACK_MODEL],
        SECOND_FALLBACK_MODEL,
        &[CHOSEN, FALLBACK_MODEL],
        &[CHOSEN, FALLBACK_MODEL, SECOND_FALLBACK_MODEL],
    )
    .await;
}
