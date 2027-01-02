#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Deterministic WebSocket turn-method and streamed-event contract checks.

use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use hermes_agent::{AIAgent, AgentConfig, TurnObserver, TurnStartInfo};
use hermes_core::{GatewayConfig, HermesConfig, HermesHome, SessionId};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{
    GatewayState, PROTOCOL_VERSION, SessionTurnCoordinator, TurnControls, build_router,
    build_router_with_prompt_submit_chunks_for_test,
};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use serde::Deserialize;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use zeroize::Zeroizing;

const UPSTREAM_SHA: &str = "69d903e9bd534542b8c8a72cc5171d0a6d881835";
const UPSTREAM_PATHS: [&str; 4] = [
    "gateway/session_display.py",
    "tui_gateway/contracts/events.py",
    "tui_gateway/contracts/prompt_voice.py",
    "tui_gateway/contracts/sessions.py",
];

/// Stable stand-in for the fresh per-turn identity the gateway stamps.
///
/// A turn id is a UUID by contract (upstream stamps `uuid4().hex` and the Rust
/// gateway a v4 id), so a golden transcript pins that `message.start` carries a
/// string `turn_id`, never its random value.
const TURN_ID_PLACEHOLDER: &str = "<turn-id>";

/// Stable stand-in for the wall-clock stamp the gateway puts on `message.start`.
///
/// `turn_started_at` is epoch seconds, so a golden transcript pins that the
/// frame carries a finite positive number, never its time-varying value.
const TURN_STARTED_AT_PLACEHOLDER: &str = "<turn-started-at>";

/// Upper bound on the event frames one turn may stream before its
/// `message.complete`, so a turn that never completes fails fast.
const MAX_TURN_EVENTS: usize = 16;

type ClientStream = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

struct WsFixture {
    _directory: TempDir,
    agent: Arc<AIAgent>,
    ws_url: String,
    client: ClientStream,
    server: JoinHandle<()>,
}

impl WsFixture {
    async fn connect(responses: &[&str]) -> Self {
        Self::connect_with_webhook_secret(responses, None).await
    }

    async fn connect_with_webhook_secret(responses: &[&str], webhook_secret: Option<&str>) -> Self {
        Self::connect_inner(responses, webhook_secret, None).await
    }

    async fn connect_with_streaming_chunks(chunks: &[&str], webhook_secret: &str) -> Self {
        Self::connect_inner(&[], Some(webhook_secret), Some(chunks)).await
    }

    async fn connect_inner(
        responses: &[&str],
        webhook_secret: Option<&str>,
        streaming_chunks: Option<&[&str]>,
    ) -> Self {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let agent = Arc::new(
            AIAgent::new_scripted(
                AgentConfig {
                    config: HermesConfig::default(),
                    context_window: 32_768,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                responses
                    .iter()
                    .map(|response| (*response).to_owned())
                    .collect(),
            )
            .unwrap(),
        );
        let cron =
            Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
        let state = Arc::new(GatewayState {
            agent: Arc::clone(&agent),
            store,
            cron,
            coordinator: Arc::new(SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default()),
            pairing: Arc::new(Mutex::new(
                PairingGate::new(b"prompt-contract-pairing").unwrap(),
            )),
            bearer_token: None,
            webhook_secret: webhook_secret.map(|secret| Zeroizing::new(secret.to_owned())),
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
            config: GatewayConfig::default(),
        });
        let router = match streaming_chunks {
            Some(chunks) => build_router_with_prompt_submit_chunks_for_test(
                &state,
                chunks.iter().map(|chunk| (*chunk).to_owned()).collect(),
            ),
            None => build_router(state),
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        let ws_url = format!("ws://{address}/ws");
        let (client, _) = connect_async(&ws_url).await.unwrap();
        Self {
            _directory: directory,
            agent,
            ws_url,
            client,
            server,
        }
    }

    async fn reconnect_as_peer(&mut self) {
        let _ = self.client.close(None).await;
        let (client, _) = connect_async(&self.ws_url).await.unwrap();
        self.client = client;
    }

    async fn send_request(&mut self, id: i64, method: &str, params: Value) {
        let request = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        self.client
            .send(Message::Text(request.to_string().into()))
            .await
            .unwrap();
    }

    async fn call(&mut self, id: i64, method: &str, params: Value) -> Value {
        self.send_request(id, method, params).await;
        self.next_frame().await
    }

    async fn next_frame(&mut self) -> Value {
        loop {
            let message = timeout(Duration::from_secs(15), self.client.next())
                .await
                .unwrap()
                .expect("WebSocket closed before the expected frame")
                .unwrap();
            match message {
                Message::Text(text) => return serde_json::from_str(text.as_str()).unwrap(),
                Message::Close(_) => panic!("WebSocket closed before the expected frame"),
                _ => {}
            }
        }
    }

    /// Read one turn's event frames through its `message.complete`.
    ///
    /// A turn that answered streams `message.start`, its `message.delta`
    /// frames, `turn.finishing`, and then `message.complete`. A turn with no
    /// answer to announce skips `turn.finishing`.
    async fn read_events_through_complete(&mut self) -> Vec<Value> {
        let mut events = Vec::new();
        loop {
            assert!(
                events.len() < MAX_TURN_EVENTS,
                "a turn must complete within {MAX_TURN_EVENTS} event frames: {events:?}"
            );
            let frame = self.next_frame().await;
            assert_eq!(frame["method"], "event", "expected an event: {frame}");
            let is_complete = frame["params"]["type"] == "message.complete";
            events.push(frame);
            if is_complete {
                break;
            }
        }
        events
    }
}

impl Drop for WsFixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

struct BlockingTurnObserver {
    started: tokio::sync::mpsc::UnboundedSender<SessionId>,
    release: Mutex<std_mpsc::Receiver<()>>,
}

impl TurnObserver for BlockingTurnObserver {
    fn on_turn_start(&self, info: &TurnStartInfo) {
        let _ = self.started.send(info.session_id.clone());
        if let Ok(release) = self.release.lock() {
            let _ = release.recv_timeout(Duration::from_secs(30));
        }
    }
}

fn install_blocking_observer(
    fixture: &WsFixture,
) -> (
    std_mpsc::Sender<()>,
    tokio::sync::mpsc::UnboundedReceiver<SessionId>,
) {
    let (started_tx, started_rx) = tokio::sync::mpsc::unbounded_channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    fixture
        .agent
        .add_turn_observer(Arc::new(BlockingTurnObserver {
            started: started_tx,
            release: Mutex::new(release_rx),
        }));
    (release_tx, started_rx)
}

async fn start_blocked_prompt(
    fixture: &mut WsFixture,
    started_rx: &mut tokio::sync::mpsc::UnboundedReceiver<SessionId>,
    id: i64,
    session_id: &str,
) {
    fixture
        .send_request(
            id,
            "prompt.submit",
            json!({ "session_id": session_id, "text": "start turn" }),
        )
        .await;
    let acknowledgement = fixture.next_frame().await;
    assert_eq!(acknowledgement["id"], json!(id));
    assert_eq!(acknowledgement["result"], json!({ "status": "streaming" }));
    let start = fixture.next_frame().await;
    assert_eq!(start["params"]["type"], "message.start");
    let started = timeout(Duration::from_secs(15), started_rx.recv())
        .await
        .expect("turn did not start")
        .expect("turn observer channel closed");
    assert_eq!(started, SessionId(session_id.to_owned()));
}

/// The `params.type` of every upstream event frame, in wire order.
fn upstream_event_types(events: &[Value]) -> Vec<&str> {
    events
        .iter()
        .map(|event| event["params"]["type"].as_str().unwrap())
        .collect()
}

fn usage() -> Value {
    json!({
        "input": 0,
        "output": 0,
        "reasoning": 0,
        "prompt": 0,
        "completion": 0,
        "total": 0,
        "cache_read": 0,
        "cache_write": 0
    })
}

/// Rewrite the fresh per-turn identity in a `message.start` frame to
/// [`TURN_ID_PLACEHOLDER`] and its wall-clock stamp to
/// [`TURN_STARTED_AT_PLACEHOLDER`] so a transcript can be compared byte for
/// byte.
fn canonicalize_frame(frame: &mut Value) {
    if frame.get("method").and_then(Value::as_str) != Some("event") {
        return;
    }
    let Some(params) = frame.get_mut("params").and_then(Value::as_object_mut) else {
        return;
    };
    if let Some(replay_epoch) = params.get("replay_epoch") {
        assert!(
            replay_epoch
                .as_str()
                .is_some_and(|epoch| !epoch.is_empty() && epoch.starts_with("live-")),
            "live replay epoch must be a non-empty live-prefixed string"
        );
    }
    params.remove("replay_epoch");
    if let Some(seq) = params.get("seq") {
        assert!(
            seq.as_i64().is_some_and(|seq| seq >= 1),
            "live sequence must be a positive integer"
        );
    }
    params.remove("seq");
    if params.get("type").and_then(Value::as_str) != Some("message.start") {
        return;
    }
    let Some(payload) = params.get_mut("payload").and_then(Value::as_object_mut) else {
        return;
    };
    if payload.get("turn_id").is_some_and(Value::is_string) {
        payload.insert(
            "turn_id".to_owned(),
            Value::String(TURN_ID_PLACEHOLDER.to_owned()),
        );
    }
    if payload
        .get("turn_started_at")
        .and_then(Value::as_f64)
        .is_some_and(|ts| ts.is_finite() && ts > 0.0)
    {
        payload.insert(
            "turn_started_at".to_owned(),
            Value::String(TURN_STARTED_AT_PLACEHOLDER.to_owned()),
        );
    }
}

fn canonicalize_frames(frames: &mut [Value]) {
    for frame in frames {
        canonicalize_frame(frame);
    }
}

/// Read one turn's events through `message.complete` and canonicalize their
/// turn identities.
async fn read_canonical_events(fixture: &mut WsFixture) -> Vec<Value> {
    let mut events = fixture.read_events_through_complete().await;
    canonicalize_frames(&mut events);
    events
}

fn upstream_events(session_id: &str, input_text: &str, reply: &str) -> Vec<Value> {
    vec![
        json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "message.start",
                "session_id": session_id,
                "payload": {
                    "turn_id": TURN_ID_PLACEHOLDER,
                    "turn_started_at": TURN_STARTED_AT_PLACEHOLDER,
                    "user_text": input_text
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "message.delta",
                "session_id": session_id,
                "payload": {"text": reply}
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "turn.finishing",
                "session_id": session_id,
                "payload": {}
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "message.complete",
                "session_id": session_id,
                "payload": {
                    "text": reply,
                    "usage": usage(),
                    "status": "complete"
                }
            }
        }),
    ]
}

#[tokio::test]
async fn prompt_submit_starts_a_turn_with_upstream_result_shape() {
    let mut fixture = WsFixture::connect(&["first reply", "native reply"]).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({
                "session_id": "submit-shape",
                "text": "first input",
                "profile": null,
                "goal_resume": null
            }),
        )
        .await;
    assert_eq!(
        response,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "protocol": PROTOCOL_VERSION,
            "result": {"status": "streaming"}
        })
    );
    assert_eq!(
        read_canonical_events(&mut fixture).await,
        upstream_events("submit-shape", "first input", "first reply")
    );

    fixture
        .send_request(
            2,
            "turn.send",
            json!({"session_id": "native-shape", "prompt": "native input"}),
        )
        .await;
    let mut native_events = Vec::new();
    let native_response = loop {
        let frame = fixture.next_frame().await;
        if frame["id"] == json!(2) {
            break frame;
        }
        native_events.push(frame);
    };
    assert_eq!(native_response["result"]["response"], "native reply");
    assert_eq!(native_response["result"]["session_id"], "native-shape");
    assert!(native_response["result"].get("status").is_none());
    let event_types: Vec<&str> = native_events
        .iter()
        .map(|event| event["params"]["event"]["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        event_types,
        [
            "turn_started",
            "text_delta",
            "turn.finishing",
            "turn_completed"
        ]
    );
}

#[tokio::test]
async fn prompt_cancel_before_submit_tombstones_without_running_a_turn() {
    let mut fixture = WsFixture::connect(&["must not run"]).await;
    let cancelled = fixture
        .call(
            1,
            "prompt.cancel",
            json!({"session_id": "pre-admission", "input_id": "ghost-1"}),
        )
        .await;
    assert_eq!(cancelled["result"]["status"], "terminal");
    assert_eq!(cancelled["result"]["outcome"], "cancelled");
    assert_eq!(cancelled["result"]["cancelled"], true);
    assert_eq!(cancelled["result"]["pre_admission"], true);
    assert_eq!(cancelled["result"]["input_id"], "ghost-1");

    let submitted = fixture
        .call(
            2,
            "prompt.submit",
            json!({
                "session_id": "pre-admission",
                "input_id": "ghost-1",
                "text": "must not run"
            }),
        )
        .await;
    assert_eq!(submitted["id"], 2);
    assert_eq!(submitted["result"]["status"], "terminal");
    assert_eq!(submitted["result"]["outcome"], "cancelled");
    assert_eq!(submitted["result"]["cancelled"], true);
    assert_eq!(submitted["result"]["pre_admission"], true);
}

#[tokio::test]
async fn prompt_submit_refuses_unimplemented_parameters() {
    let mut fixture = WsFixture::connect(&["accepted reply"]).await;
    let mut id = 1_i64;
    let prompt_cases = [
        ("goal_resume", json!("resume")),
        ("profile", json!("other")),
        ("reply_to", json!({"row_id": 1})),
        ("attachments", json!([])),
        ("skill", json!("review")),
        ("force_new_session", json!(true)),
        ("_hosted_task", Value::Null),
        ("_turn_author", Value::Null),
        ("_hosted_terminal_callback", Value::Null),
        ("_hosted_images", Value::Null),
        ("unknown_parameter", json!(true)),
        ("sessionId", json!("alias")),
        ("text", json!({"parts": []})),
    ];
    for (key, value) in prompt_cases {
        let mut params = json!({"session_id": "strict-params", "text": "not admitted"});
        params[key] = value;
        let response = fixture.call(id, "prompt.submit", params).await;
        assert_eq!(response["error"]["code"], -32602, "prompt.submit {key}");
        assert!(
            response["error"]["message"].as_str().unwrap().contains(key),
            "prompt.submit must name {key}: {response}"
        );
        id += 1;
    }

    for (key, value) in [
        ("profile", json!("other")),
        ("expected_hosted_task_id", json!("hosted-task")),
        ("resume", json!(true)),
    ] {
        let mut params = json!({"session_id": "strict-params"});
        params[key] = value;
        let response = fixture.call(id, "session.interrupt", params).await;
        assert_eq!(response["error"]["code"], -32602, "session.interrupt {key}");
        assert!(
            response["error"]["message"].as_str().unwrap().contains(key),
            "session.interrupt must name {key}: {response}"
        );
        id += 1;
    }

    let steer = fixture
        .call(
            id,
            "session.steer",
            json!({
                "session_id": "strict-params",
                "text": "not admitted",
                "attachments": []
            }),
        )
        .await;
    assert_eq!(steer["error"]["code"], -32602);
    assert!(
        steer["error"]["message"]
            .as_str()
            .unwrap()
            .contains("attachments"),
        "session.steer must name attachments: {steer}"
    );
    id += 1;

    let accepted = fixture
        .call(
            id,
            "prompt.submit",
            json!({"session_id": "strict-params", "text": "accepted input"}),
        )
        .await;
    assert_eq!(accepted["result"], json!({"status": "streaming"}));
    assert_eq!(
        read_canonical_events(&mut fixture).await,
        upstream_events("strict-params", "accepted input", "accepted reply")
    );
}

#[tokio::test]
async fn session_interrupt_reports_not_interrupted_when_idle() {
    let mut fixture = WsFixture::connect(&[]).await;
    let response = fixture
        .call(
            1,
            "session.interrupt",
            json!({"session_id": "idle-session"}),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "not_interrupted"}));

    let native = fixture
        .call(2, "turn.cancel", json!({"session_id": "idle-session"}))
        .await;
    assert_eq!(
        native["result"],
        json!({"session_id": "idle-session", "cancelled": false})
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn session_steer_returns_upstream_result_shape() {
    let mut fixture = WsFixture::connect(&["steered reply"]).await;
    let session = SessionId("steering-session".to_owned());
    let (release_tx, mut started_rx) = install_blocking_observer(&fixture);
    start_blocked_prompt(&mut fixture, &mut started_rx, 1, session.as_str()).await;

    let response = fixture
        .call(
            2,
            "session.steer",
            json!({"session_id": session.as_str(), "text": "course correction"}),
        )
        .await;
    let result = response["result"]
        .as_object()
        .expect("session.steer result object");
    assert_eq!(result.get("status").and_then(Value::as_str), Some("queued"));
    assert_eq!(
        result.get("text").and_then(Value::as_str),
        Some("course correction")
    );
    let submission_id = result
        .get("submission_id")
        .and_then(Value::as_str)
        .expect("session.steer must return submission_id");
    assert_eq!(submission_id.len(), 32);
    assert!(submission_id.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(
        fixture.agent.drain_steers_for(&session),
        ["course correction".to_owned()]
    );

    let native = fixture
        .call(
            3,
            "turn.steer",
            json!({"session_id": session.as_str(), "text": "native correction"}),
        )
        .await;
    let native_result = native["result"]
        .as_object()
        .expect("turn.steer result object");
    assert_eq!(
        native_result.get("session_id").and_then(Value::as_str),
        Some(session.as_str())
    );
    assert_eq!(
        native_result.get("queued").and_then(Value::as_bool),
        Some(true)
    );
    let native_submission_id = native_result
        .get("submission_id")
        .and_then(Value::as_str)
        .expect("turn.steer must return submission_id");
    assert_eq!(native_submission_id.len(), 32);
    assert!(native_submission_id.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(
        fixture.agent.drain_steers_for(&session),
        ["native correction".to_owned()]
    );

    let oversized = "x".repeat(65_537);
    let rejected = fixture
        .call(
            4,
            "session.steer",
            json!({"session_id": session.as_str(), "text": oversized.clone()}),
        )
        .await;
    assert_eq!(
        rejected["result"],
        json!({"status": "rejected", "text": ""})
    );
    assert_eq!(fixture.agent.drain_steers_for(&session), [] as [String; 0]);

    release_tx.send(()).unwrap();
    let events = fixture.read_events_through_complete().await;
    assert_eq!(
        upstream_event_types(&events),
        ["message.delta", "turn.finishing", "message.complete"]
    );
    assert_eq!(events[0]["params"]["payload"]["text"], "steered reply");
    assert_eq!(events[2]["params"]["payload"]["status"], "complete");
}

#[tokio::test]
async fn session_steer_rejects_unknown_session() {
    let mut fixture = WsFixture::connect(&[]).await;
    let session = SessionId("missing-session".to_owned());
    let response = fixture
        .call(
            1,
            "session.steer",
            json!({"session_id": session.as_str(), "text": "course correction"}),
        )
        .await;
    assert_eq!(response["error"]["code"], -32004);
    assert_eq!(response["error"]["message"], "Session not found");
    assert_eq!(fixture.agent.drain_steers_for(&session), [] as [String; 0]);
}

#[tokio::test]
async fn session_steer_returns_rejected_when_session_is_idle() {
    let mut fixture = WsFixture::connect(&[]).await;
    let session = SessionId("idle-stored-session".to_owned());
    fixture.agent.ensure_session(&session, "ws").unwrap();
    let response = fixture
        .call(
            1,
            "session.steer",
            json!({"session_id": session.as_str(), "text": "course correction"}),
        )
        .await;
    assert_eq!(
        response["result"],
        json!({"status": "rejected", "text": "course correction"})
    );
    assert_eq!(fixture.agent.drain_steers_for(&session), [] as [String; 0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn session_interrupt_cancels_active_turn() {
    let mut fixture = WsFixture::connect(&["should not complete"]).await;
    let session = SessionId("interrupt-session".to_owned());
    let (release_tx, mut started_rx) = install_blocking_observer(&fixture);
    start_blocked_prompt(&mut fixture, &mut started_rx, 1, session.as_str()).await;

    let response = fixture
        .call(
            2,
            "session.interrupt",
            json!({"session_id": session.as_str()}),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "interrupted"}));

    release_tx.send(()).unwrap();
    let events = fixture.read_events_through_complete().await;
    let complete = events.last().unwrap();
    assert_eq!(complete["params"]["payload"]["status"], "interrupted");
    assert_eq!(complete["params"]["payload"]["text"], json!(""));
    assert!(!complete.to_string().contains("should not complete"));
    assert!(
        !upstream_event_types(&events).contains(&"turn.finishing"),
        "an interrupted turn has no answer to announce: {events:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_submit_rejects_concurrent_turn_as_busy() {
    let mut fixture = WsFixture::connect(&["first completion"]).await;
    let session = SessionId("busy-session".to_owned());
    let (release_tx, mut started_rx) = install_blocking_observer(&fixture);
    start_blocked_prompt(&mut fixture, &mut started_rx, 1, session.as_str()).await;

    let second = fixture
        .call(
            2,
            "prompt.submit",
            json!({"session_id": session.as_str(), "text": "second input"}),
        )
        .await;
    assert_eq!(second["error"]["code"], -32029);
    assert!(
        second["error"]["message"]
            .as_str()
            .unwrap()
            .contains("running turn"),
        "busy error must explain the running turn: {second}"
    );

    release_tx.send(()).unwrap();
    let events = fixture.read_events_through_complete().await;
    assert_eq!(
        upstream_event_types(&events),
        ["message.delta", "turn.finishing", "message.complete"]
    );
    assert_eq!(events[0]["params"]["payload"]["text"], "first completion");
    assert_eq!(events[2]["params"]["payload"]["status"], "complete");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_submit_does_not_shortcut_control_commands_for_active_turn() {
    let mut fixture = WsFixture::connect(&["original completion"]).await;
    let session = SessionId("prompt-control-session".to_owned());
    let (release_tx, mut started_rx) = install_blocking_observer(&fixture);
    start_blocked_prompt(&mut fixture, &mut started_rx, 1, session.as_str()).await;

    for (id, command) in [(2, "/stop"), (3, "/approve once")] {
        let response = fixture
            .call(
                id,
                "prompt.submit",
                json!({ "session_id": session.as_str(), "text": command }),
            )
            .await;
        assert_eq!(response["error"]["code"], -32029, "{command}: {response}");
        assert!(
            response["error"]["message"]
                .as_str()
                .unwrap()
                .contains("running turn"),
            "prompt.submit {command} must not bypass turn admission: {response}"
        );
    }

    release_tx.send(()).unwrap();
    let events = fixture.read_events_through_complete().await;
    assert_eq!(
        upstream_event_types(&events),
        ["message.delta", "turn.finishing", "message.complete"]
    );
    assert_eq!(
        events[0]["params"]["payload"]["text"],
        "original completion"
    );
    assert_eq!(events[2]["params"]["payload"]["status"], "complete");
}

#[tokio::test]
async fn prompt_submit_error_event_redacts_secrets() {
    // No scripted reply remains, so the turn fails with a Provider error whose
    // text contains the registered gateway secret below.
    const PROVIDER_FAILURE_SECRET: &str = "mock provider has no queued response remaining";
    let mut fixture =
        WsFixture::connect_with_webhook_secret(&[], Some(PROVIDER_FAILURE_SECRET)).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({"session_id": "redaction-session", "text": "trigger provider error"}),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "streaming"}));
    let start = fixture.next_frame().await;
    assert_eq!(start["params"]["type"], "message.start");
    let events = fixture.read_events_through_complete().await;
    let complete = events.last().unwrap();
    assert_eq!(complete["params"]["payload"]["status"], "error");
    assert!(
        !complete.to_string().contains(PROVIDER_FAILURE_SECRET),
        "message.complete leaked a registered secret: {complete}"
    );
    assert!(
        complete["params"]["payload"]["error"]
            .as_str()
            .unwrap()
            .contains("[REDACTED]"),
        "message.complete error must be redacted: {complete}"
    );
    assert!(
        !upstream_event_types(&events).contains(&"turn.finishing"),
        "a failed turn has no answer to announce: {events:?}"
    );
    for frame in [&response, &start, complete] {
        assert!(
            !frame.to_string().contains(PROVIDER_FAILURE_SECRET),
            "frames must never contain a registered secret: {frame}"
        );
    }
}

#[tokio::test]
async fn prompt_submit_redacts_secrets_in_delta_and_complete_events() {
    const ECHOED_SECRET: &str = "zq7pLm2Vn8Xc4Bt6";
    let reply = format!("reply echoes {ECHOED_SECRET} here");
    let mut fixture =
        WsFixture::connect_with_webhook_secret(&[reply.as_str()], Some(ECHOED_SECRET)).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({"session_id": "redaction-events", "text": "echo the registered secret"}),
        )
        .await;
    assert_eq!(response["result"], json!({ "status": "streaming" }));
    let events = fixture.read_events_through_complete().await;
    assert_eq!(
        upstream_event_types(&events),
        [
            "message.start",
            "message.delta",
            "turn.finishing",
            "message.complete"
        ]
    );
    assert_eq!(
        events[1]["params"]["payload"]["text"],
        "reply echoes [REDACTED] here"
    );
    assert_eq!(
        events[3]["params"]["payload"]["text"],
        "reply echoes [REDACTED] here"
    );
    for event in &events {
        assert!(
            !event.to_string().contains(ECHOED_SECRET),
            "event frames must never contain a registered secret: {event}"
        );
    }
}

#[tokio::test]
async fn prompt_submit_redacts_registered_and_pattern_secrets_split_across_deltas() {
    const REGISTERED_SECRET: &str = "registered-split-secret-98765";
    let prefix = "streaming prefix stays intact. ".repeat(8);
    let suffix = " streaming suffix stays intact.".repeat(4);
    let chunks = [
        format!("{prefix}registered-split-"),
        "secret-98765 and sk-test-split-secret-part".to_owned(),
        "-tail-99999".to_owned(),
        format!(" suffix{suffix}"),
    ];
    assert!(chunks.len() >= 4);
    assert!(chunks.concat().len() > 200);
    assert_eq!(
        chunks.concat(),
        format!(
            "{prefix}{REGISTERED_SECRET} and sk-test-split-secret-part-tail-99999 suffix{suffix}"
        )
    );
    let chunk_refs = chunks.iter().map(String::as_str).collect::<Vec<_>>();

    let mut fixture =
        WsFixture::connect_with_streaming_chunks(&chunk_refs, REGISTERED_SECRET).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({"session_id": "split-redaction-events", "text": "stream split secrets"}),
        )
        .await;
    assert_eq!(response["result"], json!({ "status": "streaming" }));
    let events = fixture.read_events_through_complete().await;

    let deltas = events
        .iter()
        .filter(|event| event["params"]["type"] == "message.delta")
        .collect::<Vec<_>>();
    let delta_count = deltas.len();
    assert!(delta_count >= 2);
    let mut expected_order = vec!["message.start"];
    expected_order.extend(std::iter::repeat_n("message.delta", delta_count));
    expected_order.push("message.complete");
    assert_eq!(upstream_event_types(&events), expected_order);
    let streamed = deltas
        .iter()
        .filter_map(|event| event["params"]["payload"]["text"].as_str())
        .collect::<String>();
    let complete = events.last().unwrap();
    let complete_text = complete["params"]["payload"]["text"].as_str().unwrap();
    let expected = format!("{prefix}[REDACTED] and [REDACTED] suffix{suffix}");
    assert_eq!(streamed, complete_text);
    assert_eq!(streamed, expected);
    assert_eq!(complete["params"]["payload"]["status"], "complete");
    assert!(streamed.starts_with(&prefix));
    assert!(streamed.ends_with(&suffix));
    assert_eq!(streamed.matches("[REDACTED]").count(), 2);
    assert_eq!(complete_text.matches("[REDACTED]").count(), 2);

    for fragment in [
        REGISTERED_SECRET,
        "registered-split-",
        "secret-98765",
        "sk-test-split-secret-part",
        "-tail-99999",
    ] {
        for event in &events {
            assert!(
                !event.to_string().contains(fragment),
                "event frame contained secret material"
            );
        }
        assert!(
            !streamed.contains(fragment),
            "concatenated delta stream contained secret material"
        );
    }
}

#[tokio::test]
async fn prompt_submit_turn_emits_upstream_message_events_in_order() {
    let mut fixture = WsFixture::connect(&["ordered reply"]).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({"session_id": "ordered-events", "text": "ordered input"}),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "streaming"}));
    let events = read_canonical_events(&mut fixture).await;
    assert_eq!(
        events,
        upstream_events("ordered-events", "ordered input", "ordered reply")
    );
    assert_eq!(
        upstream_event_types(&events),
        [
            "message.start",
            "message.delta",
            "turn.finishing",
            "message.complete"
        ]
    );
    assert_eq!(
        events[2]["params"]["payload"],
        json!({}),
        "turn.finishing carries an empty payload"
    );
}

/// The public human-prompt fields a peer viewer paints before stored history
/// catches up: prompt text, the submitter's submission id, the turn id, and
/// when that turn started.
#[tokio::test]
async fn prompt_submit_start_frame_carries_peer_user_prompt_fields() {
    let mut fixture = WsFixture::connect(&["peer reply"]).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({
                "session_id": "peer-prompt",
                "text": "Look at these two error screenshots",
                "input_id": "sub-mobile-1"
            }),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "streaming"}));

    let start = fixture.next_frame().await;
    assert_eq!(start["params"]["type"], "message.start");
    let payload = &start["params"]["payload"];
    assert!(
        payload["turn_id"].as_str().is_some_and(|id| !id.is_empty()),
        "start must stamp its turn: {start}"
    );
    assert!(
        payload
            .get("turn_started_at")
            .and_then(Value::as_f64)
            .is_some_and(|ts| ts.is_finite() && ts > 0.0),
        "start must stamp when its turn started: {start}"
    );
    assert_eq!(payload["user_submission_id"], "sub-mobile-1");
    assert_eq!(payload["user_text"], "Look at these two error screenshots");
    assert!(payload.get("user_attachment_refs").is_none());
    assert!(payload.get("user_prompt_deferred").is_none());
    assert!(payload.get("user_prompt_batch").is_none());
    let mut keys: Vec<&str> = payload
        .as_object()
        .map_or_default(|object| object.keys().map(String::as_str).collect());
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "turn_id",
            "turn_started_at",
            "user_submission_id",
            "user_text"
        ]
    );

    let events = fixture.read_events_through_complete().await;
    assert_eq!(
        upstream_event_types(&events),
        ["message.delta", "turn.finishing", "message.complete"]
    );
}

/// A prompt too large for an inline bubble defers to stored history instead of
/// painting a truncated message.
#[tokio::test]
async fn prompt_submit_start_frame_defers_oversized_pastes() {
    let mut fixture = WsFixture::connect(&["deferred reply"]).await;
    let oversized = "x".repeat(hermes_core::START_USER_TEXT_LIMIT_CHARS + 1);
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({
                "session_id": "peer-deferred",
                "text": oversized,
                "input_id": "sub-big"
            }),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "streaming"}));

    let start = fixture.next_frame().await;
    assert_eq!(start["params"]["type"], "message.start");
    let payload = &start["params"]["payload"];
    assert_eq!(payload["user_submission_id"], "sub-big");
    assert_eq!(payload["user_prompt_deferred"], true);
    assert!(payload.get("user_text").is_none());
    assert!(payload.get("user_prompt_batch").is_none());
    assert!(!start.to_string().contains(&"x".repeat(1_024)));

    let events = fixture.read_events_through_complete().await;
    assert_eq!(
        upstream_event_types(&events),
        ["message.delta", "turn.finishing", "message.complete"]
    );
}

/// Both registered gateway and profile secrets are redacted from the peer's
/// prompt before it is broadcast.
#[tokio::test]
async fn prompt_submit_start_frame_redacts_registered_secrets() {
    const PROMPT_SECRET: &str = "peer-prompt-secret-4711";
    let mut fixture =
        WsFixture::connect_with_webhook_secret(&["redacted reply"], Some(PROMPT_SECRET)).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({
                "session_id": "peer-redaction",
                "text": format!("please echo {PROMPT_SECRET} back")
            }),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "streaming"}));

    let start = fixture.next_frame().await;
    assert_eq!(start["params"]["type"], "message.start");
    assert_eq!(
        start["params"]["payload"]["user_text"],
        "please echo [REDACTED] back"
    );
    assert!(
        !start.to_string().contains(PROMPT_SECRET),
        "start frame leaked a registered secret: {start}"
    );
    let events = fixture.read_events_through_complete().await;
    assert_eq!(
        upstream_event_types(&events),
        ["message.delta", "turn.finishing", "message.complete"]
    );
}

/// A producer-notice admission keeps its async-result card and never paints a
/// user bubble.
#[tokio::test]
async fn prompt_submit_start_frame_keeps_producer_notice_cards() {
    let mut fixture = WsFixture::connect(&["card reply"]).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({
                "session_id": "peer-card",
                "text": "background process finished",
                "display_kind": "process_complete"
            }),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "streaming"}));

    let start = fixture.next_frame().await;
    assert_eq!(start["params"]["type"], "message.start");
    let payload = &start["params"]["payload"];
    assert_eq!(payload["display_kind"], "process_complete");
    assert_eq!(payload["text"], "background process finished");
    assert!(payload.get("user_text").is_none());
    assert!(payload.get("user_submission_id").is_none());
    assert!(
        payload["turn_id"].as_str().is_some_and(|id| !id.is_empty()),
        "card start must stamp its turn: {start}"
    );
    let events = fixture.read_events_through_complete().await;
    assert_eq!(
        upstream_event_types(&events),
        ["message.delta", "turn.finishing", "message.complete"]
    );
}

/// A viewer that subscribes to a prompt turn it did not submit receives the
/// peer's public prompt fields on `message.start` before the streamed reply.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribed_peer_receives_the_public_user_prompt_start() {
    let mut fixture = WsFixture::connect(&["peer subscriber reply"]).await;
    let session = SessionId("peer-subscriber".to_owned());
    let (release_tx, mut started_rx) = install_blocking_observer(&fixture);
    fixture
        .send_request(
            1,
            "prompt.submit",
            json!({
                "session_id": session.as_str(),
                "text": "queued from the phone",
                "input_id": "sub-phone-9"
            }),
        )
        .await;
    let acknowledgement = fixture.next_frame().await;
    assert_eq!(acknowledgement["result"], json!({"status": "streaming"}));
    let submitter_start = fixture.next_frame().await;
    assert_eq!(submitter_start["params"]["type"], "message.start");
    assert_eq!(
        submitter_start["params"]["payload"]["user_submission_id"],
        "sub-phone-9"
    );
    timeout(Duration::from_secs(15), started_rx.recv())
        .await
        .expect("turn did not start")
        .expect("turn observer channel closed");

    // Disconnect the submitting client so a peer connection can attach to the
    // still-running detached turn and receive its public user prompt start.
    fixture.reconnect_as_peer().await;

    let mut subscribed_start = None;
    let mut subscribe_response = None;
    for attempt in 0_i64..20 {
        let request_id = 2 + attempt;
        fixture
            .send_request(
                request_id,
                "turn.subscribe",
                json!({"session_id": session.as_str()}),
            )
            .await;
        let frame = fixture.next_frame().await;
        if frame["id"] == json!(request_id) && frame["error"]["code"] == json!(-32001) {
            tokio::time::sleep(Duration::from_millis(25)).await;
            continue;
        }
        if frame["id"] == json!(request_id) {
            subscribe_response = Some(frame);
        } else if frame["params"]["type"] == "message.start" {
            subscribed_start = Some(frame);
        }
        while subscribed_start.is_none() || subscribe_response.is_none() {
            let next = fixture.next_frame().await;
            if next["id"] == json!(request_id) {
                subscribe_response = Some(next);
                continue;
            }
            if next["params"]["type"] == "message.start" {
                subscribed_start = Some(next);
            }
        }
        break;
    }
    assert_eq!(
        subscribe_response
            .as_ref()
            .map(|frame| frame["result"]["status"].clone()),
        Some(json!("running"))
    );
    let peer_start = subscribed_start.expect("peer message.start");
    assert_eq!(
        peer_start["params"]["payload"]["user_text"],
        "queued from the phone"
    );
    assert_eq!(
        peer_start["params"]["payload"]["user_submission_id"],
        "sub-phone-9"
    );

    release_tx.send(()).unwrap();
    let events = fixture.read_events_through_complete().await;
    let names = upstream_event_types(&events);
    assert_eq!(
        names,
        ["message.delta", "turn.finishing", "message.complete"]
    );
}

/// A native (`turn.send`) turn's peer subscriber receives the public prompt
/// fields too, even though the submitting connection streams native events.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_turn_subscriber_receives_the_public_user_prompt_start() {
    let mut fixture = WsFixture::connect(&["native peer reply"]).await;
    let session = SessionId("native-peer-subscriber".to_owned());
    let (release_tx, mut started_rx) = install_blocking_observer(&fixture);
    fixture
        .send_request(
            1,
            "turn.send",
            json!({"session_id": session.as_str(), "prompt": "native input from another client"}),
        )
        .await;
    timeout(Duration::from_secs(15), started_rx.recv())
        .await
        .expect("turn did not start")
        .expect("turn observer channel closed");

    // Disconnect the submitting client so a peer connection can attach to the
    // still-running detached turn and receive its public user prompt start.
    fixture.reconnect_as_peer().await;

    let mut subscribed_start = None;
    let mut subscribe_response = None;
    for attempt in 0_i64..20 {
        let request_id = 2 + attempt;
        fixture
            .send_request(
                request_id,
                "turn.subscribe",
                json!({"session_id": session.as_str()}),
            )
            .await;
        let frame = fixture.next_frame().await;
        if frame["id"] == json!(request_id) && frame["error"]["code"] == json!(-32001) {
            tokio::time::sleep(Duration::from_millis(25)).await;
            continue;
        }
        if frame["id"] == json!(request_id) {
            subscribe_response = Some(frame);
        } else if frame["params"]["type"] == "message.start" {
            subscribed_start = Some(frame);
        }
        while subscribed_start.is_none() || subscribe_response.is_none() {
            let next = fixture.next_frame().await;
            if next["id"] == json!(request_id) {
                subscribe_response = Some(next);
                continue;
            }
            if next["params"]["type"] == "message.start" {
                subscribed_start = Some(next);
            }
        }
        break;
    }
    assert_eq!(
        subscribe_response
            .as_ref()
            .map(|frame| frame["result"]["status"].clone()),
        Some(json!("running"))
    );
    let peer_start = subscribed_start.expect("peer message.start");
    assert_eq!(
        peer_start["params"]["payload"]["user_text"],
        "native input from another client"
    );

    release_tx.send(()).unwrap();
    let mut native_types = Vec::new();
    for _ in 0..12 {
        let frame = fixture.next_frame().await;
        if let Some(kind) = frame["params"]["event"]["type"].as_str() {
            native_types.push(kind.to_owned());
            if kind == "turn_completed" {
                break;
            }
        }
    }
    assert_eq!(
        native_types,
        [
            "turn_started",
            "text_delta",
            "turn.finishing",
            "turn_completed"
        ]
    );
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    upstream_paths: Vec<String>,
    family: String,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    session_id: String,
    reply: String,
    requests: Vec<Value>,
    results: Vec<Value>,
    events: Vec<Value>,
}

async fn evaluate_golden(contract: &GoldenFixture) -> Value {
    let mut fixture = WsFixture::connect(&[&contract.reply]).await;
    for request in &contract.requests {
        fixture
            .client
            .send(Message::Text(request.to_string().into()))
            .await
            .unwrap();
    }
    let mut results = Vec::with_capacity(contract.results.len());
    let mut events = Vec::with_capacity(contract.events.len());
    while results.len() < contract.results.len() || events.len() < contract.events.len() {
        let frame = fixture.next_frame().await;
        if frame["method"] == "event" {
            events.push(frame);
        } else {
            results.push(frame);
        }
    }
    canonicalize_frames(&mut events);
    json!({"results": results, "events": events})
}

#[tokio::test]
async fn gateway_prompt_submit_contract_matches_golden_twice() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/gateway_prompt_submit_contract.json");
    let bytes = std::fs::read(path).unwrap();
    let contract: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(contract.upstream_sha, UPSTREAM_SHA);
    assert_eq!(contract.upstream_paths, UPSTREAM_PATHS);
    assert_eq!(contract.family, "gateway_prompt_submit_contract");
    assert_ne!(contract.description.trim(), "");
    assert_eq!(contract.session_id, "golden-session");
    assert_eq!(contract.requests.len(), 1);
    assert_eq!(contract.results.len(), 1);
    assert_eq!(contract.events.len(), 4);
    assert_eq!(
        upstream_event_types(&contract.events),
        [
            "message.start",
            "message.delta",
            "turn.finishing",
            "message.complete"
        ]
    );

    let first = serde_json::to_vec(&evaluate_golden(&contract).await).unwrap();
    let second = serde_json::to_vec(&evaluate_golden(&contract).await).unwrap();
    let expected = serde_json::to_vec(&json!({
        "results": contract.results,
        "events": contract.events
    }))
    .unwrap();
    assert_eq!(first, second);
    assert_eq!(first, expected);
}
