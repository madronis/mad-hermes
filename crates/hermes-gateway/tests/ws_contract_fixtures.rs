//! Live dashboard contract fixtures.
//!
//! These tests drive the real gateway WS/HTTP handlers and pin the exact JSON
//! containers consumed by `web/src/api/gatewayClient.ts`, so backend/frontend
//! drift is caught in CI instead of surfacing as a dashboard crash.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::{GatewayConfig, HermesConfig, HermesHome, Message as ChatMessage, SessionId};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{
    GatewayState, PROTOCOL_VERSION, SessionTurnCoordinator, TurnControls,
    build_router_strict_session_create, build_router_with_home,
};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};
use zeroize::Zeroizing;

const GATEWAY_TOKEN: &str = "dashboard-contract-token";
const CONTRACT_MODEL: &str = "contract-model";
const CONTRACT_SESSION: &str = "contract-session";

struct Fixture {
    _directory: TempDir,
    address: SocketAddr,
    server: JoinHandle<()>,
    store: Arc<StateStore>,
    cron: Arc<CronScheduler>,
    http: reqwest::Client,
}

impl Fixture {
    async fn new() -> Self {
        Self::new_with_strict_session_create(true).await
    }

    async fn new_lenient() -> Self {
        Self::new_with_strict_session_create(false).await
    }

    async fn new_with_strict_session_create(strict_session_create: bool) -> Self {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();

        let skill_dir = home.skills_dir().join("contract-skill");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: contract-skill\ndescription: Contract helper\ncategory: ops\n---\nBODY\n",
        )
        .unwrap();

        let store = Arc::new(StateStore::open_in_memory().unwrap());
        store.set_memory_policy(true, 20);
        let agent = Arc::new(
            AIAgent::new_scripted(
                AgentConfig {
                    config: HermesConfig {
                        model: CONTRACT_MODEL.to_owned(),
                        ..HermesConfig::default()
                    },
                    context_window: 32_768,
                    workspace_root: workspace,
                    home: home.clone(),
                },
                Arc::clone(&store),
                vec!["contract response".to_owned()],
            )
            .unwrap(),
        );
        let cron =
            Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
        let state = Arc::new(GatewayState {
            agent,
            store: Arc::clone(&store),
            cron: Arc::clone(&cron),
            coordinator: Arc::new(SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default()),
            pairing: Arc::new(Mutex::new(
                PairingGate::new(b"dashboard-contract-pairing").unwrap(),
            )),
            bearer_token: Some(Zeroizing::new(GATEWAY_TOKEN.to_owned())),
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
                bind: "127.0.0.1".to_owned(),
                port: 0,
                ..GatewayConfig::default()
            },
        });
        let router = if strict_session_create {
            build_router_strict_session_create(state, Some(home.root().to_path_buf()))
        } else {
            build_router_with_home(state, Some(home.root().to_path_buf()))
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        Self {
            _directory: directory,
            address,
            server,
            store,
            cron,
            http: reqwest::Client::new(),
        }
    }

    async fn get_json(&self, path: &str) -> Value {
        let response = self
            .http
            .get(format!("http://{}{path}", self.address))
            .bearer_auth(GATEWAY_TOKEN)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK, "{path}");
        response.json().await.unwrap()
    }

    async fn put_json(&self, path: &str, body: Value) -> Value {
        let response = self
            .http
            .put(format!("http://{}{path}", self.address))
            .bearer_auth(GATEWAY_TOKEN)
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK, "{path}");
        response.json().await.unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

struct WsClient {
    socket: WebSocketStream<MaybeTlsStream<TcpStream>>,
    next_id: i64,
}

impl WsClient {
    async fn connect(address: SocketAddr) -> Self {
        let (socket, _) = tokio_tungstenite::connect_async(format!("ws://{address}/ws"))
            .await
            .unwrap();
        let mut client = Self { socket, next_id: 1 };
        let response = client.rpc("auth", json!({"token": GATEWAY_TOKEN})).await;
        assert_eq!(response["result"]["authenticated"], true, "{response}");
        client
    }

    async fn rpc_response(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let request = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        self.socket
            .send(Message::Text(request.to_string().into()))
            .await
            .unwrap();
        loop {
            let message = timeout(Duration::from_secs(10), self.socket.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            if !message.is_text() {
                continue;
            }
            let text = message.into_text().unwrap();
            let response: Value = serde_json::from_str(text.as_str()).unwrap();
            if response.get("id").and_then(Value::as_i64) == Some(id) {
                assert_eq!(response.get("jsonrpc").and_then(Value::as_str), Some("2.0"));
                assert_eq!(
                    response.get("protocol").and_then(Value::as_str),
                    Some(PROTOCOL_VERSION)
                );
                return response;
            }
        }
    }

    async fn rpc(&mut self, method: &str, params: Value) -> Value {
        let response = self.rpc_response(method, params).await;
        assert!(response.get("result").is_some(), "{response}");
        assert!(response.get("error").is_none(), "{response}");
        response
    }

    async fn rpc_error(&mut self, method: &str, params: Value) -> Value {
        let response = self.rpc_response(method, params).await;
        assert!(response.get("result").is_none(), "{response}");
        assert!(response.get("error").is_some(), "{response}");
        response
    }

    /// Read event frames until one of `event_type` arrives.
    async fn next_event(&mut self, event_type: &str) -> Value {
        loop {
            let message = timeout(Duration::from_secs(10), self.socket.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            if !message.is_text() {
                continue;
            }
            let text = message.into_text().unwrap();
            let frame: Value = serde_json::from_str(text.as_str()).unwrap();
            if frame.get("method").and_then(Value::as_str) == Some("event")
                && frame.pointer("/params/type").and_then(Value::as_str) == Some(event_type)
            {
                return frame;
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn strict_and_lenient_session_create_router_contract() {
    let strict = Fixture::new().await;
    let mut strict_client = WsClient::connect(strict.address).await;
    for params in [
        json!({"unexpected_param": true}),
        json!({"session_id": "bad id!"}),
    ] {
        let response = strict_client.rpc_error("session.create", params).await;
        assert_eq!(response["error"]["code"], json!(-32602));
    }
    let created = strict_client
        .rpc(
            "session.create",
            json!({"session_id": "strict-contract-session"}),
        )
        .await;
    assert_eq!(created["result"]["id"], json!("strict-contract-session"));

    let lenient = Fixture::new_lenient().await;
    let mut lenient_client = WsClient::connect(lenient.address).await;
    let created = lenient_client
        .rpc(
            "session.create",
            json!({"unexpected_param": true, "session_id": "bad id!"}),
        )
        .await;
    assert!(created["result"]["id"].is_string(), "{created}");
    assert_ne!(created["result"]["id"], json!("bad id!"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dashboard_ws_message_start_matches_frontend_peer_prompt_contract() {
    let fixture = Fixture::new().await;
    let mut client = WsClient::connect(fixture.address).await;
    client
        .rpc(
            "session.create",
            json!({"session_id": CONTRACT_SESSION, "model": CONTRACT_MODEL}),
        )
        .await;

    let acknowledgement = client
        .rpc(
            "prompt.submit",
            json!({
                "session_id": CONTRACT_SESSION,
                "text": "hello peer viewer",
                "input_id": "contract-sub-1"
            }),
        )
        .await;
    assert_eq!(acknowledgement["result"], json!({"status": "streaming"}));

    // The dashboard normalizes `params.type` + `params.payload`; every field
    // below is consumed by `normalizeMessageStart` in `gatewayClient.ts`.
    let start = client.next_event("message.start").await;
    assert_eq!(start["params"]["session_id"], json!(CONTRACT_SESSION));
    let payload = &start["params"]["payload"];
    assert!(
        payload["turn_id"].as_str().is_some_and(|id| !id.is_empty()),
        "start must stamp its turn: {start}"
    );
    assert_eq!(payload["user_text"], json!("hello peer viewer"));
    assert_eq!(payload["user_submission_id"], json!("contract-sub-1"));
    assert!(payload.get("user_attachment_refs").is_none());
    assert!(payload.get("user_prompt_deferred").is_none());
    assert!(payload.get("user_prompt_batch").is_none());

    let complete = client.next_event("message.complete").await;
    assert_eq!(complete["params"]["payload"]["status"], json!("complete"));
    assert_eq!(
        complete["params"]["payload"]["text"],
        json!("contract response")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dashboard_ws_lists_match_frontend_container_contract() {
    let fixture = Fixture::new().await;
    let mut client = WsClient::connect(fixture.address).await;

    let created = client
        .rpc(
            "session.create",
            json!({"session_id": CONTRACT_SESSION, "model": CONTRACT_MODEL}),
        )
        .await;
    assert_eq!(created["result"]["id"], json!(CONTRACT_SESSION));
    fixture
        .store
        .append_message(
            &SessionId(CONTRACT_SESSION.to_owned()),
            &ChatMessage::user("hello contract"),
        )
        .unwrap();
    let job = fixture
        .cron
        .create_job("Contract job", "0 * * * *", "Ping the gateway", "cli", None)
        .unwrap();
    assert_eq!(job.name, "Contract job");

    // `tools.list` returns an object wrapper, never a bare array.
    let tools = client.rpc("tools.list", json!({})).await;
    assert_eq!(tools["result"], json!({"tools": [], "count": 0}));

    // `toolsets.list` returns `{ toolsets, count }`.
    let toolsets = client.rpc("toolsets.list", json!({})).await;
    assert_eq!(toolsets["result"], json!({"toolsets": [], "count": 0}));

    // `skills.manage` list returns `{ skills, count, action }` with string fields.
    let skills = client.rpc("skills.manage", json!({"action": "list"})).await;
    assert_eq!(
        skills["result"],
        json!({
            "skills": [{
                "name": "contract-skill",
                "description": "Contract helper",
                "category": "ops",
            }],
            "count": 1,
            "action": "list",
        })
    );

    // `cron.list` is a bare array of cron job records.
    let cron = client.rpc("cron.list", json!({})).await;
    let jobs = cron["result"]
        .as_array()
        .expect("cron.list result is an array");
    assert_eq!(jobs.len(), 1);
    let record = &jobs[0];
    assert_eq!(record["id"], json!(job.id));
    assert_eq!(record["name"], json!("Contract job"));
    assert_eq!(record["schedule"], json!("0 * * * *"));
    assert_eq!(record["prompt"], json!("Ping the gateway"));
    assert_eq!(record["platform"], json!("cli"));
    assert_eq!(record["enabled"], json!(true));
    assert_eq!(record["target"], Value::Null);
    assert!(record["next_run_at"].is_null() || record["next_run_at"].is_string());
    assert!(record["created_at"].is_string());

    // `session.list` is a bare array of session metadata.
    let sessions = client.rpc("session.list", json!({"limit": 10})).await;
    let listed = sessions["result"]
        .as_array()
        .expect("session.list result is an array");
    assert_eq!(listed.len(), 1);
    let session = &listed[0];
    assert_eq!(session["id"], json!(CONTRACT_SESSION));
    assert_eq!(session["platform"], json!("ws"));
    assert_eq!(session["provider"], json!("mock"));
    assert_eq!(session["model"], json!(CONTRACT_MODEL));
    assert!(session["cwd"].is_string());
    assert!(session["message_count"].is_u64());
    assert!(session["created_at"].is_string());
    assert!(session["updated_at"].is_string());

    // `session.history` (unpaginated) is a bare array of messages.
    let history = client
        .rpc("session.history", json!({"session_id": CONTRACT_SESSION}))
        .await;
    let messages = history["result"]
        .as_array()
        .expect("session.history result is an array");
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], json!("system"));
    assert_eq!(messages[1]["role"], json!("user"));
    assert_eq!(messages[1]["content"], json!("hello contract"));
    assert!(messages[1]["created_at"].is_string());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dashboard_ws_history_exposes_message_uid_contract() {
    let fixture = Fixture::new().await;
    let mut client = WsClient::connect(fixture.address).await;
    client
        .rpc(
            "session.create",
            json!({"session_id": CONTRACT_SESSION, "model": CONTRACT_MODEL}),
        )
        .await;

    let session = SessionId(CONTRACT_SESSION.to_owned());
    let mut human = ChatMessage::user("hello contract");
    human.uid = Some("human-message-uid".to_owned());
    fixture.store.append_message(&session, &human).unwrap();

    let mut assistant = ChatMessage::assistant(
        "assistant reply",
        Some("assistant reasoning".to_owned()),
        Vec::new(),
    );
    assistant.uid = Some("assistant-message-uid".to_owned());
    fixture.store.append_message(&session, &assistant).unwrap();

    let mut producer = ChatMessage::user("background result");
    producer.display_kind = Some("process_complete".to_owned());
    producer.uid = Some("producer-notice-uid".to_owned());
    fixture.store.append_message(&session, &producer).unwrap();

    // The unpaginated history stays a bare array. Every persisted row keeps
    // its existing fields and carries the durable identity alongside them.
    let history = client
        .rpc("session.history", json!({"session_id": CONTRACT_SESSION}))
        .await;
    let rows = history["result"]
        .as_array()
        .expect("session.history result is an array");
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0]["role"], json!("system"));
    assert!(rows[0]["content"].is_string());
    assert!(rows[0]["created_at"].is_string());
    assert!(rows[0]["message_uid"].is_string());

    // A normal human row keeps every existing field and gains its durable
    // identity alongside them.
    assert_eq!(rows[1]["role"], json!("user"));
    assert_eq!(rows[1]["content"], json!("hello contract"));
    assert!(rows[1]["created_at"].is_string());
    assert_eq!(rows[1]["message_uid"], json!("human-message-uid"));
    assert!(rows[1].get("display_kind").is_none());

    // A normal assistant row keeps role-specific fields.
    assert_eq!(rows[2]["role"], json!("assistant"));
    assert_eq!(rows[2]["content"], json!("assistant reply"));
    assert_eq!(rows[2]["reasoning"], json!("assistant reasoning"));
    assert!(rows[2]["created_at"].is_string());
    assert_eq!(rows[2]["message_uid"], json!("assistant-message-uid"));

    // A stored producer notice exposes both its display kind and durable
    // identity so the dashboard can dedupe hydrated background cards.
    assert_eq!(rows[3]["role"], json!("user"));
    assert_eq!(rows[3]["content"], json!("background result"));
    assert_eq!(rows[3]["display_kind"], json!("process_complete"));
    assert_eq!(rows[3]["message_uid"], json!("producer-notice-uid"));
    assert!(rows[3]["created_at"].is_string());

    // The paginated container keeps `messages`, `has_more`, and
    // `next_after_seq` while every row gains the same `message_uid` field.
    let first_page = client
        .rpc(
            "session.history",
            json!({
                "session_id": CONTRACT_SESSION,
                "paginated": true,
                "limit": 2
            }),
        )
        .await;
    assert_eq!(first_page["result"]["has_more"], json!(true));
    assert_eq!(first_page["result"]["next_after_seq"], json!(2));
    let rows = first_page["result"]["messages"]
        .as_array()
        .expect("paginated session.history messages is an array");
    assert_eq!(rows.len(), 2);
    assert!(rows[0]["message_uid"].is_string());
    assert_eq!(rows[1]["message_uid"], json!("human-message-uid"));

    let second_page = client
        .rpc(
            "session.history",
            json!({
                "session_id": CONTRACT_SESSION,
                "paginated": true,
                "after_seq": 2,
                "limit": 2
            }),
        )
        .await;
    assert_eq!(second_page["result"]["has_more"], json!(false));
    assert_eq!(second_page["result"]["next_after_seq"], json!(4));
    let rows = second_page["result"]["messages"]
        .as_array()
        .expect("paginated session.history messages is an array");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["message_uid"], json!("assistant-message-uid"));
    assert_eq!(rows[1]["display_kind"], json!("process_complete"));
    assert_eq!(rows[1]["message_uid"], json!("producer-notice-uid"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_events_round_trip_repaired_reply_continuation_cursors() {
    let fixture = Fixture::new().await;
    let mut client = WsClient::connect(fixture.address).await;
    client
        .rpc(
            "session.create",
            json!({"session_id": CONTRACT_SESSION, "model": CONTRACT_MODEL}),
        )
        .await;

    let session = SessionId(CONTRACT_SESSION.to_owned());
    let mut ping = ChatMessage::user("ping");
    ping.uid = Some("ws-cursor-ping".to_owned());
    let mut alpha = ChatMessage::assistant("alpha", None, Vec::new());
    alpha.uid = Some("ws-cursor-alpha".to_owned());
    let mut bravo = ChatMessage::assistant("bravo", None, Vec::new());
    bravo.uid = Some("ws-cursor-bravo".to_owned());
    for message in [&ping, &alpha, &bravo] {
        fixture.store.append_message(&session, message).unwrap();
    }
    let watermark = fixture.store.active_transcript_watermark(&session).unwrap();
    assert!(
        fixture
            .store
            .try_acquire_compression_lock(&session, "ws-cursor-compaction", 300)
            .unwrap()
    );
    let mut carrier = ChatMessage::assistant("alpha\nbravo", None, Vec::new());
    carrier.uid = Some("ws-cursor-alpha".to_owned());
    carrier.display_metadata = Some(serde_json::Map::from_iter([(
        "_absorbed_message_uids".to_owned(),
        json!(["ws-cursor-bravo"]),
    )]));
    fixture
        .store
        .replace_messages_in_place_compressed(
            &session,
            &[ChatMessage::assistant("summary", None, Vec::new())],
            &[ping, carrier],
            watermark,
            "ws-cursor-compaction",
            "websocket display cursor fixture",
        )
        .unwrap();

    let mut after_seq = None;
    let mut contents = Vec::new();
    let mut negative_cursor = None;
    for _ in 0..8 {
        let response = client
            .rpc(
                "session.events.since",
                json!({
                    "session_id": CONTRACT_SESSION,
                    "after_seq": after_seq,
                    "limit": 1,
                }),
            )
            .await;
        assert_eq!(response["result"]["after_seq"], json!(after_seq));
        let events = response["result"]["events"].as_array().unwrap();
        assert_eq!(events.len(), 1, "{response}");
        contents.push(events[0]["content"].as_str().unwrap().to_owned());
        if !response["result"]["has_more"].as_bool().unwrap() {
            break;
        }
        let cursor = response["result"]["next_after_seq"].as_i64().unwrap();
        if cursor < 0 {
            negative_cursor = Some(cursor);
        }
        after_seq = Some(cursor);
    }
    assert_eq!(contents, ["summary", "ping", "alpha", "bravo"]);
    let negative_cursor = negative_cursor.expect("the repaired reply must paginate mid-carrier");
    assert!(hermes_storage::is_valid_display_cursor(negative_cursor));

    for malformed in [-1, -64, i64::MIN] {
        let response = client
            .rpc_error(
                "session.events.since",
                json!({"session_id": CONTRACT_SESSION, "after_seq": malformed}),
            )
            .await;
        assert_eq!(response["error"]["code"], json!(-32602), "{response}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dashboard_http_views_match_frontend_container_contract() {
    let fixture = Fixture::new().await;

    // `/api/status` scalar fields consumed by `getStatus`.
    let status = fixture.get_json("/api/status").await;
    assert_eq!(status["status"], json!("ok"));
    assert!(status["version"].is_string());
    assert!(status["session_count"].is_u64());
    assert!(status["job_count"].is_u64());

    // `/v1/models` is an OpenAI list wrapper with a `data` array.
    let models = fixture.get_json("/v1/models").await;
    assert_eq!(models["object"], json!("list"));
    let entries = models["data"].as_array().expect("models data is an array");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["id"], json!(CONTRACT_MODEL));
    assert_eq!(entries[0]["object"], json!("model"));
    assert!(entries[0]["created"].is_i64());
    assert!(entries[0]["owned_by"].is_string());

    // `/v1/toolsets` uses `{ toolsets, count, total_tools }`.
    let toolsets = fixture.get_json("/v1/toolsets").await;
    assert_eq!(
        toolsets,
        json!({"toolsets": [], "count": 0, "total_tools": 0})
    );

    // `/v1/skills` uses `{ skills, count }` with managed metadata fields.
    let skills = fixture.get_json("/v1/skills").await;
    assert_eq!(skills["count"], json!(1));
    let skill_rows = skills["skills"].as_array().expect("skills is an array");
    assert_eq!(skill_rows.len(), 1);
    assert_eq!(skill_rows[0]["name"], json!("contract-skill"));
    assert_eq!(skill_rows[0]["description"], json!("Contract helper"));
    assert_eq!(skill_rows[0]["category"], json!("ops"));
    assert_eq!(skill_rows[0]["enabled"], json!(true));
    assert_eq!(skill_rows[0]["locked"], json!(false));
    assert!(
        skill_rows[0]["path"]
            .as_str()
            .is_some_and(|path| path.replace('\\', "/").ends_with("/skills/contract-skill")),
        "expected managed skill path in `/v1/skills`: {skills}"
    );

    // `/api/memory` uses `{ memories: [] }` where each entry keeps tags as an array.
    let upserted = fixture
        .put_json(
            "/api/memory",
            json!({
                "scope": "user",
                "key": "note.env",
                "content": "production",
                "tags": ["ops"],
            }),
        )
        .await;
    assert_eq!(upserted["memory"]["scope"], json!("user"));
    assert_eq!(upserted["memory"]["key"], json!("note.env"));
    let memory = fixture.get_json("/api/memory").await;
    let memories = memory["memories"]
        .as_array()
        .expect("memory list is an array");
    assert_eq!(memories.len(), 1);
    let entry = &memories[0];
    assert_eq!(entry["scope"], json!("user"));
    assert_eq!(entry["key"], json!("note.env"));
    assert_eq!(entry["content"], json!("production"));
    assert_eq!(entry["tags"], json!(["ops"]));
    assert!(entry["id"].is_string());
    assert!(entry["updated_at"].is_string());
}
