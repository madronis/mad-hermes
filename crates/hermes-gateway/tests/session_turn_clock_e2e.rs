//! End-to-end turn clock agreement across WebSocket and dashboard surfaces.
//!
//! These tests drive the real gateway router with a durable [`StateStore`] and
//! verify that a live turn's `turn_started_at` is identical on every client
//! surface, that it clears after the turn completes, and that a dead stored
//! clock is hidden without mutating the stored column.

#![forbid(unsafe_code)]

use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use hermes_agent::{AIAgent, AgentConfig, TurnObserver, TurnStartInfo};
use hermes_core::{GatewayConfig, HermesConfig, HermesHome, SessionId};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{
    GatewayState, PROTOCOL_VERSION, SessionTurnCoordinator, TurnControls, build_router_with_home,
};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use time::OffsetDateTime;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use zeroize::Zeroizing;

const GATEWAY_TOKEN: &str = "turn-clock-e2e-token";
const MODEL: &str = "turn-clock-model";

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

struct TurnClockFixture {
    _directory: TempDir,
    address: SocketAddr,
    store: Arc<StateStore>,
    http: reqwest::Client,
    started_rx: tokio::sync::mpsc::UnboundedReceiver<SessionId>,
    release_tx: std_mpsc::Sender<()>,
    server: JoinHandle<()>,
}

impl TurnClockFixture {
    async fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let directory = tempdir()?;
        let home = HermesHome::new(directory.path().join("home"), "default")
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        home.ensure_layout()
            .map_err(|error| std::io::Error::other(format!("{error:?}")))?;
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace)?;

        let store = Arc::new(StateStore::open_in_memory()?);
        let agent = Arc::new(AIAgent::new_scripted(
            AgentConfig {
                config: HermesConfig {
                    model: MODEL.to_owned(),
                    ..HermesConfig::default()
                },
                context_window: 32_768,
                workspace_root: workspace,
                home: home.clone(),
            },
            Arc::clone(&store),
            vec!["turn clock response".to_owned()],
        )?);
        let (started_tx, started_rx) = tokio::sync::mpsc::unbounded_channel();
        let (release_tx, release_rx) = std_mpsc::channel();
        agent.add_turn_observer(Arc::new(BlockingTurnObserver {
            started: started_tx,
            release: Mutex::new(release_rx),
        }));

        let cron = Arc::new(CronScheduler::new(
            Arc::clone(&store),
            1,
            MissedRunPolicy::RunOnce,
        )?);
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"turn-clock-e2e-pairing")
                .map_err(|error| std::io::Error::other(format!("{error:?}")))?,
        ));
        let controls = Arc::new(TurnControls::default().with_store(Arc::clone(&store)));
        let state = Arc::new(GatewayState {
            agent,
            store: Arc::clone(&store),
            cron,
            coordinator: Arc::new(SessionTurnCoordinator::new()),
            controls,
            pairing,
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
        let router = build_router_with_home(state, Some(home.root().to_path_buf()));
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let http = reqwest::Client::builder().no_proxy().build()?;
        Ok(Self {
            _directory: directory,
            address,
            store,
            http,
            started_rx,
            release_tx,
            server,
        })
    }

    async fn http_get(&self, path: &str) -> Result<Value, Box<dyn std::error::Error>> {
        let response = self
            .http
            .get(format!("http://{}{path}", self.address))
            .bearer_auth(GATEWAY_TOKEN)
            .send()
            .await?;
        assert_eq!(response.status(), reqwest::StatusCode::OK, "{path}");
        let body = response.json().await?;
        Ok(body)
    }
}

impl Drop for TurnClockFixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

struct WsClient {
    socket: WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>,
    next_id: i64,
}

impl WsClient {
    async fn connect(address: SocketAddr) -> Result<Self, Box<dyn std::error::Error>> {
        let (socket, _) = connect_async(format!("ws://{address}/ws")).await?;
        let mut client = Self { socket, next_id: 1 };
        let response = client.rpc("auth", json!({"token": GATEWAY_TOKEN})).await?;
        assert_eq!(
            response["result"]["authenticated"],
            json!(true),
            "{response}"
        );
        Ok(client)
    }

    async fn rpc_response(
        &mut self,
        method: &str,
        params: Value,
    ) -> Result<Value, Box<dyn std::error::Error>> {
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
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        loop {
            let frame = self.next_frame().await?;
            if frame.get("id").and_then(Value::as_i64) == Some(id) {
                assert_eq!(
                    frame.get("jsonrpc").and_then(Value::as_str),
                    Some("2.0"),
                    "{frame}"
                );
                assert_eq!(
                    frame.get("protocol").and_then(Value::as_str),
                    Some(PROTOCOL_VERSION),
                    "{frame}"
                );
                return Ok(frame);
            }
        }
    }

    async fn rpc(
        &mut self,
        method: &str,
        params: Value,
    ) -> Result<Value, Box<dyn std::error::Error>> {
        let response = self.rpc_response(method, params).await?;
        assert!(response.get("result").is_some(), "{response}");
        assert!(response.get("error").is_none(), "{response}");
        Ok(response)
    }

    async fn next_frame(&mut self) -> Result<Value, Box<dyn std::error::Error>> {
        loop {
            let next = timeout(Duration::from_secs(15), self.socket.next())
                .await
                .map_err(|error| std::io::Error::other(error.to_string()))?;
            let message = next.ok_or_else(|| std::io::Error::other("WebSocket closed"))?;
            let message = message.map_err(|error| std::io::Error::other(error.to_string()))?;
            if let Message::Text(text) = message {
                return Ok(serde_json::from_str(text.as_str())?);
            }
        }
    }

    async fn next_event(&mut self, event_type: &str) -> Result<Value, Box<dyn std::error::Error>> {
        loop {
            let frame = self.next_frame().await?;
            if frame.get("method").and_then(Value::as_str) == Some("event")
                && frame.pointer("/params/type").and_then(Value::as_str) == Some(event_type)
            {
                return Ok(frame);
            }
        }
    }
}

fn find_session_row<'a>(rows: Option<&'a Value>, id: &str) -> Option<&'a Value> {
    rows.and_then(Value::as_array).and_then(|rows| {
        rows.iter()
            .find(|row| row.get("id").and_then(Value::as_str) == Some(id))
    })
}

fn assert_json_epoch(slot: Option<&Value>, expected: f64, label: &str) {
    assert!(
        slot.and_then(Value::as_f64)
            .is_some_and(|value| (value - expected).abs() < 1e-6),
        "{label}: expected epoch {expected}, got {slot:?}"
    );
}

fn assert_json_null(slot: Option<&Value>, label: &str) {
    assert!(
        slot.is_some_and(Value::is_null),
        "{label}: expected null, got {slot:?}"
    );
}

async fn assert_ws_surfaces_report_epoch(
    ws: &mut WsClient,
    session_id: &str,
    expected: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    let active = ws.rpc("session.active_list", json!({})).await?;
    let active_row = find_session_row(active.pointer("/result/sessions"), session_id)
        .ok_or_else(|| std::io::Error::other("active_list missing live session"))?;
    assert_eq!(
        active_row.get("status").and_then(Value::as_str),
        Some("working"),
        "{active}"
    );
    assert_json_epoch(
        active_row.get("turn_started_at"),
        expected,
        "session.active_list",
    );

    let listed = ws.rpc("session.list", json!({"limit": 20})).await?;
    let list_row = find_session_row(listed.pointer("/result"), session_id)
        .ok_or_else(|| std::io::Error::other("session.list missing live session"))?;
    assert_json_epoch(list_row.get("turn_started_at"), expected, "session.list");

    let resumed = ws
        .rpc("session.resume", json!({"session_id": session_id}))
        .await?;
    assert_json_epoch(
        resumed.pointer("/result/turn_started_at"),
        expected,
        "session.resume top-level",
    );
    assert_json_epoch(
        resumed.pointer("/result/metadata/turn_started_at"),
        expected,
        "session.resume metadata",
    );

    let status = ws
        .rpc("session.status", json!({"session_id": session_id}))
        .await?;
    assert_json_epoch(
        status.pointer("/result/turn_started_at"),
        expected,
        "session.status top-level",
    );
    assert_json_epoch(
        status.pointer("/result/metadata/turn_started_at"),
        expected,
        "session.status metadata",
    );
    Ok(())
}

async fn assert_ws_surfaces_report_null(
    ws: &mut WsClient,
    session_id: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let active = ws.rpc("session.active_list", json!({})).await?;
    let active_rows = active.pointer("/result/sessions").and_then(Value::as_array);
    assert_eq!(active_rows.map(Vec::len), Some(0), "{active}");

    let listed = ws.rpc("session.list", json!({"limit": 20})).await?;
    let list_row = find_session_row(listed.pointer("/result"), session_id)
        .ok_or_else(|| std::io::Error::other("session.list missing idle session"))?;
    assert_json_null(
        list_row.get("turn_started_at"),
        "session.list turn_started_at",
    );

    let resumed = ws
        .rpc("session.resume", json!({"session_id": session_id}))
        .await?;
    assert_json_null(
        resumed.pointer("/result/turn_started_at"),
        "session.resume top-level turn_started_at",
    );
    assert_json_null(
        resumed.pointer("/result/metadata/turn_started_at"),
        "session.resume metadata turn_started_at",
    );

    let status = ws
        .rpc("session.status", json!({"session_id": session_id}))
        .await?;
    assert_json_null(
        status.pointer("/result/turn_started_at"),
        "session.status top-level turn_started_at",
    );
    assert_json_null(
        status.pointer("/result/metadata/turn_started_at"),
        "session.status metadata turn_started_at",
    );
    Ok(())
}

async fn assert_dashboard_surfaces_report_epoch(
    fixture: &TurnClockFixture,
    session_id: &str,
    expected: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    let listed = fixture.http_get("/api/sessions").await?;
    let list_row = find_session_row(listed.get("sessions"), session_id)
        .ok_or_else(|| std::io::Error::other("dashboard list missing live session"))?;
    assert_json_epoch(
        list_row.get("turn_started_at"),
        expected,
        "GET /api/sessions turn_started_at",
    );

    let detail = fixture
        .http_get(&format!("/api/sessions/{session_id}"))
        .await?;
    assert_json_epoch(
        detail.pointer("/session/turn_started_at"),
        expected,
        "GET /api/sessions/{id} turn_started_at",
    );
    Ok(())
}

async fn assert_dashboard_surfaces_report_null(
    fixture: &TurnClockFixture,
    session_id: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let listed = fixture.http_get("/api/sessions").await?;
    let list_row = find_session_row(listed.get("sessions"), session_id)
        .ok_or_else(|| std::io::Error::other("dashboard list missing idle session"))?;
    assert_json_null(
        list_row.get("turn_started_at"),
        "GET /api/sessions turn_started_at",
    );

    let detail = fixture
        .http_get(&format!("/api/sessions/{session_id}"))
        .await?;
    assert_json_null(
        detail.pointer("/session/turn_started_at"),
        "GET /api/sessions/{id} turn_started_at",
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn live_turn_clock_agrees_across_ws_and_dashboard_surfaces()
-> Result<(), Box<dyn std::error::Error>> {
    let mut fixture = TurnClockFixture::new().await?;
    let session_id = "turn-clock-e2e-live";
    let mut ws = WsClient::connect(fixture.address).await?;
    let created = ws
        .rpc(
            "session.create",
            json!({"session_id": session_id, "model": MODEL}),
        )
        .await?;
    assert_eq!(created["result"]["id"], json!(session_id), "{created}");
    assert!(created["result"]["turn_started_at"].is_null(), "{created}");

    let submitted = ws
        .rpc(
            "prompt.submit",
            json!({
                "session_id": session_id,
                "text": "live turn clock",
                "input_id": "e2e-live-input",
            }),
        )
        .await?;
    assert_eq!(
        submitted["result"],
        json!({"status": "streaming"}),
        "{submitted}"
    );

    let start_frame = ws.next_event("message.start").await?;
    let started = timeout(Duration::from_secs(15), fixture.started_rx.recv())
        .await
        .map_err(|error| std::io::Error::other(error.to_string()))?
        .ok_or_else(|| std::io::Error::other("turn observer channel closed"))?;
    assert_eq!(started.as_str(), session_id);

    let session = SessionId(session_id.to_owned());
    let expected = fixture
        .store
        .session_turn_started_at(&session)?
        .ok_or_else(|| std::io::Error::other("live turn has no stored clock"))?;
    assert_json_epoch(
        start_frame.pointer("/params/payload/turn_started_at"),
        expected,
        "message.start payload turn_started_at",
    );
    assert_ws_surfaces_report_epoch(&mut ws, session_id, expected).await?;
    assert_dashboard_surfaces_report_epoch(&fixture, session_id, expected).await?;

    fixture
        .release_tx
        .send(())
        .map_err(|error| std::io::Error::other(error.to_string()))?;
    let complete = ws.next_event("message.complete").await?;
    assert_eq!(
        complete.pointer("/params/payload/status"),
        Some(&json!("complete")),
        "{complete}"
    );

    assert_ws_surfaces_report_null(&mut ws, session_id).await?;
    assert_dashboard_surfaces_report_null(&fixture, session_id).await?;
    assert!(
        fixture.store.session_turn_started_at(&session)?.is_none(),
        "completed turn left a stored clock"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backdated_turn_clock_is_hidden_everywhere_without_mutation()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = TurnClockFixture::new().await?;
    let session_id = "turn-clock-e2e-backdated";
    let mut ws = WsClient::connect(fixture.address).await?;
    ws.rpc(
        "session.create",
        json!({"session_id": session_id, "model": MODEL}),
    )
    .await?;

    let session = SessionId(session_id.to_owned());
    let lease = fixture
        .store
        .set_turn_started_at(&session, 1_790_001_234.75)?;
    let stored_start = lease.started_at();
    let backdated = OffsetDateTime::now_utc() - time::Duration::seconds(301);
    fixture
        .store
        .append_imported_messages(&session, &[], backdated)?;

    let before_reads = fixture
        .store
        .session_turn_started_at(&session)?
        .ok_or_else(|| std::io::Error::other("backdated clock unexpectedly absent"))?;
    assert!(
        (before_reads - stored_start).abs() < 1e-6,
        "backdated setup changed the stored clock"
    );

    assert_ws_surfaces_report_null(&mut ws, session_id).await?;
    assert_dashboard_surfaces_report_null(&fixture, session_id).await?;

    let after_reads = fixture
        .store
        .session_turn_started_at(&session)?
        .ok_or_else(|| std::io::Error::other("reads mutated the stored clock"))?;
    assert!(
        (after_reads - stored_start).abs() < 1e-6,
        "reads mutated the stored turn clock"
    );
    Ok(())
}

fn find_named_schema<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    match value {
        Value::Object(map) => {
            if let Some(schema) = map.get(name).filter(|schema| schema.is_object()) {
                return Some(schema);
            }
            map.values()
                .find_map(|child| find_named_schema(child, name))
        }
        Value::Array(items) => items
            .iter()
            .find_map(|child| find_named_schema(child, name)),
        _ => None,
    }
}

fn turn_started_at_accepts_number_and_null(property: &Value) -> bool {
    if let Some(types) = property.get("type") {
        let accepts = match types {
            Value::String(kind) => {
                kind == "number" && property.get("nullable").and_then(Value::as_bool) == Some(true)
            }
            Value::Array(kinds) => {
                kinds.iter().any(|kind| kind.as_str() == Some("number"))
                    && kinds.iter().any(|kind| kind.as_str() == Some("null"))
            }
            _ => false,
        };
        if accepts {
            return true;
        }
    }
    ["anyOf", "oneOf"].iter().any(|keyword| {
        property
            .get(*keyword)
            .and_then(Value::as_array)
            .is_some_and(|variants| {
                let accepts_number = variants
                    .iter()
                    .any(|variant| variant.get("type").and_then(Value::as_str) == Some("number"));
                let accepts_null = variants
                    .iter()
                    .any(|variant| variant.get("type").and_then(Value::as_str) == Some("null"));
                accepts_number && accepts_null
            })
    })
}

#[test]
fn turn_clock_parity_contract_declares_canonical_fields() -> Result<(), Box<dyn std::error::Error>>
{
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/turn_clock_contract.json");
    if !path.is_file() {
        return Ok(());
    }
    let document = std::fs::read_to_string(&path)?;
    let contract: Value = serde_json::from_str(&document)?;
    for schema_name in [
        "SessionActiveItem",
        "CanonicalSessionInfo",
        "CanonicalSnapshot",
        "CanonicalSnapshotInfo",
    ] {
        let schema = find_named_schema(&contract, schema_name).ok_or_else(|| {
            std::io::Error::other(format!("parity schema {schema_name} is missing"))
        })?;
        let property = schema
            .get("properties")
            .and_then(|properties| properties.get("turn_started_at"))
            .ok_or_else(|| {
                std::io::Error::other(format!("{schema_name}.turn_started_at is missing"))
            })?;
        assert!(
            turn_started_at_accepts_number_and_null(property),
            "{schema_name}.turn_started_at must accept a number or null: {property}"
        );
    }

    let adoption = find_named_schema(&contract, "WorkerAdoption")
        .ok_or_else(|| std::io::Error::other("parity schema WorkerAdoption is missing"))?;
    let turn_clock = adoption
        .get("properties")
        .and_then(|properties| properties.get("turn_clock"))
        .ok_or_else(|| std::io::Error::other("WorkerAdoption.turn_clock is missing"))?;
    assert_eq!(
        turn_clock.get("type").and_then(Value::as_str),
        Some("boolean"),
        "WorkerAdoption.turn_clock must be boolean: {turn_clock}"
    );
    if let Some(default) = turn_clock.get("default") {
        assert_eq!(
            default,
            &json!(false),
            "WorkerAdoption.turn_clock must default to false"
        );
    }
    let required = adoption
        .get("required")
        .and_then(Value::as_array)
        .is_some_and(|required| {
            required
                .iter()
                .any(|field| field.as_str() == Some("turn_clock"))
        });
    assert!(!required, "WorkerAdoption.turn_clock must remain optional");
    Ok(())
}
