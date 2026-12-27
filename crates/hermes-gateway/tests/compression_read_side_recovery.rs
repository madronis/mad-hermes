//! Gateway compaction responses resolve legacy compression continuations.

#![forbid(unsafe_code)]

use std::error::Error;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::{
    ApprovalAudience, GatewayConfig, HermesConfig, HermesError, HermesHome, Message, SessionId,
    SessionMetadata, TokenUsage,
};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::session_notifications::{
    GATEWAY_STORE_PROFILE, GatewayNotificationService, LiveSession,
};
use hermes_gateway::{
    GatewayState, SessionTurnCoordinator, TurnControls, build_router_with_notifications_for_test,
};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use time::OffsetDateTime;
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use zeroize::Zeroizing;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;
type TestSocket = WebSocketStream<MaybeTlsStream<TcpStream>>;

const GATEWAY_TOKEN: &str = "compression-recovery-test-token";

struct Fixture {
    _directory: TempDir,
    address: SocketAddr,
    server: JoinHandle<()>,
    store: Arc<StateStore>,
    notifications: Arc<GatewayNotificationService>,
    workspace: std::path::PathBuf,
    agent: Arc<AIAgent>,
    http: reqwest::Client,
}

impl Fixture {
    async fn new() -> TestResult<Self> {
        let directory = tempdir()?;
        let home = HermesHome::new(directory.path().join("home"), "default")?;
        home.ensure_layout()?;
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace)?;
        let store = Arc::new(StateStore::open_in_memory()?);
        let agent = Arc::new(AIAgent::new_scripted(
            AgentConfig {
                config: HermesConfig::default(),
                context_window: 32_768,
                workspace_root: workspace.clone(),
                home: home.clone(),
            },
            Arc::clone(&store),
            Vec::new(),
        )?);
        let cron = Arc::new(CronScheduler::new(
            Arc::clone(&store),
            1,
            MissedRunPolicy::RunOnce,
        )?);
        let state = Arc::new(GatewayState {
            agent: Arc::clone(&agent),
            store: Arc::clone(&store),
            cron,
            coordinator: Arc::new(SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default()),
            pairing: Arc::new(Mutex::new(PairingGate::new(
                b"compression-recovery-pairing",
            )?)),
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
        let notifications = Arc::new(GatewayNotificationService::for_store(Arc::clone(&store)));
        let router = build_router_with_notifications_for_test(
            &state,
            Some(home.root().to_path_buf()),
            Arc::clone(&notifications),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Ok(Self {
            _directory: directory,
            address,
            server,
            store,
            notifications,
            workspace,
            agent,
            http: reqwest::Client::new(),
        })
    }

    fn seed_session(&self, id: &str, parent: Option<&SessionId>) -> TestResult<SessionId> {
        let session_id = SessionId(id.to_owned());
        self.store.create_session(&SessionMetadata {
            id: session_id.clone(),
            title: format!("session {id}"),
            platform: "cli".to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: self.workspace.to_string_lossy().into_owned(),
            parent_session_id: parent.cloned(),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: OffsetDateTime::UNIX_EPOCH,
            updated_at: OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        })?;
        for message in [
            Message::system("system prompt"),
            Message::user("legacy question"),
            Message::assistant("legacy answer", None, Vec::new()),
            Message::user("continued question"),
            Message::assistant("continued answer", None, Vec::new()),
        ] {
            self.store.append_message(&session_id, &message)?;
        }
        Ok(session_id)
    }

    fn rotated_pair(&self, prefix: &str) -> TestResult<(SessionId, SessionId)> {
        let parent = self.seed_session(&format!("{prefix}-parent"), None)?;
        let child = self.seed_session(&format!("{prefix}-child"), Some(&parent))?;
        self.store.stop_session(&parent, "compression")?;
        self.notifications.open_session(LiveSession::new(
            parent.as_str(),
            GATEWAY_STORE_PROFILE,
            parent.as_str(),
        ));
        Ok((parent, child))
    }

    fn assert_adopted_notification(&self, parent: &SessionId, child: &SessionId) -> TestResult {
        let live = self
            .notifications
            .session(parent.as_str())
            .ok_or("the live parent tab disappeared")?;
        assert_eq!(live.session_key(), child.as_str());
        assert!(live.rotated_away_from(parent.as_str()));
        Ok(())
    }

    fn assert_parent_closed_and_unchanged(
        &self,
        parent: &SessionId,
        before: &[Message],
    ) -> TestResult {
        assert_eq!(self.store.load_messages(parent)?, before);
        assert!(self.store.is_session_stopped_by_compression(parent)?);
        assert_eq!(self.store.compression_lock_holder(parent)?, None);
        assert!(matches!(
            self.store
                .append_message(parent, &Message::user("must remain fenced")),
            Err(HermesError::Conflict(_))
        ));
        Ok(())
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn next_response(socket: &mut TestSocket, request_id: u64) -> TestResult<Value> {
    loop {
        let frame = timeout(Duration::from_secs(10), socket.next())
            .await
            .map_err(|_| "timed out waiting for WebSocket response")?
            .ok_or("WebSocket closed before response")??;
        if let WsMessage::Text(text) = frame {
            let value: Value = serde_json::from_str(text.as_str())?;
            if value.get("id") == Some(&json!(request_id)) {
                return Ok(value);
            }
        }
    }
}

async fn next_frame(socket: &mut TestSocket) -> TestResult<Value> {
    loop {
        let frame = timeout(Duration::from_secs(10), socket.next())
            .await
            .map_err(|_| "timed out waiting for WebSocket frame")?
            .ok_or("WebSocket closed before frame")??;
        if let WsMessage::Text(text) = frame {
            return Ok(serde_json::from_str(text.as_str())?);
        }
    }
}

#[tokio::test]
async fn websocket_compaction_returns_the_child_and_releases_the_parent_lane() -> TestResult {
    let fixture = Fixture::new().await?;
    let (parent, child) = fixture.rotated_pair("ws-recovery")?;
    let before = fixture.store.load_messages(&parent)?;
    let (mut socket, _) = connect_async(format!("ws://{}/ws", fixture.address)).await?;
    socket
        .send(WsMessage::Text(
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "auth",
                "params": { "token": GATEWAY_TOKEN },
            })
            .to_string()
            .into(),
        ))
        .await?;
    let auth = next_response(&mut socket, 1).await?;
    assert!(auth.get("error").is_none(), "{auth}");

    for request_id in [7, 8] {
        socket
            .send(WsMessage::Text(
                json!({
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": "session.mutate",
                    "params": {
                        "session_id": parent.as_str(),
                        "operation": "compress",
                    },
                })
                .to_string()
                .into(),
            ))
            .await?;
        let response = next_response(&mut socket, request_id).await?;
        assert!(response.get("error").is_none(), "{response}");
        assert_eq!(response["result"]["session_id"], child.as_str());
        assert_eq!(response["result"]["compressed"], false);
    }
    fixture.assert_adopted_notification(&parent, &child)?;
    fixture.assert_parent_closed_and_unchanged(&parent, &before)?;
    socket.close(None).await?;
    Ok(())
}

#[tokio::test]
async fn http_compaction_returns_the_child_and_adopts_notification_ownership() -> TestResult {
    let fixture = Fixture::new().await?;
    let (parent, child) = fixture.rotated_pair("http-recovery")?;
    let before = fixture.store.load_messages(&parent)?;
    let child_count = fixture.store.load_messages(&child)?.len();

    let response = fixture
        .http
        .post(format!(
            "http://{}/api/sessions/{}/compact",
            fixture.address,
            parent.as_str()
        ))
        .bearer_auth(GATEWAY_TOKEN)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body("{}")
        .send()
        .await?;
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let payload: Value = response.json().await?;
    assert_eq!(payload["session_id"], child.as_str());
    assert_eq!(payload["compressed"], false);
    assert_eq!(payload["before_messages"], child_count);
    assert_eq!(payload["after_messages"], child_count);
    fixture.assert_adopted_notification(&parent, &child)?;
    fixture.assert_parent_closed_and_unchanged(&parent, &before)?;
    Ok(())
}

#[tokio::test]
async fn failed_recovered_turn_clears_adopted_child_approval_audience() -> TestResult {
    let fixture = Fixture::new().await?;
    let (parent, child) = fixture.rotated_pair("failed-turn-audience")?;
    fixture
        .agent
        .set_approval_audience(parent.clone(), ApprovalAudience::for_chat_type("group"));
    assert!(
        fixture
            .agent
            .pinned_approval_audience_for_test(&parent)
            .is_some()
    );

    let (mut socket, _) = connect_async(format!("ws://{}/ws", fixture.address)).await?;
    socket
        .send(WsMessage::Text(
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "auth",
                "params": { "token": GATEWAY_TOKEN },
            })
            .to_string()
            .into(),
        ))
        .await?;
    let auth = next_response(&mut socket, 1).await?;
    assert!(auth.get("error").is_none(), "{auth}");

    socket
        .send(WsMessage::Text(
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "prompt.submit",
                "params": {
                    "session_id": parent.as_str(),
                    "text": "fail after adopting child",
                },
            })
            .to_string()
            .into(),
        ))
        .await?;

    let complete = loop {
        let frame = next_frame(&mut socket).await?;
        if frame["params"]["type"] == "message.complete" {
            break frame;
        }
    };
    assert_eq!(
        complete["params"]["payload"]["status"], "error",
        "{complete}"
    );

    let child_messages = fixture.store.load_messages(&child)?;
    assert!(
        child_messages
            .iter()
            .any(|message| message.content == "fail after adopting child")
    );
    assert!(
        fixture
            .agent
            .pinned_approval_audience_for_test(&child)
            .is_none()
    );
    assert!(
        fixture
            .agent
            .pinned_approval_audience_for_test(&parent)
            .is_none()
    );
    let audience = fixture.agent.approval_audience_for_test(&child);
    assert!(audience.is_unknown_chat());
    assert!(!audience.is_shared_chat());
    socket.close(None).await?;
    Ok(())
}
