//! Rewind and direct-submit cuts remove tool results, so a repeat skill
//! reference view must serve text again: the "unchanged" stub the registry
//! would return points at a turn that is no longer in the conversation.
//!
//! These tests drive the real gateway routes and WebSocket handlers instead of
//! calling the reset helper directly.

#![forbid(unsafe_code)]

use std::error::Error;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use hermes_agent::{AIAgent, AgentConfig, CheckpointManager};
use hermes_core::{GatewayConfig, HermesConfig, HermesHome, Message, SessionId, TokenUsage};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{GatewayState, SessionTurnCoordinator, TurnControls, build_router_with_home};
use hermes_security::PairingGate;
use hermes_skills::view_dedup::{SkillViewDedup, SkillViewOutcome};
use hermes_storage::StateStore;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use time::OffsetDateTime;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use zeroize::Zeroizing;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const GATEWAY_TOKEN: &str = "rewind-live-token";

/// One whole-skill view as the tool host serves it, returning the JSON the
/// model received (`dedup: true` marks the "unchanged" stub).
fn view(registry: &SkillViewDedup, task: &str, call_id: &str) -> TestResult<Value> {
    let payload = json!({
        "success": true,
        "name": "guide-skill",
        "content": "# Guide\n\nThe full reference body lives here.\n",
    });
    let outcome = SkillViewOutcome::document(serde_json::to_string(&payload)?);
    let served = registry
        .dedup_skill_view(
            Some(task),
            "guide-skill",
            None,
            Some(call_id),
            &payload,
            &outcome,
        )
        .unwrap_or_else(|| outcome.result.clone());
    Ok(serde_json::from_str(&served)?)
}

fn assert_stub_starts_fresh(registry: &SkillViewDedup, task: &str) -> TestResult {
    let first = view(registry, task, "call-1")?;
    assert!(first["dedup"].is_null(), "{first}");
    let repeat = view(registry, task, "call-2")?;
    assert_eq!(repeat["dedup"], Value::Bool(true), "{repeat}");
    Ok(())
}

fn assert_full_again(registry: &SkillViewDedup, task: &str) -> TestResult {
    let after = view(registry, task, "call-3")?;
    assert!(
        after["dedup"].is_null()
            && after["content"]
                .as_str()
                .is_some_and(|content| content.contains("full reference body")),
        "the repeat after the cut must serve the full body: {after}"
    );
    Ok(())
}

struct Fixture {
    _directory: TempDir,
    address: SocketAddr,
    server: JoinHandle<()>,
    store: Arc<StateStore>,
    workspace: std::path::PathBuf,
    agent: Arc<AIAgent>,
    http: reqwest::Client,
}

impl Fixture {
    async fn new(with_checkpoints: bool) -> TestResult<Self> {
        let directory = tempdir()?;
        let home = HermesHome::new(directory.path().join("home"), "default")?;
        home.ensure_layout()?;
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace)?;
        let store = Arc::new(StateStore::open_in_memory()?);
        let config = AgentConfig {
            config: HermesConfig::default(),
            context_window: 32_768,
            workspace_root: workspace.clone(),
            home: home.clone(),
        };
        let agent = AIAgent::new_scripted(
            config,
            Arc::clone(&store),
            vec!["after cut".to_owned(), "after undo".to_owned()],
        )?;
        let agent = if with_checkpoints {
            let checkpoints = Arc::new(CheckpointManager::new(home.root().to_path_buf(), 20)?);
            Arc::new(agent.with_checkpoints(checkpoints))
        } else {
            Arc::new(agent)
        };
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
            pairing: Arc::new(Mutex::new(PairingGate::new(b"rewind-live-pairing")?)),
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
        Ok(Self {
            _directory: directory,
            address,
            server,
            store,
            workspace,
            agent,
            http: reqwest::Client::new(),
        })
    }

    fn seed_session(&self, id: &str, parent: Option<&str>) -> TestResult<SessionId> {
        let session_id = SessionId(id.to_owned());
        let metadata = hermes_core::SessionMetadata {
            id: session_id.clone(),
            title: format!("session {id}"),
            platform: "cli".to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: self.workspace.to_string_lossy().into_owned(),
            parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: OffsetDateTime::UNIX_EPOCH,
            updated_at: OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        };
        self.store.create_session(&metadata)?;
        for message in [
            Message::system("system prompt"),
            Message::user("hello"),
            Message::assistant("hi", None, Vec::new()),
            Message::user("read guide"),
            Message::assistant("read", None, Vec::new()),
        ] {
            self.store.append_message(&session_id, &message)?;
        }
        Ok(session_id)
    }

    async fn send_prompt_submit(&self, params: Value) -> TestResult<Value> {
        let (mut client, _) = connect_async(format!("ws://{}/ws", self.address)).await?;
        let auth = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "auth",
            "params": { "token": GATEWAY_TOKEN },
        });
        client
            .send(WsMessage::Text(auth.to_string().into()))
            .await?;
        let mut expected_id = 1;
        let request = json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "prompt.submit",
            "params": params,
        });
        client
            .send(WsMessage::Text(request.to_string().into()))
            .await?;
        loop {
            let message = timeout(Duration::from_secs(10), client.next())
                .await
                .map_err(|_| "timed out waiting for prompt.submit reply")?
                .ok_or("WebSocket closed before reply")??;
            if let WsMessage::Text(text) = message {
                let frame: Value = serde_json::from_str(text.as_str())?;
                if frame.get("id") == Some(&json!(expected_id)) {
                    if expected_id == 1 {
                        expected_id = 7;
                    } else {
                        let _ = client.close(None).await;
                        return Ok(frame);
                    }
                }
            }
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

#[tokio::test]
async fn a_live_prompt_submit_cut_resets_tracking_for_the_conversation_lineage() -> TestResult {
    let fixture = Fixture::new(false).await?;
    let sid = fixture.seed_session("child-session", Some("ancestor-session"))?;
    let registry = SkillViewDedup::shared();
    let ancestor_task = "ancestor-session";
    assert_stub_starts_fresh(&registry, ancestor_task)?;

    let headers = fixture.store.transcript_row_headers(&sid)?;
    let cut_row = headers
        .get(3)
        .ok_or("seeded transcript is missing its guide row")?
        .0;
    let response = fixture
        .send_prompt_submit(json!({
            "session_id": sid,
            "text": "cut here",
            "truncate_before_row_id": cut_row,
            "confirm_truncate": true,
        }))
        .await?;
    assert!(
        response.get("error").is_none(),
        "prompt.submit refused the confirmed cut: {response}"
    );
    // The live route cleared the conversation's stored ids, including the
    // ancestor segment whose earlier view created the stub.
    assert_full_again(&registry, ancestor_task)?;
    let messages = fixture.store.load_messages(&sid)?;
    assert!(
        !messages
            .iter()
            .any(|message| message.content == "read guide"),
        "the confirmed direct-submit cut removed the guide turn"
    );
    Ok(())
}

#[tokio::test]
async fn a_live_prompt_submit_cut_enforces_confirmation_and_deep_gates() -> TestResult {
    let fixture = Fixture::new(false).await?;
    let sid = fixture.seed_session("gated-session", None)?;
    let registry = SkillViewDedup::shared();
    let task = "gated-session";
    assert_stub_starts_fresh(&registry, task)?;
    let headers = fixture.store.transcript_row_headers(&sid)?;
    let cut_row = headers
        .get(1)
        .ok_or("seeded transcript is missing its early user row")?
        .0;

    let unconfirmed = fixture
        .send_prompt_submit(json!({
            "session_id": sid,
            "text": "cut here",
            "truncate_before_row_id": cut_row,
        }))
        .await?;
    assert!(
        unconfirmed["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("confirm_truncate")),
        "{unconfirmed}"
    );
    assert_eq!(fixture.store.load_messages(&sid)?.len(), 5);

    let deep = fixture
        .send_prompt_submit(json!({
            "session_id": sid,
            "text": "cut here",
            "truncate_before_row_id": cut_row,
            "confirm_truncate": true,
        }))
        .await?;
    assert!(
        deep["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("confirm_deep_truncate")),
        "{deep}"
    );
    let still_stub = view(&registry, task, "call-2")?;
    assert_eq!(still_stub["dedup"], Value::Bool(true));
    Ok(())
}

#[tokio::test]
async fn a_live_dashboard_undo_route_resets_read_tracking() -> TestResult {
    let fixture = Fixture::new(true).await?;
    let session = fixture.agent.new_session("Undo", "cli")?;
    std::fs::write(fixture.workspace.join("work.txt"), "before\n")?;
    let checkpoint = fixture
        .agent
        .checkpoints()
        .ok_or("checkpoints were not configured")?
        .snapshot(&fixture.workspace, session.id.as_str(), 1, "snapshot")
        .await?
        .ok_or("snapshot was not created")?;
    let registry = SkillViewDedup::shared();
    let task = session.id.as_str();
    assert_stub_starts_fresh(&registry, task)?;

    let response = fixture
        .http
        .post(format!(
            "http://{}/api/sessions/{}/undo",
            fixture.address,
            session.id.as_str()
        ))
        .bearer_auth(GATEWAY_TOKEN)
        .header("content-type", "application/json")
        .send()
        .await?;
    assert!(response.status().is_success(), "undo route failed");
    let body: Value = response.json().await?;
    assert_eq!(body["restored"], Value::Bool(true), "{body}");
    assert_eq!(body["turn"], json!(checkpoint.turn), "{body}");
    assert_full_again(&registry, task)?;
    Ok(())
}
