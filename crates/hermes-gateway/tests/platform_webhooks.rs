#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Live-router checks for platform-owned native webhook parsing.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::{GatewayConfig, HermesConfig, HermesHome};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{GatewayState, SessionTurnCoordinator, TurnControls, build_router};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use hmac::{Hmac, Mac};
use serde_json::{Value, json};
use sha2::Sha256;
use tempfile::{TempDir, tempdir};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use zeroize::Zeroizing;

const WA_SECRET: &str = "wa-integration-app-secret";
const MS_STATE: &str = "msgraph-integration-client-state";
const AGENT_REPLY: &str = "shared-platform-response";

struct RouterFixture {
    _directory: TempDir,
    address: SocketAddr,
    client: reqwest::Client,
    store: Arc<StateStore>,
    server: JoinHandle<()>,
}

impl RouterFixture {
    async fn spawn() -> Self {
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
                vec![AGENT_REPLY.to_owned()],
            )
            .unwrap(),
        );
        let cron =
            Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
        let state = Arc::new(GatewayState {
            agent,
            store: Arc::clone(&store),
            cron,
            coordinator: Arc::new(SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default()),
            pairing: Arc::new(Mutex::new(
                PairingGate::new(b"platform-webhook-integration").unwrap(),
            )),
            bearer_token: None,
            webhook_secret: None,
            whatsapp_app_secret: Some(Zeroizing::new(WA_SECRET.to_owned())),
            whatsapp_verify_token: Some(Zeroizing::new("wa-integration-verify".to_owned())),
            msgraph_client_state: Some(Zeroizing::new(MS_STATE.to_owned())),
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            config: GatewayConfig {
                allow_from: vec!["whatsapp:15550001".to_owned(), "msgraph:user-1".to_owned()],
                whatsapp_phone_number_id: Some("phone-integration".to_owned()),
                msgraph_tenant_id: Some("tenant-integration".to_owned()),
                ..GatewayConfig::default()
            },
        });
        let router = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        Self {
            _directory: directory,
            address,
            client: reqwest::Client::new(),
            store,
            server,
        }
    }

    async fn post(&self, path: &str, body: &str, headers: &[(&str, String)]) -> (u16, Value) {
        let mut request = self
            .client
            .post(format!("http://{}{path}", self.address))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_owned());
        for (name, value) in headers {
            request = request.header(*name, value.as_str());
        }
        let response = request.send().await.unwrap();
        let status = response.status().as_u16();
        let payload = response.json::<Value>().await.unwrap_or(Value::Null);
        (status, payload)
    }

    fn assert_no_dispatch(&self, platform: &str, event_id: &str) {
        assert_eq!(self.store.list_sessions(16, 0).unwrap().len(), 0);
        assert_eq!(
            self.store
                .webhook_event_status_for_test(platform, event_id)
                .unwrap(),
            None
        );
    }

    fn assert_single_turn(&self, prompt: &str) {
        let sessions = self.store.list_sessions(16, 0).unwrap();
        assert_eq!(sessions.len(), 1, "unexpected sessions: {sessions:?}");
        let messages = self.store.load_messages(&sessions[0].id).unwrap();
        assert!(
            messages.iter().any(|message| message.content == prompt),
            "platform text was not persisted: {messages:?}"
        );
    }
}

impl Drop for RouterFixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

fn whatsapp_signature(body: &str) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(WA_SECRET.as_bytes()).unwrap();
    mac.update(body.as_bytes());
    format!("sha256={}", hex::encode(mac.finalize().into_bytes()))
}

#[tokio::test]
async fn whatsapp_native_webhook_fails_closed_dispatches_and_deduplicates() {
    let fixture = RouterFixture::spawn().await;
    let prompt = "hello from the shared WhatsApp parser";
    let body = json!({
        "object": "whatsapp_business_account",
        "entry": [{"changes": [{"value": {
            "metadata": {"phone_number_id": "phone-integration"},
            "messages": [{
                "from": "15550001",
                "id": "wamid.integration",
                "timestamp": "1700000000",
                "text": {"body": prompt},
                "type": "text"
            }]
        }}]}]
    })
    .to_string();

    let (status, _) = fixture
        .post(
            "/webhooks/whatsapp",
            &body,
            &[("x-hub-signature-256", format!("sha256={}", "0".repeat(64)))],
        )
        .await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("whatsapp", "wamid.integration");

    let headers = [("x-hub-signature-256", whatsapp_signature(&body))];
    let (status, response) = fixture.post("/webhooks/whatsapp", &body, &headers).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["response"], AGENT_REPLY);
    assert_eq!(response["outcome"], "accepted");
    fixture.assert_single_turn(prompt);

    let (status, replay) = fixture.post("/webhooks/whatsapp", &body, &headers).await;
    assert_eq!(status, 200, "{replay}");
    assert_eq!(replay["duplicate"], true);
    assert_eq!(replay["outcome"], "duplicate");
    fixture.assert_single_turn(prompt);
}

#[tokio::test]
async fn msgraph_native_webhook_fails_closed_dispatches_and_deduplicates() {
    let fixture = RouterFixture::spawn().await;
    let prompt = "hello from the shared Microsoft Graph parser";
    let payload = |client_state: &str| {
        json!({
            "value": [{
                "subscriptionId": "subscription-integration",
                "clientState": client_state,
                "tenantId": "tenant-integration",
                "resourceData": {
                    "id": "teams-message-integration",
                    "chatId": "19:integration@thread.tacv2",
                    "chatType": "groupChat",
                    "from": {"user": {"id": "user-1"}},
                    "body": {"contentType": "text", "content": prompt}
                }
            }]
        })
        .to_string()
    };

    let body = payload(MS_STATE);
    let timestamp = time::OffsetDateTime::now_utc().unix_timestamp().to_string();
    let (status, _) = fixture
        .post(
            "/webhooks/msgraph",
            &body,
            &[
                ("x-hermes-signature", format!("sha256={}", "0".repeat(64))),
                ("x-webhook-timestamp", timestamp),
            ],
        )
        .await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("msgraph", "teams-message-integration");

    let (status, response) = fixture.post("/webhooks/msgraph", &body, &[]).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["response"], AGENT_REPLY);
    assert_eq!(response["outcome"], "accepted");
    fixture.assert_single_turn(prompt);

    let (status, replay) = fixture.post("/webhooks/msgraph", &body, &[]).await;
    assert_eq!(status, 200, "{replay}");
    assert_eq!(replay["duplicate"], true);
    assert_eq!(replay["outcome"], "duplicate");
    fixture.assert_single_turn(prompt);
}
