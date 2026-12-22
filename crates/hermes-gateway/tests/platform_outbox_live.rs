#![forbid(unsafe_code)]
#![allow(
    clippy::assert_is_empty,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

//! Live loopback TCP end-to-end checks for the canonical platform registry and
//! the authenticated platform outbox API.
//!
//! Every server under test binds `127.0.0.1` and every outbound provider is a
//! local Axum mock. Tests cover authentication, the canonical 23-platform
//! catalog, WhatsApp Cloud and LINE push delivery, transient retry, permanent
//! failure, scoped-secret redaction, queue saturation, unconfigured platforms,
//! and graceful outbox drain.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::Request;
use axum::http::StatusCode;
use axum::http::header::AUTHORIZATION;
use axum::response;
use axum::routing::post;
use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::{GatewayConfig, HermesConfig, HermesHome, SecretScope};
use hermes_cron::{CronScheduler, DeliveryItem, DeliveryQueue, MissedRunPolicy};
use hermes_gateway::{
    GatewayState, LineMessagingOutTransport, MAX_OUTBOX_PENDING, OutboundDeliveryReceipt,
    OutboundEnqueueError, OutboundError, OutboundPlatformMessage, OutboundTransport,
    PlatformOutbox, PlatformOutboxCronSink, SessionTurnCoordinator, TurnControls,
    WhatsAppCloudOutTransport, build_router_with_home,
};
use hermes_platforms::{LineConfig, WhatsAppConfig};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio::task::JoinHandle;

const BEARER: &str = "platform-outbox-live-bearer";
const WA_TOKEN: &str = "wa-live-provider-token";
const LINE_TOKEN: &str = "line-live-provider-token";
const WA_PHONE_ID: &str = "15541234567";
const REDACTED_SECRET: &str = "platform-outbox-redaction-sentinel-7719";

const EXPECTED_SLUGS: [&str; 23] = [
    "telegram",
    "discord",
    "slack",
    "webhook",
    "whatsapp",
    "msgraph",
    "matrix",
    "mattermost",
    "signal",
    "dingtalk",
    "feishu",
    "wecom",
    "sms",
    "email",
    "irc",
    "simplex",
    "google_chat",
    "line",
    "bluebubbles",
    "ntfy",
    "weixin",
    "qq",
    "home_assistant",
];

#[derive(Debug, Clone)]
struct Captured {
    path: String,
    authorization: Option<String>,
    body: Value,
}

type Responder = Arc<dyn Fn(usize) -> StatusCode + Send + Sync>;

struct MockServer {
    address: String,
    captured: Arc<Mutex<Vec<Captured>>>,
    task: JoinHandle<()>,
}

impl MockServer {
    async fn spawn(responder: Responder) -> Self {
        let captured: Arc<Mutex<Vec<Captured>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = Arc::clone(&captured);
        let responder_for_handler = Arc::clone(&responder);
        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new().route(
            "/{*path}",
            post(move |request: Request<Body>| {
                let captured = Arc::clone(&captured_for_handler);
                let responder = Arc::clone(&responder_for_handler);
                let call = calls.fetch_add(1, Ordering::SeqCst);
                async move {
                    let path = request.uri().path().to_owned();
                    let authorization = request
                        .headers()
                        .get(AUTHORIZATION)
                        .and_then(|value| value.to_str().ok())
                        .map(str::to_owned);
                    let body = to_bytes(request.into_body(), 64 * 1024)
                        .await
                        .unwrap_or_default();
                    let body = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
                    captured.lock().unwrap().push(Captured {
                        path,
                        authorization,
                        body,
                    });
                    response::Response::builder()
                        .status(responder(call))
                        .body(Body::empty())
                        .unwrap()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self {
            address,
            captured,
            task,
        }
    }

    fn captured(&self) -> Vec<Captured> {
        self.captured.lock().unwrap().clone()
    }

    async fn wait_for_requests(&self, expected: usize) {
        for _ in 0..250 {
            if self.captured().len() >= expected {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!(
            "timed out waiting for {expected} provider request(s); saw {}",
            self.captured().len()
        );
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct GatewayFixture {
    _directory: TempDir,
    address: SocketAddr,
    client: reqwest::Client,
    server: JoinHandle<()>,
}

impl GatewayFixture {
    async fn spawn(outbox: Option<Arc<PlatformOutbox>>) -> Self {
        Self::spawn_with_line_channel_secret(outbox, None).await
    }

    async fn spawn_with_line_channel_secret(
        outbox: Option<Arc<PlatformOutbox>>,
        line_channel_secret: Option<&str>,
    ) -> Self {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        let home_root = home.root().to_path_buf();
        std::fs::create_dir_all(&home_root).unwrap();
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
                vec!["platform outbox fixture".to_owned()],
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
                PairingGate::new(b"platform-outbox-live-pairing").unwrap(),
            )),
            bearer_token: Some(zeroize::Zeroizing::new(BEARER.to_owned())),
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            matrix_webhook_token: None,
            mattermost_webhook_token: None,
            signal_webhook_token: None,
            google_chat_webhook_token: None,
            line_channel_secret: line_channel_secret
                .map(|secret| zeroize::Zeroizing::new(secret.to_owned())),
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
            platform_outbox: outbox.clone(),
            config: GatewayConfig::default(),
        });
        let router = build_router_with_home(state, Some(home_root));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        Self {
            _directory: directory,
            address,
            client: reqwest::Client::new(),
            server,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.address)
    }

    async fn get(&self, path: &str, authenticated: bool) -> (StatusCode, String) {
        let mut request = self.client.get(self.url(path));
        if authenticated {
            request = request.bearer_auth(BEARER);
        }
        let response = request.send().await.unwrap();
        let status = response.status();
        (status, response.text().await.unwrap_or_default())
    }

    async fn post_outbox(&self, payload: Value) -> (StatusCode, String) {
        let response = self
            .client
            .post(self.url("/api/platforms/outbox"))
            .bearer_auth(BEARER)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(payload.to_string())
            .send()
            .await
            .unwrap();
        let status = response.status();
        (status, response.text().await.unwrap_or_default())
    }
}

fn whatsapp_transport(base: &str, token: &str) -> Arc<dyn OutboundTransport> {
    let config = WhatsAppConfig::with_private_access(
        base,
        WA_PHONE_ID,
        token,
        "wa-live-app-secret",
        "wa-live-verify-token",
        true,
    )
    .unwrap();
    Arc::new(WhatsAppCloudOutTransport::new(config).unwrap())
}

fn line_transport(base: &str, token: &str) -> Arc<dyn OutboundTransport> {
    let config =
        LineConfig::new_with_private_access(base, token, "line-live-channel-secret", true).unwrap();
    Arc::new(LineMessagingOutTransport::new(config).unwrap())
}

fn outbox_with(
    scope: SecretScope,
    transports: impl IntoIterator<Item = Arc<dyn OutboundTransport>>,
) -> Arc<PlatformOutbox> {
    Arc::new(PlatformOutbox::new(scope).with_transports(transports))
}

fn always_ok() -> Responder {
    Arc::new(|_| StatusCode::OK)
}

struct SlowLineTransport {
    started: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl OutboundTransport for SlowLineTransport {
    #[allow(clippy::unnecessary_literal_bound)]
    fn platform(&self) -> &str {
        "line"
    }

    async fn deliver(
        &self,
        _msg: OutboundPlatformMessage,
    ) -> Result<Option<String>, OutboundError> {
        self.started.notify_one();
        self.release.notified().await;
        Ok(Some("slow-line-provider-id".to_owned()))
    }
}

#[tokio::test]
async fn get_platforms_requires_auth_and_reports_canonical_live_catalog() {
    let scope = SecretScope::in_memory();
    let outbox = outbox_with(
        scope,
        [
            whatsapp_transport("http://127.0.0.1:9/v21.0", WA_TOKEN),
            line_transport("http://127.0.0.1:9", LINE_TOKEN),
        ],
    );
    let fixture = GatewayFixture::spawn(Some(Arc::clone(&outbox))).await;

    let (unauthorized, _) = fixture.get("/api/platforms", false).await;
    assert_eq!(unauthorized, StatusCode::UNAUTHORIZED);

    let (status, body) = fixture.get("/api/platforms", true).await;
    assert_eq!(status, StatusCode::OK);
    assert!(!body.contains(BEARER), "bearer token leaked: {body}");
    assert!(!body.contains(WA_TOKEN), "WhatsApp token leaked: {body}");
    assert!(!body.contains(LINE_TOKEN), "LINE token leaked: {body}");

    let report: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(report["count"], 23);
    assert_eq!(report["outbox"]["enabled"], true);
    assert_eq!(report["outbox"]["whatsapp_cloud"], true);
    assert_eq!(report["outbox"]["line_messaging"], true);
    let platforms = report["platforms"].as_array().unwrap();
    assert_eq!(platforms.len(), 23);
    for (entry, slug) in platforms.iter().zip(EXPECTED_SLUGS) {
        assert_eq!(entry["slug"], slug);
        assert_eq!(entry["platform"], slug);
        assert!(
            entry["display_name"]
                .as_str()
                .is_some_and(|name| !name.is_empty())
        );
        assert!(entry["webhook_path"].as_str().is_some());
        assert!(entry["transport_tier"].as_str().is_some());
        assert!(entry["parity_tier"].as_str().is_some());
        assert!(entry["configured"].is_boolean());
    }
    assert_eq!(platforms[0]["slug"], "telegram");
    assert_eq!(platforms[0]["runtime_status"], "round_trip_verified");
    let whatsapp = platforms
        .iter()
        .find(|entry| entry["slug"] == "whatsapp")
        .unwrap();
    assert_eq!(whatsapp["outbound_transport_active"], true);
    assert_eq!(whatsapp["outbound_transport"], "whatsapp_cloud");
    assert_eq!(whatsapp["runtime_status"], "running");
    assert_eq!(whatsapp["ready"], true);
    let line = platforms
        .iter()
        .find(|entry| entry["slug"] == "line")
        .unwrap();
    assert_eq!(line["outbound_transport"], "line_messaging");
    let email = platforms
        .iter()
        .find(|entry| entry["slug"] == "email")
        .unwrap();
    assert_eq!(email["outbound_transport_active"], false);
    assert_eq!(email["outbound_transport"], Value::Null);

    outbox.shutdown().await;
    fixture.server.abort();
}

#[tokio::test]
async fn line_outbound_only_reports_outbound_ready_without_inbound_ready() {
    let outbox = outbox_with(
        SecretScope::in_memory(),
        [line_transport("http://127.0.0.1:9", LINE_TOKEN)],
    );
    let fixture = GatewayFixture::spawn(Some(Arc::clone(&outbox))).await;

    let (status, body) = fixture.get("/api/platforms", true).await;
    assert_eq!(status, StatusCode::OK);
    let report: Value = serde_json::from_str(&body).unwrap();
    let line = report["platforms"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["slug"] == "line")
        .unwrap();
    assert_eq!(line["configured"], true);
    assert_eq!(line["outbound_ready"], true);
    assert_eq!(line["outbound_transport_active"], true);
    assert_eq!(line["inbound_ready"], false);

    outbox.shutdown().await;
    fixture.server.abort();
}

#[tokio::test]
async fn line_full_setup_reports_inbound_and_outbound_ready() {
    let outbox = outbox_with(
        SecretScope::in_memory(),
        [line_transport("http://127.0.0.1:9", LINE_TOKEN)],
    );
    let fixture = GatewayFixture::spawn_with_line_channel_secret(
        Some(Arc::clone(&outbox)),
        Some("line-real-channel-secret"),
    )
    .await;

    let (status, body) = fixture.get("/api/platforms", true).await;
    assert_eq!(status, StatusCode::OK);
    let report: Value = serde_json::from_str(&body).unwrap();
    let line = report["platforms"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["slug"] == "line")
        .unwrap();
    assert_eq!(line["configured"], true);
    assert_eq!(line["outbound_ready"], true);
    assert_eq!(line["inbound_ready"], true);

    outbox.shutdown().await;
    fixture.server.abort();
}

#[tokio::test]
async fn post_outbox_delivers_whatsapp_cloud_and_line_over_loopback() {
    let whatsapp_server = MockServer::spawn(always_ok()).await;
    let line_server = MockServer::spawn(always_ok()).await;
    let outbox = outbox_with(
        SecretScope::in_memory(),
        [
            whatsapp_transport(&format!("{}/v21.0", whatsapp_server.address), WA_TOKEN),
            line_transport(&line_server.address, LINE_TOKEN),
        ],
    );
    let fixture = GatewayFixture::spawn(Some(Arc::clone(&outbox))).await;

    let (status, body) = fixture
        .post_outbox(json!({
            "platform": "whatsapp",
            "destination": "15550001",
            "text": "hello from whatsapp",
        }))
        .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    let receipt: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(receipt["status"], "accepted");
    assert_eq!(receipt["platform"], "whatsapp");
    assert!(
        receipt["idempotency_key"]
            .as_str()
            .is_some_and(|key| !key.is_empty())
    );

    whatsapp_server.wait_for_requests(1).await;
    let whatsapp = whatsapp_server.captured();
    assert_eq!(whatsapp[0].path, format!("/v21.0/{WA_PHONE_ID}/messages"));
    assert_eq!(
        whatsapp[0].authorization,
        Some(format!("Bearer {WA_TOKEN}"))
    );
    assert!(whatsapp[0].body.to_string().contains("hello from whatsapp"));

    let (status, body) = fixture
        .post_outbox(json!({
            "platform": "line",
            "destination": "U1234567890abcdef",
            "text": "hello from line",
        }))
        .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    let receipt: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(receipt["platform"], "line");

    line_server.wait_for_requests(1).await;
    let line = line_server.captured();
    assert_eq!(line[0].path, "/v2/bot/message/push");
    assert_eq!(line[0].authorization, Some(format!("Bearer {LINE_TOKEN}")));
    assert!(line[0].body.to_string().contains("hello from line"));

    outbox.shutdown().await;
    fixture.server.abort();
}

#[tokio::test]
async fn outbox_retries_transient_503_and_fails_fast_on_permanent_401() {
    let retry_server = MockServer::spawn(Arc::new(|call| {
        if call == 0 {
            StatusCode::SERVICE_UNAVAILABLE
        } else {
            StatusCode::OK
        }
    }))
    .await;
    let outbox = outbox_with(
        SecretScope::in_memory(),
        [whatsapp_transport(
            &format!("{}/v21.0", retry_server.address),
            WA_TOKEN,
        )],
    );
    let message = OutboundPlatformMessage::new("whatsapp", "15550002", "retry me");
    let mut receipt = outbox.try_enqueue_configured(message).unwrap();
    let receipt = tokio::time::timeout(Duration::from_secs(5), receipt.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(receipt, OutboundDeliveryReceipt::Sent { attempts: 2, .. }),
        "expected retry success on the second attempt, got {receipt:?}"
    );
    retry_server.wait_for_requests(2).await;
    outbox.shutdown().await;

    let permanent_server = MockServer::spawn(Arc::new(|_| StatusCode::UNAUTHORIZED)).await;
    let outbox = outbox_with(
        SecretScope::in_memory(),
        [whatsapp_transport(
            &format!("{}/v21.0", permanent_server.address),
            WA_TOKEN,
        )],
    );
    let message = OutboundPlatformMessage::new("whatsapp", "15550003", "fail fast");
    let mut receipt = outbox.try_enqueue_configured(message).unwrap();
    let receipt = tokio::time::timeout(Duration::from_secs(5), receipt.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(
            receipt,
            OutboundDeliveryReceipt::Failed {
                status: Some(401),
                retryable: false,
                attempts: 1,
                ..
            }
        ),
        "expected permanent 401 failure, got {receipt:?}"
    );
    tokio::time::sleep(Duration::from_millis(150)).await;
    permanent_server.wait_for_requests(1).await;
    assert_eq!(permanent_server.captured().len(), 1);
    outbox.shutdown().await;
}

#[tokio::test]
async fn post_outbox_redacts_scoped_secrets_before_delivery_and_response() {
    let provider = MockServer::spawn(always_ok()).await;
    let mut scope = SecretScope::in_memory();
    scope
        .set("PLATFORM_OUTBOX_TEST_SECRET", REDACTED_SECRET)
        .unwrap();
    let outbox = outbox_with(
        scope,
        [whatsapp_transport(
            &format!("{}/v21.0", provider.address),
            WA_TOKEN,
        )],
    );
    let fixture = GatewayFixture::spawn(Some(Arc::clone(&outbox))).await;

    let (status, body) = fixture
        .post_outbox(json!({
            "platform": "whatsapp",
            "destination": "15550004",
            "text": format!("provider must never see {REDACTED_SECRET}"),
        }))
        .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{body}");
    assert!(
        !body.contains(REDACTED_SECRET),
        "response leaked secret: {body}"
    );

    provider.wait_for_requests(1).await;
    let captured = provider.captured();
    let wire = captured[0].body.to_string();
    assert!(
        !wire.contains(REDACTED_SECRET),
        "provider saw secret: {wire}"
    );
    assert!(
        wire.contains("[REDACTED]"),
        "expected redaction marker: {wire}"
    );

    outbox.shutdown().await;
    fixture.server.abort();
}

struct BlockingTransport {
    started: Arc<Notify>,
    release: Arc<Notify>,
    calls: AtomicUsize,
}

#[async_trait]
impl OutboundTransport for BlockingTransport {
    #[allow(clippy::unnecessary_literal_bound)]
    fn platform(&self) -> &str {
        "whatsapp"
    }

    async fn deliver(
        &self,
        _msg: OutboundPlatformMessage,
    ) -> Result<Option<String>, OutboundError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            self.started.notify_one();
            self.release.notified().await;
        }
        Ok(None)
    }
}

#[tokio::test]
async fn post_outbox_returns_429_when_full_and_503_when_unconfigured() {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let outbox = outbox_with(
        SecretScope::in_memory(),
        [Arc::new(BlockingTransport {
            started: Arc::clone(&started),
            release: Arc::clone(&release),
            calls: AtomicUsize::new(0),
        }) as Arc<dyn OutboundTransport>],
    );
    let fixture = GatewayFixture::spawn(Some(Arc::clone(&outbox))).await;

    let first = OutboundPlatformMessage::new("whatsapp", "15550005", "in flight");
    let _first_receipt = outbox.try_enqueue_configured(first).unwrap();
    started.notified().await;
    for index in 0..MAX_OUTBOX_PENDING {
        let message =
            OutboundPlatformMessage::new("whatsapp", "15550005", format!("queued-{index}"));
        assert!(
            outbox.try_enqueue_configured(message).is_ok(),
            "queue fill failed at {index}"
        );
    }
    assert!(matches!(
        outbox.try_enqueue_configured(OutboundPlatformMessage::new(
            "whatsapp", "15550005", "overflow"
        )),
        Err(OutboundEnqueueError::QueueFull)
    ));

    let (status, body) = fixture
        .post_outbox(json!({
            "platform": "whatsapp",
            "destination": "15550005",
            "text": "queue full",
        }))
        .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
    let error: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(error["error"]["code"], "outbox_full");
    assert_eq!(error["error"]["retryable"], true);

    let (status, body) = fixture
        .post_outbox(json!({
            "platform": "line",
            "destination": "U1234567890abcdef",
            "text": "not configured",
        }))
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    let error: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(error["error"]["code"], "platform_unconfigured");

    release.notify_one();
    outbox.shutdown().await;
    fixture.server.abort();
}

#[tokio::test]
async fn platform_outbox_shutdown_drains_every_queued_delivery() {
    let provider = MockServer::spawn(always_ok()).await;
    let outbox = outbox_with(
        SecretScope::in_memory(),
        [whatsapp_transport(
            &format!("{}/v21.0", provider.address),
            WA_TOKEN,
        )],
    );
    for index in 0..3 {
        outbox
            .try_enqueue_configured(OutboundPlatformMessage::new(
                "whatsapp",
                "15550006",
                format!("drain-{index}"),
            ))
            .unwrap();
    }
    tokio::time::timeout(Duration::from_secs(6), outbox.shutdown())
        .await
        .expect("shutdown must drain within budget");
    provider.wait_for_requests(3).await;
    assert_eq!(provider.captured().len(), 3);
}

#[tokio::test]
async fn cron_sink_commits_slow_delivery_during_outbox_shutdown() {
    let queue_dir = tempdir().unwrap();
    let queue = Arc::new(DeliveryQueue::open(queue_dir.path()).unwrap());
    queue
        .enqueue(DeliveryItem::new_run_delivery(
            "job-slow",
            "run-slow",
            "line",
            "slow-target",
            "slow-payload",
            "slow-replay-marker",
            0,
        ))
        .unwrap();

    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let outbox = outbox_with(
        SecretScope::in_memory(),
        [Arc::new(SlowLineTransport {
            started: Arc::clone(&started),
            release: Arc::clone(&release),
        }) as Arc<dyn OutboundTransport>],
    );
    let sink = PlatformOutboxCronSink::new(Arc::clone(&outbox));

    let queue_for_flush = Arc::clone(&queue);
    let flush = tokio::spawn(async move {
        queue_for_flush
            .flush_due_for_platforms(0, &sink, &["line"])
            .await
    });
    started.notified().await;

    let outbox_for_shutdown = Arc::clone(&outbox);
    let shutdown = tokio::spawn(async move {
        tokio::time::timeout(Duration::from_secs(6), outbox_for_shutdown.shutdown()).await
    });
    tokio::time::sleep(Duration::from_millis(1_200)).await;
    release.notify_one();

    let report = flush.await.unwrap().unwrap();
    shutdown
        .await
        .unwrap()
        .expect("outbox shutdown must drain within its budget");
    assert_eq!(report.delivered, 1);
    assert_eq!(report.retried, 0);
    assert!(queue.pending().unwrap().is_empty());
    let reloaded = DeliveryQueue::open(queue_dir.path()).unwrap();
    assert!(
        reloaded.pending().unwrap().is_empty(),
        "slow delivery must be committed to disk before shutdown completes"
    );
}

#[tokio::test]
async fn api_outbox_rejects_unknown_platforms_and_invalid_payloads() {
    let outbox = outbox_with(
        SecretScope::in_memory(),
        [whatsapp_transport("http://127.0.0.1:9/v21.0", WA_TOKEN)],
    );
    let fixture = GatewayFixture::spawn(Some(Arc::clone(&outbox))).await;

    let (status, body) = fixture
        .post_outbox(json!({
            "platform": "not-a-platform",
            "destination": "15550007",
            "text": "hello",
        }))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let error: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(error["error"]["code"], "unknown_platform");

    let (status, body) = fixture
        .post_outbox(json!({
            "platform": "whatsapp",
            "destination": "",
            "text": "hello",
        }))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let error: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(error["error"]["code"], "invalid_destination");

    outbox.shutdown().await;
    fixture.server.abort();
}

#[tokio::test]
async fn api_outbox_rejects_missing_bearer_and_cross_origin_writes() {
    let outbox = outbox_with(
        SecretScope::in_memory(),
        [whatsapp_transport("http://127.0.0.1:9/v21.0", WA_TOKEN)],
    );
    let fixture = GatewayFixture::spawn(Some(Arc::clone(&outbox))).await;

    let response = fixture
        .client
        .post(fixture.url("/api/platforms/outbox"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(
            json!({
                "platform": "whatsapp",
                "destination": "15550008",
                "text": "unauthenticated",
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let response = fixture
        .client
        .post(fixture.url("/api/platforms/outbox"))
        .bearer_auth(BEARER)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .header(reqwest::header::ORIGIN, "https://evil.example.invalid")
        .body(
            json!({
                "platform": "whatsapp",
                "destination": "15550008",
                "text": "cross origin",
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);

    outbox.shutdown().await;
    fixture.server.abort();
}
