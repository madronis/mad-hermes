#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Live-router checks for platform-owned native webhook parsing.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::{GatewayConfig, HermesConfig, HermesHome, Role};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{
    GatewayState, SessionTurnCoordinator, TurnControls, build_router, is_private_chat,
};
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
const MATRIX_TOKEN: &str = "matrix-integration-webhook-token";
const MATTERMOST_TOKEN: &str = "mattermost-integration-webhook-token";
const SIGNAL_TOKEN: &str = "signal-integration-webhook-token";
const GOOGLE_CHAT_TOKEN: &str = "google-chat-integration-webhook-token";
const LINE_SECRET: &str = "line-integration-channel-secret";
const BLUEBUBBLES_TOKEN: &str = "bluebubbles-integration-webhook-token";
const NTFY_TOKEN: &str = "ntfy-integration-webhook-token";
const DINGTALK_TOKEN: &str = "dingtalk-integration-webhook-token";
const FEISHU_TOKEN: &str = "feishu-integration-webhook-token";
const WECOM_TOKEN: &str = "wecom-integration-webhook-token";
const WEIXIN_TOKEN: &str = "weixin-integration-webhook-token";
const QQ_TOKEN: &str = "qq-integration-webhook-token";
const SMS_TOKEN: &str = "sms-integration-webhook-token";
const EMAIL_TOKEN: &str = "email-integration-webhook-token";
const IRC_TOKEN: &str = "irc-integration-webhook-token";
const SIMPLEX_TOKEN: &str = "simplex-integration-webhook-token";
const HOME_ASSISTANT_TOKEN: &str = "home-assistant-integration-webhook-token";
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
        Self::spawn_with_platform_tokens(true, true, true).await
    }

    /// Spawn a router whose native platform webhook secrets are unconfigured,
    /// exercising the fail-closed `503` path.
    async fn spawn_without_platform_tokens() -> Self {
        Self::spawn_with_config(false, false, false, 1, false).await
    }

    async fn spawn_with_replies(reply_count: usize) -> Self {
        Self::spawn_with_config(true, true, true, reply_count, false).await
    }

    /// Spawn a router that explicitly opts in to trusting relay-asserted email
    /// `from` mailboxes on `/webhooks/email`.
    async fn spawn_with_email_trust_from_header() -> Self {
        Self::spawn_with_config(true, true, true, 1, true).await
    }

    async fn spawn_with_platform_tokens(matrix: bool, mattermost: bool, signal: bool) -> Self {
        Self::spawn_with_config(matrix, mattermost, signal, 1, false).await
    }

    #[allow(clippy::fn_params_excessive_bools)]
    async fn spawn_with_config(
        matrix: bool,
        mattermost: bool,
        signal: bool,
        reply_count: usize,
        email_trust_from_header: bool,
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
                vec![AGENT_REPLY.to_owned(); reply_count],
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
            matrix_webhook_token: matrix.then(|| Zeroizing::new(MATRIX_TOKEN.to_owned())),
            mattermost_webhook_token: mattermost
                .then(|| Zeroizing::new(MATTERMOST_TOKEN.to_owned())),
            signal_webhook_token: signal.then(|| Zeroizing::new(SIGNAL_TOKEN.to_owned())),
            google_chat_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(GOOGLE_CHAT_TOKEN.to_owned())),
            line_channel_secret: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(LINE_SECRET.to_owned())),
            bluebubbles_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(BLUEBUBBLES_TOKEN.to_owned())),
            ntfy_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(NTFY_TOKEN.to_owned())),
            dingtalk_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(DINGTALK_TOKEN.to_owned())),
            feishu_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(FEISHU_TOKEN.to_owned())),
            wecom_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(WECOM_TOKEN.to_owned())),
            weixin_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(WEIXIN_TOKEN.to_owned())),
            qq_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(QQ_TOKEN.to_owned())),
            sms_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(SMS_TOKEN.to_owned())),
            email_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(EMAIL_TOKEN.to_owned())),
            irc_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(IRC_TOKEN.to_owned())),
            simplex_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(SIMPLEX_TOKEN.to_owned())),
            home_assistant_webhook_token: (matrix && mattermost && signal)
                .then(|| Zeroizing::new(HOME_ASSISTANT_TOKEN.to_owned())),
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            platform_outbox: None,
            config: GatewayConfig {
                allow_from: vec![
                    "whatsapp:15550001".to_owned(),
                    "msgraph:user-1".to_owned(),
                    "matrix:@alice:example.org".to_owned(),
                    "mattermost:user-integration".to_owned(),
                    "signal:+15550001".to_owned(),
                    "google_chat:users/123".to_owned(),
                    "line:Uintegration".to_owned(),
                    "bluebubbles:+15550001".to_owned(),
                    "ntfy:alerts".to_owned(),
                    "dingtalk:staff-1".to_owned(),
                    "feishu:ou_sender_1".to_owned(),
                    "wecom:user_1".to_owned(),
                    "weixin:openid-1".to_owned(),
                    "qq:openid-1".to_owned(),
                    "sms:+15550001".to_owned(),
                    "email:sender@example.org".to_owned(),
                    "irc:alice".to_owned(),
                    "simplex:alice".to_owned(),
                    "home_assistant:user_1".to_owned(),
                ],
                whatsapp_phone_number_id: Some("phone-integration".to_owned()),
                msgraph_tenant_id: Some("tenant-integration".to_owned()),
                email_trust_from_header,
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
        for status in ["processing", "completed", "failed"] {
            assert_eq!(
                self.store
                    .count_webhook_events_by_status_for_test(status)
                    .unwrap(),
                0,
                "unexpected {status} replay ledger rows"
            );
        }
    }

    /// Assert exactly one dispatched turn: one session, one persisted
    /// user message carrying `prompt`, one persisted assistant reply, the
    /// byte-stable index-0 system prompt and nothing else in the transcript,
    /// and a replay ledger row marked completed for `event_id`.
    fn assert_single_turn(&self, prompt: &str, platform: &str, event_id: &str) {
        let sessions = self.store.list_sessions(16, 0).unwrap();
        assert_eq!(sessions.len(), 1, "unexpected sessions: {sessions:?}");
        let messages = self.store.load_messages(&sessions[0].id).unwrap();
        assert_eq!(
            messages.len(),
            3,
            "expected the system prompt plus exactly 2 turn messages (1 user + 1 assistant): {messages:?}"
        );
        assert_eq!(messages[0].role, Role::System);
        let user_turns = messages
            .iter()
            .filter(|message| message.role == Role::User)
            .collect::<Vec<_>>();
        assert_eq!(user_turns.len(), 1, "unexpected turn count: {messages:?}");
        assert_eq!(user_turns[0].content, prompt);
        let assistant_turns = messages
            .iter()
            .filter(|message| message.role == Role::Assistant)
            .collect::<Vec<_>>();
        assert_eq!(assistant_turns.len(), 1);
        assert_eq!(assistant_turns[0].content, AGENT_REPLY);
        assert_eq!(
            self.store
                .webhook_event_status_for_test(platform, event_id)
                .unwrap()
                .as_deref(),
            Some("completed"),
            "replay ledger row for {platform}:{event_id} was not marked completed"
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

/// Sign a request body the way `x-hermes-signature` verifies it: the
/// length-prefixed canonical header is HMAC-SHA256'd with the platform
/// secret over the header bytes followed by the raw body.
fn hermes_signature(
    secret: &str,
    platform: &str,
    timestamp: &str,
    event_id: Option<&str>,
    body: &str,
) -> String {
    let (has_id, id_str) = match event_id {
        Some(id) => ('1', id),
        None => ('0', ""),
    };
    let signed = format!(
        "v1:{}:{platform}:{}:{timestamp}:{has_id}:{}:{id_str}:",
        platform.len(),
        timestamp.len(),
        id_str.len(),
    );
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
    mac.update(signed.as_bytes());
    mac.update(body.as_bytes());
    format!("sha256={}", hex::encode(mac.finalize().into_bytes()))
}

/// Build a valid `x-hermes-signature` header set for one platform body.
fn hermes_signed_headers(
    secret: &str,
    platform: &str,
    event_id: Option<&str>,
    body: &str,
) -> Vec<(&'static str, String)> {
    let timestamp = time::OffsetDateTime::now_utc().unix_timestamp().to_string();
    let mut headers = vec![
        (
            "x-hermes-signature",
            hermes_signature(secret, platform, &timestamp, event_id, body),
        ),
        ("x-webhook-timestamp", timestamp),
    ];
    if let Some(id) = event_id {
        headers.push(("x-event-id", id.to_owned()));
    }
    headers
}

/// Build a valid `x-hermes-signature` header set for an explicit timestamp,
/// so stale-timestamp rejections can sign the exact value they carry.
fn hermes_signed_headers_at(
    secret: &str,
    platform: &str,
    event_id: Option<&str>,
    body: &str,
    timestamp: &str,
) -> Vec<(&'static str, String)> {
    let mut headers = vec![
        (
            "x-hermes-signature",
            hermes_signature(secret, platform, timestamp, event_id, body),
        ),
        ("x-webhook-timestamp", timestamp.to_owned()),
    ];
    if let Some(id) = event_id {
        headers.push(("x-event-id", id.to_owned()));
    }
    headers
}

struct NativeWebhookCase {
    path: &'static str,
    platform: &'static str,
    secret: &'static str,
    native_header: &'static str,
    event_id: &'static str,
    prompt: &'static str,
    timestamp_pointer: &'static str,
    body: String,
}

fn native_webhook_cases() -> Vec<NativeWebhookCase> {
    let mut cases = base_native_webhook_cases();
    cases.extend(additional_native_webhook_cases());
    cases.extend(relay_native_webhook_cases());
    cases
}

fn base_native_webhook_cases() -> Vec<NativeWebhookCase> {
    vec![
        NativeWebhookCase {
            path: "/webhooks/google_chat",
            platform: "google_chat",
            secret: GOOGLE_CHAT_TOKEN,
            native_header: "authorization",
            event_id: "11:spaces/AAAA:spaces/AAAA/messages/CCCC",
            prompt: "hello from the shared Google Chat parser",
            timestamp_pointer: "/message/createTime",
            body: json!({
                "type": "MESSAGE",
                "space": {"name": "spaces/AAAA", "type": "ROOM"},
                "message": {
                    "name": "spaces/AAAA/messages/CCCC",
                    "createTime": "2024-01-01T00:00:00Z",
                    "text": "hello from the shared Google Chat parser",
                    "sender": {"name": "users/123", "type": "HUMAN"}
                }
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/line",
            platform: "line",
            secret: LINE_SECRET,
            native_header: "x-line-signature",
            event_id: "12:Uintegration:line-message-1",
            prompt: "hello from the shared LINE parser",
            timestamp_pointer: "/events/0/timestamp",
            body: json!({
                "events": [{
                    "type": "message",
                    "timestamp": 1_700_000_000_000_i64,
                    "source": {"type": "user", "userId": "Uintegration"},
                    "message": {"id": "line-message-1", "type": "text", "text": "hello from the shared LINE parser"}
                }]
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/bluebubbles",
            platform: "bluebubbles",
            secret: BLUEBUBBLES_TOKEN,
            native_header: "x-bluebubbles-password",
            event_id: "20:iMessage;-;+15550001:bb-message-1",
            prompt: "hello from the shared BlueBubbles parser",
            timestamp_pointer: "/data/dateCreated",
            body: json!({
                "type": "new-message",
                "data": {
                    "guid": "bb-message-1",
                    "text": "hello from the shared BlueBubbles parser",
                    "chatGuid": "iMessage;-;+15550001",
                    "handle": {"address": "+15550001"},
                    "dateCreated": "2024-01-01T00:00:00Z"
                }
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/ntfy",
            platform: "ntfy",
            secret: NTFY_TOKEN,
            native_header: "authorization",
            event_id: "6:alerts:ntfy-message-1",
            prompt: "hello from the shared ntfy parser",
            timestamp_pointer: "/time",
            body: json!({
                "id": "ntfy-message-1",
                "time": 1_700_000_000_i64,
                "event": "message",
                "topic": "alerts",
                "message": "hello from the shared ntfy parser"
            })
            .to_string(),
        },
    ]
}

fn additional_native_webhook_cases() -> Vec<NativeWebhookCase> {
    vec![
        NativeWebhookCase {
            path: "/webhooks/dingtalk",
            platform: "dingtalk",
            secret: DINGTALK_TOKEN,
            native_header: "authorization",
            event_id: "5:cid-1:dingtalk-message-1",
            prompt: "hello from the shared DingTalk parser",
            timestamp_pointer: "/createAt",
            body: json!({
                "conversationId": "cid-1",
                "conversationType": "2",
                "senderStaffId": "staff-1",
                "msgId": "dingtalk-message-1",
                "createAt": 1_700_000_000_000_i64,
                "text": {"content": "hello from the shared DingTalk parser"}
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/feishu",
            platform: "feishu",
            secret: FEISHU_TOKEN,
            native_header: "authorization",
            event_id: "9:oc_chat_1:feishu-event-1",
            prompt: "hello from the shared Feishu parser",
            timestamp_pointer: "/header/create_time",
            body: json!({
                "schema": "2.0",
                "header": {
                    "event_type": "im.message.receive_v1",
                    "event_id": "feishu-event-1",
                    "create_time": "1700000000000"
                },
                "event": {
                    "sender": {"sender_id": {"open_id": "ou_sender_1"}},
                    "message": {
                        "message_type": "text",
                        "chat_type": "group",
                        "chat_id": "oc_chat_1",
                        "content": "{\"text\":\"hello from the shared Feishu parser\"}"
                    }
                }
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/wecom",
            platform: "wecom",
            secret: WECOM_TOKEN,
            native_header: "authorization",
            event_id: "7:ww_corp:wecom-message-1",
            prompt: "hello from the shared WeCom parser",
            timestamp_pointer: "/CreateTime",
            body: json!({
                "FromUserName": "user_1",
                "ToUserName": "ww_corp",
                "MsgId": "wecom-message-1",
                "Content": "hello from the shared WeCom parser",
                "CreateTime": 1_700_000_000_i64
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/weixin",
            platform: "weixin",
            secret: WEIXIN_TOKEN,
            native_header: "authorization",
            event_id: "9:account-1:weixin-message-1",
            prompt: "hello from the shared Weixin parser",
            timestamp_pointer: "/CreateTime",
            body: json!({
                "MsgType": "text",
                "FromUserName": "openid-1",
                "ToUserName": "account-1",
                "MsgId": "weixin-message-1",
                "Content": "hello from the shared Weixin parser",
                "CreateTime": 1_700_000_000_i64
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/qq",
            platform: "qq",
            secret: QQ_TOKEN,
            native_header: "authorization",
            event_id: "8:openid-1:qq-message-1",
            prompt: "hello from the shared QQ parser",
            timestamp_pointer: "/d/timestamp",
            body: json!({
                "op": 0,
                "id": "qq-delivery-1",
                "d": {
                    "id": "qq-message-1",
                    "author": {"openid": "openid-1"},
                    "content": "hello from the shared QQ parser",
                    "timestamp": "1700000000"
                }
            })
            .to_string(),
        },
    ]
}

fn relay_native_webhook_cases() -> Vec<NativeWebhookCase> {
    vec![
        NativeWebhookCase {
            path: "/webhooks/sms",
            platform: "sms",
            secret: SMS_TOKEN,
            native_header: "authorization",
            event_id: "9:+15550001:SMbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            prompt: "hello from the shared SMS parser",
            timestamp_pointer: "/DateCreated",
            body: json!({
                "From": "+15550001",
                "To": "+15550002",
                "Body": "hello from the shared SMS parser",
                "MessageSid": "SMbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                "DateCreated": 1_700_000_000_i64
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/email",
            platform: "email",
            secret: EMAIL_TOKEN,
            native_header: "authorization",
            event_id: "18:sender@example.org:email-message-1",
            prompt: "hello from the shared email parser",
            timestamp_pointer: "/timestamp",
            body: json!({
                "from": "sender@example.org",
                "to": "recipient@example.org",
                "subject": "Integration message",
                "text": "hello from the shared email parser",
                "message_id": "email-message-1",
                "timestamp": 1_700_000_000_i64
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/irc",
            platform: "irc",
            secret: IRC_TOKEN,
            native_header: "authorization",
            event_id: "12:#integration:irc-message-1",
            prompt: "hello from the shared IRC parser",
            timestamp_pointer: "/timestamp",
            body: json!({
                "nick": "alice",
                "channel": "#integration",
                "text": "hello from the shared IRC parser",
                "msgid": "irc-message-1",
                "timestamp": 1_700_000_000_i64
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/simplex",
            platform: "simplex",
            secret: SIMPLEX_TOKEN,
            native_header: "authorization",
            event_id: "6:@alice:simplex-message-1",
            prompt: "hello from the shared SimpleX parser",
            timestamp_pointer: "/timestamp",
            body: json!({
                "contact": "alice",
                "text": "hello from the shared SimpleX parser",
                "msg_id": "simplex-message-1",
                "timestamp": 1_700_000_000_i64
            })
            .to_string(),
        },
        NativeWebhookCase {
            path: "/webhooks/home_assistant",
            platform: "home_assistant",
            secret: HOME_ASSISTANT_TOKEN,
            native_header: "authorization",
            event_id: "18:notify.integration:home-assistant-event-1",
            prompt: "hello from the shared Home Assistant parser",
            timestamp_pointer: "/timestamp",
            body: json!({
                "entity_id": "notify.integration",
                "user_id": "user_1",
                "message": "hello from the shared Home Assistant parser",
                "event_id": "home-assistant-event-1",
                "timestamp": "2023-11-14T22:13:20Z"
            })
            .to_string(),
        },
    ]
}

impl NativeWebhookCase {
    fn native_headers(&self, body: &str, valid: bool) -> Vec<(&'static str, String)> {
        let credential = if self.platform == "line" {
            if valid {
                let mut mac = Hmac::<Sha256>::new_from_slice(self.secret.as_bytes()).unwrap();
                mac.update(body.as_bytes());
                base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes())
            } else {
                "invalid-signature".to_owned()
            }
        } else if self.native_header == "authorization" {
            format!("Bearer {}", if valid { self.secret } else { "wrong-token" })
        } else if valid {
            self.secret.to_owned()
        } else {
            "wrong-token".to_owned()
        };
        vec![(self.native_header, credential)]
    }

    fn malformed_timestamp_body(&self) -> String {
        let mut payload = serde_json::from_str::<Value>(&self.body).unwrap();
        *payload.pointer_mut(self.timestamp_pointer).unwrap() = json!("not-a-timestamp");
        payload.to_string()
    }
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
    fixture.assert_single_turn(prompt, "whatsapp", "wamid.integration");

    let (status, replay) = fixture.post("/webhooks/whatsapp", &body, &headers).await;
    assert_eq!(status, 200, "{replay}");
    assert_eq!(replay["duplicate"], true);
    assert_eq!(replay["outcome"], "duplicate");
    fixture.assert_single_turn(prompt, "whatsapp", "wamid.integration");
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
    fixture.assert_single_turn(prompt, "msgraph", "teams-message-integration");

    let (status, replay) = fixture.post("/webhooks/msgraph", &body, &[]).await;
    assert_eq!(status, 200, "{replay}");
    assert_eq!(replay["duplicate"], true);
    assert_eq!(replay["outcome"], "duplicate");
    fixture.assert_single_turn(prompt, "msgraph", "teams-message-integration");
}

#[tokio::test]
async fn matrix_native_webhook_fails_closed_dispatches_and_deduplicates() {
    let fixture = RouterFixture::spawn().await;
    let prompt = "hello from the shared Matrix parser";
    let event_id = "$matrix-integration:example.org";
    let body = json!({
        "events": [{
            "type": "m.room.message",
            "event_id": event_id,
            "sender": "@alice:example.org",
            "room_id": "!room-integration:example.org",
            "origin_server_ts": 1_700_000_000_000_i64,
            "content": {"msgtype": "m.text", "body": prompt}
        }]
    })
    .to_string();

    let (status, _) = fixture.post("/webhooks/matrix", &body, &[]).await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("matrix", event_id);

    let (status, _) = fixture
        .post(
            "/webhooks/matrix",
            &body,
            &[("authorization", "Bearer wrong-token".to_owned())],
        )
        .await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("matrix", event_id);

    let (status, _) = fixture
        .post("/webhooks/matrix?access_token=wrong-token", &body, &[])
        .await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("matrix", event_id);

    // Matrix v1.11 deprecated query-string `access_token` authentication
    // because the full URI leaks through proxies and request logs, so even
    // the correct secret placed in the query cannot authenticate without a
    // bearer or signature header.
    let (status, _) = fixture
        .post(
            &format!("/webhooks/matrix?access_token={MATRIX_TOKEN}"),
            &body,
            &[],
        )
        .await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("matrix", event_id);

    let timestamp = time::OffsetDateTime::now_utc().unix_timestamp().to_string();
    let (status, _) = fixture
        .post(
            "/webhooks/matrix",
            &body,
            &[
                ("x-hermes-signature", format!("sha256={}", "0".repeat(64))),
                ("x-webhook-timestamp", timestamp),
            ],
        )
        .await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("matrix", event_id);

    let headers = [("authorization", format!("Bearer {MATRIX_TOKEN}"))];
    let (status, response) = fixture.post("/webhooks/matrix", &body, &headers).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["response"], AGENT_REPLY);
    assert_eq!(response["outcome"], "accepted");
    fixture.assert_single_turn(prompt, "matrix", event_id);

    let (status, replay) = fixture.post("/webhooks/matrix", &body, &headers).await;
    assert_eq!(status, 200, "{replay}");
    assert_eq!(replay["duplicate"], true);
    assert_eq!(replay["outcome"], "duplicate");
    fixture.assert_single_turn(prompt, "matrix", event_id);
}

#[tokio::test]
async fn mattermost_native_webhook_fails_closed_dispatches_and_deduplicates() {
    let fixture = RouterFixture::spawn().await;
    let prompt = "hello from the shared Mattermost parser";
    let post_id = "post-integration";
    let body = json!({
        "token": MATTERMOST_TOKEN,
        "post_id": post_id,
        "channel_id": "channel-integration",
        "user_id": "user-integration",
        "text": prompt,
        "timestamp": "1700000000000"
    })
    .to_string();

    let missing_token = json!({
        "post_id": post_id,
        "channel_id": "channel-integration",
        "user_id": "user-integration",
        "text": prompt
    })
    .to_string();
    let (status, _) = fixture
        .post("/webhooks/mattermost", &missing_token, &[])
        .await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("mattermost", post_id);

    let bad_token = json!({
        "token": "wrong-token",
        "post_id": post_id,
        "channel_id": "channel-integration",
        "user_id": "user-integration",
        "text": prompt
    })
    .to_string();
    let (status, _) = fixture.post("/webhooks/mattermost", &bad_token, &[]).await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("mattermost", post_id);

    let timestamp = time::OffsetDateTime::now_utc().unix_timestamp().to_string();
    let (status, _) = fixture
        .post(
            "/webhooks/mattermost",
            &body,
            &[
                ("x-hermes-signature", format!("sha256={}", "0".repeat(64))),
                ("x-webhook-timestamp", timestamp),
            ],
        )
        .await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("mattermost", post_id);

    let (status, response) = fixture.post("/webhooks/mattermost", &body, &[]).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["response"], AGENT_REPLY);
    assert_eq!(response["outcome"], "accepted");
    fixture.assert_single_turn(prompt, "mattermost", post_id);

    let (status, replay) = fixture.post("/webhooks/mattermost", &body, &[]).await;
    assert_eq!(status, 200, "{replay}");
    assert_eq!(replay["duplicate"], true);
    assert_eq!(replay["outcome"], "duplicate");
    fixture.assert_single_turn(prompt, "mattermost", post_id);
}

#[tokio::test]
async fn mattermost_bearer_header_authenticates_before_payload_parsing() {
    let fixture = RouterFixture::spawn().await;
    let prompt = "hello through the mattermost bearer header";
    // The body deliberately omits the native `token` field: the bearer
    // header alone must authenticate before the payload is parsed.
    let body = json!({
        "post_id": "post-bearer",
        "channel_id": "channel-integration",
        "user_id": "user-integration",
        "text": prompt,
        "timestamp": 1_700_000_000_000_i64
    })
    .to_string();

    let (status, response) = fixture
        .post(
            "/webhooks/mattermost",
            &body,
            &[("authorization", "Bearer wrong-token".to_owned())],
        )
        .await;
    assert_eq!(status, 401, "{response}");
    fixture.assert_no_dispatch("mattermost", "post-bearer");

    let headers = [("authorization", format!("Bearer {MATTERMOST_TOKEN}"))];
    let (status, response) = fixture.post("/webhooks/mattermost", &body, &headers).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["response"], AGENT_REPLY);
    assert_eq!(response["outcome"], "accepted");
    fixture.assert_single_turn(prompt, "mattermost", "post-bearer");

    // Under a valid bearer header, malformed JSON is a structural client
    // error rather than an authentication failure.
    let (status, response) = fixture
        .post("/webhooks/mattermost", "{\"token\":", &headers)
        .await;
    assert_eq!(status, 400, "{response}");
}

#[tokio::test]
async fn signal_native_webhook_fails_closed_dispatches_and_deduplicates() {
    let fixture = RouterFixture::spawn().await;
    let prompt = "hello from the shared Signal parser";
    let event_id = "+15550001:dm:msg:1700000000000";
    let body = json!({
        "jsonrpc": "2.0",
        "method": "receive",
        "params": {
            "envelope": {
                "sourceNumber": "+15550001",
                "sourceUuid": "11111111-2222-3333-4444-555555555555",
                "timestamp": 1_700_000_000_000_i64,
                "dataMessage": {
                    "timestamp": 1_700_000_000_000_i64,
                    "message": prompt
                }
            }
        }
    })
    .to_string();

    let (status, _) = fixture.post("/webhooks/signal", &body, &[]).await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("signal", event_id);

    let (status, _) = fixture
        .post(
            "/webhooks/signal",
            &body,
            &[("authorization", "Bearer wrong-token".to_owned())],
        )
        .await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("signal", event_id);

    let timestamp = time::OffsetDateTime::now_utc().unix_timestamp().to_string();
    let (status, _) = fixture
        .post(
            "/webhooks/signal",
            &body,
            &[
                ("x-hermes-signature", format!("sha256={}", "0".repeat(64))),
                ("x-webhook-timestamp", timestamp),
            ],
        )
        .await;
    assert_eq!(status, 401);
    fixture.assert_no_dispatch("signal", event_id);

    let headers = [("authorization", format!("Bearer {SIGNAL_TOKEN}"))];
    let (status, response) = fixture.post("/webhooks/signal", &body, &headers).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["response"], AGENT_REPLY);
    assert_eq!(response["outcome"], "accepted");
    fixture.assert_single_turn(prompt, "signal", event_id);

    let (status, replay) = fixture.post("/webhooks/signal", &body, &headers).await;
    assert_eq!(status, 200, "{replay}");
    assert_eq!(replay["duplicate"], true);
    assert_eq!(replay["outcome"], "duplicate");
    fixture.assert_single_turn(prompt, "signal", event_id);
}

#[tokio::test]
async fn hermes_signature_authenticates_matrix_mattermost_and_signal_dispatch() {
    struct SignedCase {
        path: &'static str,
        platform: &'static str,
        secret: &'static str,
        event_id: &'static str,
        prompt: &'static str,
        body: String,
    }

    let matrix_body = json!({
        "events": [{
            "type": "m.room.message",
            "event_id": "$signed-matrix:example.org",
            "sender": "@alice:example.org",
            "room_id": "!room-integration:example.org",
            "origin_server_ts": 1_700_000_000_000_i64,
            "content": {"msgtype": "m.text", "body": "hello via signed matrix delivery"}
        }]
    })
    .to_string();
    // The Mattermost body deliberately omits the native `token` field: the
    // signature alone must authenticate the delivery.
    let mattermost_body = json!({
        "post_id": "post-signed",
        "channel_id": "channel-integration",
        "user_id": "user-integration",
        "text": "hello via signed mattermost delivery",
        "timestamp": 1_700_000_000_000_i64
    })
    .to_string();
    let signal_body = json!({
        "envelope": {
            "sourceNumber": "+15550001",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": {
                "timestamp": 1_700_000_000_000_i64,
                "message": "hello via signed signal delivery"
            }
        }
    })
    .to_string();

    let cases = vec![
        SignedCase {
            path: "/webhooks/matrix",
            platform: "matrix",
            secret: MATRIX_TOKEN,
            event_id: "$signed-matrix:example.org",
            prompt: "hello via signed matrix delivery",
            body: matrix_body,
        },
        SignedCase {
            path: "/webhooks/mattermost",
            platform: "mattermost",
            secret: MATTERMOST_TOKEN,
            event_id: "post-signed",
            prompt: "hello via signed mattermost delivery",
            body: mattermost_body,
        },
        SignedCase {
            path: "/webhooks/signal",
            platform: "signal",
            secret: SIGNAL_TOKEN,
            event_id: "+15550001:dm:msg:1700000000000",
            prompt: "hello via signed signal delivery",
            body: signal_body,
        },
    ];

    for case in cases {
        let fixture = RouterFixture::spawn().await;
        let headers = hermes_signed_headers(case.secret, case.platform, None, &case.body);
        let (status, response) = fixture.post(case.path, &case.body, &headers).await;
        assert_eq!(status, 200, "{0}: {response}", case.platform);
        assert_eq!(response["response"], AGENT_REPLY, "{0}", case.platform);
        assert_eq!(response["outcome"], "accepted", "{0}", case.platform);
        fixture.assert_single_turn(case.prompt, case.platform, case.event_id);
    }

    // A signed `x-event-id` header that conflicts with the single parsed
    // event is rejected instead of silently repointing the replay identity.
    let fixture = RouterFixture::spawn().await;
    let body = json!({
        "events": [{
            "type": "m.room.message",
            "event_id": "$signed-matrix:example.org",
            "sender": "@alice:example.org",
            "room_id": "!room-integration:example.org",
            "origin_server_ts": 1_700_000_000_000_i64,
            "content": {"msgtype": "m.text", "body": "conflicting header"}
        }]
    })
    .to_string();
    let headers = hermes_signed_headers(
        MATRIX_TOKEN,
        "matrix",
        Some("$different-event:example.org"),
        &body,
    );
    let (status, response) = fixture.post("/webhooks/matrix", &body, &headers).await;
    assert_eq!(status, 400, "{response}");
    fixture.assert_no_dispatch("matrix", "$signed-matrix:example.org");
}

#[tokio::test]
async fn malformed_unauthenticated_json_fails_closed_with_401() {
    let fixture = RouterFixture::spawn().await;
    let malformed = "{\"token\": \"truncated";

    for (path, platform, message) in [
        ("/webhooks/matrix", "matrix", "Invalid webhook signature"),
        (
            "/webhooks/mattermost",
            "mattermost",
            "Invalid webhook token",
        ),
        ("/webhooks/signal", "signal", "Invalid webhook signature"),
        (
            "/webhooks/google_chat",
            "google_chat",
            "Invalid webhook signature",
        ),
        ("/webhooks/line", "line", "Invalid webhook signature"),
        (
            "/webhooks/bluebubbles",
            "bluebubbles",
            "Invalid webhook signature",
        ),
        ("/webhooks/ntfy", "ntfy", "Invalid webhook signature"),
        (
            "/webhooks/dingtalk",
            "dingtalk",
            "Invalid webhook signature",
        ),
        ("/webhooks/feishu", "feishu", "Invalid webhook signature"),
        ("/webhooks/wecom", "wecom", "Invalid webhook signature"),
        ("/webhooks/weixin", "weixin", "Invalid webhook signature"),
        ("/webhooks/qq", "qq", "Invalid webhook signature"),
        ("/webhooks/sms", "sms", "Invalid webhook signature"),
        ("/webhooks/email", "email", "Invalid webhook signature"),
        ("/webhooks/irc", "irc", "Invalid webhook signature"),
        ("/webhooks/simplex", "simplex", "Invalid webhook signature"),
        (
            "/webhooks/home_assistant",
            "home_assistant",
            "Invalid webhook signature",
        ),
    ] {
        let (status, response) = fixture.post(path, malformed, &[]).await;
        assert_eq!(status, 401, "{platform}: {response}");
        assert_eq!(
            response["error"]["message"], message,
            "{platform}: {response}"
        );
        fixture.assert_no_dispatch(platform, "unparsed-malformed-body");
    }

    // The same malformed body becomes a structural client error only once a
    // valid signature has authenticated the request.
    let headers = hermes_signed_headers(MATTERMOST_TOKEN, "mattermost", None, malformed);
    let (status, response) = fixture
        .post("/webhooks/mattermost", malformed, &headers)
        .await;
    assert_eq!(status, 400, "{response}");
    fixture.assert_no_dispatch("mattermost", "unparsed-malformed-body");
}

#[tokio::test]
async fn unconfigured_platform_tokens_fail_closed_with_503() {
    let fixture = RouterFixture::spawn_without_platform_tokens().await;
    let matrix_body = json!({
        "events": [{
            "type": "m.room.message",
            "event_id": "$unconfigured:example.org",
            "sender": "@alice:example.org",
            "room_id": "!room-integration:example.org",
            "origin_server_ts": 1_700_000_000_000_i64,
            "content": {"msgtype": "m.text", "body": "hello"}
        }]
    })
    .to_string();
    let mattermost_body = json!({
        "token": MATTERMOST_TOKEN,
        "post_id": "post-unconfigured",
        "channel_id": "channel-integration",
        "user_id": "user-integration",
        "text": "hello"
    })
    .to_string();
    let signal_body = json!({
        "envelope": {
            "sourceNumber": "+15550001",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": { "message": "hello" }
        }
    })
    .to_string();

    for (path, platform, body) in [
        ("/webhooks/matrix", "matrix", matrix_body.as_str()),
        (
            "/webhooks/mattermost",
            "mattermost",
            mattermost_body.as_str(),
        ),
        ("/webhooks/signal", "signal", signal_body.as_str()),
    ] {
        let (status, response) = fixture.post(path, body, &[]).await;
        assert_eq!(status, 503, "{platform}: {response}");
        fixture.assert_no_dispatch(platform, "unconfigured-token");
    }

    for case in native_webhook_cases() {
        let headers = case.native_headers(&case.body, true);
        let (status, response) = fixture.post(case.path, &case.body, &headers).await;
        assert_eq!(status, 503, "{}: {response}", case.platform);
        fixture.assert_no_dispatch(case.platform, case.event_id);
    }

    // Even a correctly signed request fails closed before verification when
    // the shared secret is not configured.
    let headers = hermes_signed_headers(MATRIX_TOKEN, "matrix", None, &matrix_body);
    let (status, response) = fixture
        .post("/webhooks/matrix", &matrix_body, &headers)
        .await;
    assert_eq!(status, 503, "{response}");
    fixture.assert_no_dispatch("matrix", "unconfigured-token");
}

#[tokio::test]
async fn additional_platform_native_webhooks_dispatch_and_deduplicate() {
    for case in native_webhook_cases() {
        // Email sender identity is asserted by the relay rather than proven by
        // the platform, so its explicit trust opt-in is enabled only for this
        // email case.
        let fixture = if case.platform == "email" {
            RouterFixture::spawn_with_email_trust_from_header().await
        } else {
            RouterFixture::spawn().await
        };

        let (status, response) = fixture.post(case.path, &case.body, &[]).await;
        assert_eq!(status, 401, "{}: {response}", case.platform);
        fixture.assert_no_dispatch(case.platform, case.event_id);

        let invalid = case.native_headers(&case.body, false);
        let (status, response) = fixture.post(case.path, &case.body, &invalid).await;
        assert_eq!(status, 401, "{}: {response}", case.platform);
        fixture.assert_no_dispatch(case.platform, case.event_id);

        let malformed_time = case.malformed_timestamp_body();
        let valid = case.native_headers(&malformed_time, true);
        let (status, response) = fixture.post(case.path, &malformed_time, &valid).await;
        assert_eq!(status, 202, "{}: {response}", case.platform);
        fixture.assert_no_dispatch(case.platform, case.event_id);

        if case.platform == "bluebubbles" {
            let query_path = format!("{}?password={}", case.path, case.secret);
            let (status, response) = fixture.post(&query_path, &case.body, &[]).await;
            assert_eq!(status, 401, "{response}");
            fixture.assert_no_dispatch(case.platform, case.event_id);
        }

        let conflicting = hermes_signed_headers(
            case.secret,
            case.platform,
            Some("different-event"),
            &case.body,
        );
        let (status, response) = fixture.post(case.path, &case.body, &conflicting).await;
        assert_eq!(status, 400, "{}: {response}", case.platform);
        fixture.assert_no_dispatch(case.platform, case.event_id);

        let valid = case.native_headers(&case.body, true);
        let (status, response) = fixture.post(case.path, &case.body, &valid).await;
        assert_eq!(status, 200, "{}: {response}", case.platform);
        assert_eq!(response["response"], AGENT_REPLY);
        assert_eq!(response["outcome"], "accepted");
        fixture.assert_single_turn(case.prompt, case.platform, case.event_id);

        let signed =
            hermes_signed_headers(case.secret, case.platform, Some(case.event_id), &case.body);
        let (status, replay) = fixture.post(case.path, &case.body, &signed).await;
        assert_eq!(status, 200, "{}: {replay}", case.platform);
        assert_eq!(replay["duplicate"], true);
        assert_eq!(replay["outcome"], "duplicate");
        fixture.assert_single_turn(case.prompt, case.platform, case.event_id);
    }
}

#[tokio::test]
async fn email_webhook_fails_closed_without_trust_from_header_opt_in() {
    let fixture = RouterFixture::spawn().await;
    let prompt = "hello from the shared email parser";
    let event_id = "18:sender@example.org:email-message-1";
    let body = json!({
        "from": "sender@example.org",
        "to": "recipient@example.org",
        "subject": "Integration message",
        "text": prompt,
        "message_id": "email-message-1",
        "timestamp": 1_700_000_000_i64
    })
    .to_string();
    let headers = [("authorization", format!("Bearer {EMAIL_TOKEN}"))];

    // Valid Bearer authentication with the default `email_trust_from_header:
    // false` fails closed before parsing or dispatching the payload.
    let (status, response) = fixture.post("/webhooks/email", &body, &headers).await;
    assert_eq!(status, 403, "{response}");
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("EMAIL_TRUST_FROM_HEADER")),
        "{response}"
    );
    fixture.assert_no_dispatch("email", event_id);

    // The trust gate runs before JSON parsing, so an authenticated malformed
    // body receives the same 403 rather than a parse diagnostic.
    let (status, response) = fixture
        .post("/webhooks/email", "{\"from\":", &headers)
        .await;
    assert_eq!(status, 403, "{response}");
    fixture.assert_no_dispatch("email", event_id);

    // Missing authentication still fails closed with 401 before the trust gate.
    let (status, response) = fixture.post("/webhooks/email", &body, &[]).await;
    assert_eq!(status, 401, "{response}");
    fixture.assert_no_dispatch("email", event_id);
}

#[tokio::test]
async fn home_assistant_webhooks_are_shared_and_isolated_per_entity() {
    let fixture = RouterFixture::spawn_with_replies(2).await;
    let kitchen_prompt = "light kitchen shared event";
    let garage_prompt = "switch garage shared event";
    let kitchen_event_id = format!("{}:light.kitchen:ha-event-kitchen", "light.kitchen".len());
    let garage_event_id = format!("{}:switch.garage:ha-event-garage", "switch.garage".len());
    let headers = [("authorization", format!("Bearer {HOME_ASSISTANT_TOKEN}"))];
    let kitchen = json!({
        "entity_id": "light.kitchen",
        "user_id": "user_1",
        "message": kitchen_prompt,
        "event_id": "ha-event-kitchen",
        "timestamp": "2023-11-14T22:13:20Z"
    })
    .to_string();
    let garage = json!({
        "event": {
            "entity_id": "switch.garage",
            "user_id": "user_1",
            "message": garage_prompt,
            "event_id": "ha-event-garage",
            "timestamp": "2023-11-14T22:13:21Z"
        }
    })
    .to_string();

    for body in [&kitchen, &garage] {
        let (status, response) = fixture
            .post("/webhooks/home_assistant", body, &headers)
            .await;
        assert_eq!(status, 200, "{response}");
        assert_eq!(response["outcome"], "accepted", "{response}");
    }

    let sessions = fixture.store.list_sessions(16, 0).unwrap();
    assert_eq!(sessions.len(), 2, "unexpected sessions: {sessions:?}");
    let mut chat_ids = Vec::new();
    let mut prompts = Vec::new();
    for session in &sessions {
        let origin = fixture
            .store
            .get_session_origin(&session.id)
            .unwrap()
            .expect("home assistant session origin");
        assert_eq!(origin.user_id.as_deref(), Some("user_1"));
        assert_eq!(origin.chat_type.as_deref(), Some("group"));
        assert!(
            !is_private_chat(
                "home_assistant",
                origin.chat_type.as_deref(),
                origin.chat_id.as_deref(),
                false
            ),
            "home assistant event classified as private: {origin:?}"
        );
        chat_ids.push(
            origin
                .chat_id
                .expect("home assistant session origin chat id"),
        );
        let messages = fixture.store.load_messages(&session.id).unwrap();
        assert_eq!(messages.len(), 3, "unexpected transcript: {messages:?}");
        prompts.push(
            messages
                .iter()
                .find(|message| message.role == Role::User)
                .map(|message| message.content.clone()),
        );
    }
    chat_ids.sort();
    assert_eq!(
        chat_ids,
        vec!["light.kitchen".to_owned(), "switch.garage".to_owned()]
    );
    let mut expected_prompts = vec![kitchen_prompt.to_owned(), garage_prompt.to_owned()];
    expected_prompts.sort();
    prompts.sort();
    assert_eq!(
        prompts,
        expected_prompts.into_iter().map(Some).collect::<Vec<_>>()
    );

    for event_id in [&kitchen_event_id, &garage_event_id] {
        assert_eq!(
            fixture
                .store
                .webhook_event_status_for_test("home_assistant", event_id)
                .unwrap()
                .as_deref(),
            Some("completed"),
            "missing completed replay row for {event_id}"
        );
    }

    // Shared household events cannot change approval policy through /approvals.
    let approvals = json!({
        "entity_id": "light.kitchen",
        "user_id": "user_1",
        "message": "/approvals off",
        "event_id": "ha-event-approvals",
        "timestamp": "2023-11-14T22:13:22Z"
    })
    .to_string();
    let (status, response) = fixture
        .post("/webhooks/home_assistant", &approvals, &headers)
        .await;
    assert_eq!(status, 403, "{response}");
    assert_eq!(response["accepted"], false, "{response}");
    assert_eq!(fixture.store.list_sessions(16, 0).unwrap().len(), 2);
}

#[tokio::test]
async fn signal_dm_and_group_at_same_millisecond_both_dispatch_and_pad_dedups() {
    let fixture = RouterFixture::spawn_with_replies(2).await;
    let dm_prompt = "signal dm message at the shared millisecond";
    let group_prompt = "signal group message at the shared millisecond";
    let direct = json!({
        "envelope": {
            "sourceNumber": "+15550001",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": {
                "timestamp": 1_700_000_000_000_i64,
                "message": dm_prompt
            }
        }
    })
    .to_string();
    let group = json!({
        "envelope": {
            "sourceNumber": "+15550001",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": {
                "timestamp": 1_700_000_000_000_i64,
                "message": group_prompt,
                "groupInfo": { "groupId": "groupintegration" }
            }
        }
    })
    .to_string();
    let headers = [("authorization", format!("Bearer {SIGNAL_TOKEN}"))];

    let (status, response) = fixture.post("/webhooks/signal", &direct, &headers).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["outcome"], "accepted", "{response}");
    let (status, response) = fixture.post("/webhooks/signal", &group, &headers).await;
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["outcome"], "accepted", "{response}");

    // One sender, one millisecond, two conversation scopes: both turns
    // dispatched into two isolated sessions, each with its own completed
    // replay ledger row.
    let sessions = fixture.store.list_sessions(16, 0).unwrap();
    assert_eq!(sessions.len(), 2, "unexpected sessions: {sessions:?}");
    let mut persisted_prompts = Vec::new();
    for session in &sessions {
        let messages = fixture.store.load_messages(&session.id).unwrap();
        assert_eq!(messages.len(), 3, "unexpected transcript: {messages:?}");
        persisted_prompts.push(
            messages
                .iter()
                .find(|message| message.role == Role::User)
                .map_or_default(|message| message.content.clone()),
        );
    }
    assert!(persisted_prompts.contains(&dm_prompt.to_owned()));
    assert!(persisted_prompts.contains(&group_prompt.to_owned()));
    assert_eq!(
        fixture
            .store
            .webhook_event_status_for_test("signal", "+15550001:dm:msg:1700000000000")
            .unwrap()
            .as_deref(),
        Some("completed")
    );
    assert_eq!(
        fixture
            .store
            .webhook_event_status_for_test(
                "signal",
                "+15550001:group:groupintegration:msg:1700000000000"
            )
            .unwrap()
            .as_deref(),
        Some("completed")
    );

    // A padded timestamp spelling of the already-delivered DM redelivery
    // canonicalizes to the same event id, so it deduplicates instead of
    // dispatching a second turn.
    let padded = json!({
        "envelope": {
            "sourceNumber": "+15550001",
            "timestamp": "01700000000000",
            "dataMessage": {
                "timestamp": "01700000000000",
                "message": dm_prompt
            }
        }
    })
    .to_string();
    let (status, replay) = fixture.post("/webhooks/signal", &padded, &headers).await;
    assert_eq!(status, 200, "{replay}");
    assert_eq!(replay["duplicate"], true, "{replay}");
    assert_eq!(replay["outcome"], "duplicate", "{replay}");
    assert_eq!(fixture.store.list_sessions(16, 0).unwrap().len(), 2);
}

/// The shared `x-hermes-signature` HMAC lane must fail closed on every
/// extended native route: a tampered digest, a correctly signed but stale
/// timestamp, a missing timestamp header, and duplicated authentication
/// headers are all rejected before any payload parsing or dispatch.
#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn hermes_signature_rejects_tampered_stale_and_malformed_native_deliveries() {
    let fixture = RouterFixture::spawn().await;
    let stale_timestamp = (time::OffsetDateTime::now_utc().unix_timestamp() - 3_600).to_string();
    let fresh_timestamp = time::OffsetDateTime::now_utc().unix_timestamp().to_string();
    let tampered = vec![
        ("x-hermes-signature", format!("sha256={}", "0".repeat(64))),
        ("x-webhook-timestamp", fresh_timestamp),
    ];
    let timestampless = vec![(
        "x-hermes-signature",
        hermes_signature(
            SIGNAL_TOKEN,
            "signal",
            &time::OffsetDateTime::now_utc().unix_timestamp().to_string(),
            None,
            "",
        ),
    )];

    for case in native_webhook_cases() {
        // A fresh timestamp with a forged digest never authenticates.
        let (status, response) = fixture.post(case.path, &case.body, &tampered).await;
        assert_eq!(status, 401, "{}: {response}", case.platform);
        assert_eq!(
            response["error"]["message"], "Invalid webhook signature",
            "{}: {response}",
            case.platform
        );
        fixture.assert_no_dispatch(case.platform, case.event_id);

        // A correct signature over a timestamp outside the 300-second window
        // is rejected as expired rather than authenticated by its digest.
        let stale = hermes_signed_headers_at(
            case.secret,
            case.platform,
            None,
            &case.body,
            &stale_timestamp,
        );
        let (status, response) = fixture.post(case.path, &case.body, &stale).await;
        assert_eq!(status, 401, "{}: {response}", case.platform);
        assert_eq!(
            response["error"]["message"], "Expired webhook timestamp",
            "{}: {response}",
            case.platform
        );
        fixture.assert_no_dispatch(case.platform, case.event_id);

        // A signature header without its timestamp cannot be verified.
        let (status, response) = fixture.post(case.path, &case.body, &timestampless).await;
        assert_eq!(status, 401, "{}: {response}", case.platform);
        assert_eq!(
            response["error"]["message"], "Missing webhook timestamp",
            "{}: {response}",
            case.platform
        );
        fixture.assert_no_dispatch(case.platform, case.event_id);

        // Duplicated authentication headers are a structural client error.
        let duplicated = vec![
            ("authorization", "Bearer first-value".to_owned()),
            ("authorization", "Bearer second-value".to_owned()),
        ];
        let (status, response) = fixture.post(case.path, &case.body, &duplicated).await;
        assert_eq!(status, 400, "{}: {response}", case.platform);
        assert_eq!(
            response["error"]["message"], "Duplicate authorization header",
            "{}: {response}",
            case.platform
        );
        fixture.assert_no_dispatch(case.platform, case.event_id);
    }

    // The Signal route rejects duplicated headers through the same guard
    // before its bearer lane runs.
    let signal_body = json!({
        "envelope": {
            "sourceNumber": "+15550001",
            "timestamp": 1_700_000_000_000_i64,
            "dataMessage": {"message": "duplicate header body", "timestamp": 1_700_000_000_000_i64}
        }
    })
    .to_string();
    let duplicated = vec![
        ("authorization", format!("Bearer {SIGNAL_TOKEN}")),
        ("authorization", format!("Bearer {SIGNAL_TOKEN}")),
    ];
    let (status, response) = fixture
        .post("/webhooks/signal", &signal_body, &duplicated)
        .await;
    assert_eq!(status, 400, "{response}");
    assert_eq!(
        response["error"]["message"],
        "Duplicate authorization header"
    );
    fixture.assert_no_dispatch("signal", "+15550001:dm:msg:1700000000000");
}

/// A correctly computed `x-hermes-signature` is sufficient authentication on
/// every extended native route without any platform-native credential, and a
/// replay of the same signed delivery deduplicates instead of redispatching.
#[tokio::test]
async fn hermes_signature_alone_authenticates_and_deduplicates_native_routes() {
    for case in native_webhook_cases() {
        let fixture = if case.platform == "email" {
            RouterFixture::spawn_with_email_trust_from_header().await
        } else {
            RouterFixture::spawn().await
        };
        let headers =
            hermes_signed_headers(case.secret, case.platform, Some(case.event_id), &case.body);
        let (status, response) = fixture.post(case.path, &case.body, &headers).await;
        assert_eq!(status, 200, "{}: {response}", case.platform);
        assert_eq!(
            response["response"], AGENT_REPLY,
            "{}: {response}",
            case.platform
        );
        assert_eq!(
            response["outcome"], "accepted",
            "{}: {response}",
            case.platform
        );
        fixture.assert_single_turn(case.prompt, case.platform, case.event_id);

        let (status, replay) = fixture.post(case.path, &case.body, &headers).await;
        assert_eq!(status, 200, "{}: {replay}", case.platform);
        assert_eq!(replay["duplicate"], true, "{}: {replay}", case.platform);
        assert_eq!(
            replay["outcome"], "duplicate",
            "{}: {replay}",
            case.platform
        );
        fixture.assert_single_turn(case.prompt, case.platform, case.event_id);
    }
}

/// Every extended native route rejects event batches larger than the shared
/// inspection cap with a structural 400 instead of parsing them, and the
/// Signal route answers the same oversized batch with its bounded 202 path.
#[tokio::test]
async fn native_routes_reject_or_bound_oversized_event_batches() {
    let oversized_events: Vec<Value> = (0..257).map(|_| json!({})).collect();

    for case in native_webhook_cases() {
        let fixture = if case.platform == "email" {
            RouterFixture::spawn_with_email_trust_from_header().await
        } else {
            RouterFixture::spawn().await
        };
        let body = match case.platform {
            "line" => json!({ "events": oversized_events }).to_string(),
            "bluebubbles" => json!({ "data": { "chats": oversized_events } }).to_string(),
            _ => serde_json::to_string(&oversized_events).unwrap_or_default(),
        };
        let valid = case.native_headers(&body, true);
        let (status, response) = fixture.post(case.path, &body, &valid).await;
        assert_eq!(status, 400, "{}: {response}", case.platform);
        assert_eq!(
            response["error"]["message"], "webhook payload exceeds the inspected-item limit",
            "{}: {response}",
            case.platform
        );
        fixture.assert_no_dispatch(case.platform, "oversized-batch");
    }

    // The Signal collector is bounded by the same inspection cap, so an
    // oversized batch of empty envelopes yields the accepted-nothing 202
    // rather than unbounded work or a dispatch.
    let fixture = RouterFixture::spawn().await;
    let headers = [("authorization", format!("Bearer {SIGNAL_TOKEN}"))];
    let body = serde_json::to_string(&oversized_events).unwrap_or_default();
    let (status, response) = fixture.post("/webhooks/signal", &body, &headers).await;
    assert_eq!(status, 202, "{response}");
    assert_eq!(response["accepted"], true, "{response}");
    assert_eq!(response["processed"], 0, "{response}");
    fixture.assert_no_dispatch("signal", "oversized-batch");
}
