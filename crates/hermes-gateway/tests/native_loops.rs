#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::too_many_lines, clippy::unwrap_used)]

//! Loopback end-to-end checks for the supervised native platform loops.
//!
//! IRC and SimpleX peers are in-process TCP and WebSocket servers on
//! `127.0.0.1`, vendor REST APIs are a local Axum mock, and signed vendor
//! callbacks are posted to the mounted ingress routes over loopback TCP.
//! Tests cover mounting, signed inbound to handler to outbound round trips,
//! sender gating, forged and replayed callbacks, fail-closed configuration,
//! terminal loop failures, and shutdown on the gateway signal.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::Request;
use axum::http::header::AUTHORIZATION;
use axum::http::{HeaderValue, StatusCode};
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::{
    GatewayConfig, HermesConfig, HermesError, HermesHome, HermesResult, SecretScope,
};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{
    GatewayApprovalBroker, GatewayNativeTurnHandler, GatewayState, IrcLoopConfig,
    NativeInboundTurn, NativeLoopConfig, NativeLoopPlatform, NativeLoopSupervisor,
    NativeSenderPolicy, NativeTurnHandler, SessionTurnCoordinator, SimplexLoopConfig, TurnControls,
    serve_with_native_loops,
};
use hermes_platforms::{
    DingTalkConfig, EmailConfig, FeishuConfig, IrcConfig, SmsConfig, WecomConfig,
};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use hmac::{Hmac, Mac};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::{TempDir, tempdir};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::TcpListener;
use tokio::net::tcp::OwnedReadHalf;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;

const PEER_TIMEOUT: Duration = Duration::from_secs(10);
const STOP_TIMEOUT: Duration = Duration::from_secs(20);

const DINGTALK_ACCESS_TOKEN: &str = "dingtalk-loopback-access-token";
const DINGTALK_SECRET: &str = "SECdingtalk-loopback-signing-secret";
const FEISHU_APP_ID: &str = "cli_native_loop";
const FEISHU_APP_SECRET: &str = "feishu-loopback-app-secret";
const FEISHU_VERIFY_TOKEN: &str = "feishu-loopback-verification-token";
const FEISHU_ENCRYPT_KEY: &str = "feishu-loopback-encrypt-key";
const FEISHU_TENANT_TOKEN: &str = "t-loopback-tenant-token";
const WECOM_CORP_ID: &str = "wwnativeloop";
const WECOM_SECRET: &str = "wecom-loopback-corp-secret";
const WECOM_AGENT_ID: &str = "1000002";
const WECOM_CALLBACK_TOKEN: &str = "wecomLoopbackToken";
const WECOM_ACCESS_TOKEN: &str = "wecom-loopback-access-token";
const SMS_ACCOUNT_SID: &str = concat!("AC", "0123456789abcdef", "0123456789abcdef");
const SMS_AUTH_TOKEN: &str = "sms-loopback-auth-token";
const SMS_NUMBER: &str = "+15550001111";
const SMS_WEBHOOK_URL: &str = "https://hooks.example.org/hermes/sms";
const EMAIL_FROM: &str = "hermes@example.org";
const EMAIL_API_KEY: &str = "email-loopback-api-key";
const EMAIL_WEBHOOK_TOKEN: &str = "email-loopback-webhook-token";
const IRC_RELAY_SECRET: &str = "irc-loopback-relay-secret-0123456789";
const IRC_SERVER_PASSWORD: &str = "irc-loopback-server-password";
const IRC_SASL_PASSWORD: &str = "irc-loopback-sasl-password-sentinel";
const GATEWAY_BEARER: &str = "native-loop-gateway-bearer";
const SECRET_SENTINEL: &str = "native-loop-secret-sentinel-5521";

const PUSH_SECRETS: [&str; 11] = [
    DINGTALK_ACCESS_TOKEN,
    DINGTALK_SECRET,
    FEISHU_APP_SECRET,
    FEISHU_VERIFY_TOKEN,
    FEISHU_ENCRYPT_KEY,
    WECOM_SECRET,
    WECOM_CALLBACK_TOKEN,
    SMS_AUTH_TOKEN,
    EMAIL_API_KEY,
    EMAIL_WEBHOOK_TOKEN,
    FEISHU_TENANT_TOKEN,
];

/// Records every turn and answers `echo: <text>`.
#[derive(Default)]
struct EchoHandler {
    turns: Mutex<Vec<NativeInboundTurn>>,
}

impl EchoHandler {
    fn turns(&self) -> Vec<NativeInboundTurn> {
        self.turns.lock().unwrap().clone()
    }

    fn sorted_texts(&self) -> Vec<String> {
        let mut texts: Vec<String> = self.turns().into_iter().map(|turn| turn.text).collect();
        texts.sort();
        texts
    }
}

#[async_trait]
impl NativeTurnHandler for EchoHandler {
    async fn handle_turn(&self, turn: &NativeInboundTurn) -> HermesResult<String> {
        self.turns.lock().unwrap().push(turn.clone());
        Ok(format!("echo: {}", turn.text))
    }
}

fn pairing_gate() -> Arc<Mutex<PairingGate>> {
    Arc::new(Mutex::new(
        PairingGate::new(b"native-loop-loopback-pairing").unwrap(),
    ))
}

fn sender_policy(pairing: &Arc<Mutex<PairingGate>>, allowed: &[&str]) -> NativeSenderPolicy {
    NativeSenderPolicy::new(
        Arc::clone(pairing),
        allowed.iter().map(|entry| (*entry).to_owned()).collect(),
    )
}

#[derive(Debug, Clone)]
struct ProviderCall {
    method: String,
    path: String,
    query: String,
    authorization: Option<String>,
    body: String,
}

/// Local stand-in for every vendor REST API a push loop replies through.
struct ProviderMock {
    base: String,
    calls: Arc<Mutex<Vec<ProviderCall>>>,
    task: JoinHandle<()>,
}

fn provider_response(path: &str) -> (StatusCode, axum::Json<Value>) {
    let body = match path {
        "/open-apis/auth/v3/tenant_access_token/internal" => json!({
            "code": 0,
            "msg": "ok",
            "tenant_access_token": FEISHU_TENANT_TOKEN,
            "expire": 7200,
        }),
        "/cgi-bin/gettoken" => json!({
            "errcode": 0,
            "errmsg": "ok",
            "access_token": WECOM_ACCESS_TOKEN,
            "expires_in": 7200,
        }),
        "/open-apis/im/v1/messages" => json!({ "code": 0, "msg": "ok" }),
        "/v1/messages" => json!({ "id": "queued" }),
        path if path.ends_with("/Messages.json") => {
            return (
                StatusCode::CREATED,
                axum::Json(json!({ "sid": "SM0123456789abcdef0123456789abcdef" })),
            );
        }
        _ => json!({ "errcode": 0, "errmsg": "ok" }),
    };
    (StatusCode::OK, axum::Json(body))
}

impl ProviderMock {
    async fn spawn() -> Self {
        let calls: Arc<Mutex<Vec<ProviderCall>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&calls);
        let app = Router::new().fallback(move |request: Request<Body>| {
            let recorded = Arc::clone(&recorded);
            async move {
                let method = request.method().to_string();
                let path = request.uri().path().to_owned();
                let query = request.uri().query().unwrap_or_default().to_owned();
                let authorization = request
                    .headers()
                    .get(AUTHORIZATION)
                    .and_then(|value| value.to_str().ok())
                    .map(str::to_owned);
                let body = to_bytes(request.into_body(), 256 * 1024)
                    .await
                    .unwrap_or_default();
                let response = provider_response(&path);
                recorded.lock().unwrap().push(ProviderCall {
                    method,
                    path,
                    query,
                    authorization,
                    body: String::from_utf8_lossy(&body).into_owned(),
                });
                response
            }
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self { base, calls, task }
    }

    fn calls(&self) -> Vec<ProviderCall> {
        self.calls.lock().unwrap().clone()
    }

    async fn wait_for_call(&self, path: &str, needle: &str) -> ProviderCall {
        let deadline = tokio::time::Instant::now() + PEER_TIMEOUT;
        loop {
            if let Some(call) = self
                .calls()
                .into_iter()
                .find(|call| call.path == path && call.body.contains(needle))
            {
                return call;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for {path} carrying {needle:?}; saw {:?}",
                self.calls()
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

impl Drop for ProviderMock {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Serves a native ingress router on an ephemeral loopback port.
struct IngressServer {
    address: SocketAddr,
    client: reqwest::Client,
    task: JoinHandle<()>,
}

impl IngressServer {
    async fn spawn(router: Router) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        Self {
            address,
            client: reqwest::Client::new(),
            task,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.address)
    }
}

impl Drop for IngressServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn read_response(response: reqwest::Response) -> (StatusCode, String) {
    let status = response.status();
    (status, response.text().await.unwrap_or_default())
}

fn assert_no_secret(text: &str, secrets: &[&str]) {
    for secret in secrets {
        assert!(!text.contains(secret), "secret value leaked into {text:?}");
    }
}

fn unix_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}

fn unix_secs() -> String {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        .to_string()
}

fn dingtalk_signature(timestamp: &str) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(DINGTALK_SECRET.as_bytes()).unwrap();
    mac.update(format!("{timestamp}\n{DINGTALK_SECRET}").as_bytes());
    base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes())
}

fn feishu_signature(timestamp: &str, nonce: &str, body: &str) -> String {
    hex::encode(Sha256::digest(
        format!("{timestamp}{nonce}{FEISHU_ENCRYPT_KEY}{body}").as_bytes(),
    ))
}

fn wecom_signature(timestamp: &str, nonce: &str, body: &str) -> String {
    let mut parts = [WECOM_CALLBACK_TOKEN, timestamp, nonce, body];
    parts.sort_unstable();
    hex::encode(sha1(parts.concat().as_bytes()))
}

/// RFC 3174 SHA-1, needed only to sign WeCom and Twilio test callbacks.
#[allow(clippy::many_single_char_names, clippy::needless_range_loop)]
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut state: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let bit_length = u64::try_from(data.len()).unwrap().wrapping_mul(8);
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_length.to_be_bytes());
    for block in message.as_chunks::<64>().0 {
        let mut words = [0_u32; 80];
        for (word, bytes) in words.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*bytes);
        }
        for index in 16..80 {
            words[index] =
                (words[index - 3] ^ words[index - 8] ^ words[index - 14] ^ words[index - 16])
                    .rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = state;
        for (index, word) in words.iter().enumerate() {
            let (f, k) = match index {
                0..=19 => ((b & c) | (!b & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let next = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(*word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = next;
        }
        for (slot, value) in state.iter_mut().zip([a, b, c, d, e]) {
            *slot = slot.wrapping_add(value);
        }
    }
    let mut digest = [0_u8; 20];
    for (bytes, value) in digest.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        *bytes = value.to_be_bytes();
    }
    digest
}

fn hmac_sha1(key: &[u8], message: &[u8]) -> [u8; 20] {
    let mut block = [0_u8; 64];
    if key.len() > block.len() {
        block[..20].copy_from_slice(&sha1(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut inner: Vec<u8> = block.iter().map(|byte| byte ^ 0x36).collect();
    inner.extend_from_slice(message);
    let mut outer: Vec<u8> = block.iter().map(|byte| byte ^ 0x5c).collect();
    outer.extend_from_slice(&sha1(&inner));
    sha1(&outer)
}

fn form_encode(value: &str) -> String {
    use std::fmt::Write as _;
    let mut encoded = String::new();
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'*' => {
                encoded.push(char::from(byte));
            }
            b' ' => encoded.push('+'),
            _ => {
                let _ = write!(encoded, "%{byte:02X}");
            }
        }
    }
    encoded
}

/// Twilio-style signed form callback: `(body, X-Twilio-Signature)`.
fn sms_callback(from: &str, text: &str) -> (String, String) {
    static NEXT_SID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let sid = format!(
        "SM{:032x}",
        NEXT_SID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    );
    let params = BTreeMap::from([
        ("Body", text),
        ("From", from),
        ("MessageSid", sid.as_str()),
        ("To", SMS_NUMBER),
    ]);
    let mut canonical = SMS_WEBHOOK_URL.to_owned();
    for (key, value) in &params {
        canonical.push_str(key);
        canonical.push_str(value);
    }
    let signature = base64::engine::general_purpose::STANDARD
        .encode(hmac_sha1(SMS_AUTH_TOKEN.as_bytes(), canonical.as_bytes()));
    let body = params
        .iter()
        .map(|(key, value)| format!("{key}={}", form_encode(value)))
        .collect::<Vec<_>>()
        .join("&");
    (body, signature)
}

fn dingtalk_body(sender: &str, text: &str) -> String {
    json!({
        "msgtype": "text",
        "conversationId": "cid-native-loop",
        "senderStaffId": sender,
        "text": { "content": text },
    })
    .to_string()
}

fn feishu_body(text: &str) -> String {
    json!({
        "schema": "2.0",
        "header": {
            "event_id": "ev-native-loop-1",
            "event_type": "im.message.receive_v1",
            "token": FEISHU_VERIFY_TOKEN,
            "app_id": FEISHU_APP_ID,
            "create_time": unix_millis().to_string(),
        },
        "event": {
            "sender": { "sender_id": { "open_id": "ou_sender_1" } },
            "message": {
                "message_id": "om_native_loop_1",
                "chat_id": "oc_native_loop_chat",
                "chat_type": "group",
                "message_type": "text",
                "content": json!({ "text": text }).to_string(),
            },
        },
    })
    .to_string()
}

fn wecom_body(text: &str) -> String {
    json!({
        "ToUserName": WECOM_CORP_ID,
        "FromUserName": "alice",
        "MsgType": "text",
        "Content": text,
        "AgentID": 1_000_002,
    })
    .to_string()
}

fn email_body(text: &str) -> String {
    json!({
        "from": "alice@example.org",
        "to": EMAIL_FROM,
        "subject": "Status",
        "text": text,
        "message_id": "<native-loop-1@example.org>",
    })
    .to_string()
}

fn dingtalk_config(base: &str) -> DingTalkConfig {
    DingTalkConfig::new_with_private_access(base, DINGTALK_ACCESS_TOKEN, DINGTALK_SECRET, true)
        .unwrap()
}

fn push_config(base: &str) -> NativeLoopConfig {
    NativeLoopConfig::new()
        .with_dingtalk(dingtalk_config(base))
        .unwrap()
        .with_feishu(
            FeishuConfig::new_with_private_access(
                base,
                FEISHU_APP_ID,
                FEISHU_APP_SECRET,
                FEISHU_VERIFY_TOKEN,
                FEISHU_ENCRYPT_KEY,
                true,
            )
            .unwrap(),
        )
        .unwrap()
        .with_wecom(
            WecomConfig::new_with_private_access(
                base,
                WECOM_CORP_ID,
                WECOM_SECRET,
                WECOM_AGENT_ID,
                WECOM_CALLBACK_TOKEN,
                true,
            )
            .unwrap(),
        )
        .unwrap()
        .with_sms(
            SmsConfig::new_with_private_access(
                base,
                SMS_ACCOUNT_SID,
                SMS_AUTH_TOKEN,
                SMS_NUMBER,
                true,
            )
            .unwrap()
            .with_webhook_url(SMS_WEBHOOK_URL)
            .unwrap(),
        )
        .unwrap()
        .with_email(
            EmailConfig::new_with_private_access(
                base,
                EMAIL_FROM,
                EMAIL_API_KEY,
                EMAIL_WEBHOOK_TOKEN,
                true,
            )
            .unwrap(),
            true,
        )
        .unwrap()
}

type IrcLines = Lines<BufReader<OwnedReadHalf>>;

async fn read_irc_until(lines: &mut IrcLines, done: impl Fn(&[String]) -> bool) -> Vec<String> {
    let deadline = tokio::time::Instant::now() + PEER_TIMEOUT;
    let mut seen = Vec::new();
    while !done(&seen) {
        let Ok(next) = tokio::time::timeout_at(deadline, lines.next_line()).await else {
            panic!("timed out waiting for IRC client lines; saw {seen:?}");
        };
        seen.push(next.unwrap().expect("IRC client closed the connection"));
    }
    seen
}

fn irc_config() -> IrcConfig {
    IrcConfig::new(
        "https://irc-relay.example.invalid",
        "hermes",
        "#hermes",
        IRC_RELAY_SECRET,
    )
    .unwrap()
}

/// Plays an IRC server that refuses SASL PLAIN with numeric 904.
async fn reject_sasl(listener: &TcpListener) -> Vec<String> {
    let (stream, _) = tokio::time::timeout(PEER_TIMEOUT, listener.accept())
        .await
        .unwrap()
        .unwrap();
    let (read, mut write) = stream.into_split();
    let mut lines = BufReader::new(read).lines();
    let mut exchanged = read_irc_until(&mut lines, |got| {
        any_line(got, |line| line.starts_with("USER "))
    })
    .await;
    write
        .write_all(b":irc.example.invalid CAP * LS :multi-prefix sasl\r\n")
        .await
        .unwrap();
    exchanged.extend(
        read_irc_until(&mut lines, |got| {
            any_line(got, |line| line == "CAP REQ :sasl")
        })
        .await,
    );
    write
        .write_all(b":irc.example.invalid CAP hermes ACK :sasl\r\n")
        .await
        .unwrap();
    exchanged.extend(
        read_irc_until(&mut lines, |got| {
            any_line(got, |line| line == "AUTHENTICATE PLAIN")
        })
        .await,
    );
    write.write_all(b"AUTHENTICATE +\r\n").await.unwrap();
    exchanged.extend(
        read_irc_until(&mut lines, |got| {
            any_line(got, |line| {
                line.starts_with("AUTHENTICATE ") && line != "AUTHENTICATE PLAIN"
            })
        })
        .await,
    );
    write
        .write_all(b":irc.example.invalid 904 hermes :SASL authentication failed\r\n")
        .await
        .unwrap();
    exchanged
}

fn any_line(lines: &[String], predicate: impl Fn(&str) -> bool) -> bool {
    lines.iter().any(|line| predicate(line))
}

fn simplex_direct_event(contact_id: &str, text: &str) -> String {
    json!({
        "resp": {
            "type": "newChatItem",
            "chatItem": {
                "chatInfo": {
                    "type": "direct",
                    "contact": { "contactId": contact_id },
                },
                "chatDir": { "type": "directRcv" },
                "content": {
                    "type": "rcvMsgContent",
                    "msgContent": { "text": text },
                },
            },
        },
    })
    .to_string()
}

fn secret_scope(entries: &[(&str, &str)]) -> SecretScope {
    let mut scope = SecretScope::in_memory();
    for (key, value) in entries {
        scope.set(key, *value).unwrap();
    }
    scope
}

fn full_secret_entries() -> Vec<(&'static str, &'static str)> {
    vec![
        ("DINGTALK_ACCESS_TOKEN", DINGTALK_ACCESS_TOKEN),
        ("DINGTALK_SIGNING_SECRET", DINGTALK_SECRET),
        ("FEISHU_APP_ID", FEISHU_APP_ID),
        ("FEISHU_APP_SECRET", FEISHU_APP_SECRET),
        ("FEISHU_VERIFICATION_TOKEN", FEISHU_VERIFY_TOKEN),
        ("FEISHU_ENCRYPT_KEY", FEISHU_ENCRYPT_KEY),
        ("WECOM_CORP_ID", WECOM_CORP_ID),
        ("WECOM_SECRET", WECOM_SECRET),
        ("WECOM_AGENT_ID", WECOM_AGENT_ID),
        ("WECOM_CALLBACK_TOKEN", WECOM_CALLBACK_TOKEN),
        ("TWILIO_ACCOUNT_SID", SMS_ACCOUNT_SID),
        ("TWILIO_AUTH_TOKEN", SMS_AUTH_TOKEN),
        ("TWILIO_PHONE_NUMBER", SMS_NUMBER),
        ("SMS_WEBHOOK_URL", SMS_WEBHOOK_URL),
        ("EMAIL_API_BASE", "https://mail-gateway.example.org"),
        ("EMAIL_API_KEY", EMAIL_API_KEY),
        ("EMAIL_FROM_ADDRESS", EMAIL_FROM),
        ("EMAIL_WEBHOOK_TOKEN", EMAIL_WEBHOOK_TOKEN),
        ("EMAIL_TRUST_FROM_HEADER", "true"),
        ("IRC_SERVER", "irc.example.org"),
        ("IRC_PORT", "6697"),
        ("IRC_NICK", "hermes"),
        ("IRC_CHANNEL", "#hermes"),
        ("IRC_SASL_PASSWORD", IRC_SASL_PASSWORD),
        ("SIMPLEX_WS_URL", "ws://127.0.0.1:5225"),
    ]
}

fn free_loopback_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

struct GatewayHarness {
    _directory: TempDir,
    state: Arc<GatewayState>,
    agent: Arc<AIAgent>,
    client: reqwest::Client,
}

impl GatewayHarness {
    fn new(scripted_reply: &str) -> Self {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        std::fs::create_dir_all(home.root()).unwrap();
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
                vec![scripted_reply.to_owned()],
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
            pairing: pairing_gate(),
            bearer_token: Some(zeroize::Zeroizing::new(GATEWAY_BEARER.to_owned())),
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
                port: free_loopback_port(),
                ..GatewayConfig::default()
            },
        });
        Self {
            _directory: directory,
            state,
            agent,
            client: reqwest::Client::new(),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.state.config.port)
    }

    fn handler(&self) -> Arc<GatewayNativeTurnHandler> {
        Arc::new(GatewayNativeTurnHandler::new(
            Arc::clone(&self.agent),
            Arc::clone(&self.state.controls),
            Arc::new(GatewayApprovalBroker::new()),
        ))
    }

    async fn wait_until_serving(&self) {
        for _ in 0..250 {
            let response = self
                .client
                .get(self.url("/api/platforms"))
                .bearer_auth(GATEWAY_BEARER)
                .send()
                .await;
            if response.is_ok_and(|response| response.status() == StatusCode::OK) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("gateway did not start serving on loopback");
    }
}

#[test]
fn sha1_helper_matches_the_rfc_3174_vectors() {
    assert_eq!(
        hex::encode(sha1(b"abc")),
        "a9993e364706816aba3e25717850c26c9cd0d89d"
    );
    assert_eq!(
        hex::encode(sha1(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
    );
    assert_eq!(
        hex::encode(hmac_sha1(
            b"key",
            b"The quick brown fox jumps over the lazy dog"
        )),
        "de7c9b85b8b78aa6bc8a7a36f70a90701c9db4d9"
    );
}

#[tokio::test]
async fn push_loops_round_trip_signed_callbacks_and_stop_on_signal() {
    let provider = ProviderMock::spawn().await;
    let handler = Arc::new(EchoHandler::default());
    let pairing = pairing_gate();
    let supervisor = NativeLoopSupervisor::new(
        push_config(&provider.base),
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(
            &pairing,
            &[
                "dingtalk:staff-1",
                "feishu:ou_sender_1",
                "wecom:alice",
                "sms:+15552223333",
                "email:alice@example.org",
            ],
        ),
    );
    assert_eq!(
        supervisor.platforms(),
        &[
            NativeLoopPlatform::DingTalk,
            NativeLoopPlatform::Feishu,
            NativeLoopPlatform::Wecom,
            NativeLoopPlatform::Sms,
            NativeLoopPlatform::Email,
        ]
    );
    let ingress = IngressServer::spawn(supervisor.ingress_router().expect("push ingress")).await;
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));

    let body = dingtalk_body("staff-1", "hello dingtalk");
    let timestamp = unix_millis().to_string();
    let signature = dingtalk_signature(&timestamp);
    let dingtalk = || {
        ingress
            .client
            .post(ingress.url("/native/webhooks/dingtalk"))
            .header("timestamp", &timestamp)
            .header("sign", &signature)
            .header("content-type", "application/json")
            .body(body.clone())
    };
    let (status, text) = read_response(dingtalk().send().await.unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 1 })
    );
    let sent = provider
        .wait_for_call("/robot/send", "echo: hello dingtalk")
        .await;
    assert_eq!(sent.method, "POST");
    assert!(sent.query.contains("sign="), "{}", sent.query);
    let (status, _) = read_response(dingtalk().send().await.unwrap()).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "replayed callback");

    let body = feishu_body("hello feishu");
    let timestamp = unix_secs();
    let nonce = "feishu-loopback-nonce";
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/feishu"))
        .header("x-lark-request-timestamp", &timestamp)
        .header("x-lark-request-nonce", nonce)
        .header(
            "x-lark-signature",
            feishu_signature(&timestamp, nonce, &body),
        )
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let sent = provider
        .wait_for_call("/open-apis/im/v1/messages", "echo: hello feishu")
        .await;
    assert_eq!(
        sent.authorization.as_deref(),
        Some(format!("Bearer {FEISHU_TENANT_TOKEN}").as_str())
    );
    assert!(
        sent.query.contains("receive_id_type=chat_id"),
        "{}",
        sent.query
    );
    assert!(sent.body.contains("oc_native_loop_chat"), "{}", sent.body);

    let body = wecom_body("hello wecom");
    let timestamp = unix_secs();
    let nonce = "wecomnonce1";
    let wecom_url = ingress.url(&format!(
        "/native/webhooks/wecom?timestamp={timestamp}&nonce={nonce}&msg_signature={}",
        wecom_signature(&timestamp, nonce, &body)
    ));
    let wecom = || {
        ingress
            .client
            .post(&wecom_url)
            .header("content-type", "application/json")
            .body(body.clone())
    };
    let (status, text) = read_response(wecom().send().await.unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let sent = provider
        .wait_for_call("/cgi-bin/message/send", "echo: hello wecom")
        .await;
    assert!(
        sent.query
            .contains(&format!("access_token={WECOM_ACCESS_TOKEN}")),
        "{}",
        sent.query
    );
    assert!(sent.body.contains("alice"), "{}", sent.body);
    let (status, _) = read_response(wecom().send().await.unwrap()).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "replayed callback");

    let (body, signature) = sms_callback("+15552223333", "hello sms");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/sms"))
        .header("X-Twilio-Signature", signature)
        .header("content-type", "application/x-www-form-urlencoded")
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("application/xml")
    );
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(text, "<Response></Response>");
    let sent = provider
        .wait_for_call(
            &format!("/2010-04-01/Accounts/{SMS_ACCOUNT_SID}/Messages.json"),
            "Body=echo%3A+hello+sms",
        )
        .await;
    assert!(sent.body.contains("To=%2B15552223333"), "{}", sent.body);

    let (body, signature) = sms_callback("+15559990000", "drop me");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/sms"))
        .header("X-Twilio-Signature", signature)
        .header("content-type", "application/x-www-form-urlencoded")
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/email"))
        .bearer_auth(EMAIL_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(email_body("status please"))
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let sent = provider
        .wait_for_call("/v1/messages", "echo: status please")
        .await;
    assert_eq!(
        sent.authorization.as_deref(),
        Some(format!("Bearer {EMAIL_API_KEY}").as_str())
    );
    let email: Value = serde_json::from_str(&sent.body).unwrap();
    assert_eq!(email["to"], "alice@example.org");
    assert_eq!(email["from"], EMAIL_FROM);
    assert_eq!(email["subject"], "Re: Status");
    assert_eq!(email["in_reply_to"], "<native-loop-1@example.org>");

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("native loops stop on the shutdown signal")
        .unwrap()
        .unwrap();

    assert_eq!(
        handler.sorted_texts(),
        [
            "hello dingtalk",
            "hello feishu",
            "hello sms",
            "hello wecom",
            "status please",
        ]
    );
    let turns = handler.turns();
    let chat_type = |platform: NativeLoopPlatform| {
        turns
            .iter()
            .find(|turn| turn.platform == platform)
            .map(|turn| turn.chat_type)
    };
    assert_eq!(chat_type(NativeLoopPlatform::DingTalk), Some("group"));
    assert_eq!(chat_type(NativeLoopPlatform::Feishu), Some("group"));
    assert_eq!(chat_type(NativeLoopPlatform::Sms), Some("dm"));
    assert_eq!(chat_type(NativeLoopPlatform::Email), Some("dm"));
    let mut sessions: Vec<&str> = turns.iter().map(|turn| turn.session_id.as_str()).collect();
    sessions.sort_unstable();
    sessions.dedup();
    assert_eq!(sessions.len(), turns.len());
    let calls = provider.calls();
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.body.contains("15559990000") || call.body.contains("drop me"))
            .count(),
        0
    );
    for call in &calls {
        assert_no_secret(
            &call.body,
            &[DINGTALK_SECRET, FEISHU_ENCRYPT_KEY, SMS_AUTH_TOKEN],
        );
    }

    let timestamp = unix_millis().to_string();
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/dingtalk"))
        .header("timestamp", &timestamp)
        .header("sign", dingtalk_signature(&timestamp))
        .header("content-type", "application/json")
        .body(dingtalk_body("staff-1", "after shutdown"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn push_ingress_rejects_forged_callbacks_without_leaking_secrets() {
    let provider = ProviderMock::spawn().await;
    let handler = Arc::new(EchoHandler::default());
    let pairing = pairing_gate();
    let supervisor = NativeLoopSupervisor::new(
        push_config(&provider.base),
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(
            &pairing,
            &[
                "dingtalk:staff-1",
                "feishu:ou_sender_1",
                "wecom:alice",
                "sms:+15552223333",
                "email:alice@example.org",
            ],
        ),
    );
    let ingress = IngressServer::spawn(supervisor.ingress_router().expect("push ingress")).await;
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));
    let mut rejected = Vec::new();

    let timestamp = unix_millis().to_string();
    let forged = ingress
        .client
        .post(ingress.url("/native/webhooks/dingtalk"))
        .header("timestamp", &timestamp)
        .header("sign", "Zm9yZ2VkLXNpZ25hdHVyZQ==")
        .body(dingtalk_body("staff-1", "forged"));
    rejected.push((
        "dingtalk forged",
        StatusCode::UNAUTHORIZED,
        forged.send().await.unwrap(),
    ));
    let stale = (unix_millis() - 3_660_000).to_string();
    let replayed = ingress
        .client
        .post(ingress.url("/native/webhooks/dingtalk"))
        .header("timestamp", &stale)
        .header("sign", dingtalk_signature(&stale))
        .body(dingtalk_body("staff-1", "stale"));
    rejected.push((
        "dingtalk stale",
        StatusCode::UNAUTHORIZED,
        replayed.send().await.unwrap(),
    ));
    let timestamp = unix_millis().to_string();
    let malformed = ingress
        .client
        .post(ingress.url("/native/webhooks/dingtalk"))
        .header("timestamp", &timestamp)
        .header("sign", dingtalk_signature(&timestamp))
        .body("{not json");
    rejected.push((
        "dingtalk malformed",
        StatusCode::BAD_REQUEST,
        malformed.send().await.unwrap(),
    ));

    let body = feishu_body("forged");
    let timestamp = unix_secs();
    let forged = ingress
        .client
        .post(ingress.url("/native/webhooks/feishu"))
        .header("x-lark-request-timestamp", &timestamp)
        .header("x-lark-request-nonce", "nonce")
        .header(
            "x-lark-signature",
            feishu_signature(&timestamp, "other", &body),
        )
        .body(body);
    rejected.push((
        "feishu forged",
        StatusCode::UNAUTHORIZED,
        forged.send().await.unwrap(),
    ));
    let wrong_token = ingress
        .client
        .post(ingress.url("/native/webhooks/feishu"))
        .body(
            json!({
                "type": "url_verification",
                "token": "not-the-verification-token",
                "challenge": "challenge-native-loop",
            })
            .to_string(),
        );
    rejected.push((
        "feishu url verification",
        StatusCode::UNAUTHORIZED,
        wrong_token.send().await.unwrap(),
    ));

    let body = wecom_body("forged");
    let timestamp = unix_secs();
    let forged = ingress
        .client
        .post(ingress.url(&format!(
            "/native/webhooks/wecom?timestamp={timestamp}&nonce=n1&msg_signature={}",
            wecom_signature(&timestamp, "n2", &body)
        )))
        .body(body);
    rejected.push((
        "wecom forged",
        StatusCode::UNAUTHORIZED,
        forged.send().await.unwrap(),
    ));

    let (body, _) = sms_callback("+15552223333", "forged");
    let (_, other_signature) = sms_callback("+15552223333", "different");
    let forged = ingress
        .client
        .post(ingress.url("/native/webhooks/sms"))
        .header("X-Twilio-Signature", other_signature)
        .header("content-type", "application/x-www-form-urlencoded")
        .body(body);
    rejected.push((
        "sms forged",
        StatusCode::UNAUTHORIZED,
        forged.send().await.unwrap(),
    ));

    let missing = ingress
        .client
        .post(ingress.url("/native/webhooks/email"))
        .header("content-type", "application/json")
        .body(email_body("forged"));
    rejected.push((
        "email without bearer",
        StatusCode::UNAUTHORIZED,
        missing.send().await.unwrap(),
    ));
    let wrong = ingress
        .client
        .post(ingress.url("/native/webhooks/email"))
        .bearer_auth("not-the-webhook-token")
        .header("content-type", "application/json")
        .body(email_body("forged"));
    rejected.push((
        "email wrong bearer",
        StatusCode::UNAUTHORIZED,
        wrong.send().await.unwrap(),
    ));

    for slug in ["irc", "simplex", "telegram", "unknown"] {
        let unmounted = ingress
            .client
            .post(ingress.url(&format!("/native/webhooks/{slug}")))
            .body("{}");
        rejected.push((
            "unmounted platform",
            StatusCode::NOT_FOUND,
            unmounted.send().await.unwrap(),
        ));
    }
    for (case, expected, response) in rejected {
        assert_eq!(
            response
                .headers()
                .get("x-content-type-options")
                .map(HeaderValue::as_bytes),
            Some(b"nosniff".as_slice()),
            "{case}"
        );
        let (status, text) = read_response(response).await;
        assert_eq!(status, expected, "{case}: {text}");
        assert_no_secret(&text, &PUSH_SECRETS);
    }

    let verification = ingress
        .client
        .post(ingress.url("/native/webhooks/feishu"))
        .body(
            json!({
                "type": "url_verification",
                "token": FEISHU_VERIFY_TOKEN,
                "challenge": "challenge-native-loop",
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(verification).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "challenge": "challenge-native-loop" })
    );

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("native loops stop on the shutdown signal")
        .unwrap()
        .unwrap();
    assert_eq!(handler.turns().len(), 0);
    assert_eq!(provider.calls().len(), 0);
}

#[tokio::test]
async fn pairing_code_admits_a_new_native_sender() {
    let provider = ProviderMock::spawn().await;
    let handler = Arc::new(EchoHandler::default());
    let pairing = pairing_gate();
    let config = NativeLoopConfig::new()
        .with_sms(
            SmsConfig::new_with_private_access(
                &provider.base,
                SMS_ACCOUNT_SID,
                SMS_AUTH_TOKEN,
                SMS_NUMBER,
                true,
            )
            .unwrap()
            .with_webhook_url(SMS_WEBHOOK_URL)
            .unwrap(),
        )
        .unwrap();
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing, &[]),
    );
    let ingress = IngressServer::spawn(supervisor.ingress_router().expect("sms ingress")).await;
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));
    let messages_path = format!("/2010-04-01/Accounts/{SMS_ACCOUNT_SID}/Messages.json");
    let send = |text: &str| {
        let (body, signature) = sms_callback("+15553334444", text);
        ingress
            .client
            .post(ingress.url("/native/webhooks/sms"))
            .header("X-Twilio-Signature", signature)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(body)
            .send()
    };

    let code = pairing.lock().unwrap().issue_code().unwrap();
    assert_eq!(
        send("/pair 000000-wrong").await.unwrap().status(),
        StatusCode::OK
    );
    provider
        .wait_for_call(&messages_path, "Body=Pairing+failed")
        .await;
    assert_eq!(
        send(&format!("/pair {code}")).await.unwrap().status(),
        StatusCode::OK
    );
    provider
        .wait_for_call(&messages_path, "Body=Pairing+complete")
        .await;
    assert!(pairing.lock().unwrap().is_authorized("sms", "+15553334444"));
    assert_eq!(
        send("hello after pairing").await.unwrap().status(),
        StatusCode::OK
    );
    provider
        .wait_for_call(&messages_path, "Body=echo%3A+hello+after+pairing")
        .await;

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("native loops stop on the shutdown signal")
        .unwrap()
        .unwrap();
    assert_eq!(handler.sorted_texts(), ["hello after pairing"]);
}

#[tokio::test]
async fn irc_loop_answers_privmsg_over_loopback_and_quits_on_signal() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let irc = irc_config()
        .with_server_password(IRC_SERVER_PASSWORD)
        .unwrap();
    let config =
        NativeLoopConfig::new().with_irc(IrcLoopConfig::new(irc, "127.0.0.1", port).unwrap());
    let handler = Arc::new(EchoHandler::default());
    let pairing = pairing_gate();
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing, &["irc:alice"]),
    );
    assert_eq!(supervisor.platforms(), &[NativeLoopPlatform::Irc]);
    assert!(supervisor.ingress_router().is_none());
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));

    let (stream, _) = tokio::time::timeout(PEER_TIMEOUT, listener.accept())
        .await
        .unwrap()
        .unwrap();
    let (read, mut write) = stream.into_split();
    let mut lines = BufReader::new(read).lines();
    let registration = read_irc_until(&mut lines, |got| {
        any_line(got, |line| line.starts_with("JOIN "))
    })
    .await;
    assert_eq!(
        registration,
        [
            format!("PASS :{IRC_SERVER_PASSWORD}"),
            "NICK hermes".to_owned(),
            "USER hermes 0 * :IRC relay".to_owned(),
            "JOIN #hermes".to_owned(),
        ]
    );

    write
        .write_all(
            concat!(
                ":irc.example.invalid 001 hermes :Welcome\r\n",
                "PING :loopback-token\r\n",
                ":mallory!m@example.invalid PRIVMSG #hermes :drop me\r\n",
                ":hermes!h@example.invalid PRIVMSG #hermes :own echo\r\n",
                ":alice!a@example.invalid PRIVMSG #hermes :hello irc\r\n",
                ":alice!a@example.invalid PRIVMSG hermes :hello direct\r\n",
            )
            .as_bytes(),
        )
        .await
        .unwrap();
    let expected = [
        "PONG :loopback-token",
        "PRIVMSG #hermes :echo: hello irc",
        "PRIVMSG alice :echo: hello direct",
    ];
    let replies = read_irc_until(&mut lines, |got| {
        expected
            .iter()
            .all(|wanted| any_line(got, |line| line == *wanted))
    })
    .await;
    assert_eq!(replies.len(), expected.len(), "{replies:?}");

    stop.send(true).unwrap();
    let closing = read_irc_until(&mut lines, |got| {
        any_line(got, |line| line.starts_with("QUIT"))
    })
    .await;
    assert_eq!(closing, ["QUIT :Hermes gateway shutting down"]);
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("IRC loop stops on the shutdown signal")
        .unwrap()
        .unwrap();

    assert_eq!(handler.sorted_texts(), ["hello direct", "hello irc"]);
    let turns = handler.turns();
    let channel = turns.iter().find(|turn| turn.text == "hello irc").unwrap();
    let direct = turns
        .iter()
        .find(|turn| turn.text == "hello direct")
        .unwrap();
    assert_eq!(
        (channel.channel_id.as_str(), channel.chat_type),
        ("#hermes", "group")
    );
    assert_eq!(
        (direct.channel_id.as_str(), direct.chat_type),
        ("alice", "dm")
    );
    assert_ne!(channel.session_id, direct.session_id);
}

#[tokio::test]
async fn irc_sasl_rejection_fails_closed_without_leaking_the_password() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let irc = irc_config().with_sasl_password(IRC_SASL_PASSWORD).unwrap();
    let config =
        NativeLoopConfig::new().with_irc(IrcLoopConfig::new(irc, "127.0.0.1", port).unwrap());
    let handler = Arc::new(EchoHandler::default());
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing_gate(), &["irc:alice"]),
    );
    let (_stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));

    let exchanged = reject_sasl(&listener).await;
    assert_eq!(exchanged.first().map(String::as_str), Some("CAP LS 302"));
    let error = tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("a terminal SASL refusal stops the loop")
        .unwrap()
        .expect_err("SASL refusal must fail closed");
    assert!(matches!(error, HermesError::Protocol(_)), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("IRC"), "{message}");
    let payload = exchanged
        .last()
        .unwrap()
        .trim_start_matches("AUTHENTICATE ");
    assert_no_secret(&message, &[IRC_SASL_PASSWORD, payload]);
    assert_no_secret(&format!("{error:?}"), &[IRC_SASL_PASSWORD, payload]);
    assert_eq!(handler.turns().len(), 0);
}

#[tokio::test]
async fn simplex_loop_answers_direct_messages_and_closes_on_signal() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let config = NativeLoopConfig::new()
        .with_simplex(SimplexLoopConfig::new(format!("ws://{address}")).unwrap());
    let handler = Arc::new(EchoHandler::default());
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing_gate(), &["simplex:7"]),
    );
    assert_eq!(supervisor.platforms(), &[NativeLoopPlatform::Simplex]);
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));

    let (stream, _) = tokio::time::timeout(PEER_TIMEOUT, listener.accept())
        .await
        .unwrap()
        .unwrap();
    let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
    socket
        .send(Message::text(simplex_direct_event("9", "drop me")))
        .await
        .unwrap();
    socket
        .send(Message::text(simplex_direct_event("7", "hello simplex")))
        .await
        .unwrap();
    let command = loop {
        let frame = tokio::time::timeout(PEER_TIMEOUT, socket.next())
            .await
            .expect("SimpleX reply arrives")
            .expect("SimpleX client stays connected")
            .unwrap();
        if let Message::Text(text) = frame {
            break serde_json::from_str::<Value>(text.as_str()).unwrap();
        }
    };
    assert!(
        command["corrId"]
            .as_str()
            .is_some_and(|corr_id| corr_id.starts_with("hermes-")),
        "{command}"
    );
    let cmd = command["cmd"].as_str().unwrap();
    assert!(cmd.starts_with("/s @7 "), "{cmd}");
    assert!(cmd.ends_with("echo: hello simplex"), "{cmd}");

    stop.send(true).unwrap();
    let closing = tokio::time::timeout(PEER_TIMEOUT, socket.next())
        .await
        .expect("SimpleX client closes on shutdown");
    assert!(
        matches!(closing, None | Some(Ok(Message::Close(_)) | Err(_))),
        "{closing:?}"
    );
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("SimpleX loop stops on the shutdown signal")
        .unwrap()
        .unwrap();

    assert_eq!(handler.sorted_texts(), ["hello simplex"]);
    let turns = handler.turns();
    assert_eq!(turns[0].sender_id, "7");
    assert_eq!(turns[0].channel_id, "@7");
    assert_eq!(turns[0].chat_type, "dm");
}

#[test]
fn secret_scope_without_native_keys_mounts_no_loop() {
    let relay_only = secret_scope(&[
        ("EMAIL_WEBHOOK_TOKEN", EMAIL_WEBHOOK_TOKEN),
        ("TWILIO_ACCOUNT_SID", SMS_ACCOUNT_SID),
        ("TWILIO_AUTH_TOKEN", SMS_AUTH_TOKEN),
        ("TWILIO_PHONE_NUMBER", SMS_NUMBER),
        ("TELEGRAM_BOT_TOKEN", SECRET_SENTINEL),
    ]);
    let config = NativeLoopConfig::from_secret_scope(&relay_only).unwrap();
    assert_eq!(config.platforms().len(), 0);
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::new(EchoHandler::default()),
        sender_policy(&pairing_gate(), &[]),
    );
    assert_eq!(supervisor.platforms().len(), 0);
    assert!(supervisor.ingress_router().is_none());
}

#[test]
fn fully_configured_secret_scope_mounts_every_native_loop() {
    let scope = secret_scope(&full_secret_entries());
    let config = NativeLoopConfig::from_secret_scope(&scope).unwrap();
    assert_eq!(config.platforms(), NativeLoopPlatform::ALL);
    let debug = format!("{config:?}");
    let secrets: Vec<&str> = PUSH_SECRETS
        .iter()
        .copied()
        .chain([IRC_SASL_PASSWORD])
        .collect();
    assert_no_secret(&debug, &secrets);
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::new(EchoHandler::default()),
        sender_policy(&pairing_gate(), &[]),
    );
    assert_eq!(supervisor.platforms(), NativeLoopPlatform::ALL);
    assert!(supervisor.ingress_router().is_some());
    assert_no_secret(&format!("{supervisor:?}"), &secrets);
}

#[test]
fn partially_configured_native_loops_fail_closed_without_leaking_secrets() {
    type PartialConfigCase<'a> = (&'a [(&'a str, &'a str)], &'a str, &'a [&'a str]);
    let cases: [PartialConfigCase<'_>; 6] = [
        (
            &[("DINGTALK_ACCESS_TOKEN", SECRET_SENTINEL)],
            "DingTalk",
            &["DINGTALK_SIGNING_SECRET"],
        ),
        (
            &[("FEISHU_APP_SECRET", SECRET_SENTINEL)],
            "Feishu",
            &[
                "FEISHU_APP_ID",
                "FEISHU_VERIFICATION_TOKEN",
                "FEISHU_ENCRYPT_KEY",
            ],
        ),
        (
            &[
                ("WECOM_CORP_ID", WECOM_CORP_ID),
                ("WECOM_SECRET", SECRET_SENTINEL),
            ],
            "WeCom",
            &["WECOM_AGENT_ID", "WECOM_CALLBACK_TOKEN"],
        ),
        (
            &[
                ("SMS_WEBHOOK_URL", SMS_WEBHOOK_URL),
                ("TWILIO_AUTH_TOKEN", SECRET_SENTINEL),
            ],
            "SMS",
            &["TWILIO_ACCOUNT_SID", "TWILIO_PHONE_NUMBER"],
        ),
        (
            &[("EMAIL_API_KEY", SECRET_SENTINEL)],
            "Email",
            &[
                "EMAIL_API_BASE",
                "EMAIL_FROM_ADDRESS",
                "EMAIL_WEBHOOK_TOKEN",
            ],
        ),
        (
            &[
                ("IRC_SERVER", "irc.example.org"),
                ("IRC_SASL_PASSWORD", SECRET_SENTINEL),
            ],
            "IRC",
            &["IRC_NICK", "IRC_CHANNEL"],
        ),
    ];
    for (entries, display_name, missing) in cases {
        let error = NativeLoopConfig::from_secret_scope(&secret_scope(entries)).unwrap_err();
        assert!(matches!(error, HermesError::Config(_)), "{error:?}");
        let message = error.to_string();
        assert!(message.contains(display_name), "{message}");
        for key in missing {
            assert!(message.contains(key), "{message} should name {key}");
        }
        assert_no_secret(&message, &[SECRET_SENTINEL]);
        assert_no_secret(&format!("{error:?}"), &[SECRET_SENTINEL]);
    }
}

#[test]
fn invalid_native_loop_values_fail_closed_without_leaking_secrets() {
    let replace = |key: &str, value: &'static str| {
        full_secret_entries()
            .into_iter()
            .map(|(entry, current)| (entry, if entry == key { value } else { current }))
            .collect::<Vec<_>>()
    };
    let without = |key: &str| {
        full_secret_entries()
            .into_iter()
            .filter(|(entry, _)| *entry != key)
            .collect::<Vec<_>>()
    };
    let cases: Vec<(Vec<(&str, &str)>, &str)> = vec![
        (replace("TWILIO_ACCOUNT_SID", "not-an-account-sid"), "SMS"),
        (
            without("EMAIL_TRUST_FROM_HEADER"),
            "EMAIL_TRUST_FROM_HEADER",
        ),
        (
            replace("EMAIL_TRUST_FROM_HEADER", "no"),
            "EMAIL_TRUST_FROM_HEADER",
        ),
        (replace("EMAIL_API_BASE", "http://10.0.0.8"), "Email"),
        (replace("IRC_PORT", "0"), "IRC_PORT"),
        (replace("IRC_PORT", "70000"), "IRC_PORT"),
        (replace("IRC_CHANNEL", "no-channel-prefix"), "IRC"),
        (replace("SIMPLEX_WS_URL", "ws://10.0.0.5:5225"), "SimpleX"),
        (replace("SIMPLEX_WS_URL", "wss://127.0.0.1:5225"), "SimpleX"),
        (replace("SIMPLEX_WS_URL", "ws://127.0.0.1"), "SimpleX"),
        (replace("WECOM_AGENT_ID", "agent"), "WeCom"),
    ];
    let secrets: Vec<&str> = PUSH_SECRETS
        .iter()
        .copied()
        .chain([IRC_SASL_PASSWORD])
        .collect();
    for (entries, expected) in cases {
        let error = NativeLoopConfig::from_secret_scope(&secret_scope(&entries)).unwrap_err();
        assert!(matches!(error, HermesError::Config(_)), "{error:?}");
        let message = error.to_string();
        assert!(
            message.contains(expected),
            "{message} should mention {expected}"
        );
        assert_no_secret(&message, &secrets);
        assert_no_secret(&format!("{error:?}"), &secrets);
    }
}

#[tokio::test]
async fn gateway_mounts_native_loops_beside_the_api_and_stops_on_signal() {
    let provider = ProviderMock::spawn().await;
    let harness = GatewayHarness::new("Native loop agent reply");
    let config = NativeLoopConfig::new()
        .with_dingtalk(dingtalk_config(&provider.base))
        .unwrap();
    let supervisor = NativeLoopSupervisor::new(
        config,
        harness.handler(),
        sender_policy(&harness.state.pairing, &["dingtalk:staff-1"]),
    );
    let (stop, stop_receiver) = watch::channel(false);
    let server = tokio::spawn(serve_with_native_loops(
        Arc::clone(&harness.state),
        None,
        stop_receiver,
        None,
        supervisor,
    ));
    harness.wait_until_serving().await;

    let unauthenticated = harness
        .client
        .get(harness.url("/api/platforms"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);
    let (status, text) = read_response(
        harness
            .client
            .get(harness.url("/api/platforms"))
            .bearer_auth(GATEWAY_BEARER)
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let catalog: Value = serde_json::from_str(&text).unwrap();
    let platform = |slug: &str| {
        catalog["platforms"]
            .as_array()
            .unwrap()
            .iter()
            .find(|platform| platform["slug"] == slug)
            .cloned()
            .unwrap()
    };
    let dingtalk = platform("dingtalk");
    assert_eq!(dingtalk["native_loop_active"], true);
    assert_eq!(dingtalk["outbound_transport"], "native_loop");
    assert_eq!(dingtalk["outbound_transport_active"], true);
    assert_eq!(dingtalk["runtime_status"], "running");
    assert_eq!(dingtalk["transport_tier"], "native_gateway_loop");
    for slug in ["feishu", "wecom", "sms", "email", "irc", "simplex"] {
        let other = platform(slug);
        assert_eq!(other["native_loop_active"], false, "{slug}");
        assert_eq!(other["transport_tier"], "native_gateway_loop", "{slug}");
    }

    let timestamp = unix_millis().to_string();
    let (status, text) = read_response(
        harness
            .client
            .post(harness.url("/native/webhooks/dingtalk"))
            .header("timestamp", &timestamp)
            .header("sign", dingtalk_signature(&timestamp))
            .header("content-type", "application/json")
            .body(dingtalk_body("staff-1", "hello gateway"))
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let sent = provider
        .wait_for_call("/robot/send", "Native loop agent reply")
        .await;
    assert!(sent.body.contains("cid-native-loop"), "{}", sent.body);

    let (status, _) = read_response(
        harness
            .client
            .post(harness.url("/native/webhooks/wecom"))
            .body("{}")
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, server)
        .await
        .expect("gateway and native loops stop on the shutdown signal")
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn gateway_stops_when_a_native_loop_fails_terminally() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let irc = irc_config().with_sasl_password(IRC_SASL_PASSWORD).unwrap();
    let config =
        NativeLoopConfig::new().with_irc(IrcLoopConfig::new(irc, "127.0.0.1", port).unwrap());
    let harness = GatewayHarness::new("unused");
    let supervisor = NativeLoopSupervisor::new(
        config,
        harness.handler(),
        sender_policy(&harness.state.pairing, &[]),
    );
    let (_stop, stop_receiver) = watch::channel(false);
    let server = tokio::spawn(serve_with_native_loops(
        Arc::clone(&harness.state),
        None,
        stop_receiver,
        None,
        supervisor,
    ));
    let exchanged = reject_sasl(&listener).await;
    let error = tokio::time::timeout(STOP_TIMEOUT, server)
        .await
        .expect("a failed native loop stops the gateway")
        .unwrap()
        .expect_err("the gateway reports the failed loop");
    let message = error.to_string();
    assert!(message.contains("IRC"), "{message}");
    let payload = exchanged
        .last()
        .unwrap()
        .trim_start_matches("AUTHENTICATE ");
    assert_no_secret(&message, &[IRC_SASL_PASSWORD, payload]);
    assert!(
        harness
            .client
            .get(harness.url("/api/platforms"))
            .bearer_auth(GATEWAY_BEARER)
            .send()
            .await
            .is_err(),
        "the gateway listener closed with the failed loop"
    );
}
