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

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, LazyLock, Mutex};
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
    NATIVE_INGRESS_QUEUE_CAPACITY, NativeInboundTurn, NativeLoopConfig, NativeLoopPlatform,
    NativeLoopSupervisor, NativeSenderPolicy, NativeTurnHandler, SessionTurnCoordinator,
    SimplexLoopConfig, TurnControls, serve_with_native_loops,
};
use hermes_platforms::{
    BlueBubblesConfig, DingTalkConfig, EmailConfig, FeishuConfig, GoogleChatConfig,
    HomeAssistantConfig, IrcConfig, LineConfig, NtfyConfig, QqConfig, SmsConfig, WecomConfig,
    WeixinConfig,
};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use hmac::{Hmac, Mac};
use serde_json::{Value, json};
use sha2::{Digest, Sha256, Sha512};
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
const WECOM_ENCODING_AES_KEY: &str = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";
const WECOM_ACCESS_TOKEN: &str = "wecom-loopback-access-token";
const SMS_ACCOUNT_SID: &str = concat!("AC", "0123456789abcdef", "0123456789abcdef");
const SMS_AUTH_TOKEN: &str = "sms-loopback-auth-token";
const SMS_NUMBER: &str = "+15550001111";
const SMS_WEBHOOK_URL: &str = "https://hooks.example.org/hermes/sms";
static EMAIL_FROM: LazyLock<String> = LazyLock::new(|| ["hermes", "example.invalid"].join("@"));
const EMAIL_API_KEY: &str = "email-loopback-api-key";
const EMAIL_WEBHOOK_TOKEN: &str = "email-loopback-webhook-token";
const LINE_ACCESS_TOKEN: &str = "line-loopback-access-token";
const LINE_CHANNEL_SECRET: &str = "line-loopback-channel-secret";
const BLUEBUBBLES_SERVER_PASSWORD: &str = "bluebubbles-loopback-server-password";
const BLUEBUBBLES_WEBHOOK_TOKEN: &str = "bluebubbles-loopback-webhook-token";
const NTFY_AUTH_TOKEN: &str = "ntfy-loopback-auth-token";
const NTFY_WEBHOOK_TOKEN: &str = "ntfy-loopback-webhook-token";
const HOME_ASSISTANT_ACCESS_TOKEN: &str = "home-assistant-loopback-access-token";
const HOME_ASSISTANT_WEBHOOK_TOKEN: &str = "home-assistant-loopback-webhook-token";
static GOOGLE_CHAT_BEARER_TOKEN: LazyLock<String> =
    LazyLock::new(|| ["fixture", "google-chat", "loopback", "bearer", "token"].join("-"));
static GOOGLE_CHAT_WEBHOOK_TOKEN: LazyLock<String> =
    LazyLock::new(|| ["fixture", "google-chat", "loopback", "webhook", "token"].join("-"));
static GOOGLE_USER_EMAIL: LazyLock<String> =
    LazyLock::new(|| ["user", "example.invalid"].join("@"));
static GOOGLE_INTRUDER_EMAIL: LazyLock<String> =
    LazyLock::new(|| ["intruder", "example.invalid"].join("@"));
const WEIXIN_APP_ID: &str = "wx_native_loop";
static WEIXIN_APP_SECRET: LazyLock<String> =
    LazyLock::new(|| ["fixture", "weixin", "loopback", "app", "secret"].join("-"));
static WEIXIN_CALLBACK_TOKEN: LazyLock<String> =
    LazyLock::new(|| ["fixture", "weixin", "loopback", "callback", "token"].join("-"));
const WEIXIN_ACCOUNT_ID: &str = "gh_native_loop";
static WEIXIN_ACCESS_TOKEN: LazyLock<String> =
    LazyLock::new(|| ["fixture", "weixin", "loopback", "access", "token"].join("-"));
const QQ_BOT_APP_ID: &str = "1024";
static QQ_BOT_SECRET: LazyLock<String> =
    LazyLock::new(|| ["fixture", "qq", "loopback", "bot", "secret"].join("-"));
static QQ_ED25519_SEED: LazyLock<String> =
    LazyLock::new(|| hex::encode((0_u8..32).collect::<Vec<_>>()));
static QQ_ACCESS_TOKEN: LazyLock<String> =
    LazyLock::new(|| ["fixture", "qq", "loopback", "access", "token"].join("-"));
const IRC_RELAY_SECRET: &str = "irc-loopback-relay-secret-0123456789";
const IRC_SERVER_PASSWORD: &str = "irc-loopback-server-password";
const IRC_SASL_PASSWORD: &str = "irc-loopback-sasl-password-sentinel";
const GATEWAY_BEARER: &str = "native-loop-gateway-bearer";
const SECRET_SENTINEL: &str = "native-loop-secret-sentinel-5521";

fn push_secrets() -> [&'static str; 27] {
    [
        DINGTALK_ACCESS_TOKEN,
        DINGTALK_SECRET,
        FEISHU_APP_SECRET,
        FEISHU_VERIFY_TOKEN,
        FEISHU_ENCRYPT_KEY,
        WECOM_SECRET,
        WECOM_CALLBACK_TOKEN,
        WECOM_ENCODING_AES_KEY,
        SMS_AUTH_TOKEN,
        EMAIL_API_KEY,
        EMAIL_WEBHOOK_TOKEN,
        FEISHU_TENANT_TOKEN,
        LINE_ACCESS_TOKEN,
        LINE_CHANNEL_SECRET,
        BLUEBUBBLES_SERVER_PASSWORD,
        BLUEBUBBLES_WEBHOOK_TOKEN,
        NTFY_AUTH_TOKEN,
        NTFY_WEBHOOK_TOKEN,
        HOME_ASSISTANT_ACCESS_TOKEN,
        HOME_ASSISTANT_WEBHOOK_TOKEN,
        GOOGLE_CHAT_BEARER_TOKEN.as_str(),
        GOOGLE_CHAT_WEBHOOK_TOKEN.as_str(),
        WEIXIN_APP_SECRET.as_str(),
        WEIXIN_CALLBACK_TOKEN.as_str(),
        QQ_BOT_SECRET.as_str(),
        QQ_ED25519_SEED.as_str(),
        weixin_encoding_aes_key(),
    ]
}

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
        "/cgi-bin/token" => json!({
            "errcode": 0,
            "errmsg": "ok",
            "access_token": WEIXIN_ACCESS_TOKEN.as_str(),
            "expires_in": 7200,
        }),
        "/app/getAppAccessToken" => json!({
            "access_token": QQ_ACCESS_TOKEN.as_str(),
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

/// One supervised native push loop serving its ingress over loopback TCP.
struct LoopbackLoop {
    handler: Arc<EchoHandler>,
    ingress: IngressServer,
    stop: watch::Sender<bool>,
    running: Option<JoinHandle<HermesResult<()>>>,
}

impl LoopbackLoop {
    async fn spawn(config: NativeLoopConfig, allowed: &[&str]) -> Self {
        let handler = Arc::new(EchoHandler::default());
        let supervisor = NativeLoopSupervisor::new(
            config,
            Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
            sender_policy(&pairing_gate(), allowed),
        );
        let ingress =
            IngressServer::spawn(supervisor.ingress_router().expect("push ingress")).await;
        let (stop, stop_receiver) = watch::channel(false);
        let running = tokio::spawn(supervisor.run(stop_receiver));
        Self {
            handler,
            ingress,
            stop,
            running: Some(running),
        }
    }

    async fn stop_and_join(&mut self) {
        self.stop.send(true).unwrap();
        let Some(running) = self.running.take() else {
            return;
        };
        tokio::time::timeout(STOP_TIMEOUT, running)
            .await
            .expect("native loop stops on the shutdown signal")
            .unwrap()
            .unwrap();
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

/// Block until the handler has recorded at least `count` turns.
async fn wait_for_turns(handler: &EchoHandler, count: usize) {
    let deadline = tokio::time::Instant::now() + PEER_TIMEOUT;
    while handler.turns().len() < count {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {count} native-loop turns; saw {:?}",
            handler.sorted_texts()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Block until the recorded provider calls to `path` reach `expected`.
async fn wait_for_provider_count(
    calls: &Arc<Mutex<Vec<ProviderCall>>>,
    path: &str,
    expected: usize,
) {
    let deadline = tokio::time::Instant::now() + PEER_TIMEOUT;
    loop {
        let count = calls
            .lock()
            .unwrap()
            .iter()
            .filter(|call| call.path == path)
            .count();
        if count >= expected {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {expected} calls to {path}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The recorded turn that arrived on `channel`, by exact channel id.
fn find_turn(turns: &[NativeInboundTurn], channel: &str) -> NativeInboundTurn {
    turns
        .iter()
        .find(|turn| turn.channel_id == channel)
        .cloned()
        .unwrap()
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

fn wecom_encrypted_signature(timestamp: &str, nonce: &str, encrypt: &str) -> String {
    wecom_signature(timestamp, nonce, encrypt)
}

fn feishu_encrypted_body(plaintext: &str) -> String {
    let encrypted = hermes_platforms::feishu::encrypt_webhook_payload_for_test(
        FEISHU_ENCRYPT_KEY,
        plaintext.as_bytes(),
        &[0x5a_u8; 16],
    )
    .unwrap();
    json!({ "encrypt": encrypted }).to_string()
}

fn wecom_encrypted_envelope(xml: &str, corp_id: &str) -> (String, String) {
    let encrypted = hermes_platforms::wecom::encrypt_callback_xml_for_test(
        WECOM_ENCODING_AES_KEY,
        corp_id,
        xml.as_bytes(),
        &[0x6b_u8; 16],
    )
    .unwrap();
    let body = format!(
        "<xml><ToUserName><![CDATA[{WECOM_CORP_ID}]]></ToUserName><AgentID>{WECOM_AGENT_ID}</AgentID><Encrypt><![CDATA[{encrypted}]]></Encrypt></xml>"
    );
    (body, encrypted)
}

fn wecom_encrypted_message(text: &str, message_id: &str) -> String {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    format!(
        "<xml><ToUserName><![CDATA[{WECOM_CORP_ID}]]></ToUserName><FromUserName><![CDATA[alice]]></FromUserName><CreateTime>{timestamp}</CreateTime><MsgType><![CDATA[text]]></MsgType><Content><![CDATA[{text}]]></Content><MsgId>{message_id}</MsgId><AgentID>{WECOM_AGENT_ID}</AgentID></xml>"
    )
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

// ---------------------------------------------------------------------------
// Pure-Rust RFC 8032 Ed25519 signer, needed to sign QQ loopback callbacks
// without adding a crypto dependency to the gateway test suite.
// ---------------------------------------------------------------------------

/// Field element: four little-endian u64 limbs, always reduced below `FE_P`.
type Fe = [u64; 4];

fn low_u64(value: u128) -> u64 {
    u64::try_from(value & u128::from(u64::MAX)).expect("masked to u64")
}

/// Ed25519 prime `2^255 - 19` as little-endian limbs.
const FE_P: Fe = [
    0xFFFF_FFFF_FFFF_FFED,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0x7FFF_FFFF_FFFF_FFFF,
];

/// Ed25519 group order `L = 2^252 + 27742317777372353535851937790883648493`.
const SCALAR_L: Fe = [
    0x5812_631a_5cf5_d3ed,
    0x14de_f9de_a2f7_9cd6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

/// Parse 32 big-endian hexadecimal bytes into little-endian limbs.
fn fe_from_hex32(hex: &str) -> Fe {
    let bytes = hex::decode(hex).unwrap();
    let mut limbs = [0_u64; 4];
    for index in 0..4 {
        let mut value = 0_u64;
        for byte in &bytes[index * 8..index * 8 + 8] {
            value = (value << 8) | u64::from(*byte);
        }
        limbs[3 - index] = value;
    }
    limbs
}

/// Compare two little-endian limb values.
fn fe_cmp(left: &Fe, right: &Fe) -> Ordering {
    for index in (0..4).rev() {
        match left[index].cmp(&right[index]) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    Ordering::Equal
}

/// Subtract `FE_P` from `value`, which must be at least `FE_P`.
fn fe_sub_p(value: &Fe) -> Fe {
    let mut out = [0_u64; 4];
    let mut borrow: u128 = 0;
    for index in 0..4 {
        let current =
            (u128::from(value[index]) + (1_u128 << 64)) - u128::from(FE_P[index]) - borrow;
        out[index] = low_u64(current);
        borrow = 1 - (current >> 64);
    }
    out
}

/// Conditionally subtract `FE_P` until the value is fully reduced.
fn fe_canon(mut value: Fe) -> Fe {
    while fe_cmp(&value, &FE_P) != Ordering::Less {
        value = fe_sub_p(&value);
    }
    value
}

fn fe_add(left: &Fe, right: &Fe) -> Fe {
    let mut out = [0_u64; 4];
    let mut carry: u128 = 0;
    for index in 0..4 {
        let current = u128::from(left[index]) + u128::from(right[index]) + carry;
        out[index] = low_u64(current);
        carry = current >> 64;
    }
    if fe_cmp(&out, &FE_P) == Ordering::Less {
        out
    } else {
        fe_sub_p(&out)
    }
}

fn fe_sub(left: &Fe, right: &Fe) -> Fe {
    let mut out = [0_u64; 4];
    let mut carry: u128 = 0;
    for index in 0..4 {
        let current =
            u128::from(left[index]) + u128::from(FE_P[index]) + carry - u128::from(right[index]);
        out[index] = low_u64(current);
        carry = current >> 64;
    }
    if fe_cmp(&out, &FE_P) == Ordering::Less {
        out
    } else {
        fe_sub_p(&out)
    }
}

fn fe_mul(left: &Fe, right: &Fe) -> Fe {
    let mut product = [0_u128; 8];
    for i in 0..4 {
        let mut carry: u128 = 0;
        for j in 0..4 {
            let current = product[i + j] + u128::from(left[i]) * u128::from(right[j]) + carry;
            product[i + j] = current & u128::from(u64::MAX);
            carry = current >> 64;
        }
        let mut index = i + 4;
        while carry != 0 && index < 8 {
            let current = product[index] + carry;
            product[index] = current & u128::from(u64::MAX);
            carry = current >> 64;
            index += 1;
        }
    }
    // Fold the 512-bit product with 2^256 = 38 (mod p), twice.
    let mut folded = [0_u128; 5];
    folded[..4].copy_from_slice(&product[..4]);
    let mut carry: u128 = 0;
    for index in 0..4 {
        let current = folded[index] + product[4 + index] * 38 + carry;
        folded[index] = current & u128::from(u64::MAX);
        carry = current >> 64;
    }
    folded[4] = carry;
    let mut out = [0_u64; 4];
    let mut fold: u128 = folded[4] * 38;
    for index in 0..4 {
        let current = folded[index] + fold;
        out[index] = low_u64(current & u128::from(u64::MAX));
        fold = current >> 64;
    }
    if fold != 0 {
        // The wrapped residual is below 38, so limb 0 cannot carry again.
        out[0] += 38;
    }
    fe_canon(out)
}

/// Invert a nonzero field element with `a^(p-2)`.
fn fe_inv(value: &Fe) -> Fe {
    let exponent: Fe = [
        0xFFFF_FFFF_FFFF_FFEB,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0x7FFF_FFFF_FFFF_FFFF,
    ];
    let mut result: Fe = [1, 0, 0, 0];
    for bit in (0..255).rev() {
        result = fe_mul(&result, &result);
        if (exponent[bit / 64] >> (bit % 64)) & 1 == 1 {
            result = fe_mul(&result, value);
        }
    }
    result
}

/// Convert 32 little-endian bytes into limbs.
fn fe_from_le32(bytes: &[u8; 32]) -> Fe {
    let mut limbs = [0_u64; 4];
    for index in 0..4 {
        let mut value = 0_u64;
        for byte in 0..8 {
            value |= u64::from(bytes[index * 8 + byte]) << (8 * byte);
        }
        limbs[index] = value;
    }
    limbs
}

/// Extended twisted-Edwards coordinates.
#[derive(Clone, Copy)]
struct EdPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

fn ed25519_identity() -> EdPoint {
    EdPoint {
        x: [0, 0, 0, 0],
        y: [1, 0, 0, 0],
        z: [1, 0, 0, 0],
        t: [0, 0, 0, 0],
    }
}

fn ed25519_base_point() -> EdPoint {
    let x = fe_from_hex32("216936d3cd6e53fec0a4e231fdd6dc5c692cc7609525a7b2c9562d608f25d51a");
    let y = fe_from_hex32("6666666666666666666666666666666666666666666666666666666666666658");
    EdPoint {
        x,
        y,
        z: [1, 0, 0, 0],
        t: fe_mul(&x, &y),
    }
}

/// `k = 2d` with `d = -121665/121666` mod `p`.
fn ed25519_k2d() -> Fe {
    let numerator = fe_sub(&[0, 0, 0, 0], &[121_665, 0, 0, 0]);
    let denominator = fe_inv(&[121_666, 0, 0, 0]);
    let d = fe_mul(&numerator, &denominator);
    fe_add(&d, &d)
}

/// RFC 8032 section 5.1.4 point addition for `a = -1`.
fn ed25519_add(left: &EdPoint, right: &EdPoint, k2d: &Fe) -> EdPoint {
    let term_a = fe_mul(&fe_sub(&left.y, &left.x), &fe_sub(&right.y, &right.x));
    let term_b = fe_mul(&fe_add(&left.y, &left.x), &fe_add(&right.y, &right.x));
    let term_c = fe_mul(&fe_mul(&left.t, k2d), &right.t);
    let term_d = fe_mul(&fe_mul(&left.z, &[2, 0, 0, 0]), &right.z);
    let term_e = fe_sub(&term_b, &term_a);
    let term_f = fe_sub(&term_d, &term_c);
    let term_g = fe_add(&term_d, &term_c);
    let term_h = fe_add(&term_b, &term_a);
    EdPoint {
        x: fe_mul(&term_e, &term_f),
        y: fe_mul(&term_g, &term_h),
        z: fe_mul(&term_f, &term_g),
        t: fe_mul(&term_e, &term_h),
    }
}

/// RFC 8032 section 5.1.4 point doubling for `a = -1`.
fn ed25519_double(point: &EdPoint) -> EdPoint {
    let term_a = fe_mul(&point.x, &point.x);
    let term_b = fe_mul(&point.y, &point.y);
    let term_c = fe_mul(&[2, 0, 0, 0], &fe_mul(&point.z, &point.z));
    let term_d = fe_sub(&[0, 0, 0, 0], &term_a);
    let term_e = fe_sub(
        &fe_sub(
            &fe_mul(&fe_add(&point.x, &point.y), &fe_add(&point.x, &point.y)),
            &term_a,
        ),
        &term_b,
    );
    let term_g = fe_add(&term_d, &term_b);
    let term_f = fe_sub(&term_g, &term_c);
    let term_h = fe_sub(&term_d, &term_b);
    EdPoint {
        x: fe_mul(&term_e, &term_f),
        y: fe_mul(&term_g, &term_h),
        z: fe_mul(&term_f, &term_g),
        t: fe_mul(&term_e, &term_h),
    }
}

fn ed25519_scalar_mul(scalar: &Fe, base: &EdPoint, k2d: &Fe) -> EdPoint {
    let mut result = ed25519_identity();
    for bit in (0..255).rev() {
        result = ed25519_double(&result);
        if (scalar[bit / 64] >> (bit % 64)) & 1 == 1 {
            result = ed25519_add(&result, base, k2d);
        }
    }
    result
}

/// Compress a point to the 32-byte Ed25519 encoding.
fn ed25519_encode(point: &EdPoint) -> [u8; 32] {
    let inverse = fe_inv(&point.z);
    let x = fe_mul(&point.x, &inverse);
    let y = fe_mul(&point.y, &inverse);
    let mut encoded = [0_u8; 32];
    for index in 0..4 {
        encoded[index * 8..index * 8 + 8].copy_from_slice(&y[index].to_le_bytes());
    }
    encoded[31] |= ((x[0] & 1) as u8) << 7;
    encoded
}

/// Compare two little-endian limb values of any length.
fn big_cmp(left: &[u64], right: &[u64]) -> Ordering {
    for index in (0..left.len().max(right.len())).rev() {
        let a = left.get(index).copied().unwrap_or_default();
        let b = right.get(index).copied().unwrap_or_default();
        match a.cmp(&b) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    Ordering::Equal
}

/// Subtract `right` from `left` in place; `left` must be at least `right`.
fn big_sub(left: &mut [u64], right: &[u64]) {
    let mut borrow: u128 = 0;
    for (index, left_limb) in left.iter_mut().enumerate() {
        let current = (u128::from(*left_limb) + (1_u128 << 64))
            - u128::from(right.get(index).copied().unwrap_or_default())
            - borrow;
        *left_limb = low_u64(current);
        borrow = 1 - (current >> 64);
    }
}

/// Reduce little-endian limbs below `modulus` by binary long division.
fn big_mod(value: &[u64], modulus: &[u64]) -> Fe {
    let mut remainder = vec![0_u64; modulus.len()];
    for bit in (0..value.len() * 64).rev() {
        let carried = (value[bit / 64] >> (bit % 64)) & 1;
        let mut carry = carried;
        for limb in &mut remainder {
            let next = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = next;
        }
        if big_cmp(&remainder, modulus) != Ordering::Less {
            big_sub(&mut remainder, modulus);
        }
    }
    [remainder[0], remainder[1], remainder[2], remainder[3]]
}

/// Interpret little-endian bytes as an integer and reduce it below `L`.
fn scalar_mod_l(bytes: &[u8]) -> Fe {
    let mut limbs = vec![0_u64; bytes.len().div_ceil(8)];
    for (index, byte) in bytes.iter().enumerate() {
        limbs[index / 8] |= u64::from(*byte) << (8 * (index % 8));
    }
    big_mod(&limbs, &SCALAR_L)
}

/// Compute `(r + k * s) mod L`.
fn scalar_muladd(r: &Fe, k: &Fe, s: &Fe) -> Fe {
    let mut product = [0_u128; 8];
    for i in 0..4 {
        let mut carry: u128 = 0;
        for j in 0..4 {
            let current = product[i + j] + u128::from(k[i]) * u128::from(s[j]) + carry;
            product[i + j] = current & u128::from(u64::MAX);
            carry = current >> 64;
        }
        let mut index = i + 4;
        while carry != 0 && index < 8 {
            let current = product[index] + carry;
            product[index] = current & u128::from(u64::MAX);
            carry = current >> 64;
            index += 1;
        }
    }
    let mut carry: u128 = 0;
    for index in 0..4 {
        let current = product[index] + u128::from(r[index]) + carry;
        product[index] = current & u128::from(u64::MAX);
        carry = current >> 64;
    }
    let mut index = 4;
    while carry != 0 && index < 8 {
        let current = product[index] + carry;
        product[index] = current & u128::from(u64::MAX);
        carry = current >> 64;
        index += 1;
    }
    let limbs: Vec<u64> = product.iter().map(|limb| low_u64(*limb)).collect();
    big_mod(&limbs, &SCALAR_L)
}

/// Clamp the first half of a SHA-512 seed hash into the signing scalar.
fn ed25519_clamped_scalar(seed: &[u8; 32]) -> Fe {
    let hash = Sha512::digest(seed);
    let mut scalar_bytes = [0_u8; 32];
    scalar_bytes.copy_from_slice(&hash[0..32]);
    scalar_bytes[0] &= 0xf8;
    scalar_bytes[31] &= 0x7f;
    scalar_bytes[31] |= 0x40;
    fe_from_le32(&scalar_bytes)
}

fn ed25519_public_key(seed: &[u8; 32]) -> [u8; 32] {
    let scalar = ed25519_clamped_scalar(seed);
    ed25519_encode(&ed25519_scalar_mul(
        &scalar,
        &ed25519_base_point(),
        &ed25519_k2d(),
    ))
}

fn ed25519_sign(seed: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let hash = Sha512::digest(seed);
    let scalar = ed25519_clamped_scalar(seed);
    let k2d = ed25519_k2d();
    let base = ed25519_base_point();
    let public = ed25519_encode(&ed25519_scalar_mul(&scalar, &base, &k2d));

    let mut r_input = Vec::with_capacity(32 + message.len());
    r_input.extend_from_slice(&hash[32..64]);
    r_input.extend_from_slice(message);
    let r = scalar_mod_l(Sha512::digest(&r_input).as_slice());
    let big_r = ed25519_encode(&ed25519_scalar_mul(&r, &base, &k2d));

    let mut k_input = Vec::with_capacity(96 + message.len());
    k_input.extend_from_slice(&big_r);
    k_input.extend_from_slice(&public);
    k_input.extend_from_slice(message);
    let k = scalar_mod_l(Sha512::digest(&k_input).as_slice());
    let big_s = scalar_muladd(&r, &k, &scalar);

    let mut signature = [0_u8; 64];
    signature[..32].copy_from_slice(&big_r);
    for index in 0..4 {
        signature[32 + index * 8..32 + index * 8 + 8].copy_from_slice(&big_s[index].to_le_bytes());
    }
    signature
}

/// The loopback QQ Ed25519 seed as 32 bytes.
fn qq_seed() -> [u8; 32] {
    hex::decode(QQ_ED25519_SEED.as_str())
        .unwrap()
        .try_into()
        .unwrap()
}

/// QQ webhook signature: Ed25519 over `timestamp + body`.
fn qq_sign(timestamp: &str, body: &[u8]) -> String {
    let mut message = Vec::with_capacity(timestamp.len() + body.len());
    message.extend_from_slice(timestamp.as_bytes());
    message.extend_from_slice(body);
    hex::encode(ed25519_sign(&qq_seed(), &message))
}

/// Expected QQ opcode 13 challenge signature over `event_ts + plain_token`.
fn qq_challenge_signature(event_ts: &str, plain_token: &str) -> String {
    let mut message = Vec::with_capacity(event_ts.len() + plain_token.len());
    message.extend_from_slice(event_ts.as_bytes());
    message.extend_from_slice(plain_token.as_bytes());
    hex::encode(ed25519_sign(&qq_seed(), &message))
}

#[test]
fn ed25519_signer_matches_the_rfc_8032_test_vectors() {
    // RFC 8032 section 7.1, TEST 1 and TEST 2.
    for (seed_hex, public_hex, message_hex, signature_hex) in [
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
    ] {
        let seed: [u8; 32] = hex::decode(seed_hex).unwrap().try_into().unwrap();
        let message = hex::decode(message_hex).unwrap();
        assert_eq!(hex::encode(ed25519_public_key(&seed)), public_hex);
        assert_eq!(hex::encode(ed25519_sign(&seed, &message)), signature_hex);
    }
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
    let from = ["alice", "example.invalid"].join("@");
    json!({
        "from": from,
        "to": EMAIL_FROM.as_str(),
        "subject": "Status",
        "text": text,
        "message_id": format!("<{}>", ["native-loop-1", "example.invalid"].join("@")),
    })
    .to_string()
}

fn line_body(sender: &str, message_id: &str, text: &str) -> String {
    json!({
        "destination": "Uhermes",
        "events": [{
            "type": "message",
            "timestamp": i64::try_from(unix_millis()).unwrap_or(i64::MAX),
            "source": { "type": "user", "userId": sender },
            "message": {
                "id": message_id,
                "type": "text",
                "text": text,
            },
        }],
    })
    .to_string()
}

fn line_signature(body: &str) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(LINE_CHANNEL_SECRET.as_bytes()).unwrap();
    mac.update(body.as_bytes());
    base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes())
}

fn bluebubbles_body(guid: &str, sender: &str, chat_guid: &str, text: &str) -> String {
    json!({
        "type": "new-message",
        "data": {
            "guid": guid,
            "text": text,
            "chatGuid": chat_guid,
            "handle": { "address": sender },
            "dateCreated": i64::try_from(unix_millis()).unwrap_or(i64::MAX),
        },
    })
    .to_string()
}

/// One ntfy `message` callback for `topic` carrying a provider event id.
fn ntfy_body(topic: &str, id: &str, text: &str) -> String {
    json!({
        "event": "message",
        "topic": topic,
        "message": text,
        "time": unix_secs(),
        "id": id,
    })
    .to_string()
}

/// One Home Assistant event keyed by `entity_id` (shared chat per entity).
fn home_assistant_entity_body(entity_id: &str, event_id: &str, text: &str) -> String {
    json!({
        "entity_id": entity_id,
        "user_id": "user_1",
        "message": text,
        "event_id": event_id,
        "timestamp": unix_secs(),
    })
    .to_string()
}

/// One Home Assistant event keyed by a replyable notify target.
fn home_assistant_notify_body(user: &str, event_id: &str, text: &str) -> String {
    json!({
        "target": "notify.mobile_app_phone",
        "user_id": user,
        "message": text,
        "event_id": event_id,
        "timestamp": unix_secs(),
    })
    .to_string()
}

/// One Google Chat `MESSAGE` callback for `space` typed `space_type`; the
/// provider event id is the full `message_name` resource string.
fn google_chat_body(
    space: &str,
    space_type: &str,
    message_name: &str,
    sender: &str,
    text: &str,
) -> String {
    json!({
        "type": "MESSAGE",
        "space": { "name": space, "type": space_type },
        "message": {
            "name": message_name,
            "createTime": "2024-06-01T00:00:00Z",
            "argumentText": text,
            "sender": { "name": "users/42", "email": sender, "type": "HUMAN" },
        },
    })
    .to_string()
}

/// One Weixin inner plaintext XML text message bound to the loopback account.
fn weixin_xml_body(sender: &str, message_id: &str, text: &str) -> String {
    format!(
        "<xml><ToUserName><![CDATA[{account}]]></ToUserName><FromUserName><![CDATA[{sender}]]></FromUserName><CreateTime>{create_time}</CreateTime><MsgType><![CDATA[text]]></MsgType><Content><![CDATA[{text}]]></Content><MsgId>{message_id}</MsgId></xml>",
        account = WEIXIN_ACCOUNT_ID,
        create_time = unix_secs(),
    )
}

/// Build a synthetic EncodingAESKey at runtime.
fn weixin_encoding_aes_key() -> &'static str {
    static KEY: LazyLock<String> = LazyLock::new(|| {
        let encoded =
            base64::engine::general_purpose::STANDARD.encode((0_u8..32).collect::<Vec<_>>());
        encoded.trim_end_matches('=').to_owned()
    });
    KEY.as_str()
}

/// Weixin URL-challenge signature over token, timestamp, and nonce.
fn weixin_signature(timestamp: &str, nonce: &str) -> String {
    let mut parts = [WEIXIN_CALLBACK_TOKEN.as_str(), timestamp, nonce];
    parts.sort_unstable();
    hex::encode(sha1(parts.concat().as_bytes()))
}

/// Properly encrypt an inner XML message and sign its exact `<Encrypt>` value.
fn signed_weixin_callback(
    sender: &str,
    message_id: &str,
    text: &str,
    timestamp: &str,
    nonce: &str,
) -> (String, String) {
    let plaintext = weixin_xml_body(sender, message_id, text);
    let encrypt = hermes_platforms::weixin::encrypt_callback_xml_for_test(
        weixin_encoding_aes_key(),
        WEIXIN_APP_ID,
        plaintext.as_bytes(),
        &[0x5a_u8; 16],
    )
    .expect("loopback Weixin callback encrypts");
    let body = format!(
        "<xml><ToUserName><![CDATA[{WEIXIN_ACCOUNT_ID}]]></ToUserName><Encrypt><![CDATA[{encrypt}]]></Encrypt></xml>"
    );
    let mut parts = [
        WEIXIN_CALLBACK_TOKEN.as_str(),
        timestamp,
        nonce,
        encrypt.as_str(),
    ];
    parts.sort_unstable();
    let signature = hex::encode(sha1(parts.concat().as_bytes()));
    (body, signature)
}

/// One QQ Bot C2C event keyed by `event_id` from `sender`.
fn qq_body(event_id: &str, sender: &str, text: &str) -> String {
    json!({
        "op": 0,
        "d": {
            "id": event_id,
            "content": text,
            "author": { "openid": sender },
            "timestamp": unix_secs().parse::<i64>().unwrap_or_default(),
        },
    })
    .to_string()
}

/// One QQ Bot group event keyed by `event_id` inside `group`.
fn qq_group_body(event_id: &str, sender: &str, group: &str, text: &str) -> String {
    json!({
        "op": 0,
        "d": {
            "id": event_id,
            "content": text,
            "author": { "openid": sender },
            "group_openid": group,
            "timestamp": unix_secs().parse::<i64>().unwrap_or_default(),
        },
    })
    .to_string()
}

/// One QQ Bot opcode 13 URL-validation challenge.
fn qq_validation_body(event_ts: &str, plain_token: &str) -> String {
    json!({
        "op": 13,
        "d": { "event_ts": event_ts, "plain_token": plain_token },
    })
    .to_string()
}

fn dingtalk_config(base: &str) -> DingTalkConfig {
    DingTalkConfig::new_with_private_access(base, DINGTALK_ACCESS_TOKEN, DINGTALK_SECRET, true)
        .unwrap()
}

fn line_config(base: &str) -> LineConfig {
    LineConfig::new_with_private_access(base, LINE_ACCESS_TOKEN, LINE_CHANNEL_SECRET, true).unwrap()
}

fn bluebubbles_config(base: &str) -> BlueBubblesConfig {
    BlueBubblesConfig::new_with_private_access(base, BLUEBUBBLES_SERVER_PASSWORD, true)
        .unwrap()
        .with_webhook_secret(BLUEBUBBLES_WEBHOOK_TOKEN)
        .unwrap()
}

fn ntfy_config(base: &str) -> NtfyConfig {
    NtfyConfig::new()
        .with_private_access(true)
        .with_server_url(base)
        .unwrap()
        .with_auth_token(NTFY_AUTH_TOKEN)
        .unwrap()
        .with_webhook_token(NTFY_WEBHOOK_TOKEN)
        .unwrap()
}

fn home_assistant_config(base: &str) -> HomeAssistantConfig {
    HomeAssistantConfig::new_with_private_access(
        base,
        HOME_ASSISTANT_ACCESS_TOKEN,
        HOME_ASSISTANT_WEBHOOK_TOKEN,
        true,
    )
    .unwrap()
}

fn google_chat_config(base: &str) -> GoogleChatConfig {
    GoogleChatConfig::new_with_private_access(base, GOOGLE_CHAT_BEARER_TOKEN.as_str(), true)
        .unwrap()
        .with_webhook_token(GOOGLE_CHAT_WEBHOOK_TOKEN.as_str())
        .unwrap()
}

fn weixin_config(base: &str) -> WeixinConfig {
    WeixinConfig::new_with_private_access(
        base,
        WEIXIN_APP_ID,
        WEIXIN_APP_SECRET.as_str(),
        WEIXIN_CALLBACK_TOKEN.as_str(),
        true,
    )
    .unwrap()
    .with_callback_encryption_key(weixin_encoding_aes_key())
    .unwrap()
    .with_account_id(WEIXIN_ACCOUNT_ID)
    .unwrap()
}

fn qq_config(base: &str) -> QqConfig {
    QqConfig::new_with_private_access(
        base,
        QQ_BOT_APP_ID,
        QQ_BOT_SECRET.as_str(),
        ["fixture", "qq", "loopback", "hmac", "bridge", "secret"].join("-"),
        true,
    )
    .unwrap()
    .with_ed25519_seed_hex(QQ_ED25519_SEED.as_str())
    .unwrap()
    .with_token_url(format!("{base}/app/getAppAccessToken"))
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
                EMAIL_FROM.as_str(),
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
        ("WECOM_ENCODING_AES_KEY", WECOM_ENCODING_AES_KEY),
        ("TWILIO_ACCOUNT_SID", SMS_ACCOUNT_SID),
        ("TWILIO_AUTH_TOKEN", SMS_AUTH_TOKEN),
        ("TWILIO_PHONE_NUMBER", SMS_NUMBER),
        ("SMS_WEBHOOK_URL", SMS_WEBHOOK_URL),
        ("EMAIL_API_BASE", "https://mail-gateway.example.org"),
        ("EMAIL_API_KEY", EMAIL_API_KEY),
        ("EMAIL_FROM_ADDRESS", EMAIL_FROM.as_str()),
        ("EMAIL_WEBHOOK_TOKEN", EMAIL_WEBHOOK_TOKEN),
        ("EMAIL_TRUST_FROM_HEADER", "true"),
        ("IRC_SERVER", "irc.example.org"),
        ("IRC_PORT", "6697"),
        ("IRC_NICK", "hermes"),
        ("IRC_CHANNEL", "#hermes"),
        ("IRC_SASL_PASSWORD", IRC_SASL_PASSWORD),
        ("SIMPLEX_WS_URL", "ws://127.0.0.1:5225"),
        ("LINE_API_BASE", "https://api.line.me"),
        ("LINE_CHANNEL_ACCESS_TOKEN", LINE_ACCESS_TOKEN),
        ("LINE_CHANNEL_SECRET", LINE_CHANNEL_SECRET),
        ("BLUEBUBBLES_SERVER_URL", "https://bluebubbles.example.org"),
        ("BLUEBUBBLES_SERVER_PASSWORD", BLUEBUBBLES_SERVER_PASSWORD),
        ("BLUEBUBBLES_WEBHOOK_TOKEN", BLUEBUBBLES_WEBHOOK_TOKEN),
        ("NTFY_SERVER_URL", "https://ntfy.example.org"),
        ("NTFY_AUTH_TOKEN", NTFY_AUTH_TOKEN),
        ("NTFY_WEBHOOK_TOKEN", NTFY_WEBHOOK_TOKEN),
        (
            "HOME_ASSISTANT_API_BASE",
            "https://home-assistant.example.org",
        ),
        ("HOME_ASSISTANT_ACCESS_TOKEN", HOME_ASSISTANT_ACCESS_TOKEN),
        ("HOME_ASSISTANT_WEBHOOK_TOKEN", HOME_ASSISTANT_WEBHOOK_TOKEN),
        (
            "GOOGLE_CHAT_BEARER_TOKEN",
            GOOGLE_CHAT_BEARER_TOKEN.as_str(),
        ),
        (
            "GOOGLE_CHAT_WEBHOOK_TOKEN",
            GOOGLE_CHAT_WEBHOOK_TOKEN.as_str(),
        ),
        ("WEIXIN_APP_ID", WEIXIN_APP_ID),
        ("WEIXIN_APP_SECRET", WEIXIN_APP_SECRET.as_str()),
        ("WEIXIN_CALLBACK_TOKEN", WEIXIN_CALLBACK_TOKEN.as_str()),
        ("WEIXIN_ENCODING_AES_KEY", weixin_encoding_aes_key()),
        ("WEIXIN_ACCOUNT_ID", WEIXIN_ACCOUNT_ID),
        ("QQ_BOT_APP_ID", QQ_BOT_APP_ID),
        ("QQ_BOT_SECRET", QQ_BOT_SECRET.as_str()),
        ("QQ_ED25519_SEED", QQ_ED25519_SEED.as_str()),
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
        Self::new_with_replies(&[scripted_reply])
    }

    fn new_with_replies(scripted_replies: &[&str]) -> Self {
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
                scripted_replies
                    .iter()
                    .map(|reply| (*reply).to_owned())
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
                &format!("email:{}", ["alice", "example.invalid"].join("@")),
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
    let expected_authorization = format!("Bearer {FEISHU_TENANT_TOKEN}");
    assert_eq!(
        sent.authorization.as_deref(),
        Some(expected_authorization.as_str())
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
    assert_eq!(email["to"], ["alice", "example.invalid"].join("@"));
    assert_eq!(email["from"], EMAIL_FROM.as_str());
    assert_eq!(email["subject"], "Re: Status");
    assert_eq!(
        email["in_reply_to"],
        format!("<{}>", ["native-loop-1", "example.invalid"].join("@"))
    );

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
                &format!("email:{}", ["alice", "example.invalid"].join("@")),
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
    let body = json!({
        "type": "url_verification",
        "token": "not-the-verification-token",
        "challenge": "challenge-native-loop",
    })
    .to_string();
    let timestamp = unix_secs();
    let nonce = "feishu-wrong-token";
    let wrong_token = ingress
        .client
        .post(ingress.url("/native/webhooks/feishu"))
        .header("x-lark-request-timestamp", &timestamp)
        .header("x-lark-request-nonce", nonce)
        .header(
            "x-lark-signature",
            feishu_signature(&timestamp, nonce, &body),
        )
        .body(body);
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
        assert_no_secret(&text, &push_secrets());
    }

    let body = json!({
        "type": "url_verification",
        "token": FEISHU_VERIFY_TOKEN,
        "challenge": "challenge-native-loop",
    })
    .to_string();
    let timestamp = unix_secs();
    let nonce = "feishu-verification";
    let verification = ingress
        .client
        .post(ingress.url("/native/webhooks/feishu"))
        .header("x-lark-request-timestamp", &timestamp)
        .header("x-lark-request-nonce", nonce)
        .header(
            "x-lark-signature",
            feishu_signature(&timestamp, nonce, &body),
        )
        .body(body)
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
async fn encrypted_feishu_and_wecom_callbacks_round_trip() {
    let provider = ProviderMock::spawn().await;
    let feishu = FeishuConfig::new_with_private_access(
        provider.base.as_str(),
        FEISHU_APP_ID,
        FEISHU_APP_SECRET,
        FEISHU_VERIFY_TOKEN,
        FEISHU_ENCRYPT_KEY,
        true,
    )
    .unwrap()
    .with_tenant_access_token(FEISHU_TENANT_TOKEN)
    .unwrap();
    let wecom = WecomConfig::new_with_private_access(
        provider.base.as_str(),
        WECOM_CORP_ID,
        WECOM_SECRET,
        WECOM_AGENT_ID,
        WECOM_CALLBACK_TOKEN,
        true,
    )
    .unwrap()
    .with_encoding_aes_key(WECOM_ENCODING_AES_KEY)
    .unwrap()
    .with_access_token(WECOM_ACCESS_TOKEN)
    .unwrap();
    let config = NativeLoopConfig::new()
        .with_feishu(feishu)
        .unwrap()
        .with_wecom(wecom)
        .unwrap();
    let mut loopback = LoopbackLoop::spawn(config, &["feishu:ou_sender_1", "wecom:alice"]).await;

    let challenge_payload = json!({
        "type": "url_verification",
        "token": FEISHU_VERIFY_TOKEN,
        "challenge": "encrypted-native-loop",
    })
    .to_string();
    let challenge_body = feishu_encrypted_body(&challenge_payload);
    let timestamp = unix_secs();
    let nonce = "feishu-encrypted-challenge";
    let signature = feishu_signature(&timestamp, nonce, &challenge_body);
    let response = loopback
        .ingress
        .client
        .post(loopback.ingress.url("/native/webhooks/feishu"))
        .header("x-lark-request-timestamp", &timestamp)
        .header("x-lark-request-nonce", nonce)
        .header("x-lark-signature", &signature)
        .body(challenge_body.clone())
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "challenge": "encrypted-native-loop" })
    );
    // The URL-verification handshake is idempotent: retrying the exact same
    // signed encrypted challenge must answer the challenge again instead of
    // refusing the replay, and it must not consume any replay state that the
    // following event callback needs.
    let response = loopback
        .ingress
        .client
        .post(loopback.ingress.url("/native/webhooks/feishu"))
        .header("x-lark-request-timestamp", &timestamp)
        .header("x-lark-request-nonce", nonce)
        .header("x-lark-signature", &signature)
        .body(challenge_body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "challenge": "encrypted-native-loop" })
    );

    let event_body = feishu_encrypted_body(&feishu_body("hello encrypted feishu"));
    let timestamp = unix_secs();
    let nonce = "feishu-encrypted-event";
    let signature = feishu_signature(&timestamp, nonce, &event_body);
    let response = loopback
        .ingress
        .client
        .post(loopback.ingress.url("/native/webhooks/feishu"))
        .header("x-lark-request-timestamp", &timestamp)
        .header("x-lark-request-nonce", nonce)
        .header("x-lark-signature", &signature)
        .body(event_body.clone())
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    wait_for_turns(&loopback.handler, 1).await;
    let sent = provider
        .wait_for_call("/open-apis/im/v1/messages", "echo: hello encrypted feishu")
        .await;
    assert_eq!(
        sent.authorization.as_deref(),
        Some(format!("Bearer {FEISHU_TENANT_TOKEN}").as_str())
    );

    let timestamp = unix_secs();
    let nonce = "feishu-forged-encrypted";
    let forged = loopback
        .ingress
        .client
        .post(loopback.ingress.url("/native/webhooks/feishu"))
        .header("x-lark-request-timestamp", &timestamp)
        .header("x-lark-request-nonce", nonce)
        .header(
            "x-lark-signature",
            feishu_signature(&timestamp, "other-nonce", &event_body),
        )
        .body(event_body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(forged).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    assert_eq!(loopback.handler.turns().len(), 1);

    let timestamp = unix_secs();
    let nonce = "wecom-echo";
    let echo_plaintext = "wecom-echo-handshake-42";
    let echostr = hermes_platforms::wecom::encrypt_callback_xml_for_test(
        WECOM_ENCODING_AES_KEY,
        WECOM_CORP_ID,
        echo_plaintext.as_bytes(),
        &[0x7c_u8; 16],
    )
    .unwrap();
    let signature = wecom_encrypted_signature(&timestamp, nonce, &echostr);
    let echo_url = loopback.ingress.url(&format!(
        "/native/webhooks/wecom?timestamp={timestamp}&nonce={nonce}&msg_signature={}&echostr={}",
        form_encode(&signature),
        form_encode(&echostr),
    ));
    for _ in 0..2 {
        let response = loopback.ingress.client.get(&echo_url).send().await.unwrap();
        let (status, text) = read_response(response).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(text, echo_plaintext);
    }
    let forged_echo = loopback.ingress.url(&format!(
        "/native/webhooks/wecom?timestamp={timestamp}&nonce={nonce}&msg_signature={}&echostr={}",
        "0".repeat(40),
        form_encode(&echostr),
    ));
    let response = loopback
        .ingress
        .client
        .get(forged_echo)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let message_xml = wecom_encrypted_message("hello encrypted wecom", "2001");
    let (body, encrypt) = wecom_encrypted_envelope(&message_xml, WECOM_CORP_ID);
    let timestamp = unix_secs();
    let nonce = "wecom-encrypted-message";
    let signature = wecom_encrypted_signature(&timestamp, nonce, &encrypt);
    let wecom_url = loopback.ingress.url(&format!(
        "/native/webhooks/wecom?timestamp={timestamp}&nonce={nonce}&msg_signature={signature}"
    ));
    let forged_message_url = loopback.ingress.url(&format!(
        "/native/webhooks/wecom?timestamp={timestamp}&nonce={nonce}&msg_signature={}",
        "0".repeat(40),
    ));
    let response = loopback
        .ingress
        .client
        .post(forged_message_url)
        .body(body.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let response = loopback
        .ingress
        .client
        .post(&wecom_url)
        .body(body.clone())
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    wait_for_turns(&loopback.handler, 2).await;
    provider
        .wait_for_call("/cgi-bin/message/send", "echo: hello encrypted wecom")
        .await;
    let response = loopback
        .ingress
        .client
        .post(&wecom_url)
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let wrong_xml = wecom_encrypted_message("wrong receive id", "2002");
    let (wrong_body, wrong_encrypt) = wecom_encrypted_envelope(&wrong_xml, "ww_other");
    let timestamp = unix_secs();
    let nonce = "wecom-wrong-receive-id";
    let signature = wecom_encrypted_signature(&timestamp, nonce, &wrong_encrypt);
    let response = loopback
        .ingress
        .client
        .post(loopback.ingress.url(&format!(
            "/native/webhooks/wecom?timestamp={timestamp}&nonce={nonce}&msg_signature={signature}"
        )))
        .body(wrong_body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");

    let tampered_xml = wecom_encrypted_message("tampered padding", "2003");
    let mut frame = Vec::new();
    frame.extend_from_slice(&[0x7d_u8; 16]);
    frame.extend_from_slice(&u32::try_from(tampered_xml.len()).unwrap().to_be_bytes());
    frame.extend_from_slice(tampered_xml.as_bytes());
    frame.extend_from_slice(WECOM_CORP_ID.as_bytes());
    let padding = 32 - (frame.len() % 32);
    frame.resize(frame.len() + padding, u8::try_from(padding).unwrap());
    let last = frame.len() - 1;
    frame[last] ^= 0x01;
    let tampered_encrypt =
        hermes_platforms::wecom::encrypt_callback_blocks_for_test(WECOM_ENCODING_AES_KEY, &frame)
            .unwrap();
    let tampered_body = format!(
        "<xml><ToUserName><![CDATA[{WECOM_CORP_ID}]]></ToUserName><AgentID>{WECOM_AGENT_ID}</AgentID><Encrypt><![CDATA[{tampered_encrypt}]]></Encrypt></xml>"
    );
    let timestamp = unix_secs();
    let nonce = "wecom-tampered-padding";
    let signature = wecom_encrypted_signature(&timestamp, nonce, &tampered_encrypt);
    let response = loopback
        .ingress
        .client
        .post(loopback.ingress.url(&format!(
            "/native/webhooks/wecom?timestamp={timestamp}&nonce={nonce}&msg_signature={signature}"
        )))
        .body(tampered_body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    let xxe_xml = "<!DOCTYPE xml [<!ENTITY xxe SYSTEM \"https://example.invalid/x\">]><xml><ToUserName>ww_corp</ToUserName><FromUserName>alice</FromUserName><MsgType>text</MsgType><Content>&xxe;</Content><AgentID>100001</AgentID></xml>";
    let xxe_encrypt = hermes_platforms::wecom::encrypt_callback_xml_for_test(
        WECOM_ENCODING_AES_KEY,
        WECOM_CORP_ID,
        xxe_xml.as_bytes(),
        &[0x7e_u8; 16],
    )
    .unwrap();
    let xxe_body = format!(
        "<xml><ToUserName><![CDATA[{WECOM_CORP_ID}]]></ToUserName><AgentID>{WECOM_AGENT_ID}</AgentID><Encrypt><![CDATA[{xxe_encrypt}]]></Encrypt></xml>"
    );
    let timestamp = unix_secs();
    let nonce = "wecom-inner-xxe";
    let signature = wecom_encrypted_signature(&timestamp, nonce, &xxe_encrypt);
    let response = loopback
        .ingress
        .client
        .post(loopback.ingress.url(&format!(
            "/native/webhooks/wecom?timestamp={timestamp}&nonce={nonce}&msg_signature={signature}"
        )))
        .body(xxe_body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    assert_no_secret(&text, &push_secrets());
    assert_eq!(loopback.handler.turns().len(), 2);
    loopback.stop_and_join().await;
}

/// Encrypted WeCom and Feishu callbacks refused by a full ingress queue must
/// roll their replay reservation back: once queue space frees up the exact
/// same signed callback is admitted and processed exactly once, and only a
/// later replay is refused as a duplicate.
#[tokio::test]
async fn backpressured_encrypted_callbacks_roll_back_and_retry_exactly_once() {
    let provider = ProviderMock::spawn().await;
    let feishu = FeishuConfig::new_with_private_access(
        provider.base.as_str(),
        FEISHU_APP_ID,
        FEISHU_APP_SECRET,
        FEISHU_VERIFY_TOKEN,
        FEISHU_ENCRYPT_KEY,
        true,
    )
    .unwrap()
    .with_tenant_access_token(FEISHU_TENANT_TOKEN)
    .unwrap();
    let wecom = WecomConfig::new_with_private_access(
        provider.base.as_str(),
        WECOM_CORP_ID,
        WECOM_SECRET,
        WECOM_AGENT_ID,
        WECOM_CALLBACK_TOKEN,
        true,
    )
    .unwrap()
    .with_encoding_aes_key(WECOM_ENCODING_AES_KEY)
    .unwrap()
    .with_access_token(WECOM_ACCESS_TOKEN)
    .unwrap();
    let config = NativeLoopConfig::new()
        .with_feishu(feishu)
        .unwrap()
        .with_wecom(wecom)
        .unwrap();
    let handler = Arc::new(EchoHandler::default());
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing_gate(), &["feishu:ou_sender_1", "wecom:alice"]),
    );
    let ingress = IngressServer::spawn(supervisor.ingress_router().expect("push ingress")).await;
    // The push loops stay stopped while these queues fill, so backpressure is
    // deterministic: nothing drains admitted callbacks until the supervisor
    // starts running below.
    let wecom_post = |body: &str, timestamp: &str, nonce: &str, signature: &str| {
        ingress
            .client
            .post(ingress.url(&format!(
                "/native/webhooks/wecom?timestamp={timestamp}&nonce={nonce}&msg_signature={signature}"
            )))
            .body(body.to_owned())
    };
    let feishu_post = |body: &str, timestamp: &str, nonce: &str, signature: &str| {
        ingress
            .client
            .post(ingress.url("/native/webhooks/feishu"))
            .header("x-lark-request-timestamp", timestamp)
            .header("x-lark-request-nonce", nonce)
            .header("x-lark-signature", signature)
            .body(body.to_owned())
    };
    for index in 0..NATIVE_INGRESS_QUEUE_CAPACITY {
        let inner =
            wecom_encrypted_message(&format!("wecom-filler-{index}"), &format!("3{index:03}"));
        let (body, encrypt) = wecom_encrypted_envelope(&inner, WECOM_CORP_ID);
        let timestamp = unix_secs();
        let nonce = format!("wecom-filler-{index}");
        let signature = wecom_encrypted_signature(&timestamp, &nonce, &encrypt);
        let (status, text) = read_response(
            wecom_post(&body, &timestamp, &nonce, &signature)
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!({ "accepted": 1 })
        );
        let body = feishu_encrypted_body(&feishu_body(&format!("feishu-filler-{index}")));
        let timestamp = unix_secs();
        let nonce = format!("feishu-filler-{index}");
        let signature = feishu_signature(&timestamp, &nonce, &body);
        let (status, text) = read_response(
            feishu_post(&body, &timestamp, &nonce, &signature)
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!({ "accepted": 1 })
        );
    }

    let wecom_inner = wecom_encrypted_message("wecom-retry-exactly-once", "1099");
    let (wecom_body, wecom_encrypt) = wecom_encrypted_envelope(&wecom_inner, WECOM_CORP_ID);
    let wecom_timestamp = unix_secs();
    let wecom_nonce = "wecom-retry-exactly-once";
    let wecom_signature = wecom_encrypted_signature(&wecom_timestamp, wecom_nonce, &wecom_encrypt);
    let feishu_event = feishu_encrypted_body(&feishu_body("feishu-retry-exactly-once"));
    let feishu_timestamp = unix_secs();
    let feishu_nonce = "feishu-retry-exactly-once";
    let feishu_signature = feishu_signature(&feishu_timestamp, feishu_nonce, &feishu_event);

    // Both queues are full, so the signed callbacks are refused with 429 and
    // their replay reservations roll back with the refused admission.
    let (status, text) = read_response(
        wecom_post(&wecom_body, &wecom_timestamp, wecom_nonce, &wecom_signature)
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "error": "Native platform loop is busy" })
    );
    let (status, text) = read_response(
        feishu_post(
            &feishu_event,
            &feishu_timestamp,
            feishu_nonce,
            &feishu_signature,
        )
        .send()
        .await
        .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "error": "Native platform loop is busy" })
    );

    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));
    // Every queued fill must leave its loop before the retried callbacks rely
    // on freed queue space; each admitted turn replies through the mocked
    // vendor API whether or not it kept a turn permit.
    wait_for_provider_count(
        &provider.calls,
        "/cgi-bin/message/send",
        NATIVE_INGRESS_QUEUE_CAPACITY,
    )
    .await;
    wait_for_provider_count(
        &provider.calls,
        "/open-apis/im/v1/messages",
        NATIVE_INGRESS_QUEUE_CAPACITY,
    )
    .await;

    // Queue space has freed up: the identical signed callbacks are admitted
    // and processed exactly once.
    let (status, text) = read_response(
        wecom_post(&wecom_body, &wecom_timestamp, wecom_nonce, &wecom_signature)
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 1 })
    );
    let (status, text) = read_response(
        feishu_post(
            &feishu_event,
            &feishu_timestamp,
            feishu_nonce,
            &feishu_signature,
        )
        .send()
        .await
        .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 1 })
    );
    provider
        .wait_for_call("/cgi-bin/message/send", "echo: wecom-retry-exactly-once")
        .await;
    provider
        .wait_for_call(
            "/open-apis/im/v1/messages",
            "echo: feishu-retry-exactly-once",
        )
        .await;

    // Only after admission may each tuple be refused as a replay.
    let (status, text) = read_response(
        wecom_post(&wecom_body, &wecom_timestamp, wecom_nonce, &wecom_signature)
            .send()
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    let (status, text) = read_response(
        feishu_post(
            &feishu_event,
            &feishu_timestamp,
            feishu_nonce,
            &feishu_signature,
        )
        .send()
        .await
        .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("native loops stop on the shutdown signal")
        .unwrap()
        .unwrap();
    for needle in ["wecom-retry-exactly-once", "feishu-retry-exactly-once"] {
        assert_eq!(
            handler
                .turns()
                .iter()
                .filter(|turn| turn.text == needle)
                .count(),
            1,
            "{needle} must be processed exactly once"
        );
    }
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
async fn line_and_bluebubbles_round_trip_authenticated_callbacks_and_stop_on_signal() {
    let provider = ProviderMock::spawn().await;
    let handler = Arc::new(EchoHandler::default());
    let pairing = pairing_gate();
    let config = NativeLoopConfig::new()
        .with_line(line_config(&provider.base))
        .unwrap()
        .with_bluebubbles(bluebubbles_config(&provider.base))
        .unwrap();
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing, &["line:Uallowed", "bluebubbles:+15550001111"]),
    );
    assert_eq!(
        supervisor.platforms(),
        &[NativeLoopPlatform::Line, NativeLoopPlatform::BlueBubbles]
    );
    let ingress = IngressServer::spawn(
        supervisor
            .ingress_router()
            .expect("LINE and BlueBubbles ingress"),
    )
    .await;
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));
    let turn_count = |text: &str| {
        handler
            .turns()
            .iter()
            .filter(|turn| turn.text == text)
            .count()
    };

    let body = line_body("Uallowed", "line-message-1", "hello line");
    let signature = line_signature(&body);
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/line"))
        .header("x-line-signature", &signature)
        .header("content-type", "application/json")
        .body(body.clone())
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 1 })
    );
    let sent = provider
        .wait_for_call("/v2/bot/message/push", "echo: hello line")
        .await;
    assert_eq!(sent.method, "POST");
    assert_eq!(
        sent.authorization.as_deref(),
        Some(format!("Bearer {LINE_ACCESS_TOKEN}").as_str())
    );
    assert!(sent.body.contains("Uallowed"), "{}", sent.body);
    assert_eq!(turn_count("hello line"), 1);

    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/line"))
        .header("x-line-signature", &signature)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    assert_eq!(turn_count("hello line"), 1);

    let forged = line_body("Uallowed", "line-message-forged", "forged line");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/line"))
        .header("x-line-signature", line_signature("different body"))
        .header("content-type", "application/json")
        .body(forged)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    assert_eq!(turn_count("forged line"), 0);

    let missing = line_body("Uallowed", "line-message-missing", "missing signature");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/line"))
        .header("content-type", "application/json")
        .body(missing)
        .send()
        .await
        .unwrap();
    let (status, _) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(turn_count("missing signature"), 0);

    let body = bluebubbles_body(
        "bb-message-1",
        "+15550001111",
        "iMessage;-;+15550001111",
        "hello bluebubbles",
    );
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/bluebubbles"))
        .header("x-bluebubbles-password", BLUEBUBBLES_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body.clone())
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 1 })
    );
    let sent = provider
        .wait_for_call("/api/v1/message/text", "echo: hello bluebubbles")
        .await;
    assert_eq!(sent.method, "POST");
    assert!(sent.query.contains("password="), "{}", sent.query);
    assert!(
        sent.body.contains("iMessage;-;+15550001111"),
        "{}",
        sent.body
    );
    assert_eq!(turn_count("hello bluebubbles"), 1);

    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/bluebubbles"))
        .header("x-bluebubbles-password", BLUEBUBBLES_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    assert_eq!(turn_count("hello bluebubbles"), 1);

    let wrong_password = bluebubbles_body(
        "bb-message-wrong-password",
        "+15550001111",
        "iMessage;-;+15550001111",
        "wrong password",
    );
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/bluebubbles"))
        .header("x-bluebubbles-password", "not-the-webhook-token")
        .header("content-type", "application/json")
        .body(wrong_password)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    assert_eq!(turn_count("wrong password"), 0);

    let intruder = line_body("Uintruder", "line-message-intruder", "intruder line");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/line"))
        .header("x-line-signature", line_signature(&intruder))
        .header("content-type", "application/json")
        .body(intruder)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let again = line_body("Uallowed", "line-message-2", "hello line again");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/line"))
        .header("x-line-signature", line_signature(&again))
        .header("content-type", "application/json")
        .body(again)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/v2/bot/message/push", "echo: hello line again")
        .await;

    let intruder = bluebubbles_body(
        "bb-message-intruder",
        "+15556667777",
        "iMessage;-;+15556667777",
        "intruder bluebubbles",
    );
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/bluebubbles"))
        .header("x-bluebubbles-password", BLUEBUBBLES_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(intruder)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let again = bluebubbles_body(
        "bb-message-2",
        "+15550001111",
        "iMessage;-;+15550001111",
        "hello bluebubbles again",
    );
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/bluebubbles"))
        .header("x-bluebubbles-password", BLUEBUBBLES_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(again)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/api/v1/message/text", "echo: hello bluebubbles again")
        .await;

    assert_eq!(
        handler.sorted_texts(),
        [
            "hello bluebubbles",
            "hello bluebubbles again",
            "hello line",
            "hello line again",
        ]
    );
    let calls = provider.calls();
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.body.contains("intruder"))
            .count(),
        0
    );

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("LINE and BlueBubbles loops stop on the shutdown signal")
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn line_and_bluebubbles_pairing_codes_admit_new_senders() {
    let provider = ProviderMock::spawn().await;
    let handler = Arc::new(EchoHandler::default());
    let pairing = pairing_gate();
    let config = NativeLoopConfig::new()
        .with_line(line_config(&provider.base))
        .unwrap()
        .with_bluebubbles(bluebubbles_config(&provider.base))
        .unwrap();
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing, &[]),
    );
    let ingress = IngressServer::spawn(
        supervisor
            .ingress_router()
            .expect("LINE and BlueBubbles ingress"),
    )
    .await;
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));

    let code = pairing.lock().unwrap().issue_code().unwrap();
    let body = line_body("Unewpair", "line-pair-1", &format!("/pair {code}"));
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/line"))
        .header("x-line-signature", line_signature(&body))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/v2/bot/message/push", "Pairing complete")
        .await;
    assert!(pairing.lock().unwrap().is_authorized("line", "Unewpair"));

    let body = line_body("Unewpair", "line-paired-1", "hello paired line");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/line"))
        .header("x-line-signature", line_signature(&body))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/v2/bot/message/push", "echo: hello paired line")
        .await;

    let code = pairing.lock().unwrap().issue_code().unwrap();
    let body = bluebubbles_body(
        "bb-pair-1",
        "+15550002222",
        "iMessage;-;+15550002222",
        &format!("/pair {code}"),
    );
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/bluebubbles"))
        .header("x-bluebubbles-password", BLUEBUBBLES_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/api/v1/message/text", "Pairing complete")
        .await;
    assert!(
        pairing
            .lock()
            .unwrap()
            .is_authorized("bluebubbles", "+15550002222")
    );

    let body = bluebubbles_body(
        "bb-paired-1",
        "+15550002222",
        "iMessage;-;+15550002222",
        "hello paired bluebubbles",
    );
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/bluebubbles"))
        .header("x-bluebubbles-password", BLUEBUBBLES_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/api/v1/message/text", "echo: hello paired bluebubbles")
        .await;

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("LINE and BlueBubbles loops stop on the shutdown signal")
        .unwrap()
        .unwrap();
    assert_eq!(
        handler.sorted_texts(),
        ["hello paired bluebubbles", "hello paired line"]
    );
}

#[tokio::test]
async fn line_and_bluebubbles_reject_malformed_senders_and_chat_guids() {
    let provider = ProviderMock::spawn().await;
    let handler = Arc::new(EchoHandler::default());
    let config = NativeLoopConfig::new()
        .with_line(line_config(&provider.base))
        .unwrap()
        .with_bluebubbles(bluebubbles_config(&provider.base))
        .unwrap();
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing_gate(), &[]),
    );
    let ingress = IngressServer::spawn(
        supervisor
            .ingress_router()
            .expect("LINE and BlueBubbles ingress"),
    )
    .await;
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));

    let body = line_body("mallory", "line-message-malformed", "malformed LINE sender");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/line"))
        .header("x-line-signature", line_signature(&body))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 0 })
    );

    let body = bluebubbles_body(
        "bb-message-traversal",
        "+15550001111",
        "iMessage;+;../../escape",
        "traversal chat",
    );
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/bluebubbles"))
        .header("x-bluebubbles-password", BLUEBUBBLES_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 0 })
    );

    let body = json!({
        "type": "new-message",
        "data": {
            "guid": "bb-message-missing-handle",
            "text": "missing handle",
            "chatGuid": "iMessage;-;+15550001111",
            "dateCreated": i64::try_from(unix_millis()).unwrap_or(i64::MAX),
        },
    })
    .to_string();
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/bluebubbles"))
        .header("x-bluebubbles-password", BLUEBUBBLES_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 0 })
    );

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("LINE and BlueBubbles loops stop on the shutdown signal")
        .unwrap()
        .unwrap();
    assert_eq!(handler.turns().len(), 0);
    assert_eq!(provider.calls().len(), 0);
}

#[tokio::test]
async fn ntfy_loop_round_trips_callbacks_and_stops_on_signal() {
    let provider = ProviderMock::spawn().await;
    let handler = Arc::new(EchoHandler::default());
    let pairing = pairing_gate();
    let config = NativeLoopConfig::new()
        .with_ntfy(ntfy_config(&provider.base))
        .unwrap();
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing, &["ntfy:hermes_loop"]),
    );
    assert_eq!(supervisor.platforms(), &[NativeLoopPlatform::Ntfy]);
    let ingress = IngressServer::spawn(supervisor.ingress_router().expect("ntfy ingress")).await;
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));
    let ntfy = |body: String, bearer: &str| {
        ingress
            .client
            .post(ingress.url("/native/webhooks/ntfy"))
            .bearer_auth(bearer)
            .header("content-type", "application/json")
            .body(body)
    };

    let body = ntfy_body("hermes_loop", "ntfy-message-1", "hello ntfy");
    let response = ntfy(body.clone(), NTFY_WEBHOOK_TOKEN).send().await.unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 1 })
    );
    let sent = provider
        .wait_for_call("/hermes_loop", "echo: hello ntfy")
        .await;
    assert_eq!(sent.method, "POST");
    assert_eq!(
        sent.authorization.as_deref(),
        Some(format!("Bearer {NTFY_AUTH_TOKEN}").as_str())
    );
    assert_eq!(sent.body, "echo: hello ntfy");

    // Replaying the exact accepted callback is refused before another turn.
    let response = ntfy(body, NTFY_WEBHOOK_TOKEN).send().await.unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");

    // Forged and missing credentials never reach the handler.
    let forged = ntfy_body("hermes_loop", "ntfy-message-2", "forged ntfy");
    let response = ntfy(forged, "not-the-webhook-token").send().await.unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    let missing = ntfy_body("hermes_loop", "ntfy-message-3", "missing bearer");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/ntfy"))
        .header("content-type", "application/json")
        .body(missing)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");

    // An unauthorized topic cannot claim turns or reply capacity.
    let intruder = ntfy_body("intruder_loop", "ntfy-message-4", "intruder ntfy");
    let response = ntfy(intruder, NTFY_WEBHOOK_TOKEN).send().await.unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 0 })
    );
    wait_for_turns(&handler, 1).await;

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("ntfy loop stops on the shutdown signal")
        .unwrap()
        .unwrap();
    assert_eq!(handler.sorted_texts(), ["hello ntfy"]);
    let calls = provider.calls();
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.path == "/hermes_loop")
            .count(),
        1
    );
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.body.contains("intruder") || call.path == "/intruder_loop")
            .count(),
        0
    );
    for call in &calls {
        assert_no_secret(&call.body, &[NTFY_AUTH_TOKEN, NTFY_WEBHOOK_TOKEN]);
    }
}

#[tokio::test]
async fn home_assistant_loop_round_trips_and_classifies_shared_groups_per_entity() {
    let provider = ProviderMock::spawn().await;
    let handler = Arc::new(EchoHandler::default());
    let pairing = pairing_gate();
    let config = NativeLoopConfig::new()
        .with_home_assistant(home_assistant_config(&provider.base))
        .unwrap();
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing, &["home_assistant:user_1"]),
    );
    assert_eq!(supervisor.platforms(), &[NativeLoopPlatform::HomeAssistant]);
    let ingress =
        IngressServer::spawn(supervisor.ingress_router().expect("home assistant ingress")).await;
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));
    let notify_path = "/api/services/notify/mobile_app_phone";
    let webhook = HOME_ASSISTANT_WEBHOOK_TOKEN;
    let post = |body: String, bearer: Option<&str>| {
        let mut request = ingress
            .client
            .post(ingress.url("/native/webhooks/home_assistant"))
            .header("content-type", "application/json")
            .body(body);
        if let Some(bearer) = bearer {
            request = request.bearer_auth(bearer);
        }
        request
    };

    let body = home_assistant_notify_body("user_1", "ha-notify-1", "hello home assistant");
    let response = post(body.clone(), Some(webhook)).send().await.unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 1 })
    );
    let sent = provider
        .wait_for_call(notify_path, "echo: hello home assistant")
        .await;
    assert_eq!(sent.method, "POST");
    assert_eq!(
        sent.authorization.as_deref(),
        Some(format!("Bearer {HOME_ASSISTANT_ACCESS_TOKEN}").as_str())
    );

    // Replays, forged credentials, and missing bearers are refused.
    let response = post(body, Some(webhook)).send().await.unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
    let forged = home_assistant_notify_body("user_1", "ha-notify-2", "forged home assistant");
    let response = post(forged, Some("not-the-webhook-token"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let missing = home_assistant_notify_body("user_1", "ha-notify-3", "missing bearer");
    let response = post(missing, None).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    // Entity-keyed events are shared group chats with isolated sessions.
    for (entity, event_id, text) in [
        ("light.kitchen", "ha-kitchen-1", "turn on the kitchen light"),
        ("switch.garage", "ha-garage-1", "close the garage door"),
    ] {
        let body = home_assistant_entity_body(entity, event_id, text);
        let response = post(body, Some(webhook)).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }
    wait_for_turns(&handler, 3).await;
    let turns = handler.turns();
    let kitchen = find_turn(&turns, "light.kitchen");
    let garage = find_turn(&turns, "switch.garage");
    assert_eq!(kitchen.chat_type, "group");
    assert_eq!(garage.chat_type, "group");
    assert_eq!(kitchen.sender_id, "user_1");
    assert_ne!(kitchen.session_id, garage.session_id);

    // Entity channels never invoke a non-notify service: their replies are
    // dropped instead of being routed to another Home Assistant target.
    let calls = provider.calls();
    assert_eq!(
        calls.iter().filter(|call| call.path == notify_path).count(),
        1
    );
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.path.contains("light.") || call.path.contains("switch."))
            .count(),
        0
    );

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("home assistant loop stops on the shutdown signal")
        .unwrap()
        .unwrap();
    assert_eq!(
        handler.sorted_texts(),
        [
            "close the garage door",
            "hello home assistant",
            "turn on the kitchen light",
        ]
    );
}

#[tokio::test]
async fn ntfy_and_home_assistant_pairing_codes_admit_new_senders() {
    let provider = ProviderMock::spawn().await;
    let handler = Arc::new(EchoHandler::default());
    let pairing = pairing_gate();
    let config = NativeLoopConfig::new()
        .with_ntfy(ntfy_config(&provider.base))
        .unwrap()
        .with_home_assistant(home_assistant_config(&provider.base))
        .unwrap();
    let supervisor = NativeLoopSupervisor::new(
        config,
        Arc::clone(&handler) as Arc<dyn NativeTurnHandler>,
        sender_policy(&pairing, &[]),
    );
    assert_eq!(
        supervisor.platforms(),
        &[NativeLoopPlatform::Ntfy, NativeLoopPlatform::HomeAssistant]
    );
    let ingress = IngressServer::spawn(
        supervisor
            .ingress_router()
            .expect("ntfy and home assistant ingress"),
    )
    .await;
    let (stop, stop_receiver) = watch::channel(false);
    let running = tokio::spawn(supervisor.run(stop_receiver));
    let notify_path = "/api/services/notify/mobile_app_phone";

    let code = pairing.lock().unwrap().issue_code().unwrap();
    let body = ntfy_body("newpair_loop", "ntfy-pair-1", &format!("/pair {code}"));
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/ntfy"))
        .bearer_auth(NTFY_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/newpair_loop", "Pairing complete")
        .await;
    assert!(
        pairing
            .lock()
            .unwrap()
            .is_authorized("ntfy", "newpair_loop")
    );

    let body = ntfy_body("newpair_loop", "ntfy-paired-1", "hello paired ntfy");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/ntfy"))
        .bearer_auth(NTFY_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/newpair_loop", "echo: hello paired ntfy")
        .await;

    let code = pairing.lock().unwrap().issue_code().unwrap();
    let body = home_assistant_notify_body("user_2", "ha-pair-1", &format!("/pair {code}"));
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/home_assistant"))
        .bearer_auth(HOME_ASSISTANT_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call(notify_path, "Pairing complete")
        .await;
    assert!(
        pairing
            .lock()
            .unwrap()
            .is_authorized("home_assistant", "user_2")
    );

    let body = home_assistant_notify_body("user_2", "ha-paired-1", "hello paired home assistant");
    let response = ingress
        .client
        .post(ingress.url("/native/webhooks/home_assistant"))
        .bearer_auth(HOME_ASSISTANT_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call(notify_path, "echo: hello paired home assistant")
        .await;

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, running)
        .await
        .expect("ntfy and home assistant loops stop on the shutdown signal")
        .unwrap()
        .unwrap();
    assert_eq!(
        handler.sorted_texts(),
        ["hello paired home assistant", "hello paired ntfy"]
    );
}

#[tokio::test]
async fn google_chat_loop_round_trips_bearer_callbacks_and_stops_on_signal() {
    let provider = ProviderMock::spawn().await;
    let config = NativeLoopConfig::new()
        .with_google_chat(google_chat_config(&provider.base))
        .unwrap();
    assert_eq!(config.platforms(), &[NativeLoopPlatform::GoogleChat]);
    let mut loopback = LoopbackLoop::spawn(
        config,
        &[&format!("google_chat:{}", GOOGLE_USER_EMAIL.as_str())],
    )
    .await;
    let post = |body: String, bearer: Option<&str>| {
        let request = loopback
            .ingress
            .client
            .post(loopback.ingress.url("/native/webhooks/google_chat"))
            .header("content-type", "application/json")
            .body(body);
        match bearer {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    };

    let body = google_chat_body(
        "spaces/native",
        "ROOM",
        "spaces/native/messages/gc-message-1",
        GOOGLE_USER_EMAIL.as_str(),
        "hello google chat",
    );
    let response = post(body.clone(), Some(GOOGLE_CHAT_WEBHOOK_TOKEN.as_str()))
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 1 })
    );
    let sent = provider
        .wait_for_call("/v1/spaces/native/messages", "echo: hello google chat")
        .await;
    assert_eq!(sent.method, "POST");
    assert_eq!(
        sent.authorization.as_deref(),
        Some(format!("Bearer {}", GOOGLE_CHAT_BEARER_TOKEN.as_str()).as_str())
    );
    assert!(sent.body.contains("hello google chat"), "{}", sent.body);

    let response = post(body, Some(GOOGLE_CHAT_WEBHOOK_TOKEN.as_str()))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let padded = google_chat_body(
        "spaces/native",
        "ROOM",
        " spaces/native/messages/gc-message-1 ",
        GOOGLE_USER_EMAIL.as_str(),
        "replayed google chat",
    );
    let response = post(padded, Some(GOOGLE_CHAT_WEBHOOK_TOKEN.as_str()))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(loopback.handler.turns().len(), 1);

    let direct = google_chat_body(
        "spaces/direct",
        "DIRECT_MESSAGE",
        "spaces/direct/messages/gc-message-4",
        GOOGLE_USER_EMAIL.as_str(),
        "hello google dm",
    );
    let response = post(direct, Some(GOOGLE_CHAT_WEBHOOK_TOKEN.as_str()))
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let sent = provider
        .wait_for_call("/v1/spaces/direct/messages", "echo: hello google dm")
        .await;
    assert!(sent.body.contains("hello google dm"), "{}", sent.body);

    loopback.stop_and_join().await;
    wait_for_turns(&loopback.handler, 2).await;
    let turns = loopback.handler.turns();
    let room = find_turn(&turns, "spaces/native");
    let direct = find_turn(&turns, "spaces/direct");
    assert_eq!(room.chat_type, "group");
    assert_eq!(direct.chat_type, "dm");
    assert_ne!(room.session_id, direct.session_id);
    assert_eq!(
        loopback.handler.sorted_texts(),
        ["hello google chat", "hello google dm"]
    );
    let calls = provider.calls();
    for call in &calls {
        assert_no_secret(
            &call.body,
            &[
                GOOGLE_CHAT_BEARER_TOKEN.as_str(),
                GOOGLE_CHAT_WEBHOOK_TOKEN.as_str(),
            ],
        );
    }
}

#[tokio::test]
async fn google_chat_loop_refuses_forged_and_unauthorized_callbacks() {
    let provider = ProviderMock::spawn().await;
    let config = NativeLoopConfig::new()
        .with_google_chat(google_chat_config(&provider.base))
        .unwrap();
    let mut loopback = LoopbackLoop::spawn(
        config,
        &[&format!("google_chat:{}", GOOGLE_USER_EMAIL.as_str())],
    )
    .await;
    let post = |body: String, bearer: Option<&str>| {
        let request = loopback
            .ingress
            .client
            .post(loopback.ingress.url("/native/webhooks/google_chat"))
            .header("content-type", "application/json")
            .body(body);
        match bearer {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    };

    for (message_name, bearer) in [
        (
            "spaces/native/messages/gc-message-2",
            Some("not-the-webhook-token"),
        ),
        ("spaces/native/messages/gc-message-3", None),
    ] {
        let forged = google_chat_body(
            "spaces/native",
            "ROOM",
            message_name,
            GOOGLE_USER_EMAIL.as_str(),
            "forged google chat",
        );
        let response = post(forged, bearer).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    for index in 0..8 {
        let body = google_chat_body(
            "spaces/native",
            "ROOM",
            &format!("spaces/native/messages/gc-intruder-{index}"),
            GOOGLE_INTRUDER_EMAIL.as_str(),
            "intruder google chat",
        );
        let response = post(body, Some(GOOGLE_CHAT_WEBHOOK_TOKEN.as_str()))
            .send()
            .await
            .unwrap();
        let (status, text) = read_response(response).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!({ "accepted": 0 })
        );
    }
    assert_eq!(loopback.handler.turns().len(), 0);

    let body = google_chat_body(
        "spaces/native",
        "ROOM",
        "spaces/native/messages/gc-message-4",
        GOOGLE_USER_EMAIL.as_str(),
        "authorized after flood",
    );
    let response = post(body, Some(GOOGLE_CHAT_WEBHOOK_TOKEN.as_str()))
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/v1/spaces/native/messages", "echo: authorized after flood")
        .await;
    assert_eq!(loopback.handler.turns().len(), 1);

    loopback.stop_and_join().await;
    let calls = provider.calls();
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.body.contains("intruder") || call.body.contains("forged"))
            .count(),
        0
    );

    let after = google_chat_body(
        "spaces/native",
        "ROOM",
        "spaces/native/messages/gc-after",
        GOOGLE_USER_EMAIL.as_str(),
        "after shutdown",
    );
    let response = loopback
        .ingress
        .client
        .post(loopback.ingress.url("/native/webhooks/google_chat"))
        .header("content-type", "application/json")
        .bearer_auth(GOOGLE_CHAT_WEBHOOK_TOKEN.as_str())
        .body(after)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

/// The Google Chat loop authenticates the bearer credential before the
/// request body is parsed, so an unauthenticated caller with malformed JSON
/// is answered with the 401 auth failure rather than a 400 parse error.
#[tokio::test]
async fn google_chat_loop_authenticates_before_parsing_the_body() {
    let provider = ProviderMock::spawn().await;
    let config = NativeLoopConfig::new()
        .with_google_chat(google_chat_config(&provider.base))
        .unwrap();
    let mut loopback = LoopbackLoop::spawn(
        config,
        &[&format!("google_chat:{}", GOOGLE_USER_EMAIL.as_str())],
    )
    .await;
    let post = |body: String, bearer: Option<&str>| {
        let request = loopback
            .ingress
            .client
            .post(loopback.ingress.url("/native/webhooks/google_chat"))
            .header("content-type", "application/json")
            .body(body);
        match bearer {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    };

    for bearer in [None, Some("not-the-webhook-token")] {
        let response = post("{ not valid json".to_owned(), bearer)
            .send()
            .await
            .unwrap();
        let (status, text) = read_response(response).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{text}");
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!({ "error": "Native webhook authentication failed" })
        );
    }
    assert_eq!(loopback.handler.turns().len(), 0);

    // An authenticated caller with the same malformed body reaches the
    // parser and is answered with the 400 JSON refusal.
    let response = post(
        "{ not valid json".to_owned(),
        Some(GOOGLE_CHAT_WEBHOOK_TOKEN.as_str()),
    )
    .send()
    .await
    .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "error": "Native webhook body must be JSON" })
    );
    assert_eq!(loopback.handler.turns().len(), 0);

    loopback.stop_and_join().await;
}

#[tokio::test]
async fn weixin_loop_round_trips_signed_callbacks_and_stops_on_signal() {
    let provider = ProviderMock::spawn().await;
    let config = NativeLoopConfig::new()
        .with_weixin(weixin_config(&provider.base))
        .unwrap();
    assert_eq!(config.platforms(), &[NativeLoopPlatform::Weixin]);
    let mut loopback = LoopbackLoop::spawn(config, &["weixin:openid_allowed"]).await;
    let post = |body: String, timestamp: &str, nonce: &str, signature: &str| {
        loopback
            .ingress
            .client
            .post(loopback.ingress.url(&format!(
                "/native/webhooks/weixin?timestamp={timestamp}&nonce={nonce}&msg_signature={signature}"
            )))
            .header("content-type", "text/xml")
            .body(body)
    };

    let timestamp = unix_secs();
    let echo_url = loopback.ingress.url(&format!(
        "/native/webhooks/weixin?timestamp={timestamp}&nonce=echo-nonce&signature={}&echostr=echo-challenge-42",
        weixin_signature(&timestamp, "echo-nonce"),
    ));
    let response = loopback.ingress.client.get(&echo_url).send().await.unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(text, "echo-challenge-42");

    // The vendor may repeat the GET handshake; it must stay idempotent and
    // must not consume replay state that later POST callbacks need.
    let response = loopback.ingress.client.get(&echo_url).send().await.unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(text, "echo-challenge-42");

    let bad_echo = loopback.ingress.url(&format!(
        "/native/webhooks/weixin?timestamp={timestamp}&nonce=echo-nonce&signature=0000000000000000000000000000000000000000&echostr=echo-challenge-42",
    ));
    let response = loopback.ingress.client.get(bad_echo).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let timestamp = unix_secs();
    let (body, signature) = signed_weixin_callback(
        "openid_allowed",
        "1001",
        "hello weixin",
        &timestamp,
        "nonce-1",
    );
    let response = post(body.clone(), &timestamp, "nonce-1", &signature)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 1 })
    );
    let sent = provider
        .wait_for_call("/cgi-bin/message/custom/send", "echo: hello weixin")
        .await;
    assert!(
        sent.query
            .contains(&format!("access_token={}", WEIXIN_ACCESS_TOKEN.as_str())),
        "{}",
        sent.query
    );
    assert!(sent.body.contains("openid_allowed"), "{}", sent.body);

    let response = post(body, &timestamp, "nonce-1", &signature)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let timestamp = unix_secs();
    let (padded, signature) = signed_weixin_callback(
        "openid_allowed",
        " 1001 ",
        "replayed weixin",
        &timestamp,
        "nonce-2",
    );
    let response = post(padded, &timestamp, "nonce-2", &signature)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(loopback.handler.turns().len(), 1);
    assert_eq!(
        provider
            .calls()
            .iter()
            .filter(|call| call.path == "/cgi-bin/message/custom/send")
            .count(),
        1
    );

    loopback.stop_and_join().await;
    wait_for_turns(&loopback.handler, 1).await;
    let turns = loopback.handler.turns();
    assert_eq!(turns[0].channel_id, WEIXIN_ACCOUNT_ID);
    assert_eq!(turns[0].chat_type, "dm");
    assert_eq!(turns[0].sender_id, "openid_allowed");
    assert_eq!(loopback.handler.sorted_texts(), ["hello weixin"]);
    assert!(
        provider
            .calls()
            .iter()
            .any(|call| call.path == "/cgi-bin/token")
    );
}

#[tokio::test]
async fn weixin_loop_rejects_forged_stale_and_unauthorized_callbacks() {
    let provider = ProviderMock::spawn().await;
    let config = NativeLoopConfig::new()
        .with_weixin(weixin_config(&provider.base))
        .unwrap();
    let mut loopback = LoopbackLoop::spawn(config, &["weixin:openid_allowed"]).await;
    let post = |body: String, timestamp: &str, nonce: &str, signature: &str| {
        loopback
            .ingress
            .client
            .post(loopback.ingress.url(&format!(
                "/native/webhooks/weixin?timestamp={timestamp}&nonce={nonce}&msg_signature={signature}"
            )))
            .header("content-type", "text/xml")
            .body(body)
    };

    let timestamp = unix_secs();
    let plaintext = weixin_xml_body("openid_allowed", "1000", "unsigned plaintext");
    let response = post(plaintext, &timestamp, "plaintext", "")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let (forged, _) = signed_weixin_callback(
        "openid_allowed",
        "1002",
        "forged weixin",
        &timestamp,
        "nonce-3",
    );
    let forged_signature = "0".repeat(40);
    let response = post(forged, &timestamp, "nonce-3", &forged_signature)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let stale_seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        .saturating_sub(400)
        .to_string();
    let (stale_body, stale_signature) = signed_weixin_callback(
        "openid_allowed",
        "1003",
        "stale weixin",
        &stale_seconds,
        "nonce-4",
    );
    let response = post(stale_body, &stale_seconds, "nonce-4", &stale_signature)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    for index in 0..8 {
        let timestamp = unix_secs();
        let nonce = format!("intruder-{index}");
        let (body, signature) = signed_weixin_callback(
            "openid_intruder",
            &format!("9{index:03}"),
            "intruder weixin",
            &timestamp,
            &nonce,
        );
        let response = post(body, &timestamp, &nonce, &signature)
            .send()
            .await
            .unwrap();
        let (status, text) = read_response(response).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!({ "accepted": 0 })
        );
    }
    assert_eq!(loopback.handler.turns().len(), 0);

    // An unauthorized sender's callback is dropped before its replay key
    // commits, so repeating the exact same signed tuple is re-verified and
    // dropped again rather than being answered as a replay.
    let retry_timestamp = unix_secs();
    let (retry, retry_signature) = signed_weixin_callback(
        "openid_intruder",
        "1004",
        "unauthorized retry",
        &retry_timestamp,
        "nonce-unauthorized",
    );
    for _ in 0..2 {
        let response = post(
            retry.clone(),
            &retry_timestamp,
            "nonce-unauthorized",
            &retry_signature,
        )
        .send()
        .await
        .unwrap();
        let (status, text) = read_response(response).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!({ "accepted": 0 })
        );
    }
    assert_eq!(loopback.handler.turns().len(), 0);

    let timestamp = unix_secs();
    let (body, signature) = signed_weixin_callback(
        "openid_allowed",
        "1005",
        "second weixin",
        &timestamp,
        "nonce-5",
    );
    let response = post(body, &timestamp, "nonce-5", &signature)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/cgi-bin/message/custom/send", "echo: second weixin")
        .await;
    assert_eq!(loopback.handler.turns().len(), 1);

    loopback.stop_and_join().await;
    let calls = provider.calls();
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.body.contains("intruder") || call.body.contains("forged"))
            .count(),
        0
    );
}

#[tokio::test]
async fn qq_loop_round_trips_ed25519_callbacks_and_stops_on_signal() {
    let provider = ProviderMock::spawn().await;
    let config = NativeLoopConfig::new()
        .with_qq(qq_config(&provider.base))
        .unwrap();
    assert_eq!(config.platforms(), &[NativeLoopPlatform::Qq]);
    let mut loopback = LoopbackLoop::spawn(config, &["qq:openid_allowed"]).await;
    let post = |body: String, timestamp: &str, signature: &str| {
        loopback
            .ingress
            .client
            .post(loopback.ingress.url("/native/webhooks/qq"))
            .header("content-type", "application/json")
            .header("x-signature-timestamp", timestamp)
            .header("x-signature-ed25519", signature)
            .body(body)
    };
    let signed = |body: &str| {
        let timestamp = unix_secs();
        let signature = qq_sign(&timestamp, body.as_bytes());
        (timestamp, signature)
    };

    let event_ts = unix_secs();
    let plain_token = "loopbackPlainText42";
    let challenge_body = qq_validation_body(&event_ts, plain_token);
    let (timestamp, signature) = signed(&challenge_body);
    let response = post(challenge_body, &timestamp, &signature)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({
            "plain_token": plain_token,
            "signature": qq_challenge_signature(&event_ts, plain_token),
        })
    );

    let body = qq_body("qq-1", "openid_allowed", "hello qq");
    let (timestamp, signature) = signed(&body);
    let response = post(body.clone(), &timestamp, &signature)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({ "accepted": 1 })
    );
    let token = provider
        .wait_for_call("/app/getAppAccessToken", "clientSecret")
        .await;
    assert_eq!(token.method, "POST");
    assert!(token.body.contains(QQ_BOT_APP_ID), "{}", token.body);
    let sent = provider
        .wait_for_call("/v2/users/openid_allowed/messages", "echo: hello qq")
        .await;
    assert_eq!(
        sent.authorization.as_deref(),
        Some(format!("QQBot {}", QQ_ACCESS_TOKEN.as_str()).as_str())
    );
    assert!(sent.body.contains("hello qq"), "{}", sent.body);

    let response = post(body, &timestamp, &signature).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let group = qq_group_body("qq-2", "openid_allowed", "group_1", "hello qq group");
    let (timestamp, signature) = signed(&group);
    let response = post(group, &timestamp, &signature).send().await.unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let sent = provider
        .wait_for_call("/v2/groups/group_1/messages", "echo: hello qq group")
        .await;
    assert!(sent.body.contains("hello qq group"), "{}", sent.body);

    loopback.stop_and_join().await;
    wait_for_turns(&loopback.handler, 2).await;
    let turns = loopback.handler.turns();
    let direct = find_turn(&turns, "openid_allowed");
    let group = find_turn(&turns, "group:group_1");
    assert_eq!(direct.chat_type, "dm");
    assert_eq!(group.chat_type, "group");
    assert_eq!(
        loopback.handler.sorted_texts(),
        ["hello qq", "hello qq group"]
    );
    let calls = provider.calls();
    for call in &calls {
        if call.path != "/app/getAppAccessToken" {
            assert_no_secret(
                &call.body,
                &[QQ_BOT_SECRET.as_str(), QQ_ED25519_SEED.as_str()],
            );
        }
    }
}

#[tokio::test]
async fn qq_loop_rejects_forged_stale_and_padded_callbacks() {
    let provider = ProviderMock::spawn().await;
    let config = NativeLoopConfig::new()
        .with_qq(qq_config(&provider.base))
        .unwrap();
    let mut loopback = LoopbackLoop::spawn(config, &["qq:openid_allowed"]).await;
    let post = |body: String, timestamp: &str, signature: &str| {
        loopback
            .ingress
            .client
            .post(loopback.ingress.url("/native/webhooks/qq"))
            .header("content-type", "application/json")
            .header("x-signature-timestamp", timestamp)
            .header("x-signature-ed25519", signature)
            .body(body)
    };
    let signed = |body: &str| {
        let timestamp = unix_secs();
        let signature = qq_sign(&timestamp, body.as_bytes());
        (timestamp, signature)
    };

    let forged = qq_body("qq-forged", "openid_allowed", "forged qq");
    let (timestamp, _) = signed(&forged);
    let response = post(forged, &timestamp, &"0".repeat(64))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let unsigned = qq_body("qq-unsigned", "openid_allowed", "missing signature");
    let response = loopback
        .ingress
        .client
        .post(loopback.ingress.url("/native/webhooks/qq"))
        .header("content-type", "application/json")
        .body(unsigned)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let stale_body = qq_body("qq-stale", "openid_allowed", "stale qq");
    let stale_seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        .saturating_sub(400)
        .to_string();
    let stale_signature = qq_sign(&stale_seconds, stale_body.as_bytes());
    let response = post(stale_body, &stale_seconds, &stale_signature)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let body = qq_body("qq-1", "openid_allowed", "hello qq");
    let (timestamp, signature) = signed(&body);
    let response = post(body.clone(), &timestamp, &signature)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let padded = qq_body(" qq-1 ", "openid_allowed", "replayed qq");
    let (timestamp, signature) = signed(&padded);
    let response = post(padded, &timestamp, &signature).send().await.unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(loopback.handler.turns().len(), 1);
    provider
        .wait_for_call("/v2/users/openid_allowed/messages", "echo: hello qq")
        .await;

    for index in 0..8 {
        let body = qq_body(
            &format!("qq-intruder-{index}"),
            "openid_intruder",
            "intruder qq",
        );
        let (timestamp, signature) = signed(&body);
        let response = post(body, &timestamp, &signature).send().await.unwrap();
        let (status, text) = read_response(response).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!({ "accepted": 0 })
        );
    }
    assert_eq!(loopback.handler.turns().len(), 1);

    // An unauthorized sender's callback is dropped before its replay key
    // commits, so repeating the exact same signed tuple is re-verified and
    // dropped again rather than being answered as a replay.
    let retry = qq_body(
        "qq-unauthorized-retry",
        "openid_intruder",
        "unauthorized retry",
    );
    let (retry_timestamp, retry_signature) = signed(&retry);
    for _ in 0..2 {
        let response = post(retry.clone(), &retry_timestamp, &retry_signature)
            .send()
            .await
            .unwrap();
        let (status, text) = read_response(response).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap(),
            json!({ "accepted": 0 })
        );
    }
    assert_eq!(loopback.handler.turns().len(), 1);

    loopback.stop_and_join().await;
    let calls = provider.calls();
    assert_eq!(
        calls
            .iter()
            .filter(|call| call.body.contains("intruder") || call.body.contains("forged"))
            .count(),
        0
    );
}

/// The QQ loop fails closed at mount time unless the Ed25519 signing seed
/// itself is configured: a bare public key verifies webhook signatures but
/// cannot answer the opcode 13 validation challenges the loop signs.
#[test]
fn qq_loop_without_an_ed25519_signing_seed_fails_closed() {
    let public = hex::encode(ed25519_public_key(&qq_seed()));
    let verify_only = QqConfig::new_with_private_access(
        "http://127.0.0.1:9",
        QQ_BOT_APP_ID,
        QQ_BOT_SECRET.as_str(),
        "qq-loopback-hmac-bridge-secret",
        true,
    )
    .unwrap()
    .with_ed25519_public_key_hex(&public)
    .unwrap();
    assert!(verify_only.has_ed25519());
    assert!(!verify_only.has_ed25519_seed());
    let error = NativeLoopConfig::new().with_qq(verify_only).unwrap_err();
    assert!(matches!(error, HermesError::Config(_)), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("QQ_ED25519_SEED"), "{message}");
    assert_no_secret(
        &message,
        &[QQ_BOT_SECRET.as_str(), QQ_ED25519_SEED.as_str()],
    );

    let seeded = QqConfig::new_with_private_access(
        "http://127.0.0.1:9",
        QQ_BOT_APP_ID,
        QQ_BOT_SECRET.as_str(),
        "qq-loopback-hmac-bridge-secret",
        true,
    )
    .unwrap()
    .with_ed25519_seed_hex(QQ_ED25519_SEED.as_str())
    .unwrap();
    assert!(
        NativeLoopConfig::new()
            .with_qq(seeded)
            .is_ok_and(|config| config.platforms() == [NativeLoopPlatform::Qq])
    );
}

#[tokio::test]
async fn weixin_reply_delivery_fails_closed_on_a_nonzero_errcode() {
    let (address, calls) = spawn_weixin_errcode_mock().await;
    let base = format!("http://{address}");
    let config = NativeLoopConfig::new()
        .with_weixin(weixin_config(&base))
        .unwrap();
    let mut loopback = LoopbackLoop::spawn(config, &["weixin:openid_allowed"]).await;
    let send = |message_id: &str, text: &str| {
        let timestamp = unix_secs();
        let nonce = format!("nonce-{message_id}");
        let (body, signature) =
            signed_weixin_callback("openid_allowed", message_id, text, &timestamp, &nonce);
        loopback
            .ingress
            .client
            .post(loopback.ingress.url(&format!(
                "/native/webhooks/weixin?timestamp={timestamp}&nonce={nonce}&msg_signature={signature}"
            )))
            .header("content-type", "text/xml")
            .body(body)
    };
    let recorded = |path: &str| {
        calls
            .lock()
            .unwrap()
            .iter()
            .filter(|call| call.path == path)
            .count()
    };

    let response = send("2001", "errcode probe").send().await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    wait_for_turns(&loopback.handler, 1).await;
    wait_for_provider_count(&calls, "/cgi-bin/token", 2).await;
    wait_for_provider_count(&calls, "/cgi-bin/message/custom/send", 2).await;
    assert_eq!(recorded("/cgi-bin/token"), 2);
    assert_eq!(recorded("/cgi-bin/message/custom/send"), 2);

    let response = send("2002", "second errcode probe").send().await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    wait_for_turns(&loopback.handler, 2).await;
    wait_for_provider_count(&calls, "/cgi-bin/message/custom/send", 4).await;
    assert_eq!(recorded("/cgi-bin/token"), 3);
    assert_eq!(recorded("/cgi-bin/message/custom/send"), 4);

    loopback.stop_and_join().await;
    assert_eq!(
        loopback.handler.sorted_texts(),
        ["errcode probe", "second errcode probe"]
    );
}

/// Mock that answers the Weixin token endpoint but returns an expired-token
/// errcode on every message send, so the errcode inspection is observable
/// through the single token refresh and retry.
async fn spawn_weixin_errcode_mock() -> (SocketAddr, Arc<Mutex<Vec<ProviderCall>>>) {
    let calls: Arc<Mutex<Vec<ProviderCall>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&calls);
    let app = Router::new().fallback(move |request: Request<Body>| {
        let recorded = Arc::clone(&recorded);
        async move {
            let method = request.method().to_string();
            let path = request.uri().path().to_owned();
            let body = to_bytes(request.into_body(), 256 * 1024)
                .await
                .unwrap_or_default();
            let response = if path == "/cgi-bin/token" {
                (
                    StatusCode::OK,
                    axum::Json(json!({
                        "errcode": 0,
                        "errmsg": "ok",
                        "access_token": WEIXIN_ACCESS_TOKEN.as_str(),
                        "expires_in": 7200,
                    })),
                )
            } else {
                (
                    StatusCode::OK,
                    axum::Json(json!({
                        "errcode": 40001,
                        "errmsg": "invalid credential, access_token is invalid or not latest",
                    })),
                )
            };
            recorded.lock().unwrap().push(ProviderCall {
                method,
                path,
                query: String::new(),
                authorization: None,
                body: String::from_utf8_lossy(&body).into_owned(),
            });
            response
        }
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (address, calls)
}

#[test]
fn ntfy_and_home_assistant_outbound_and_relay_only_configs_stay_unmounted() {
    let cases: [Vec<(&str, &str)>; 6] = [
        vec![("NTFY_SERVER_URL", "https://ntfy.example.org")],
        vec![
            ("NTFY_SERVER_URL", "https://ntfy.example.org"),
            ("NTFY_AUTH_TOKEN", NTFY_AUTH_TOKEN),
        ],
        vec![("NTFY_WEBHOOK_TOKEN", NTFY_WEBHOOK_TOKEN)],
        vec![("HOME_ASSISTANT_WEBHOOK_TOKEN", HOME_ASSISTANT_WEBHOOK_TOKEN)],
        vec![
            (
                "HOME_ASSISTANT_API_BASE",
                "https://home-assistant.example.org",
            ),
            ("HOME_ASSISTANT_ACCESS_TOKEN", HOME_ASSISTANT_ACCESS_TOKEN),
        ],
        vec![
            ("NTFY_WEBHOOK_TOKEN", NTFY_WEBHOOK_TOKEN),
            ("HOME_ASSISTANT_WEBHOOK_TOKEN", HOME_ASSISTANT_WEBHOOK_TOKEN),
            ("QQ_WEBHOOK_TOKEN", "qq-relay-only-token"),
        ],
    ];
    for entries in cases {
        let config = NativeLoopConfig::from_secret_scope(&secret_scope(&entries)).unwrap();
        assert_eq!(
            config.platforms().len(),
            0,
            "a native loop mounted for {entries:?}"
        );
        let supervisor = NativeLoopSupervisor::new(
            config,
            Arc::new(EchoHandler::default()),
            sender_policy(&pairing_gate(), &[]),
        );
        assert_eq!(supervisor.platforms().len(), 0);
        assert!(supervisor.ingress_router().is_none());
    }
}

#[tokio::test]
async fn gateway_mounts_line_and_bluebubbles_beside_the_api_and_stops_on_signal() {
    let provider = ProviderMock::spawn().await;
    let harness =
        GatewayHarness::new_with_replies(&["LINE agent reply", "BlueBubbles agent reply"]);
    let config = NativeLoopConfig::new()
        .with_line(line_config(&provider.base))
        .unwrap()
        .with_bluebubbles(bluebubbles_config(&provider.base))
        .unwrap();
    let supervisor = NativeLoopSupervisor::new(
        config,
        harness.handler(),
        sender_policy(
            &harness.state.pairing,
            &["line:Uallowed", "bluebubbles:+15550001111"],
        ),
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

    let body = line_body("Uallowed", "line-gateway-1", "hello gateway line");
    let response = harness
        .client
        .post(harness.url("/native/webhooks/line"))
        .header("x-line-signature", line_signature(&body))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/v2/bot/message/push", "LINE agent reply")
        .await;

    let body = bluebubbles_body(
        "bb-gateway-1",
        "+15550001111",
        "iMessage;-;+15550001111",
        "hello gateway bluebubbles",
    );
    let response = harness
        .client
        .post(harness.url("/native/webhooks/bluebubbles"))
        .header("x-bluebubbles-password", BLUEBUBBLES_WEBHOOK_TOKEN)
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    let (status, text) = read_response(response).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    provider
        .wait_for_call("/api/v1/message/text", "BlueBubbles agent reply")
        .await;

    stop.send(true).unwrap();
    tokio::time::timeout(STOP_TIMEOUT, server)
        .await
        .expect("gateway and native loops stop on the shutdown signal")
        .unwrap()
        .unwrap();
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

    let irc_domain = ["example", "invalid"].join(".");
    write
        .write_all(
            format!(
                concat!(
                    ":irc.example.invalid 001 hermes :Welcome\r\n",
                    "PING :loopback-token\r\n",
                    ":mallory!m@{domain} PRIVMSG #hermes :drop me\r\n",
                    ":hermes!h@{domain} PRIVMSG #hermes :own echo\r\n",
                    ":alice!a@{domain} PRIVMSG #hermes :hello irc\r\n",
                    ":alice!a@{domain} PRIVMSG hermes :hello direct\r\n",
                ),
                domain = irc_domain,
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
        ("LINE_CHANNEL_SECRET", LINE_CHANNEL_SECRET),
        ("NTFY_WEBHOOK_TOKEN", NTFY_WEBHOOK_TOKEN),
        ("HOME_ASSISTANT_WEBHOOK_TOKEN", HOME_ASSISTANT_WEBHOOK_TOKEN),
        (
            "GOOGLE_CHAT_WEBHOOK_TOKEN",
            GOOGLE_CHAT_WEBHOOK_TOKEN.as_str(),
        ),
        ("WEIXIN_WEBHOOK_TOKEN", "weixin-relay-only-token"),
        ("QQ_WEBHOOK_TOKEN", "qq-relay-only-token"),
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

    let outbound_only = secret_scope(&[
        ("LINE_CHANNEL_ACCESS_TOKEN", LINE_ACCESS_TOKEN),
        ("BLUEBUBBLES_SERVER_URL", "https://bluebubbles.example.org"),
        ("BLUEBUBBLES_SERVER_PASSWORD", BLUEBUBBLES_SERVER_PASSWORD),
        (
            "GOOGLE_CHAT_BEARER_TOKEN",
            GOOGLE_CHAT_BEARER_TOKEN.as_str(),
        ),
        ("WEIXIN_APP_ID", WEIXIN_APP_ID),
        ("WEIXIN_APP_SECRET", WEIXIN_APP_SECRET.as_str()),
        ("QQ_BOT_APP_ID", QQ_BOT_APP_ID),
        ("QQ_BOT_SECRET", QQ_BOT_SECRET.as_str()),
    ]);
    let config = NativeLoopConfig::from_secret_scope(&outbound_only).unwrap();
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
fn bluebubbles_outbound_only_keeps_gateway_startup_open() {
    let outbound_only = secret_scope(&[
        ("BLUEBUBBLES_SERVER_URL", "https://bluebubbles.example.org"),
        ("BLUEBUBBLES_SERVER_PASSWORD", BLUEBUBBLES_SERVER_PASSWORD),
    ]);
    let config = NativeLoopConfig::from_secret_scope(&outbound_only).unwrap();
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
    let secrets: Vec<&str> = push_secrets()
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
    let cases: [PartialConfigCase<'_>; 12] = [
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
            &[("WECOM_ENCODING_AES_KEY", SECRET_SENTINEL)],
            "WeCom",
            &[
                "WECOM_CORP_ID",
                "WECOM_SECRET",
                "WECOM_AGENT_ID",
                "WECOM_CALLBACK_TOKEN",
            ],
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
        (
            &[
                ("LINE_API_BASE", "https://api.line.me"),
                ("LINE_CHANNEL_ACCESS_TOKEN", SECRET_SENTINEL),
            ],
            "LINE",
            &["LINE_CHANNEL_SECRET"],
        ),
        (
            &[("BLUEBUBBLES_WEBHOOK_TOKEN", SECRET_SENTINEL)],
            "BlueBubbles",
            &["BLUEBUBBLES_SERVER_URL", "BLUEBUBBLES_SERVER_PASSWORD"],
        ),
        (
            &[
                ("BLUEBUBBLES_SERVER_URL", "https://bluebubbles.example.org"),
                ("BLUEBUBBLES_WEBHOOK_TOKEN", SECRET_SENTINEL),
            ],
            "BlueBubbles",
            &["BLUEBUBBLES_SERVER_PASSWORD"],
        ),
        (
            &[("BLUEBUBBLES_SERVER_URL", "https://bluebubbles.example.org")],
            "BlueBubbles",
            &["BLUEBUBBLES_SERVER_PASSWORD", "BLUEBUBBLES_WEBHOOK_TOKEN"],
        ),
        (
            &[
                ("BLUEBUBBLES_SERVER_PASSWORD", SECRET_SENTINEL),
                ("BLUEBUBBLES_WEBHOOK_TOKEN", BLUEBUBBLES_WEBHOOK_TOKEN),
            ],
            "BlueBubbles",
            &["BLUEBUBBLES_SERVER_URL"],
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

/// Google Chat, Weixin, and QQ native-only keys must appear as complete sets;
/// partial sets fail closed naming the missing keys without leaking values.
#[test]
fn google_chat_weixin_qq_partial_configs_fail_closed_without_leaking_secrets() {
    type PartialNativeCase<'a> = (&'a [(&'a str, &'a str)], &'a str, &'a [&'a str]);
    let cases: [PartialNativeCase<'_>; 7] = [
        (
            &[("GOOGLE_CHAT_API_BASE", "https://chat.example.org")],
            "Google Chat",
            &["GOOGLE_CHAT_BEARER_TOKEN", "GOOGLE_CHAT_WEBHOOK_TOKEN"],
        ),
        (
            &[
                ("GOOGLE_CHAT_BEARER_TOKEN", SECRET_SENTINEL),
                ("GOOGLE_CHAT_API_BASE", "https://chat.example.org"),
            ],
            "Google Chat",
            &["GOOGLE_CHAT_WEBHOOK_TOKEN"],
        ),
        (
            &[
                ("GOOGLE_CHAT_WEBHOOK_TOKEN", SECRET_SENTINEL),
                ("GOOGLE_CHAT_API_BASE", "https://chat.example.org"),
            ],
            "Google Chat",
            &["GOOGLE_CHAT_BEARER_TOKEN"],
        ),
        (
            &[("WEIXIN_CALLBACK_TOKEN", SECRET_SENTINEL)],
            "Weixin",
            &[
                "WEIXIN_APP_ID",
                "WEIXIN_APP_SECRET",
                "WEIXIN_ENCODING_AES_KEY",
            ],
        ),
        (
            &[("WEIXIN_APP_ID", WEIXIN_APP_ID)],
            "Weixin",
            &[
                "WEIXIN_APP_SECRET",
                "WEIXIN_CALLBACK_TOKEN",
                "WEIXIN_ENCODING_AES_KEY",
            ],
        ),
        (
            &[("QQ_ED25519_SEED", SECRET_SENTINEL)],
            "QQ",
            &["QQ_BOT_APP_ID", "QQ_BOT_SECRET"],
        ),
        (
            &[("QQ_BOT_APP_ID", QQ_BOT_APP_ID)],
            "QQ",
            &["QQ_BOT_SECRET", "QQ_ED25519_SEED"],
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

/// Home Assistant native-only keys must appear as a complete triple; partial
/// sets fail closed naming the missing keys without leaking their values.
#[test]
fn home_assistant_partial_native_configs_fail_closed_without_leaking_secrets() {
    type PartialHomeAssistantCase<'a> = (&'a [(&'a str, &'a str)], &'a [&'a str]);
    let cases: [PartialHomeAssistantCase<'_>; 4] = [
        (
            &[(
                "HOME_ASSISTANT_API_BASE",
                "https://home-assistant.example.org",
            )],
            &[
                "HOME_ASSISTANT_ACCESS_TOKEN",
                "HOME_ASSISTANT_WEBHOOK_TOKEN",
            ],
        ),
        (
            &[("HOME_ASSISTANT_ACCESS_TOKEN", SECRET_SENTINEL)],
            &["HOME_ASSISTANT_API_BASE", "HOME_ASSISTANT_WEBHOOK_TOKEN"],
        ),
        (
            &[
                (
                    "HOME_ASSISTANT_API_BASE",
                    "https://home-assistant.example.org",
                ),
                ("HOME_ASSISTANT_WEBHOOK_TOKEN", SECRET_SENTINEL),
            ],
            &["HOME_ASSISTANT_ACCESS_TOKEN"],
        ),
        (
            &[
                ("HOME_ASSISTANT_ACCESS_TOKEN", SECRET_SENTINEL),
                ("HOME_ASSISTANT_WEBHOOK_TOKEN", HOME_ASSISTANT_WEBHOOK_TOKEN),
            ],
            &["HOME_ASSISTANT_API_BASE"],
        ),
    ];
    for (entries, missing) in cases {
        let error = NativeLoopConfig::from_secret_scope(&secret_scope(entries)).unwrap_err();
        assert!(matches!(error, HermesError::Config(_)), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("Home Assistant"), "{message}");
        for key in missing {
            assert!(message.contains(key), "{message} should name {key}");
        }
        assert_no_secret(&message, &[SECRET_SENTINEL]);
        assert_no_secret(&format!("{error:?}"), &[SECRET_SENTINEL]);
    }
}

#[test]
fn invalid_native_loop_values_fail_closed_without_leaking_secrets() {
    let replace = |key: &'static str, value: &'static str| {
        let mut entries = full_secret_entries();
        if let Some((_, current)) = entries.iter_mut().find(|(entry, _)| *entry == key) {
            *current = value;
        } else {
            entries.push((key, value));
        }
        entries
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
        (
            replace("WECOM_ENCODING_AES_KEY", "not-a-canonical-key"),
            "WeCom",
        ),
        (replace("LINE_API_BASE", "http://10.0.0.8"), "LINE"),
        (
            replace("BLUEBUBBLES_SERVER_URL", "http://10.0.0.8"),
            "BlueBubbles",
        ),
        (replace("NTFY_SERVER_URL", "http://10.0.0.8"), "ntfy"),
        (replace("NTFY_WEBHOOK_TOKEN", "bad\ntoken"), "ntfy"),
        (replace("NTFY_AUTH_TOKEN", "bad\ntoken"), "ntfy"),
        (
            replace("HOME_ASSISTANT_API_BASE", "http://10.0.0.8"),
            "Home Assistant",
        ),
        (
            replace("HOME_ASSISTANT_WEBHOOK_TOKEN", "bad\ntoken"),
            "Home Assistant",
        ),
        (
            replace("HOME_ASSISTANT_ACCESS_TOKEN", "bad\ntoken"),
            "Home Assistant",
        ),
        (
            replace("GOOGLE_CHAT_API_BASE", "http://10.0.0.8"),
            "Google Chat",
        ),
        (
            replace("GOOGLE_CHAT_BEARER_TOKEN", "bad\ntoken"),
            "Google Chat",
        ),
        (
            replace("GOOGLE_CHAT_WEBHOOK_TOKEN", "bad\ntoken"),
            "Google Chat",
        ),
        (replace("WEIXIN_API_BASE", "http://10.0.0.8"), "Weixin"),
        (replace("WEIXIN_CALLBACK_TOKEN", "bad\ntoken"), "Weixin"),
        (replace("QQ_ED25519_SEED", "not-hex"), "QQ"),
        (replace("QQ_API_BASE", "http://10.0.0.8"), "QQ"),
        (replace("QQ_TOKEN_URL", "http://10.0.0.8"), "QQ"),
        (replace("QQ_BOT_APP_ID", "bad id!"), "QQ"),
    ];
    let secrets: Vec<&str> = push_secrets()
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
    for slug in [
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
    ] {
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
