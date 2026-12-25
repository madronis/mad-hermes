#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]

//! Loopback integration coverage for DingTalk, Feishu, WeCom, Weixin, QQ,
//! and Home Assistant adapters.
//!
//! Every test drives a real adapter through its native handshake, challenge,
//! or signed-webhook entry point and completes the conversation turn over
//! deterministic loopback TCP (`127.0.0.1:0`). Signatures are recomputed
//! independently in this file (HMAC-SHA256, SHA-256, sorted-token SHA-1 via
//! `ring`, and RFC 8032 Ed25519 via `ring`) so the adapters are verified
//! against externally computed digests. Fail-closed behavior is covered for
//! nonzero application error codes on HTTP 200, invalid signatures and
//! tokens, replayed webhooks, bad Ed25519 signatures, refused redirects, and
//! credential echoes in upstream error bodies.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Bytes;
use axum::http::{HeaderMap, Method, StatusCode, Uri, header};
use axum::response::IntoResponse;
use axum::routing::post;
use base64::Engine as _;
use hermes_core::HermesError;
use hermes_platforms::dingtalk::{DINGTALK_MAX_CLOCK_SKEW_SECS, DingTalkAdapter, DingTalkConfig};
use hermes_platforms::feishu::{FeishuAdapter, FeishuConfig};
use hermes_platforms::home_assistant::{
    HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS, HomeAssistantAdapter, HomeAssistantConfig,
    parse_gateway_webhook,
};
use hermes_platforms::qq::{QQ_MAX_CLOCK_SKEW_SECS, QqAdapter, QqConfig};
use hermes_platforms::wecom::{WecomAdapter, WecomConfig};
use hermes_platforms::weixin::{WeixinAdapter, WeixinConfig};
use hmac::{Hmac, Mac};
use ring::digest::{SHA1_FOR_LEGACY_USE_ONLY, digest};
use ring::signature::{ED25519, Ed25519KeyPair, UnparsedPublicKey};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;

// ---------------------------------------------------------------------------
// Loopback HTTP mock
// ---------------------------------------------------------------------------

/// One captured HTTP request made by an adapter under test.
#[derive(Clone)]
struct CapturedRequest {
    /// HTTP method as text (for example `POST`).
    method: String,
    /// Request path (for example `/robot/send`).
    path: String,
    /// Raw query string, when present.
    query: Option<String>,
    /// Raw `Authorization` header, when present.
    authorization: Option<String>,
    /// Raw request body bytes.
    body: Vec<u8>,
}

impl CapturedRequest {
    /// Parse the captured body as JSON, defaulting to `Null`.
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }

    /// Decode the captured query string into ordered pairs.
    fn query_pairs(&self) -> Vec<(String, String)> {
        match self.query.as_deref() {
            Some(query) => url::form_urlencoded::parse(query.as_bytes())
                .into_owned()
                .collect(),
            None => Vec::new(),
        }
    }
}

/// Look up one query parameter value in a captured request.
fn query_value<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    pairs
        .iter()
        .find(|(candidate, _)| candidate == key)
        .map(|(_, value)| value.as_str())
}

/// Loopback HTTP server on `127.0.0.1:0` that records every POST it receives
/// and always answers with one fixed response.
struct LoopbackServer {
    /// Bound loopback address of the server.
    address: SocketAddr,
    requests: Arc<Mutex<Vec<CapturedRequest>>>,
    _task: tokio::task::JoinHandle<()>,
}

impl LoopbackServer {
    /// Spawn a mock server that answers every POST with `status` and `body`.
    async fn spawn(status: StatusCode, body: impl Into<String>) -> Self {
        Self::spawn_with_redirect(status, body, None).await
    }

    /// Spawn a mock server that answers every POST with `status`, `body`, and
    /// an optional `Location` header for redirect-refusal tests.
    async fn spawn_with_redirect(
        status: StatusCode,
        body: impl Into<String>,
        location: Option<String>,
    ) -> Self {
        let requests: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let requests_for_handler = Arc::clone(&requests);
        let response_body = body.into();
        let app = Router::new().route(
            "/{*path}",
            post(
                move |method: Method, uri: Uri, headers: HeaderMap, body: Bytes| {
                    let requests = Arc::clone(&requests_for_handler);
                    let response_body = response_body.clone();
                    let location = location.clone();
                    async move {
                        requests.lock().expect("request log is not poisoned").push(
                            CapturedRequest {
                                method: method.to_string(),
                                path: uri.path().to_owned(),
                                query: uri.query().map(str::to_owned),
                                authorization: headers
                                    .get(header::AUTHORIZATION)
                                    .and_then(|value| value.to_str().ok())
                                    .map(str::to_owned),
                                body: body.to_vec(),
                            },
                        );
                        let mut response = (status, response_body).into_response();
                        if let Some(location) = location {
                            response.headers_mut().insert(
                                header::LOCATION,
                                header::HeaderValue::from_str(&location)
                                    .expect("redirect location is a valid header value"),
                            );
                        }
                        response
                    }
                },
            ),
        );
        Self::serve(requests, app).await
    }

    /// Spawn a mock Feishu server that answers the tenant-token endpoint
    /// with `dynamic_token` and rejects every other POST with HTTP 500
    /// echoing that exact token, so dynamic-token redaction can be asserted.
    async fn spawn_feishu_dynamic_token_echo(dynamic_token: impl Into<String>) -> Self {
        let dynamic_token = dynamic_token.into();
        let requests: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let requests_for_handler = Arc::clone(&requests);
        let app = Router::new().route(
            "/{*path}",
            post(
                move |method: Method, uri: Uri, headers: HeaderMap, body: Bytes| {
                    let requests = Arc::clone(&requests_for_handler);
                    let dynamic_token = dynamic_token.clone();
                    async move {
                        requests.lock().expect("request log is not poisoned").push(
                            CapturedRequest {
                                method: method.to_string(),
                                path: uri.path().to_owned(),
                                query: uri.query().map(str::to_owned),
                                authorization: headers
                                    .get(header::AUTHORIZATION)
                                    .and_then(|value| value.to_str().ok())
                                    .map(str::to_owned),
                                body: body.to_vec(),
                            },
                        );
                        if uri.path().ends_with("/tenant_access_token/internal") {
                            let token_response = serde_json::json!({
                                "code": 0,
                                "tenant_access_token": dynamic_token,
                            })
                            .to_string();
                            (StatusCode::OK, token_response).into_response()
                        } else {
                            (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("upstream rejected tenant token {dynamic_token}"),
                            )
                                .into_response()
                        }
                    }
                },
            ),
        );
        Self::serve(requests, app).await
    }

    /// Bind the loopback listener and serve `app`, recording requests.
    async fn serve(requests: Arc<Mutex<Vec<CapturedRequest>>>, app: Router) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("loopback mock binds an ephemeral port");
        let address = listener
            .local_addr()
            .expect("loopback mock reports its address");
        let task = tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("loopback mock serves until the test ends");
        });
        Self {
            address,
            requests,
            _task: task,
        }
    }

    /// Base URL of the mock server.
    fn base_url(&self) -> String {
        format!("http://{}", self.address)
    }

    /// Snapshot of every request captured so far.
    fn captured(&self) -> Vec<CapturedRequest> {
        self.requests
            .lock()
            .expect("request log is not poisoned")
            .clone()
    }
}

// ---------------------------------------------------------------------------
// Shared fixtures and signature helpers
// ---------------------------------------------------------------------------

/// Synthetic credential that cannot resemble a production key.
fn test_secret(label: &str) -> String {
    format!("test-{label}-placeholder")
}

/// Fixed verification clock shared by every deterministic signature test.
fn fixed_now() -> OffsetDateTime {
    OffsetDateTime::from_unix_timestamp(1_700_000_000).expect("fixed instant")
}

/// DingTalk custom-robot signature: Base64 HMAC-SHA256 over `timestamp \n secret`.
fn dingtalk_signature(secret: &str, timestamp: &str) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes())
        .expect("dingtalk secret is a valid HMAC key");
    mac.update(timestamp.as_bytes());
    mac.update(b"\n");
    mac.update(secret.as_bytes());
    base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes())
}

/// Feishu callback signature: lowercase hex SHA-256 over
/// `timestamp + nonce + encrypt_key + body`.
fn feishu_signature(encrypt_key: &str, timestamp: &str, nonce: &str, body: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(timestamp.as_bytes());
    hasher.update(nonce.as_bytes());
    hasher.update(encrypt_key.as_bytes());
    hasher.update(body);
    hex::encode(hasher.finalize())
}

/// Sorted-token SHA-1 callback signature shared by WeCom and Weixin.
fn sorted_sha1_signature(parts: &[&str]) -> String {
    let mut parts = parts.to_vec();
    parts.sort_unstable();
    hex::encode(digest(&SHA1_FOR_LEGACY_USE_ONLY, parts.concat().as_bytes()).as_ref())
}

/// Hex HMAC-SHA256 over `timestamp + body`, used by QQ bridge webhooks and
/// Home Assistant webhook verification.
fn hmac_sha256_signature(secret: &str, timestamp: &str, body: &[u8]) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes())
        .expect("webhook secret is a valid HMAC key");
    mac.update(timestamp.as_bytes());
    mac.update(body);
    hex::encode(mac.finalize().into_bytes())
}

/// Synthetic 32-byte Ed25519 seed.
fn test_seed() -> Vec<u8> {
    (0_u8..32).collect()
}

/// Synthetic 32-byte Ed25519 seed as hexadecimal.
fn test_seed_hex() -> String {
    hex::encode(test_seed())
}

fn dingtalk_loopback(server: &LoopbackServer) -> DingTalkAdapter {
    let config = DingTalkConfig::new_with_private_access(
        server.base_url(),
        test_secret("token"),
        test_secret("secret"),
        true,
    )
    .expect("dingtalk loopback config");
    DingTalkAdapter::new(config, test_secret("pairing")).expect("dingtalk adapter")
}

fn feishu_loopback(server: &LoopbackServer) -> FeishuAdapter {
    let config = FeishuConfig::new_with_private_access(
        server.base_url(),
        "cli_test_app",
        test_secret("app-secret"),
        test_secret("verification"),
        test_secret("encrypt"),
        true,
    )
    .expect("feishu loopback config")
    .with_tenant_access_token(test_secret("tenant"))
    .expect("feishu tenant token");
    FeishuAdapter::new(config, test_secret("pairing")).expect("feishu adapter")
}

fn wecom_loopback(server: &LoopbackServer) -> WecomAdapter {
    let config = WecomConfig::new_with_private_access(
        server.base_url(),
        "ww_corp",
        test_secret("corp-secret"),
        "100001",
        test_secret("callback"),
        true,
    )
    .expect("wecom loopback config")
    .with_access_token(test_secret("access"))
    .expect("wecom access token");
    WecomAdapter::new(config, test_secret("pairing")).expect("wecom adapter")
}

/// WeCom adapter on the default API origin for signature-only checks.
fn wecom_native_adapter() -> WecomAdapter {
    let config = WecomConfig::new(
        "ww_corp",
        test_secret("corp-secret"),
        "100001",
        test_secret("callback"),
    )
    .expect("wecom config");
    WecomAdapter::new(config, test_secret("pairing")).expect("wecom adapter")
}

fn weixin_loopback(server: &LoopbackServer, account_id: Option<&str>) -> WeixinAdapter {
    let mut config = WeixinConfig::new_with_private_access(
        server.base_url(),
        "wx_test_app",
        test_secret("app-secret"),
        test_secret("callback"),
        true,
    )
    .expect("weixin loopback config")
    .with_access_token(test_secret("access"))
    .expect("weixin access token")
    .with_plaintext_webhook(true);
    if let Some(account) = account_id {
        config = config.with_account_id(account).expect("weixin account id");
    }
    WeixinAdapter::new(config, test_secret("pairing")).expect("weixin adapter")
}

/// Weixin adapter on the default API origin for signature-only checks.
fn weixin_native_adapter(account_id: Option<&str>) -> WeixinAdapter {
    let mut config = WeixinConfig::new(
        "wx_test_app",
        test_secret("app-secret"),
        test_secret("callback"),
    )
    .expect("weixin config")
    .with_plaintext_webhook(true);
    if let Some(account) = account_id {
        config = config.with_account_id(account).expect("weixin account id");
    }
    WeixinAdapter::new(config, test_secret("pairing")).expect("weixin adapter")
}

fn qq_hmac_loopback(server: &LoopbackServer) -> QqAdapter {
    let config = QqConfig::new_with_private_access(
        server.base_url(),
        "1024",
        test_secret("app-secret"),
        test_secret("webhook"),
        true,
    )
    .expect("qq loopback config")
    .with_access_token(test_secret("access"))
    .expect("qq access token");
    QqAdapter::new(config, test_secret("pairing")).expect("qq adapter")
}

/// QQ adapter with an Ed25519 seed and opcode 13 challenge signing enabled.
fn qq_ed25519_validation_adapter() -> QqAdapter {
    let config = QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
        .expect("qq config")
        .with_ed25519_seed_hex(test_seed_hex())
        .expect("qq ed25519 seed")
        .with_validation_challenge(true);
    QqAdapter::new(config, test_secret("pairing")).expect("qq ed25519 adapter")
}

/// QQ adapter with an Ed25519 seed for webhook signature checks.
fn qq_ed25519_adapter() -> QqAdapter {
    let config = QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
        .expect("qq config")
        .with_ed25519_seed_hex(test_seed_hex())
        .expect("qq ed25519 seed");
    QqAdapter::new(config, test_secret("pairing")).expect("qq ed25519 adapter")
}

fn ha_loopback(server: &LoopbackServer) -> HomeAssistantAdapter {
    let config = HomeAssistantConfig::new_with_private_access(
        server.base_url(),
        test_secret("token"),
        test_secret("webhook"),
        true,
    )
    .expect("home assistant loopback config");
    HomeAssistantAdapter::new(config, test_secret("pairing")).expect("home assistant adapter")
}

/// Home Assistant adapter on the default origin for signature-only checks.
fn ha_native_adapter() -> HomeAssistantAdapter {
    let config = HomeAssistantConfig::new(
        "https://ha.example.org",
        test_secret("token"),
        test_secret("webhook"),
    )
    .expect("home assistant config");
    HomeAssistantAdapter::new(config, test_secret("pairing")).expect("home assistant adapter")
}

// ---------------------------------------------------------------------------
// DingTalk
// ---------------------------------------------------------------------------

#[tokio::test]
async fn dingtalk_signed_webhook_and_reply_loop() {
    let server = LoopbackServer::spawn(StatusCode::OK, r#"{"errcode":0,"errmsg":"ok"}"#).await;
    let adapter = dingtalk_loopback(&server);
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let payload = json!({
        "conversationId": "cid-1",
        "senderStaffId": "staff-1",
        "createAt": 1_700_000_000_000_i64,
        "text": { "content": "hello robot" },
    });
    let signature = dingtalk_signature(&test_secret("secret"), &timestamp);

    let messages = adapter
        .verify_and_parse_webhook_at(&payload, &timestamp, &signature, now)
        .expect("verified dingtalk callback parses");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].platform, "dingtalk");
    assert_eq!(messages[0].channel_id, "cid-1");
    assert_eq!(messages[0].sender_id, "staff-1");
    assert_eq!(messages[0].text, "hello robot");
    assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);

    // Replaying the exact verified callback tuple is rejected.
    let replay = adapter
        .verify_and_parse_webhook_at(&payload, &timestamp, &signature, now)
        .expect_err("replayed dingtalk callback is rejected");
    assert!(matches!(replay, HermesError::Security(_)), "{replay}");

    let code = adapter.issue_pairing_code().expect("pairing code");
    adapter.pair("staff-1", &code).expect("pairing succeeds");
    adapter
        .authorize_inbound(&messages[0])
        .expect("paired sender is admitted");

    adapter
        .send_message("cid-1", "echo: hello robot")
        .await
        .expect("robot reply is delivered");

    let calls = server.captured();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].method, "POST");
    assert_eq!(calls[0].path, "/robot/send");
    let pairs = calls[0].query_pairs();
    let expected_token = test_secret("token");
    assert_eq!(
        query_value(&pairs, "access_token"),
        Some(expected_token.as_str())
    );
    let sent_timestamp = query_value(&pairs, "timestamp").expect("request carries a timestamp");
    let sent_signature = query_value(&pairs, "sign").expect("request carries a signature");
    assert_eq!(
        adapter
            .sign_timestamp(sent_timestamp)
            .expect("timestamp signs"),
        sent_signature
    );
    let body = calls[0].json();
    assert_eq!(body["msgtype"], "text");
    assert_eq!(body["conversationId"], "cid-1");
    assert_eq!(body["text"]["content"], "echo: hello robot");
}

#[test]
fn dingtalk_signatures_fail_closed() {
    let config =
        DingTalkConfig::new(test_secret("token"), test_secret("secret")).expect("dingtalk config");
    let adapter = DingTalkAdapter::new(config, test_secret("pairing")).expect("dingtalk adapter");
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let signature = dingtalk_signature(&test_secret("secret"), &timestamp);
    assert!(adapter.verify_signature_at(&timestamp, &signature, now));
    // Empty, malformed, and wrong-secret digests fail closed.
    assert!(!adapter.verify_signature_at(&timestamp, "", now));
    assert!(!adapter.verify_signature_at(&timestamp, "not-base64", now));
    let wrong = dingtalk_signature(&test_secret("wrong-secret"), &timestamp);
    assert!(!adapter.verify_signature_at(&timestamp, &wrong, now));
    // Stale and future timestamps outside the bounded replay window fail.
    let stale = (now.unix_timestamp() - DINGTALK_MAX_CLOCK_SKEW_SECS - 1).to_string();
    let stale_signature = dingtalk_signature(&test_secret("secret"), &stale);
    assert!(!adapter.verify_signature_at(&stale, &stale_signature, now));
    let future = (now.unix_timestamp() + DINGTALK_MAX_CLOCK_SKEW_SECS + 1).to_string();
    let future_signature = dingtalk_signature(&test_secret("secret"), &future);
    assert!(!adapter.verify_signature_at(&future, &future_signature, now));
    // A signature minted for another timestamp cannot be replayed.
    assert!(!adapter.verify_signature_at(&timestamp, &stale_signature, now));
    // The combined verify-and-parse helper refuses unverified payloads.
    let payload = json!({ "conversationId": "cid-1", "senderStaffId": "staff-1" });
    let error = adapter
        .verify_and_parse_webhook_at(&payload, &timestamp, &wrong, now)
        .expect_err("unverified payload is rejected");
    assert!(matches!(error, HermesError::Security(_)), "{error}");
}

#[tokio::test]
async fn dingtalk_fails_closed_on_errcode_redirects_and_secret_echoes() {
    let errcode_server = LoopbackServer::spawn(
        StatusCode::OK,
        r#"{"errcode":310000,"errmsg":"invalid sign"}"#,
    )
    .await;
    let adapter = dingtalk_loopback(&errcode_server);
    let error = adapter
        .send_message("cid-1", "hello")
        .await
        .expect_err("nonzero errcode on HTTP 200 is rejected");
    assert!(matches!(error, HermesError::Provider(_)), "{error}");
    assert!(error.to_string().contains("310000"), "{error}");
    assert_eq!(errcode_server.captured().len(), 1);

    let ok_server = LoopbackServer::spawn(StatusCode::OK, r#"{"errcode":0,"errmsg":"ok"}"#).await;
    let adapter = dingtalk_loopback(&ok_server);
    adapter
        .send_message("cid-1", "hello")
        .await
        .expect("errcode 0 is accepted");
    assert_eq!(ok_server.captured().len(), 1);

    let secret_server = LoopbackServer::spawn(
        StatusCode::INTERNAL_SERVER_ERROR,
        format!(
            "upstream rejected token {} and secret {}",
            test_secret("token"),
            test_secret("secret")
        ),
    )
    .await;
    let adapter = dingtalk_loopback(&secret_server);
    let error = adapter
        .send_message("cid-1", "hello")
        .await
        .expect_err("HTTP 500 is rejected");
    let rendered = error.to_string();
    assert!(rendered.contains("500"), "{rendered}");
    let token = test_secret("token");
    let secret = test_secret("secret");
    assert!(!rendered.contains(&token), "token leaked: {rendered}");
    assert!(!rendered.contains(&secret), "secret leaked: {rendered}");
    assert!(rendered.contains("[REDACTED]"), "{rendered}");

    let target_server = LoopbackServer::spawn(StatusCode::OK, "").await;
    let redirect_server = LoopbackServer::spawn_with_redirect(
        StatusCode::FOUND,
        "moved",
        Some(target_server.base_url()),
    )
    .await;
    let adapter = dingtalk_loopback(&redirect_server);
    let error = adapter
        .send_message("cid-1", "hello")
        .await
        .expect_err("redirects are refused");
    assert!(error.to_string().contains("302"), "{error}");
    assert_eq!(redirect_server.captured().len(), 1);
    assert_eq!(target_server.captured().len(), 0);
}

// ---------------------------------------------------------------------------
// Feishu
// ---------------------------------------------------------------------------

#[tokio::test]
async fn feishu_challenge_signed_webhook_and_reply_loop() {
    let server = LoopbackServer::spawn(StatusCode::OK, r#"{"code":0,"msg":"ok"}"#).await;
    let adapter = feishu_loopback(&server);
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();

    // Native URL-verification challenge: the verified token echoes the
    // challenge, a mismatched token fails closed.
    let challenge = "challenge-abcdef123456";
    let verification = json!({
        "type": "url_verification",
        "token": test_secret("verification"),
        "challenge": challenge,
    });
    assert_eq!(
        adapter
            .handle_url_verification(&verification)
            .expect("challenge is answered"),
        Some(challenge.to_owned())
    );
    let wrong = json!({
        "type": "url_verification",
        "token": test_secret("wrong-token"),
        "challenge": challenge,
    });
    let error = adapter
        .handle_url_verification(&wrong)
        .expect_err("mismatched verification token is rejected");
    assert!(matches!(error, HermesError::Security(_)), "{error}");

    // Native signed event callback over the raw body.
    let payload = json!({
        "schema": "2.0",
        "header": {
            "token": test_secret("verification"),
            "event_type": "im.message.receive_v1",
            "create_time": "1700000000000"
        },
        "event": {
            "sender": { "sender_id": { "open_id": "ou_sender_1" } },
            "message": {
                "message_type": "text",
                "chat_id": "oc_chat_1",
                "content": "{\"text\":\"hello feishu\"}"
            }
        }
    });
    let body = serde_json::to_vec(&payload).expect("payload serializes");
    let nonce = "nonce-1";
    let signature = feishu_signature(&test_secret("encrypt"), &timestamp, nonce, &body);
    assert!(adapter.verify_webhook_signature_at(&timestamp, nonce, &body, &signature, now));

    let messages = adapter
        .verify_and_parse_webhook_at(&body, &timestamp, nonce, &signature, now)
        .expect("verified feishu callback parses");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].platform, "feishu");
    assert_eq!(messages[0].channel_id, "oc_chat_1");
    assert_eq!(messages[0].sender_id, "ou_sender_1");
    assert_eq!(messages[0].text, "hello feishu");

    // Replaying the exact verified callback tuple is rejected.
    let replay = adapter
        .verify_and_parse_webhook_at(&body, &timestamp, nonce, &signature, now)
        .expect_err("replayed feishu callback is rejected");
    assert!(matches!(replay, HermesError::Security(_)), "{replay}");

    let code = adapter.issue_pairing_code().expect("pairing code");
    adapter
        .pair("ou_sender_1", &code)
        .expect("pairing succeeds");
    adapter
        .authorize_inbound(&messages[0])
        .expect("paired sender is admitted");

    adapter
        .send_message("oc_chat_1", "echo: hello feishu")
        .await
        .expect("feishu reply is delivered");

    let calls = server.captured();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].path, "/open-apis/im/v1/messages");
    let expected_authorization = format!("Bearer {}", test_secret("tenant"));
    assert_eq!(
        calls[0].authorization.as_deref(),
        Some(expected_authorization.as_str())
    );
    let pairs = calls[0].query_pairs();
    assert_eq!(query_value(&pairs, "receive_id_type"), Some("chat_id"));
    let body = calls[0].json();
    assert_eq!(body["receive_id"], "oc_chat_1");
    assert_eq!(body["msg_type"], "text");
    let content: Value =
        serde_json::from_str(body["content"].as_str().expect("content is JSON text"))
            .expect("content is valid JSON");
    assert_eq!(content["text"], "echo: hello feishu");
}

#[tokio::test]
async fn feishu_fails_closed_on_code_signatures_and_secret_echoes() {
    let code_server = LoopbackServer::spawn(
        StatusCode::OK,
        r#"{"code":99991400,"msg":"invalid request"}"#,
    )
    .await;
    let adapter = feishu_loopback(&code_server);
    let error = adapter
        .send_message("oc_chat_1", "hello")
        .await
        .expect_err("nonzero application code on HTTP 200 is rejected");
    assert!(matches!(error, HermesError::Provider(_)), "{error}");
    assert!(error.to_string().contains("99991400"), "{error}");
    assert_eq!(code_server.captured().len(), 1);

    // A body that does not match the signed digest is refused before parsing.
    let parse_server = LoopbackServer::spawn(StatusCode::OK, r#"{"code":0}"#).await;
    let adapter = feishu_loopback(&parse_server);
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let payload = json!({
        "header": {
            "event_type": "im.message.receive_v1",
            "create_time": "1700000000000"
        },
        "event": {
            "sender": { "sender_id": { "open_id": "ou_sender_1" } },
            "message": {
                "message_type": "text",
                "chat_id": "oc_chat_1",
                "content": "{\"text\":\"hi\"}"
            }
        }
    });
    let body = serde_json::to_vec(&payload).expect("payload serializes");
    let nonce = "nonce-1";
    let signature = feishu_signature(&test_secret("encrypt"), &timestamp, nonce, &body);
    let tampered = br#"{"header":{"event_type":"im.message.receive_v1"}}"#.to_vec();
    let error = adapter
        .verify_and_parse_webhook_at(&tampered, &timestamp, nonce, &signature, now)
        .expect_err("tampered body is rejected");
    assert!(matches!(error, HermesError::Security(_)), "{error}");

    let secret_server = LoopbackServer::spawn(
        StatusCode::INTERNAL_SERVER_ERROR,
        format!(
            "upstream rejected secret {} token {} key {}",
            test_secret("app-secret"),
            test_secret("verification"),
            test_secret("encrypt")
        ),
    )
    .await;
    let adapter = feishu_loopback(&secret_server);
    let error = adapter
        .send_message("oc_chat_1", "hello")
        .await
        .expect_err("HTTP 500 is rejected");
    let rendered = error.to_string();
    for secret in [
        test_secret("app-secret"),
        test_secret("verification"),
        test_secret("encrypt"),
    ] {
        assert!(!rendered.contains(&secret), "secret leaked: {rendered}");
    }
    assert!(rendered.contains("[REDACTED]"), "{rendered}");

    let target_server = LoopbackServer::spawn(StatusCode::OK, "").await;
    let redirect_server = LoopbackServer::spawn_with_redirect(
        StatusCode::FOUND,
        "moved",
        Some(target_server.base_url()),
    )
    .await;
    let adapter = feishu_loopback(&redirect_server);
    let error = adapter
        .send_message("oc_chat_1", "hello")
        .await
        .expect_err("redirects are refused");
    assert!(error.to_string().contains("302"), "{error}");
    assert_eq!(redirect_server.captured().len(), 1);
    assert_eq!(target_server.captured().len(), 0);
}

#[tokio::test]
async fn feishu_dynamically_fetched_tenant_token_is_redacted_from_errors() {
    // The mock issues a fresh dynamic tenant token that is NOT preconfigured
    // in FeishuConfig, then echoes it back in an HTTP 500 error body.
    let dynamic_token = test_secret("dynamic-tenant");
    let server = LoopbackServer::spawn_feishu_dynamic_token_echo(dynamic_token.clone()).await;
    let config = FeishuConfig::new_with_private_access(
        server.base_url(),
        "cli_test_app",
        test_secret("app-secret"),
        test_secret("verification"),
        test_secret("encrypt"),
        true,
    )
    .expect("feishu loopback config");
    let adapter = FeishuAdapter::new(config, test_secret("pairing")).expect("feishu adapter");
    assert!(!adapter.config().has_tenant_access_token());

    let error = adapter
        .send_message("oc_chat_1", "hello")
        .await
        .expect_err("HTTP 500 echo is rejected");
    assert!(matches!(error, HermesError::Provider(_)), "{error}");
    let rendered = error.to_string();
    assert!(rendered.contains("500"), "{rendered}");
    assert!(
        !rendered.contains(&dynamic_token),
        "dynamic tenant token leaked: {rendered}"
    );
    assert!(rendered.contains("[REDACTED]"), "{rendered}");

    // The token was fetched dynamically and used as the send bearer.
    let calls = server.captured();
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[0].path,
        "/open-apis/auth/v3/tenant_access_token/internal"
    );
    assert_eq!(calls[1].path, "/open-apis/im/v1/messages");
    let expected_authorization = format!("Bearer {dynamic_token}");
    assert_eq!(
        calls[1].authorization.as_deref(),
        Some(expected_authorization.as_str())
    );
}

// ---------------------------------------------------------------------------
// WeCom
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wecom_echo_envelope_and_reply_loop() {
    let server = LoopbackServer::spawn(StatusCode::OK, r#"{"errcode":0,"errmsg":"ok"}"#).await;
    let adapter = wecom_loopback(&server);
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let nonce = "nonce-1";
    let encrypted = "wecom-ciphertext-placeholder";

    // Native GET challenge: the verified echo string is returned unchanged.
    let echostr = "wecom-echostr-placeholder";
    let echo_signature = sorted_sha1_signature(&[
        test_secret("callback").as_str(),
        timestamp.as_str(),
        nonce,
        echostr,
    ]);
    assert_eq!(
        adapter
            .verify_callback_echo_at(&timestamp, nonce, echostr, &echo_signature, now)
            .expect("verified echo is returned"),
        echostr
    );

    // Native encrypted XML callback: the signature binds the envelope to the
    // configured corp and agent before any message flows.
    let body = format!(
        "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><AgentID>100001</AgentID><Encrypt><![CDATA[{encrypted}]]></Encrypt></xml>"
    );
    let signature = sorted_sha1_signature(&[
        test_secret("callback").as_str(),
        timestamp.as_str(),
        nonce,
        encrypted,
    ]);
    let envelope = adapter
        .verify_and_parse_webhook_at(body.as_bytes(), &timestamp, nonce, &signature, now)
        .expect("verified envelope parses");
    assert_eq!(envelope.to_user_name, "ww_corp");
    assert_eq!(envelope.agent_id, "100001");
    assert_eq!(envelope.encrypt, encrypted);

    // Conversation turn: parse the relay message, pair, and reply.
    let relay = json!({
        "ToUserName": "ww_corp",
        "FromUserName": "user_1",
        "CreateTime": 1_700_000_000,
        "Content": "hello wecom",
    });
    let messages = adapter
        .parse_inbound_events(&relay)
        .expect("relay callback parses");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].platform, "wecom");
    assert_eq!(messages[0].sender_id, "user_1");
    assert_eq!(messages[0].channel_id, "ww_corp");
    assert_eq!(messages[0].text, "hello wecom");

    let code = adapter.issue_pairing_code().expect("pairing code");
    adapter.pair("user_1", &code).expect("pairing succeeds");
    adapter
        .authorize_inbound(&messages[0])
        .expect("paired sender is admitted");

    adapter
        .send_message("touser:user_1", "echo: hello wecom")
        .await
        .expect("wecom reply is delivered");

    let calls = server.captured();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].path, "/cgi-bin/message/send");
    let pairs = calls[0].query_pairs();
    let expected_token = test_secret("access");
    assert_eq!(
        query_value(&pairs, "access_token"),
        Some(expected_token.as_str())
    );
    let payload = calls[0].json();
    assert_eq!(payload["touser"], "user_1");
    assert_eq!(payload["agentid"], 100_001);
    assert_eq!(payload["msgtype"], "text");
    assert_eq!(payload["text"]["content"], "echo: hello wecom");
}

#[test]
fn wecom_echo_and_envelopes_fail_closed() {
    let adapter = wecom_native_adapter();
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let echostr = "wecom-echostr-placeholder";

    // Challenge echoes: wrong token, stale timestamp, and empty echo strings
    // all fail closed.
    let wrong_token = sorted_sha1_signature(&[
        test_secret("wrong-callback").as_str(),
        timestamp.as_str(),
        "nonce-1",
        echostr,
    ]);
    let error = adapter
        .verify_callback_echo_at(&timestamp, "nonce-1", echostr, &wrong_token, now)
        .expect_err("wrong-token echo signature is rejected");
    assert!(matches!(error, HermesError::Security(_)), "{error}");
    let stale = (now.unix_timestamp() - 301).to_string();
    let stale_signature = sorted_sha1_signature(&[
        test_secret("callback").as_str(),
        stale.as_str(),
        "nonce-2",
        echostr,
    ]);
    let error = adapter
        .verify_callback_echo_at(&stale, "nonce-2", echostr, &stale_signature, now)
        .expect_err("stale echo handshake is rejected");
    assert!(matches!(error, HermesError::Security(_)), "{error}");
    let error = adapter
        .verify_callback_echo_at(&timestamp, "nonce-3", "", "signature", now)
        .expect_err("empty echo string is rejected");
    assert!(matches!(error, HermesError::Security(_)), "{error}");

    // Encrypted envelopes bound to another corp or agent are rejected even
    // with a valid signature.
    let foreign_corp = "<xml><ToUserName><![CDATA[ww_other]]></ToUserName><AgentID>100001</AgentID><Encrypt><![CDATA[cipher]]></Encrypt></xml>";
    let foreign_signature = sorted_sha1_signature(&[
        test_secret("callback").as_str(),
        timestamp.as_str(),
        "nonce-4",
        "cipher",
    ]);
    let error = adapter
        .verify_and_parse_webhook_at(
            foreign_corp.as_bytes(),
            &timestamp,
            "nonce-4",
            &foreign_signature,
            now,
        )
        .expect_err("foreign corp envelope is rejected");
    assert!(
        error.to_string().contains("ToUserName or AgentID"),
        "{error}"
    );
    let foreign_agent = "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><AgentID>100002</AgentID><Encrypt><![CDATA[cipher]]></Encrypt></xml>";
    let foreign_agent_signature = sorted_sha1_signature(&[
        test_secret("callback").as_str(),
        timestamp.as_str(),
        "nonce-5",
        "cipher",
    ]);
    let error = adapter
        .verify_and_parse_webhook_at(
            foreign_agent.as_bytes(),
            &timestamp,
            "nonce-5",
            &foreign_agent_signature,
            now,
        )
        .expect_err("foreign agent envelope is rejected");
    assert!(
        error.to_string().contains("ToUserName or AgentID"),
        "{error}"
    );

    // A verified envelope cannot be replayed.
    let encrypted = "wecom-ciphertext-placeholder";
    let body = format!(
        "<xml><ToUserName><![CDATA[ww_corp]]></ToUserName><AgentID>100001</AgentID><Encrypt><![CDATA[{encrypted}]]></Encrypt></xml>"
    );
    let signature = sorted_sha1_signature(&[
        test_secret("callback").as_str(),
        timestamp.as_str(),
        "nonce-6",
        encrypted,
    ]);
    adapter
        .verify_and_parse_webhook_at(body.as_bytes(), &timestamp, "nonce-6", &signature, now)
        .expect("first delivery verifies");
    let replay = adapter
        .verify_and_parse_webhook_at(body.as_bytes(), &timestamp, "nonce-6", &signature, now)
        .expect_err("verified envelopes cannot be replayed");
    assert!(matches!(replay, HermesError::Security(_)), "{replay}");
}

#[tokio::test]
async fn wecom_fails_closed_on_errcode_redirects_and_secret_echoes() {
    let errcode_server = LoopbackServer::spawn(
        StatusCode::OK,
        r#"{"errcode":40013,"errmsg":"invalid corpid"}"#,
    )
    .await;
    let adapter = wecom_loopback(&errcode_server);
    let error = adapter
        .send_message("touser:user_1", "hello")
        .await
        .expect_err("nonzero errcode on HTTP 200 is rejected");
    assert!(matches!(error, HermesError::Provider(_)), "{error}");
    assert!(error.to_string().contains("40013"), "{error}");
    assert_eq!(errcode_server.captured().len(), 1);

    let secret_server = LoopbackServer::spawn(
        StatusCode::INTERNAL_SERVER_ERROR,
        format!(
            "upstream echoed secret {} and token {}",
            test_secret("corp-secret"),
            test_secret("callback")
        ),
    )
    .await;
    let adapter = wecom_loopback(&secret_server);
    let error = adapter
        .send_message("touser:user_1", "hello")
        .await
        .expect_err("HTTP 500 is rejected");
    let rendered = error.to_string();
    for secret in [test_secret("corp-secret"), test_secret("callback")] {
        assert!(!rendered.contains(&secret), "secret leaked: {rendered}");
    }
    assert!(rendered.contains("[REDACTED]"), "{rendered}");

    let target_server = LoopbackServer::spawn(StatusCode::OK, "").await;
    let redirect_server = LoopbackServer::spawn_with_redirect(
        StatusCode::FOUND,
        "moved",
        Some(target_server.base_url()),
    )
    .await;
    let adapter = wecom_loopback(&redirect_server);
    let error = adapter
        .send_message("touser:user_1", "hello")
        .await
        .expect_err("redirects are refused");
    assert!(error.to_string().contains("302"), "{error}");
    assert_eq!(redirect_server.captured().len(), 1);
    assert_eq!(target_server.captured().len(), 0);
}

// ---------------------------------------------------------------------------
// Weixin
// ---------------------------------------------------------------------------

#[tokio::test]
async fn weixin_xml_webhook_and_rest_reply_loop() {
    let server = LoopbackServer::spawn(StatusCode::OK, r#"{"errcode":0,"errmsg":"ok"}"#).await;
    let adapter = weixin_loopback(&server, Some("gh_abc123"));
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let body = "<xml><ToUserName>gh_abc123</ToUserName><FromUserName>openid_1</FromUserName><CreateTime>1700000000</CreateTime><MsgType>text</MsgType><Content>hello weixin</Content></xml>";

    // Fresh plain callback signature verifies on its own.
    let probe_signature = sorted_sha1_signature(&[
        test_secret("callback").as_str(),
        timestamp.as_str(),
        "nonce-0",
    ]);
    assert!(adapter.verify_webhook_signature_at(&timestamp, "nonce-0", &probe_signature, now));

    // Verified XML callback parses into the conversation message.
    let signature = sorted_sha1_signature(&[
        test_secret("callback").as_str(),
        timestamp.as_str(),
        "nonce-1",
    ]);
    let messages = adapter
        .verify_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, "nonce-1", &signature, now)
        .expect("verified weixin callback parses");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].platform, "weixin");
    assert_eq!(messages[0].channel_id, "gh_abc123");
    assert_eq!(messages[0].sender_id, "openid_1");
    assert_eq!(messages[0].text, "hello weixin");
    assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);

    let code = adapter.issue_pairing_code().expect("pairing code");
    adapter.pair("openid_1", &code).expect("pairing succeeds");
    adapter
        .authorize_inbound(&messages[0])
        .expect("paired sender is admitted");

    adapter
        .send_message("openid_1", "echo: hello weixin")
        .await
        .expect("weixin reply is delivered");

    let calls = server.captured();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].path, "/cgi-bin/message/custom/send");
    let pairs = calls[0].query_pairs();
    let expected_token = test_secret("access");
    assert_eq!(
        query_value(&pairs, "access_token"),
        Some(expected_token.as_str())
    );
    let payload = calls[0].json();
    assert_eq!(payload["touser"], "openid_1");
    assert_eq!(payload["msgtype"], "text");
    assert_eq!(payload["text"]["content"], "echo: hello weixin");
}

#[test]
fn weixin_plain_webhooks_fail_closed() {
    let adapter = weixin_native_adapter(Some("gh_abc123"));
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let body = "<xml><ToUserName>gh_abc123</ToUserName><FromUserName>openid_1</FromUserName><CreateTime>1700000000</CreateTime><MsgType>text</MsgType><Content>hello weixin</Content></xml>";
    let signature = sorted_sha1_signature(&[
        test_secret("callback").as_str(),
        timestamp.as_str(),
        "nonce-1",
    ]);

    // Replaying the exact verified callback tuple is rejected.
    adapter
        .verify_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, "nonce-1", &signature, now)
        .expect("first delivery parses");
    let replay = adapter
        .verify_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, "nonce-1", &signature, now)
        .expect_err("verified callbacks cannot be replayed");
    assert!(matches!(replay, HermesError::Security(_)), "{replay}");

    // A signature minted with the wrong token fails closed.
    let wrong_token = sorted_sha1_signature(&[
        test_secret("wrong-callback").as_str(),
        timestamp.as_str(),
        "nonce-2",
    ]);
    let error = weixin_native_adapter(None)
        .verify_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, "nonce-2", &wrong_token, now)
        .expect_err("wrong-token signature is rejected");
    assert!(matches!(error, HermesError::Security(_)), "{error}");

    // Envelopes bound to a different account are rejected.
    let foreign = weixin_native_adapter(Some("gh_other"));
    let error = foreign
        .verify_and_parse_webhook_xml_at(
            body.as_bytes(),
            &timestamp,
            "nonce-3",
            &sorted_sha1_signature(&[
                test_secret("callback").as_str(),
                timestamp.as_str(),
                "nonce-3",
            ]),
            now,
        )
        .expect_err("foreign account envelope is rejected");
    assert!(matches!(error, HermesError::Security(_)), "{error}");

    // Plaintext XML stays disabled unless explicitly opted in.
    let config = WeixinConfig::new(
        "wx_test_app",
        test_secret("app-secret"),
        test_secret("callback"),
    )
    .expect("weixin config");
    let strict = WeixinAdapter::new(config, test_secret("pairing")).expect("weixin adapter");
    let error = strict
        .verify_and_parse_webhook_xml(body.as_bytes(), &timestamp, "nonce-4", &signature)
        .expect_err("plaintext XML is disabled by default");
    assert!(error.to_string().contains("plaintext"), "{error}");
}

#[test]
fn weixin_encrypted_envelopes_bind_signatures_to_the_payload() {
    let adapter = weixin_native_adapter(Some("gh_abc123"));
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let body =
        "<xml><ToUserName>gh_abc123</ToUserName><Encrypt><![CDATA[cipher-one]]></Encrypt></xml>";
    let signature = sorted_sha1_signature(&[
        test_secret("callback").as_str(),
        timestamp.as_str(),
        "nonce-1",
        "cipher-one",
    ]);
    let envelope = adapter
        .verify_and_parse_encrypted_webhook_at(
            body.as_bytes(),
            &timestamp,
            "nonce-1",
            &signature,
            now,
        )
        .expect("encrypted envelope verifies");
    assert_eq!(envelope.to_user_name, "gh_abc123");
    assert_eq!(envelope.encrypt, "cipher-one");

    // Tampering with the encrypted payload breaks the msg_signature.
    let tampered = body.replace("cipher-one", "cipher-two");
    let error = weixin_native_adapter(Some("gh_abc123"))
        .verify_and_parse_encrypted_webhook_at(
            tampered.as_bytes(),
            &timestamp,
            "nonce-2",
            &signature,
            now,
        )
        .expect_err("tampered encrypted payload is rejected");
    assert!(matches!(error, HermesError::Security(_)), "{error}");
}

#[tokio::test]
async fn weixin_fails_closed_on_errcode_redirects_and_secret_echoes() {
    let errcode_server = LoopbackServer::spawn(
        StatusCode::OK,
        r#"{"errcode":40013,"errmsg":"invalid credential"}"#,
    )
    .await;
    let adapter = weixin_loopback(&errcode_server, None);
    let error = adapter
        .send_message("openid_1", "hello")
        .await
        .expect_err("nonzero errcode on HTTP 200 is rejected");
    assert!(matches!(error, HermesError::Provider(_)), "{error}");
    assert!(error.to_string().contains("40013"), "{error}");
    assert_eq!(errcode_server.captured().len(), 1);

    let secret_server = LoopbackServer::spawn(
        StatusCode::INTERNAL_SERVER_ERROR,
        format!(
            "upstream echoed secret {} and token {}",
            test_secret("app-secret"),
            test_secret("callback")
        ),
    )
    .await;
    let adapter = weixin_loopback(&secret_server, None);
    let error = adapter
        .send_message("openid_1", "hello")
        .await
        .expect_err("HTTP 500 is rejected");
    let rendered = error.to_string();
    for secret in [test_secret("app-secret"), test_secret("callback")] {
        assert!(!rendered.contains(&secret), "secret leaked: {rendered}");
    }
    assert!(rendered.contains("[REDACTED]"), "{rendered}");

    let target_server = LoopbackServer::spawn(StatusCode::OK, "").await;
    let redirect_server = LoopbackServer::spawn_with_redirect(
        StatusCode::FOUND,
        "moved",
        Some(target_server.base_url()),
    )
    .await;
    let adapter = weixin_loopback(&redirect_server, None);
    let error = adapter
        .send_message("openid_1", "hello")
        .await
        .expect_err("redirects are refused");
    assert!(error.to_string().contains("302"), "{error}");
    assert_eq!(redirect_server.captured().len(), 1);
    assert_eq!(target_server.captured().len(), 0);
}

// ---------------------------------------------------------------------------
// QQ
// ---------------------------------------------------------------------------

#[tokio::test]
async fn qq_hmac_webhook_and_reply_loop() {
    let server = LoopbackServer::spawn(StatusCode::OK, r#"{"result":{"ok":true}}"#).await;
    let adapter = qq_hmac_loopback(&server);
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let payload = json!({
        "op": 0,
        "d": {
            "content": "hello qq",
            "group_openid": "group_1",
            "timestamp": 1_700_000_000,
            "author": { "openid": "openid_1" },
        },
    });
    let body = serde_json::to_vec(&payload).expect("payload serializes");
    let signature = hmac_sha256_signature(&test_secret("webhook"), &timestamp, &body);
    assert!(adapter.verify_hmac_signature_at(&timestamp, &body, &signature, now));

    let messages = adapter
        .parse_inbound_events(&payload)
        .expect("verified qq callback parses");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].platform, "qq");
    assert_eq!(messages[0].channel_id, "group:group_1");
    assert_eq!(messages[0].sender_id, "openid_1");
    assert_eq!(messages[0].text, "hello qq");
    assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);

    let code = adapter.issue_pairing_code().expect("pairing code");
    adapter.pair("openid_1", &code).expect("pairing succeeds");
    adapter
        .authorize_inbound(&messages[0])
        .expect("paired sender is admitted");

    adapter
        .send_message("group:group_1", "echo: hello qq")
        .await
        .expect("qq reply is delivered");

    let calls = server.captured();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].path, "/v2/groups/group_1/messages");
    let expected_authorization = format!("QQBot {}", test_secret("access"));
    assert_eq!(
        calls[0].authorization.as_deref(),
        Some(expected_authorization.as_str())
    );
    let sent = calls[0].json();
    assert_eq!(sent["content"], "echo: hello qq");
    assert_eq!(sent["msg_type"], 0);
}

#[test]
fn qq_validation_challenge_signs_and_verifies_with_ring() {
    let validation = qq_ed25519_validation_adapter();
    let now = fixed_now();
    let event_ts = now.unix_timestamp().to_string();
    let plain_token = "plain_token_0123456789";
    let challenge = json!({
        "op": 13,
        "d": { "plain_token": plain_token, "event_ts": event_ts },
    });
    let response = validation
        .handle_validation_event_at(&challenge, now)
        .expect("validation challenge is answered")
        .expect("opcode 13 returns a response");
    assert_eq!(response["plain_token"], plain_token);
    let signature_hex = response["signature"].as_str().expect("signature is hex");
    assert_eq!(signature_hex.len(), 128);

    let public_hex = validation
        .ed25519_public_key_hex()
        .expect("ed25519 public key is configured");
    let public: [u8; 32] = hex::decode(public_hex)
        .expect("public key is hex")
        .try_into()
        .expect("public key is 32 bytes");
    let signature_bytes: [u8; 64] = hex::decode(signature_hex)
        .expect("signature is hex")
        .try_into()
        .expect("signature is 64 bytes");
    let mut signed = Vec::new();
    signed.extend_from_slice(event_ts.as_bytes());
    signed.extend_from_slice(plain_token.as_bytes());
    UnparsedPublicKey::new(&ED25519, public)
        .verify(&signed, &signature_bytes)
        .expect("challenge signature verifies against the derived key");

    // Non-validation opcodes pass through unchanged.
    assert_eq!(
        validation
            .handle_validation_event_at(&json!({ "op": 0 }), now)
            .expect("non-validation opcode passes through"),
        None
    );
}

#[test]
fn qq_webhook_signatures_fail_closed() {
    let adapter = qq_ed25519_adapter();
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let body = br#"{"op":0,"t":"MESSAGE_CREATE"}"#;
    let key_pair =
        Ed25519KeyPair::from_seed_unchecked(&test_seed()).expect("test seed builds a key pair");
    let mut message = Vec::new();
    message.extend_from_slice(timestamp.as_bytes());
    message.extend_from_slice(body);
    let signature = hex::encode(key_pair.sign(&message).as_ref());
    assert!(adapter.verify_ed25519_signature_at(&timestamp, body, &signature, now));

    // Replaying the exact verified webhook is rejected.
    assert!(!adapter.verify_ed25519_signature_at(&timestamp, body, &signature, now));
    // A tampered body fails the Ed25519 verification.
    assert!(!adapter.verify_ed25519_signature_at(
        &timestamp,
        br#"{"op":0,"t":"TAMPERED"}"#,
        &signature,
        now,
    ));
    // A stale timestamp outside the bounded replay window is rejected.
    let stale = (now.unix_timestamp() - QQ_MAX_CLOCK_SKEW_SECS - 1).to_string();
    let mut stale_message = Vec::new();
    stale_message.extend_from_slice(stale.as_bytes());
    stale_message.extend_from_slice(body);
    let stale_signature = hex::encode(key_pair.sign(&stale_message).as_ref());
    assert!(!adapter.verify_ed25519_signature_at(&stale, body, &stale_signature, now));

    // HMAC bridge mode rejects malformed, empty, wrong-secret, and replayed
    // signatures.
    let hmac_adapter = QqAdapter::new(
        QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
            .expect("qq config"),
        test_secret("pairing"),
    )
    .expect("qq hmac adapter");
    let hmac_signature = hmac_sha256_signature(&test_secret("webhook"), &timestamp, body);
    assert!(hmac_adapter.verify_hmac_signature_at(&timestamp, body, &hmac_signature, now));
    assert!(!hmac_adapter.verify_hmac_signature_at(&timestamp, body, "not-hex", now));
    assert!(!hmac_adapter.verify_hmac_signature_at(&timestamp, body, "", now));
    let wrong = hmac_sha256_signature(&test_secret("wrong-webhook"), &timestamp, body);
    assert!(!hmac_adapter.verify_hmac_signature_at(&timestamp, body, &wrong, now));
    assert!(!hmac_adapter.verify_hmac_signature_at(&timestamp, body, &hmac_signature, now));
}

#[tokio::test]
async fn qq_fails_closed_on_http_errors_redirects_and_secret_echoes() {
    let secret_server = LoopbackServer::spawn(
        StatusCode::INTERNAL_SERVER_ERROR,
        format!(
            "upstream echoed secret {} webhook {} token {}",
            test_secret("app-secret"),
            test_secret("webhook"),
            test_secret("access")
        ),
    )
    .await;
    let adapter = qq_hmac_loopback(&secret_server);
    let error = adapter
        .send_message("group:group_1", "hello")
        .await
        .expect_err("HTTP 500 is rejected");
    let rendered = error.to_string();
    for secret in [
        test_secret("app-secret"),
        test_secret("webhook"),
        test_secret("access"),
    ] {
        assert!(!rendered.contains(&secret), "secret leaked: {rendered}");
    }
    assert!(rendered.contains("[REDACTED]"), "{rendered}");

    let target_server = LoopbackServer::spawn(StatusCode::OK, "").await;
    let redirect_server = LoopbackServer::spawn_with_redirect(
        StatusCode::FOUND,
        "moved",
        Some(target_server.base_url()),
    )
    .await;
    let adapter = qq_hmac_loopback(&redirect_server);
    let error = adapter
        .send_message("group:group_1", "hello")
        .await
        .expect_err("redirects are refused");
    assert!(error.to_string().contains("302"), "{error}");
    assert_eq!(redirect_server.captured().len(), 1);
    assert_eq!(target_server.captured().len(), 0);
}

// ---------------------------------------------------------------------------
// Home Assistant
// ---------------------------------------------------------------------------

#[tokio::test]
async fn home_assistant_hmac_webhook_shared_groups_and_service_reply_loop() {
    let server = LoopbackServer::spawn(
        StatusCode::OK,
        r#"{"response":{"speech":{"plain":{"speech":"Lights are on"}}}}"#,
    )
    .await;
    let adapter = ha_loopback(&server);
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let payload = json!({
        "sender_id": "user_1",
        "target": "notify.mobile_app_phone",
        "text": "turn on the kitchen light",
        "timestamp": "2023-11-14T22:13:20Z",
    });
    let body = serde_json::to_vec(&payload).expect("payload serializes");
    let signature = hmac_sha256_signature(&test_secret("webhook"), &timestamp, &body);
    assert!(adapter.verify_webhook_hmac_at(&timestamp, &body, &signature, now));

    let messages = adapter
        .parse_inbound_events(&payload)
        .expect("verified event parses");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].platform, "home_assistant");
    assert_eq!(messages[0].channel_id, "notify.mobile_app_phone");
    assert_eq!(messages[0].sender_id, "user_1");
    assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);

    // Shared-group isolation: every gateway event is a shared chat keyed by
    // the validated entity, so distinct entities never share a session.
    let batch = parse_gateway_webhook(&json!({
        "events": [
            {
                "entity_id": "light.kitchen",
                "user_id": "user_1",
                "message": "turn on the kitchen light",
                "event_id": "event-kitchen",
                "timestamp": "2023-11-14T22:13:20Z"
            },
            {
                "entity_id": "switch.garage",
                "user_id": "user_1",
                "message": "close the garage door",
                "event_id": "event-garage",
                "timestamp": "2023-11-14T22:13:21Z"
            }
        ]
    }))
    .expect("gateway events parse");
    assert_eq!(batch.len(), 2);
    for message in &batch {
        assert_eq!(message.chat_type.as_deref(), Some("group"));
        assert_eq!(message.reported_chat_type.as_deref(), Some("group"));
        assert_eq!(message.sender_id.as_deref(), Some("user_1"));
    }
    assert_eq!(batch[0].channel_id.as_deref(), Some("light.kitchen"));
    assert_eq!(batch[1].channel_id.as_deref(), Some("switch.garage"));

    let code = adapter.issue_pairing_code().expect("pairing code");
    adapter.pair("user_1", &code).expect("pairing succeeds");
    adapter
        .authorize_inbound(&messages[0])
        .expect("paired sender is admitted");

    adapter
        .send_notification("notify.mobile_app_phone", "kitchen light is on")
        .await
        .expect("service call is delivered");
    let speech = adapter
        .assist("turn on the kitchen light", Some("kitchen"))
        .await
        .expect("assist turn completes");
    assert_eq!(speech.as_deref(), Some("Lights are on"));

    let calls = server.captured();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].path, "/api/services/notify/mobile_app_phone");
    assert_eq!(calls[1].path, "/api/conversation/process");
    let expected_authorization = format!("Bearer {}", test_secret("token"));
    for call in &calls {
        assert_eq!(
            call.authorization.as_deref(),
            Some(expected_authorization.as_str())
        );
    }
    assert_eq!(calls[0].json()["message"], "kitchen light is on");
    assert_eq!(calls[1].json()["text"], "turn on the kitchen light");
    assert_eq!(calls[1].json()["conversation_id"], "kitchen");
}

#[test]
fn home_assistant_webhook_hmac_fails_closed() {
    let adapter = ha_native_adapter();
    let now = fixed_now();
    let timestamp = now.unix_timestamp().to_string();
    let body = br#"{"entity_id":"light.kitchen","user_id":"user_1","message":"on"}"#;
    let signature = hmac_sha256_signature(&test_secret("webhook"), &timestamp, body);
    assert!(adapter.verify_webhook_hmac_at(&timestamp, body, &signature, now));

    // Replaying the exact verified webhook is rejected.
    assert!(!adapter.verify_webhook_hmac_at(&timestamp, body, &signature, now));
    // Tampered bodies, wrong secrets, and malformed signatures fail closed.
    assert!(!adapter.verify_webhook_hmac_at(&timestamp, b"tampered", &signature, now));
    assert!(!adapter.verify_webhook_hmac_at(&timestamp, body, "not-hex", now));
    let wrong = hmac_sha256_signature(&test_secret("wrong-webhook"), &timestamp, body);
    assert!(!adapter.verify_webhook_hmac_at(&timestamp, body, &wrong, now));
    // Stale timestamps outside the bounded replay window fail.
    let stale = (now.unix_timestamp() - HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS - 1).to_string();
    let stale_signature = hmac_sha256_signature(&test_secret("webhook"), &stale, body);
    assert!(!adapter.verify_webhook_hmac_at(&stale, body, &stale_signature, now));
}

#[tokio::test]
async fn home_assistant_fails_closed_on_http_errors_redirects_and_secret_echoes() {
    let secret_server = LoopbackServer::spawn(
        StatusCode::INTERNAL_SERVER_ERROR,
        format!(
            "upstream echoed token {} and secret {}",
            test_secret("token"),
            test_secret("webhook")
        ),
    )
    .await;
    let adapter = ha_loopback(&secret_server);
    let error = adapter
        .send_notification("notify.mobile_app_phone", "hello")
        .await
        .expect_err("HTTP 500 is rejected");
    let rendered = error.to_string();
    for secret in [test_secret("token"), test_secret("webhook")] {
        assert!(!rendered.contains(&secret), "secret leaked: {rendered}");
    }
    assert!(rendered.contains("[REDACTED]"), "{rendered}");

    let target_server = LoopbackServer::spawn(StatusCode::OK, "").await;
    let redirect_server = LoopbackServer::spawn_with_redirect(
        StatusCode::FOUND,
        "moved",
        Some(target_server.base_url()),
    )
    .await;
    let adapter = ha_loopback(&redirect_server);
    let error = adapter
        .send_notification("notify.mobile_app_phone", "hello")
        .await
        .expect_err("redirects are refused");
    assert!(error.to_string().contains("302"), "{error}");
    assert_eq!(redirect_server.captured().len(), 1);
    assert_eq!(target_server.captured().len(), 0);
}
