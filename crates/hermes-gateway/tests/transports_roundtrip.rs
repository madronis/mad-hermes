//! Integration tests for the `transports` outbox pipeline.
//!
//! Most tests spin up a local Axum mock HTTP server on `127.0.0.1` and
//! validate that outbound messages are authenticated, that transient errors
//! trigger a single retry, that permanent client errors fail fast, and that
//! secrets in message text are redacted before they reach the wire. The
//! saturation test instead parks the outbox worker behind a `Notify`-gated
//! transport so the bounded channel fills deterministically.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::Router;
use axum::body::Body;
use axum::extract::Request;
use axum::http::StatusCode;
use axum::http::header::AUTHORIZATION;
use axum::response;
use axum::routing::post;
use hermes_core::SecretScope;
use hermes_gateway::transports::*;
use hermes_platforms::{LineConfig, WhatsAppConfig};
use tokio::sync::Notify;

/// A captured HTTP request recorded by the mock server.
#[derive(Debug, Clone)]
struct Captured {
    path: String,
    authorization: Option<String>,
    body: serde_json::Value,
}

/// A mock server that records POSTs and responds with a configurable status /
/// body, optionally changing response per request.
type MockFn = Arc<dyn Fn(usize) -> (StatusCode, String) + Send + Sync>;

struct MockServer {
    address: String,
    captured: Arc<Mutex<Vec<Captured>>>,
    _handle: tokio::task::JoinHandle<()>,
}

impl MockServer {
    async fn spawn(responder: MockFn) -> Self {
        let captured: Arc<Mutex<Vec<Captured>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let responder_for_handler = responder.clone();
        let call_count = Arc::new(AtomicUsize::new(0));
        let call_count_for_handler = call_count.clone();

        let app = Router::new().route(
            "/{*path}",
            post(move |req: Request<Body>| {
                let captured = captured_for_handler.clone();
                let responder = responder_for_handler.clone();
                let count = call_count_for_handler.fetch_add(1, Ordering::SeqCst);
                async move {
                    let path = req.uri().path().to_owned();
                    let auth = req
                        .headers()
                        .get(AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    let body_bytes =
                        axum::body::to_bytes(req.into_body(), MAX_OUTBOUND_RESPONSE_BYTES)
                            .await
                            .unwrap_or_default()
                            .to_vec();
                    let body_value = serde_json::from_slice::<serde_json::Value>(&body_bytes)
                        .unwrap_or(serde_json::Value::Null);
                    if let Ok(mut c) = captured.lock() {
                        c.push(Captured {
                            path,
                            authorization: auth,
                            body: body_value,
                        });
                    }
                    let (status, body) = responder(count);
                    let mut resp = response::Response::new(Body::from(body));
                    *resp.status_mut() = status;
                    resp
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let address = format!("http://{addr}");
        let handle = tokio::spawn(async move {
            axum::serve(listener, app).await.expect("server runs");
        });

        Self {
            address,
            captured,
            _handle: handle,
        }
    }

    fn captured(&self) -> Vec<Captured> {
        self.captured.lock().unwrap().clone()
    }
}

fn always_ok() -> MockFn {
    Arc::new(|_count: usize| (StatusCode::OK, "{}".to_owned()))
}

fn fail_then_ok(fail_count: usize) -> MockFn {
    Arc::new(move |count: usize| {
        if count < fail_count {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "temporarily unavailable".to_owned(),
            )
        } else {
            (StatusCode::OK, "{}".to_owned())
        }
    })
}

fn always_fail(status: StatusCode) -> MockFn {
    Arc::new(move |_count: usize| (status, "error".to_owned()))
}

fn wa_config(base: &str) -> WhatsAppConfig {
    WhatsAppConfig::with_private_access(
        base,
        "15541234567",
        "test-token",
        "test-app-secret",
        "test-verify-token",
        true,
    )
    .expect("whatsapp config")
}

fn line_config(base: &str) -> LineConfig {
    LineConfig::new_with_private_access(base, "test-channel-token", "test-channel-secret", true)
        .expect("line config")
}

/// A transport that parks its first `deliver` call until released, so the
/// outbox worker deterministically holds one item in flight while a test
/// fills the bounded channel to capacity.
struct BlockingTransport {
    /// Signals that the first `deliver` call has started.
    first_started: Arc<Notify>,
    /// Releases the parked first `deliver` call.
    release: Arc<Notify>,
    /// Number of `deliver` calls seen so far.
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
            self.first_started.notify_one();
            self.release.notified().await;
        }
        Ok(None)
    }
}

#[tokio::test]
async fn whatsapp_delivers_text_with_bearer_auth_and_path() {
    let server = MockServer::spawn(always_ok()).await;
    let config = wa_config(&format!("{}/v21.0", server.address));
    let transport = WhatsAppCloudOutTransport::new(config).expect("transport");
    let msg = OutboundPlatformMessage::new("whatsapp", "15551234567", "hello world");
    let result = transport.deliver(msg).await;
    assert!(result.is_ok(), "delivery should succeed: {result:?}");
    let captured = server.captured();
    assert_eq!(captured.len(), 1);
    let req = &captured[0];
    assert_eq!(req.path, "/v21.0/15541234567/messages");
    assert_eq!(req.authorization.as_deref(), Some("Bearer test-token"),);
    assert_eq!(req.body["messaging_product"], "whatsapp");
    assert_eq!(req.body["to"], "15551234567");
    assert_eq!(req.body["text"]["body"], "hello world");
}

#[tokio::test]
async fn line_reply_uses_reply_endpoint_when_token_present() {
    let server = MockServer::spawn(always_ok()).await;
    let config = line_config(&server.address);
    let transport = LineMessagingOutTransport::new(config).expect("transport");
    let msg = OutboundPlatformMessage::new("line", "U1234567890abcdef", "hello")
        .with_reply_token("reply-token-123");
    let result = transport.deliver(msg).await;
    assert!(result.is_ok(), "delivery should succeed: {result:?}");
    let captured = server.captured();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].path, "/v2/bot/message/reply");
    assert_eq!(captured[0].body["replyToken"], "reply-token-123");
    assert_eq!(captured[0].body["messages"][0]["text"], "hello");
}

#[tokio::test]
async fn line_push_uses_push_endpoint_when_no_reply_token() {
    let server = MockServer::spawn(always_ok()).await;
    let config = line_config(&server.address);
    let transport = LineMessagingOutTransport::new(config).expect("transport");
    let msg = OutboundPlatformMessage::new("line", "U1234567890abcdef", "push message");
    let result = transport.deliver(msg).await;
    assert!(result.is_ok(), "delivery should succeed: {result:?}");
    let captured = server.captured();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].path, "/v2/bot/message/push");
    assert_eq!(captured[0].body["to"], "U1234567890abcdef");
    assert_eq!(captured[0].body["messages"][0]["text"], "push message");
}

#[tokio::test]
async fn outbox_retries_on_transient_503_then_succeeds() {
    let server = MockServer::spawn(fail_then_ok(1)).await;
    let config = wa_config(&format!("{}/v21.0", server.address));
    let transport = Arc::new(WhatsAppCloudOutTransport::new(config).expect("transport"));
    let scope = SecretScope::default();
    let outbox = PlatformOutbox::new(scope);

    let msg = OutboundPlatformMessage::new("whatsapp", "15551234567", "retry me");
    let mut reply_rx = outbox
        .try_enqueue(msg, transport)
        .expect("enqueue succeeds");

    let receipt = reply_rx.recv().await.expect("receipt should arrive");
    assert!(
        matches!(
            receipt,
            OutboundDeliveryReceipt::Sent {
                provider_message_id: None,
                attempts: 2,
            }
        ),
        "expected Sent with attempts=2, got {receipt:?}"
    );
    outbox.shutdown().await;
    let captured = server.captured();
    assert_eq!(captured.len(), 2, "should have made 2 HTTP requests");
}

#[tokio::test]
async fn outbox_fails_fast_on_permanent_401() {
    let server = MockServer::spawn(always_fail(StatusCode::UNAUTHORIZED)).await;
    let config = wa_config(&format!("{}/v21.0", server.address));
    let transport = Arc::new(WhatsAppCloudOutTransport::new(config).expect("transport"));
    let scope = SecretScope::default();
    let outbox = PlatformOutbox::new(scope);

    let msg = OutboundPlatformMessage::new("whatsapp", "15551234567", "fail fast");
    let mut reply_rx = outbox
        .try_enqueue(msg, transport)
        .expect("enqueue succeeds");

    let receipt = reply_rx.recv().await.expect("receipt should arrive");
    assert!(
        matches!(
            receipt,
            OutboundDeliveryReceipt::Failed {
                status: Some(401),
                attempts: 1,
                ..
            }
        ),
        "expected Failed with status=401 and attempts=1, got {receipt:?}"
    );
    outbox.shutdown().await;
    let captured = server.captured();
    assert_eq!(
        captured.len(),
        1,
        "should have made exactly 1 HTTP request (no retry on 401)"
    );
}

#[tokio::test]
async fn outbox_redacts_secret_before_delivery() {
    let server = MockServer::spawn(always_ok()).await;
    let config = wa_config(&format!("{}/v21.0", server.address));
    let transport = Arc::new(WhatsAppCloudOutTransport::new(config).expect("transport"));

    let mut scope = SecretScope::in_memory();
    scope
        .set("WA_ACCESS_TOKEN", "super-secret-token-12345")
        .expect("set secret");

    let outbox = PlatformOutbox::new(scope);
    let msg = OutboundPlatformMessage::new(
        "whatsapp",
        "15551234567",
        "The token is super-secret-token-12345",
    );
    let mut reply_rx = outbox
        .try_enqueue(msg, transport)
        .expect("enqueue succeeds");
    let _ = reply_rx.recv().await;
    outbox.shutdown().await;

    let captured = server.captured();
    assert_eq!(captured.len(), 1);
    let body = &captured[0].body;
    let text = body["text"]["body"].as_str().unwrap_or("");
    assert!(
        !text.contains("super-secret-token-12345"),
        "raw secret must not reach the provider; got: {text}"
    );
    assert!(
        text.contains("[REDACTED]"),
        "secret should be replaced with [REDACTED]; got: {text}"
    );
}

#[tokio::test]
async fn outbox_rejects_when_full_and_does_not_block() {
    let first_started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let transport = Arc::new(BlockingTransport {
        first_started: first_started.clone(),
        release: release.clone(),
        calls: AtomicUsize::new(0),
    });

    let outbox = PlatformOutbox::new(SecretScope::default());

    // Park the worker on item 0 so the channel below fills deterministically.
    let inflight = OutboundPlatformMessage::new("whatsapp", "15551234567", "in flight");
    assert!(
        outbox.try_enqueue(inflight, transport.clone()).is_ok(),
        "in-flight enqueue should succeed"
    );
    first_started.notified().await;

    // While the worker holds item 0, exactly MAX_OUTBOX_PENDING further
    // items fit into the bounded channel.
    for i in 0..MAX_OUTBOX_PENDING {
        let msg = OutboundPlatformMessage::new("whatsapp", "15551234567", format!("fill {i}"));
        let result = outbox.try_enqueue(msg, transport.clone());
        assert!(result.is_ok(), "fill enqueue {i} should succeed");
    }

    // The saturated outbox rejects the next message immediately instead of
    // blocking the caller.
    let overflow = OutboundPlatformMessage::new("whatsapp", "15551234567", "overflow");
    let result = outbox.try_enqueue(overflow, transport);
    assert!(
        matches!(result, Err(OutboundDeliveryReceipt::RejectedFull)),
        "overflow should be rejected immediately, got {result:?}"
    );

    release.notify_one();
    outbox.shutdown().await;
}
