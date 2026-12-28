#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Grounded checks for a 401 that relays an auth edge's own upstream failure.
//!
//! Such a response never judged the credential. It must classify as the
//! wrapped outage so recovery does not redeem a single-use refresh token or
//! force a new sign-in. A real invalid-key or expired-token 401 stays auth.
//! The live provider checks prove a wrapped outage never reloads, rotates, or
//! benches a credential while a genuine credential rejection still does.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use hermes_core::{HermesResult, Message};
use hermes_providers::failure::ProviderFailureClass;
use hermes_providers::{
    AnthropicProvider, ChatRequest, CredentialPool, CredentialReload, LlmProvider,
    OpenAiCompatibleProvider, OpenAiResponsesProvider, ProviderError, RetryConfig,
};
use tokio::net::TcpListener;
use zeroize::Zeroizing;

const CONCURRENCY: &str =
    "401: authentication failed (status=503): {\"error\":\"Too many concurrent requests\"}";
const OUTAGE: &str = "authentication failed (status=503): upstream connect error or disconnect/reset before headers. retried and the latest reset reason: remote connection failure";
const WRAPPED_OUTAGE: &str =
    "authentication failed (status=503): upstream connect error or disconnect/reset before headers";
const INVALID_KEY: &str = "Incorrect API key provided";

const CHAT_COMPLETION_BODY: &str = concat!(
    "{\"model\":\"test-model\",\"choices\":[",
    "{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},",
    "\"finish_reason\":\"stop\"}]}"
);
const RESPONSES_BODY: &str = concat!(
    "{\"model\":\"test-model\",\"status\":\"completed\",\"output\":[",
    "{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}"
);
const MESSAGE_BODY: &str = concat!(
    "{\"model\":\"test-model\",\"content\":[",
    "{\"type\":\"text\",\"text\":\"ok\"}],",
    "\"stop_reason\":\"end_turn\"}"
);

fn http_401(message: &str) -> ProviderError {
    ProviderError::Http(format!("HTTP 401: {message}"))
}

#[test]
fn wrapped_outage_statuses_choose_the_verdict() {
    let cases = [
        (CONCURRENCY.to_owned(), ProviderFailureClass::Overloaded),
        (
            "401: authentication failed (status=529): Overloaded".to_owned(),
            ProviderFailureClass::Overloaded,
        ),
        (
            "authentication failed (status=429): {\"error\":\"Too many requests\"}".to_owned(),
            ProviderFailureClass::RateLimit,
        ),
        (
            "401: Failed to authenticate (status: 504): Gateway Timeout".to_owned(),
            ProviderFailureClass::Timeout,
        ),
        (
            "Authentication Failed (STATUS=500): bad gateway".to_owned(),
            ProviderFailureClass::ServerError,
        ),
        (
            "authentication failed (status=502)".to_owned(),
            ProviderFailureClass::ServerError,
        ),
        (
            "authentication failed (status=522): origin timeout".to_owned(),
            ProviderFailureClass::Timeout,
        ),
        (
            "authentication failed (status=524): origin timeout".to_owned(),
            ProviderFailureClass::Timeout,
        ),
        (OUTAGE.to_owned(), ProviderFailureClass::Timeout),
        (
            "cannot connect to host api.example.invalid:443".to_owned(),
            ProviderFailureClass::Timeout,
        ),
        (
            "Authentication Error, All connection attempts failed".to_owned(),
            ProviderFailureClass::Timeout,
        ),
        (
            "too many concurrent requests".to_owned(),
            ProviderFailureClass::Overloaded,
        ),
    ];
    for (message, expected) in cases {
        let classified = ProviderFailureClass::from_provider_error(&http_401(&message));
        assert_eq!(classified, expected, "{message}");
        assert!(!classified.credential_was_judged(), "{message}");
        assert!(classified.is_retryable(), "{message}");
    }
}

#[test]
fn auth_provider_error_with_wrapped_status_is_still_classified() {
    let classified = ProviderFailureClass::from_provider_error(&ProviderError::Auth(
        "authentication failed (status=503): busy".to_owned(),
    ));
    assert_eq!(classified, ProviderFailureClass::Overloaded);
    assert!(!classified.credential_was_judged());
}

#[test]
fn genuine_credential_verdicts_stay_auth() {
    let cases = [
        "Unauthorized",
        "Incorrect API key provided",
        "authentication failed (status=401)",
        "authentication failed (status=5000)",
        "authentication failed (status 503)",
        "authentication failed (status=503): api key revoked",
        "substatus=503: invalid token",
        "Your authentication token has been invalidated.",
        "unable to connect with the supplied credentials",
        "authenticated with an expired token",
    ];
    for message in cases {
        let classified = ProviderFailureClass::from_provider_error(&http_401(message));
        assert_eq!(classified, ProviderFailureClass::Auth, "{message}");
        assert!(classified.credential_was_judged(), "{message}");
        assert!(!classified.is_retryable(), "{message}");
    }
}

#[test]
fn gateway_connect_wording_never_turns_a_credential_refusal_into_an_outage() {
    let cases = [
        "Invalid API key provided. All connection attempts require a valid credential.",
        "Policy says this expired token is no longer accepted.",
    ];
    for message in cases {
        let classified = ProviderFailureClass::from_provider_error(&http_401(message));
        assert_eq!(classified, ProviderFailureClass::Auth, "{message}");
    }
}

#[test]
fn credential_verdict_words_win_over_connect_flavored_refusal() {
    for message in [
        "Invalid API key: upstream connect error",
        "expired token; connection refused",
    ] {
        let classified = ProviderFailureClass::from_provider_error(&http_401(message));
        assert_eq!(classified, ProviderFailureClass::Auth, "{message}");
        assert!(classified.credential_was_judged(), "{message}");
        assert!(!classified.is_retryable(), "{message}");
    }
}

#[derive(Clone)]
struct ProviderMock {
    first_status: StatusCode,
    first_body: &'static str,
    ok_body: &'static str,
    requests: Arc<AtomicUsize>,
    credentials: Arc<Mutex<Vec<String>>>,
}

fn credential_from_headers(headers: &HeaderMap) -> String {
    if let Some(value) = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
    {
        return value.to_owned();
    }
    headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_owned()
}

async fn provider_handler(State(mock): State<ProviderMock>, headers: HeaderMap) -> Response {
    let attempt = mock.requests.fetch_add(1, Ordering::SeqCst);
    mock.credentials
        .lock()
        .expect("request credentials")
        .push(credential_from_headers(&headers));
    let (status, body) = if attempt == 0 {
        (mock.first_status, mock.first_body)
    } else {
        (StatusCode::OK, mock.ok_body)
    };
    (status, [("content-type", "application/json")], body).into_response()
}

async fn spawn_provider_mock(path: &'static str, mock: ProviderMock) -> String {
    let app = Router::new()
        .route(path, post(provider_handler))
        .with_state(mock);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let address = listener.local_addr().expect("local address");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{address}/v1")
}

#[derive(Debug)]
struct CountingReload {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl CredentialReload for CountingReload {
    async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
        let _ = self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(Some(Zeroizing::new("rotated-key".to_owned())))
    }
}

fn one_key_pool() -> CredentialPool {
    CredentialPool::new(vec![Zeroizing::new("key-1".to_owned())])
}

fn no_retry() -> RetryConfig {
    RetryConfig {
        max_retries: 0,
        base_delay_ms: 1,
        max_delay_ms: 1,
    }
}

fn request() -> ChatRequest {
    ChatRequest {
        model: "test-model".to_owned(),
        messages: vec![Message::user("hello")],
        ..ChatRequest::default()
    }
}

async fn run_openai(
    first_status: StatusCode,
    first_body: &'static str,
) -> (usize, Vec<String>, bool) {
    let mock = ProviderMock {
        first_status,
        first_body,
        ok_body: CHAT_COMPLETION_BODY,
        requests: Arc::new(AtomicUsize::new(0)),
        credentials: Arc::new(Mutex::new(Vec::new())),
    };
    let base_url = spawn_provider_mock("/v1/chat/completions", mock.clone()).await;
    let reloads = Arc::new(AtomicUsize::new(0));
    let provider =
        OpenAiCompatibleProvider::new("openai-test", &base_url, true, one_key_pool(), no_retry())
            .expect("openai provider")
            .with_credential_reload(Arc::new(CountingReload {
                calls: Arc::clone(&reloads),
            }));
    let success = provider.complete(&request(), None).await.is_ok();
    let credentials = mock
        .credentials
        .lock()
        .expect("request credentials")
        .clone();
    (reloads.load(Ordering::SeqCst), credentials, success)
}

async fn run_responses(
    first_status: StatusCode,
    first_body: &'static str,
) -> (usize, Vec<String>, bool) {
    let mock = ProviderMock {
        first_status,
        first_body,
        ok_body: RESPONSES_BODY,
        requests: Arc::new(AtomicUsize::new(0)),
        credentials: Arc::new(Mutex::new(Vec::new())),
    };
    let base_url = spawn_provider_mock("/v1/responses", mock.clone()).await;
    let reloads = Arc::new(AtomicUsize::new(0));
    let provider = OpenAiResponsesProvider::new(
        "responses-test",
        &base_url,
        true,
        one_key_pool(),
        no_retry(),
    )
    .expect("responses provider")
    .with_credential_reload(Arc::new(CountingReload {
        calls: Arc::clone(&reloads),
    }));
    let success = provider.complete(&request(), None).await.is_ok();
    let credentials = mock
        .credentials
        .lock()
        .expect("request credentials")
        .clone();
    (reloads.load(Ordering::SeqCst), credentials, success)
}

async fn run_anthropic(
    first_status: StatusCode,
    first_body: &'static str,
) -> (usize, Vec<String>, bool) {
    let mock = ProviderMock {
        first_status,
        first_body,
        ok_body: MESSAGE_BODY,
        requests: Arc::new(AtomicUsize::new(0)),
        credentials: Arc::new(Mutex::new(Vec::new())),
    };
    let base_url = spawn_provider_mock("/v1/messages", mock.clone()).await;
    let reloads = Arc::new(AtomicUsize::new(0));
    let provider = AnthropicProvider::new(&base_url, true, one_key_pool(), no_retry())
        .expect("anthropic provider")
        .with_credential_reload(Arc::new(CountingReload {
            calls: Arc::clone(&reloads),
        }));
    let success = provider.complete(&request(), None).await.is_ok();
    let credentials = mock
        .credentials
        .lock()
        .expect("request credentials")
        .clone();
    (reloads.load(Ordering::SeqCst), credentials, success)
}

#[tokio::test]
async fn wrapped_401_never_rotates_openai_credentials() {
    let (reloads, credentials, success) =
        run_openai(StatusCode::UNAUTHORIZED, WRAPPED_OUTAGE).await;
    assert!(!success);
    assert_eq!(reloads, 0);
    assert_eq!(credentials, vec!["Bearer key-1".to_owned()]);
}

#[tokio::test]
async fn invalid_api_key_401_rotates_openai_credentials() {
    let (reloads, credentials, success) = run_openai(StatusCode::UNAUTHORIZED, INVALID_KEY).await;
    assert!(success);
    assert_eq!(reloads, 1);
    assert_eq!(
        credentials,
        vec!["Bearer key-1".to_owned(), "Bearer rotated-key".to_owned()]
    );
}

#[tokio::test]
async fn wrapped_401_never_rotates_responses_credentials() {
    let (reloads, credentials, success) =
        run_responses(StatusCode::UNAUTHORIZED, WRAPPED_OUTAGE).await;
    assert!(!success);
    assert_eq!(reloads, 0);
    assert_eq!(credentials, vec!["Bearer key-1".to_owned()]);
}

#[tokio::test]
async fn invalid_api_key_401_rotates_responses_credentials() {
    let (reloads, credentials, success) =
        run_responses(StatusCode::UNAUTHORIZED, INVALID_KEY).await;
    assert!(success);
    assert_eq!(reloads, 1);
    assert_eq!(
        credentials,
        vec!["Bearer key-1".to_owned(), "Bearer rotated-key".to_owned()]
    );
}

#[tokio::test]
async fn wrapped_401_never_rotates_anthropic_credentials() {
    let (reloads, credentials, success) =
        run_anthropic(StatusCode::UNAUTHORIZED, WRAPPED_OUTAGE).await;
    assert!(!success);
    assert_eq!(reloads, 0);
    assert_eq!(credentials, vec!["key-1".to_owned()]);
}

#[tokio::test]
async fn invalid_api_key_401_rotates_anthropic_credentials() {
    let (reloads, credentials, success) =
        run_anthropic(StatusCode::UNAUTHORIZED, INVALID_KEY).await;
    assert!(success);
    assert_eq!(reloads, 1);
    assert_eq!(
        credentials,
        vec!["key-1".to_owned(), "rotated-key".to_owned()]
    );
}
