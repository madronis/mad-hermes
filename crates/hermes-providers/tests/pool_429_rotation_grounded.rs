#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Grounded tests for the primary credential-pool retry before fallback.
//!
//! A 429 on one pooled credential is not proof that the route is exhausted:
//! the provider can rotate to a sibling that serves the requested model. The
//! chain therefore keeps one retry before the next configured route, but only
//! when the pool held more than one credential and the provider did not report
//! every sibling as cooling. The model is read directly from the request.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, Message, TokenUsage};
use hermes_providers::{
    ChatRequest, ChatResponse, ChunkSender, CredentialPool, FallbackEntry, FallbackProvider,
    LlmProvider,
};
use zeroize::Zeroizing;

const REQUESTED_MODEL: &str = "requested-model";
const FALLBACK_MODEL: &str = "fallback-model";

struct ScriptedProvider {
    name: String,
    outcomes: Mutex<VecDeque<HermesResult<ChatResponse>>>,
    requests: Mutex<Vec<ChatRequest>>,
}

impl ScriptedProvider {
    fn new(name: &str, outcomes: Vec<HermesResult<ChatResponse>>) -> Self {
        Self {
            name: name.to_owned(),
            outcomes: Mutex::new(outcomes.into()),
            requests: Mutex::new(Vec::new()),
        }
    }

    fn calls(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    fn models(&self) -> Vec<String> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .map(|request| request.model.clone())
            .collect()
    }
}

#[async_trait::async_trait]
impl LlmProvider for ScriptedProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        _stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.requests.lock().unwrap().push(req.clone());
        self.outcomes
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| {
                Err(HermesError::Protocol(
                    "scripted provider ran out of outcomes".to_owned(),
                ))
            })
    }
}

fn response(text: &str) -> ChatResponse {
    ChatResponse {
        message: Message::assistant(text, None, Vec::new()),
        usage: TokenUsage::default(),
        finish_reason: "stop".to_owned(),
        model: REQUESTED_MODEL.to_owned(),
    }
}

fn rate_limited() -> HermesError {
    HermesError::Provider("HTTP 429: rate limit exceeded".to_owned())
}

fn every_credential_cooling() -> HermesError {
    HermesError::Provider(
        "all credentials for this endpoint are cooling down after rate limiting".to_owned(),
    )
}

fn request() -> ChatRequest {
    ChatRequest {
        model: REQUESTED_MODEL.to_owned(),
        messages: vec![Message::user("hello")],
        max_tokens: Some(16),
        ..ChatRequest::default()
    }
}

fn chain(
    primary: Arc<ScriptedProvider>,
    fallback: Arc<ScriptedProvider>,
    pool_len: usize,
) -> FallbackProvider {
    FallbackProvider::new(
        primary,
        vec![FallbackEntry::new(
            fallback,
            Some(FALLBACK_MODEL.to_owned()),
        )],
    )
    .with_primary_pool_len(pool_len)
}

#[tokio::test]
async fn a_pooled_sibling_serves_the_requested_model_before_fallback() {
    let primary = Arc::new(ScriptedProvider::new(
        "primary",
        vec![Err(rate_limited()), Ok(response("pooled reply"))],
    ));
    let fallback = Arc::new(ScriptedProvider::new(
        "fallback",
        vec![Ok(response("fallback reply"))],
    ));
    let chain = chain(primary.clone(), fallback.clone(), 2);

    let reply = chain.complete(&request(), None).await.unwrap();

    assert_eq!(reply.message.content, "pooled reply");
    assert_eq!(primary.calls(), 2, "the primary keeps its retry-once");
    assert_eq!(fallback.calls(), 0, "a healthy sibling avoids fallback");
    assert_eq!(
        primary.models(),
        vec![REQUESTED_MODEL.to_owned(); 2],
        "both primary attempts read the request's model directly"
    );
}

#[tokio::test]
async fn every_sibling_cooling_falls_back_without_a_retry() {
    let primary = Arc::new(ScriptedProvider::new(
        "primary",
        vec![Err(every_credential_cooling())],
    ));
    let fallback = Arc::new(ScriptedProvider::new(
        "fallback",
        vec![Ok(response("fallback reply"))],
    ));
    let chain = chain(primary.clone(), fallback.clone(), 2);

    let reply = chain.complete(&request(), None).await.unwrap();

    assert_eq!(reply.message.content, "fallback reply");
    assert_eq!(primary.calls(), 1, "an exhausted pool must not retry");
    assert_eq!(fallback.calls(), 1);
    assert_eq!(fallback.models(), vec![FALLBACK_MODEL.to_owned()]);
}

#[tokio::test]
async fn the_rotation_retry_is_bounded_to_one_attempt() {
    let primary = Arc::new(ScriptedProvider::new(
        "primary",
        vec![Err(rate_limited()), Err(rate_limited())],
    ));
    let fallback = Arc::new(ScriptedProvider::new(
        "fallback",
        vec![Ok(response("fallback reply"))],
    ));
    let chain = chain(primary.clone(), fallback.clone(), 2);

    let reply = chain.complete(&request(), None).await.unwrap();

    assert_eq!(reply.message.content, "fallback reply");
    assert_eq!(primary.calls(), 2);
    assert_eq!(fallback.calls(), 1);
}

#[tokio::test]
async fn a_single_credential_pool_falls_back_immediately() {
    let primary = Arc::new(ScriptedProvider::new(
        "primary",
        vec![Err(rate_limited()), Ok(response("unused"))],
    ));
    let fallback = Arc::new(ScriptedProvider::new(
        "fallback",
        vec![Ok(response("fallback reply"))],
    ));
    let chain = chain(primary.clone(), fallback.clone(), 1);

    let reply = chain.complete(&request(), None).await.unwrap();

    assert_eq!(reply.message.content, "fallback reply");
    assert_eq!(primary.calls(), 1);
    assert_eq!(fallback.calls(), 1);
}

#[test]
fn a_cooling_entry_leaves_its_pool_sibling_available() {
    let pool = CredentialPool::new(vec![
        Zeroizing::new("key-a".to_owned()),
        Zeroizing::new("key-b".to_owned()),
    ]);
    pool.mark_rate_limited("key-a", Duration::from_secs(60));

    assert!(pool.has_available());
    let selected = pool.next_key().expect("a healthy sibling remains");
    assert_eq!(selected.as_str(), "key-b");
}
