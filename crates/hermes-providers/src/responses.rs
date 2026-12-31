//! OpenAI Responses API transport.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, Message, Role, TokenUsage, ToolCall};
use reqwest::{Client, StatusCode, Url};
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use crate::catalog::{
    apply_openrouter_min_coding_score, resolve_openrouter_min_coding_score, strip_ollama_prefix,
    validated_header_layers,
};
use crate::credential_reload::{
    CredentialReload, ensure_not_cancelled, reload_rotated_credential, sleep_or_cancel,
};
use crate::diagnostics::{ApiAttemptTiming, FirstOutputKind};
use crate::failure::ProviderFailureClass;
use crate::llm_http_response::{LlmHttpResponseObserver, notify_llm_http_response};
use crate::openai::{provider_status, status_error};
use crate::pool::{
    CredentialPool, LIVE_RETRY_WAIT_CAP, RetryConfig, compute_backoff, is_retryable_status,
    retry_after_delay,
};
use crate::types::{
    ChatRequest, ChatResponse, ChunkSender, LlmProvider, ProviderError, StreamChunk, ToolChoice,
    ToolDefinition, has_stream_usage_counts, normalized_reasoning_effort,
};
use crate::{
    MAX_PENDING_TOOL_CALLS, MAX_SSE_ACCUMULATED_BYTES, MAX_SSE_BUFFER_BYTES,
    MAX_SSE_LINES_PER_STREAM, PROVIDER_STREAM_IDLE_TIMEOUT, PROVIDER_STREAM_MAX_DURATION,
    StreamBudget, build_hardened_client, build_hardened_streaming_client, charge_sse_line,
    exhausted_pool_error, next_sse_chunk_with_limits, protocol_error, read_bounded_json,
    read_error_body, resolve_and_pin_provider_client, send_request_with_timeout, send_stream_chunk,
    transport_error, validate_provider_base_url,
};

/// Hard cap on HTTP sends for one call, including request-scoped key rotation.
const MAX_TOTAL_REQUEST_ATTEMPTS: usize = 8;

/// Hard wall-clock window in which retries are allowed after the first attempt.
const MAX_RETRY_WALL_CLOCK: Duration = Duration::from_secs(120);

/// Short cooldown applied to a rejected credential while live reload may heal it.
const AUTH_REJECTION_COOLDOWN: Duration = Duration::from_secs(30);

fn reasoning_issuer_kind(base_url: &str) -> String {
    Url::parse(base_url)
        .ok()
        .and_then(|url| {
            let host = url.host_str()?;
            let origin = match url.port() {
                Some(port) => format!("{}://{host}:{port}", url.scheme()),
                None => format!("{}://{host}", url.scheme()),
            };
            Some(origin)
        })
        .unwrap_or_else(|| base_url.trim().trim_end_matches('/').to_ascii_lowercase())
}

fn stamp_reasoning_issuer(message: &mut Message, issuer_kind: &str) {
    for item in message
        .display_metadata
        .as_mut()
        .and_then(|metadata| metadata.get_mut("codex_reasoning_items"))
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        if item.get("type").and_then(Value::as_str) == Some("reasoning")
            && let Some(object) = item.as_object_mut()
        {
            object.insert("_issuer_kind".to_owned(), json!(issuer_kind));
        }
    }
}

fn retry_window_allows(elapsed: Duration, delay: Duration) -> bool {
    elapsed < MAX_RETRY_WALL_CLOCK
        && elapsed
            .checked_add(delay)
            .is_some_and(|total| total < MAX_RETRY_WALL_CLOCK)
}

fn bounded_retry_delay(
    retry: &RetryConfig,
    retry_after: Option<Duration>,
    attempt: usize,
) -> Duration {
    let backoff = compute_backoff(retry, attempt).min(LIVE_RETRY_WAIT_CAP);
    let advertised = retry_after.map_or(Duration::ZERO, |delay| delay.min(LIVE_RETRY_WAIT_CAP));
    backoff.max(advertised)
}

fn auth_rejection_cooldown(advertised: Option<Duration>) -> Duration {
    advertised.map_or(AUTH_REJECTION_COOLDOWN, |delay| {
        AUTH_REJECTION_COOLDOWN.max(delay)
    })
}

/// A provider implementing OpenAI-compatible `/responses` JSON and SSE protocols.
#[derive(Debug, Clone)]
pub struct OpenAiResponsesProvider {
    name: String,
    endpoint: String,
    allow_private: bool,
    client: Client,
    streaming_client: Client,
    pool: Arc<CredentialPool>,
    retry: RetryConfig,
    credential_reload: Option<Arc<dyn CredentialReload>>,
    http_response_observer: Option<LlmHttpResponseObserver>,
    /// Prompt-cache family this route reaches.
    ///
    /// The Responses wire carries no Anthropic envelope `cache_control`
    /// position, so this is recorded for observability and routing parity with
    /// [`crate::openai::OpenAiCompatibleProvider`] rather than applied.
    cache_route: crate::prompt_caching::CacheRoute,
    /// Configured headers merged over the transport's own defaults.
    extra_headers: BTreeMap<String, String>,
    /// OpenRouter quality floor carried as a request option.
    openrouter_min_coding_score: Option<f64>,
}

/// Build a JSON POST with validated headers already attached.
///
/// `RequestBuilder::json` adds a `Content-Type` only when the builder does not
/// carry one. Applying the validated headers first therefore keeps exactly one
/// content type on the request instead of appending a duplicate after `.json`.
fn json_request_with_headers(
    client: &Client,
    url: Url,
    headers: &reqwest::header::HeaderMap,
    body: &Value,
) -> reqwest::RequestBuilder {
    let mut request = client.post(url);
    for (name, value) in headers {
        request = request.header(name, value);
    }
    request.json(body)
}

impl OpenAiResponsesProvider {
    /// Construct a Responses provider after validating `base_url` against the SSRF policy.
    pub fn new(
        name: impl Into<String>,
        base_url: &str,
        allow_private: bool,
        pool: CredentialPool,
        retry: RetryConfig,
    ) -> HermesResult<Self> {
        let validated = validate_provider_base_url(base_url, allow_private, !pool.is_empty())?;
        let base = validated.as_str().trim_end_matches('/');
        let endpoint = if base.ends_with("/responses") {
            base.to_owned()
        } else {
            format!("{base}/responses")
        };
        Ok(Self {
            name: name.into(),
            endpoint,
            allow_private,
            client: build_hardened_client()?,
            streaming_client: build_hardened_streaming_client()?,
            pool: Arc::new(pool),
            retry,
            credential_reload: None,
            http_response_observer: None,
            cache_route: crate::prompt_caching::CacheRoute::Direct,
            extra_headers: BTreeMap::new(),
            openrouter_min_coding_score: None,
        })
    }

    /// Merge configured headers over this transport's defaults.
    ///
    /// The merge is case-insensitive, and SDK-owned names keep their SDK
    /// spelling, so a configured `x-api-key` or `user-agent` replaces the
    /// default instead of being sent beside it.
    #[must_use]
    pub fn with_extra_headers(mut self, headers: BTreeMap<String, String>) -> Self {
        self.extra_headers = headers;
        self
    }

    /// Carry the OpenRouter quality floor as a request option.
    ///
    /// Callers resolve the value once with
    /// [`crate::catalog::effective_openrouter_min_coding_score`], so every chat
    /// surface transmits the same profile floor.
    #[must_use]
    pub fn with_openrouter_min_coding_score(mut self, score: Option<f64>) -> Self {
        self.openrouter_min_coding_score = score;
        self
    }

    /// Record the prompt-cache family this route reaches.
    ///
    /// The router resolves it from the configured provider slug and base URL,
    /// so an explicit `openrouter`/`or`/`nous` route is recognized behind a
    /// custom proxy exactly like its Chat Completions sibling.
    #[must_use]
    pub fn with_cache_route(mut self, cache_route: crate::prompt_caching::CacheRoute) -> Self {
        self.cache_route = cache_route;
        self
    }

    /// Prompt-cache family this route resolves to.
    pub fn cache_route(&self) -> crate::prompt_caching::CacheRoute {
        self.cache_route
    }

    /// Provider identifier supplied at construction time.
    pub fn provider_name(&self) -> &str {
        &self.name
    }

    /// Fully resolved Responses endpoint.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Enable live credential lookup without permitting route changes.
    pub fn with_credential_reload(mut self, reload: Arc<dyn CredentialReload>) -> Self {
        self.credential_reload = Some(reload);
        self
    }

    /// Observe `llm_http_response` metadata for every HTTP response this provider
    /// completes, including error statuses and each retry.
    ///
    /// The observer runs inline, is read-only, and can never alter or fail the
    /// provider call; see [`crate::llm_http_response`] for the event contract.
    #[must_use]
    pub fn with_llm_http_response_observer(mut self, observer: LlmHttpResponseObserver) -> Self {
        self.http_response_observer = Some(observer);
        self
    }

    async fn send_once(
        &self,
        model: &str,
        body: &Value,
        credential: Option<&str>,
        stream_tx: Option<ChunkSender>,
        auth_after_rotation: bool,
        emitted_any_chunk: &AtomicBool,
        pinned_endpoint: &mut Option<(Url, Client)>,
    ) -> Result<ChatResponse, ProviderError> {
        let timing = ApiAttemptTiming::new(
            &self.name,
            model,
            body.get("stream").and_then(Value::as_bool) == Some(true),
        );
        let mut result = self
            .send_once_inner(
                model,
                body,
                credential,
                stream_tx,
                &timing,
                emitted_any_chunk,
                pinned_endpoint,
            )
            .await;
        if let Ok(response) = &mut result {
            stamp_reasoning_issuer(
                &mut response.message,
                &reasoning_issuer_kind(&self.endpoint),
            );
        }
        match &result {
            Ok(_) => timing.record_refusal_if_present(),
            Err(error) => {
                if auth_after_rotation && provider_status(error) == Some(StatusCode::UNAUTHORIZED) {
                    timing.failure_as(
                        error,
                        crate::diagnostics::ProviderFailureClass::AuthPermanent,
                    );
                } else {
                    timing.failure(error);
                }
            }
        }
        drop(timing);
        result
    }

    async fn send_once_inner(
        &self,
        model: &str,
        body: &Value,
        credential: Option<&str>,
        stream_tx: Option<ChunkSender>,
        timing: &ApiAttemptTiming,
        emitted_any_chunk: &AtomicBool,
        pinned_endpoint: &mut Option<(Url, Client)>,
    ) -> Result<ChatResponse, ProviderError> {
        let active_credential = credential.filter(|value| !value.is_empty());
        let streaming = body.get("stream").and_then(Value::as_bool) == Some(true);
        // Resolve and pin once per call; retries reuse the same URL and client
        // so a DNS change mid-call cannot re-route a later attempt. A reload
        // may introduce a credential, so credential-bearing validation also
        // covers a pool that starts empty behind a live reload hook.
        let (validated_url, client) = if let Some(pinned) = pinned_endpoint.clone() {
            pinned
        } else {
            let credential_bearing = active_credential.is_some()
                || self.credential_reload.is_some()
                || !self.pool.is_empty();
            let pinned = resolve_and_pin_provider_client(
                &self.endpoint,
                self.allow_private,
                credential_bearing,
                &self.client,
                &self.streaming_client,
                active_credential,
                streaming,
            )
            .await?;
            *pinned_endpoint = Some(pinned.clone());
            pinned
        };
        let mut built_in = BTreeMap::new();
        let _ = built_in.insert("Content-Type".to_owned(), "application/json".to_owned());
        if let Some(credential) = active_credential {
            let _ = built_in.insert("Authorization".to_owned(), format!("Bearer {credential}"));
        }
        // Failing closed: a header HTTP cannot carry is an error instead of a
        // silent drop, and a configured credential replaces the built-in one
        // instead of riding beside it.
        let headers = validated_header_layers(&[&built_in, &self.extra_headers])
            .map_err(ProviderError::Http)?;
        let request = json_request_with_headers(&client, validated_url, &headers, body);
        let dispatched_at = Instant::now();
        timing.mark_dispatched_at(dispatched_at);
        let response = send_request_with_timeout(request, |error| {
            transport_error(
                &format!("OpenAI Responses request failed: {}", error.without_url()),
                active_credential,
            )
        })
        .await?;
        timing.headers();
        let status = response.status();
        // Fired before body consumption and the status check so observers see
        // error statuses and every retry; hook failures never abort the call.
        notify_llm_http_response(
            self.http_response_observer.as_ref(),
            &self.name,
            model,
            status.as_u16(),
            dispatched_at,
            response.headers(),
            active_credential.as_slice(),
        );
        if !status.is_success() {
            if matches!(status.as_u16(), 429 | 503 | 529) {
                timing.advertised_reset(response.headers());
            }
            let retry_after = if status == StatusCode::TOO_MANY_REQUESTS {
                retry_after_delay(response.headers())
            } else {
                None
            };
            let err_body = read_error_body(response, active_credential, timing).await;
            return Err(status_error(status, &err_body, retry_after));
        }
        if streaming {
            parse_stream(
                model,
                response,
                stream_tx,
                active_credential,
                timing,
                emitted_any_chunk,
            )
            .await
        } else {
            let value =
                read_bounded_json(response, "OpenAI Responses", active_credential, timing).await?;
            let parsed = parse_response(model, &value);
            if let Ok(response) = &parsed {
                timing.response_output(response);
            }
            parsed
        }
    }

    /// Sends one attempt, racing the provider call against turn cancellation.
    ///
    /// Without a cancellation channel this is a plain [`Self::send_once`].
    /// With one, a `true` flip wins the race and drops the in-flight request
    /// future, and the attempt fails with [`ProviderError::Cancelled`].
    #[allow(clippy::too_many_arguments)]
    async fn send_once_cancellable(
        &self,
        model: &str,
        body: &Value,
        credential: Option<&str>,
        stream_tx: Option<ChunkSender>,
        auth_after_rotation: bool,
        emitted_any_chunk: &AtomicBool,
        pinned_endpoint: &mut Option<(Url, Client)>,
        cancel: Option<&watch::Receiver<bool>>,
    ) -> Result<ChatResponse, ProviderError> {
        let Some(cancel) = cancel else {
            return self
                .send_once(
                    model,
                    body,
                    credential,
                    stream_tx,
                    auth_after_rotation,
                    emitted_any_chunk,
                    pinned_endpoint,
                )
                .await;
        };
        let mut rx = cancel.clone();
        tokio::select! {
            biased;
            Ok(_) = rx.wait_for(|cancelled| *cancelled) => {
                Err(ProviderError::Cancelled(
                    "provider turn cancelled during request".to_owned(),
                ))
            }
            result = self.send_once(
                model,
                body,
                credential,
                stream_tx,
                auth_after_rotation,
                emitted_any_chunk,
                pinned_endpoint,
            ) => result,
        }
    }

    #[allow(clippy::too_many_lines)]
    async fn chat_inner(
        &self,
        request: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: Option<watch::Receiver<bool>>,
    ) -> Result<ChatResponse, ProviderError> {
        let body = request_body_with_options(
            request,
            Some(&self.endpoint),
            self.openrouter_min_coding_score,
        )?;
        let mut attempt = 0_usize;
        let mut total_attempts = 0_usize;
        let mut immediate_401_retry_used = false;
        let mut rotated_credential = None;
        let mut slept_for_429_cooldown = false;
        let mut failed_credentials: Vec<zeroize::Zeroizing<String>> = Vec::new();
        let emitted_any_chunk = AtomicBool::new(false);
        let mut pinned_endpoint: Option<(Url, Client)> = None;
        let retry_started = Instant::now();
        loop {
            ensure_not_cancelled(cancel.as_ref())?;
            let excluded_keys = failed_credentials
                .iter()
                .map(|key| key.as_str())
                .collect::<Vec<_>>();
            let mut credential = rotated_credential.take().or_else(|| {
                self.pool
                    .next_key_for_endpoint_excluding(&self.endpoint, &excluded_keys)
            });
            if credential.is_none()
                && slept_for_429_cooldown
                && let Some(remaining) = self.pool.next_cooldown_remaining(&self.endpoint)
                && remaining <= Duration::from_millis(5)
            {
                sleep_or_cancel(
                    remaining.saturating_add(Duration::from_millis(1)),
                    cancel.as_ref(),
                )
                .await?;
                credential = self
                    .pool
                    .next_key_for_endpoint_excluding(&self.endpoint, &excluded_keys);
            }
            drop(excluded_keys);
            slept_for_429_cooldown = false;
            if credential.is_none() && !self.pool.is_empty() {
                return Err(exhausted_pool_error(&self.pool, &self.endpoint));
            }
            total_attempts = total_attempts.saturating_add(1);
            let result = self
                .send_once_cancellable(
                    &request.model,
                    &body,
                    credential.as_deref().map(String::as_str),
                    stream_tx.clone(),
                    immediate_401_retry_used,
                    &emitted_any_chunk,
                    &mut pinned_endpoint,
                    cancel.as_ref(),
                )
                .await;
            let Err(error) = result else {
                return result;
            };
            // A retry would splice attempt 2's deltas onto attempt 1's partial
            // output already delivered on the stream channel.
            if emitted_any_chunk.load(Ordering::SeqCst) {
                return Err(error);
            }
            let Some(status) = provider_status(&error) else {
                return Err(error);
            };
            let retry_after = error.retry_after();
            // A 401 that relays an upstream outage never judged the
            // credential. Never reload, rotate, or bench that credential for
            // such a response; the retry loop and outer router treat it as a
            // transient provider outage instead.
            let credentials_judged = status != StatusCode::UNAUTHORIZED
                || ProviderFailureClass::from_provider_error(&error).credential_was_judged();
            if status == StatusCode::UNAUTHORIZED && credentials_judged && !immediate_401_retry_used
            {
                immediate_401_retry_used = true;
                if total_attempts < MAX_TOTAL_REQUEST_ATTEMPTS
                    && retry_window_allows(retry_started.elapsed(), Duration::ZERO)
                    && let Some(fresh) = reload_rotated_credential(
                        self.credential_reload.as_ref(),
                        credential.as_ref(),
                        cancel.as_ref(),
                    )
                    .await?
                    && !failed_credentials
                        .iter()
                        .any(|failed| failed.as_str() == fresh.as_str())
                {
                    tracing::info!(
                        provider = %self.name,
                        "retrying HTTP 401 immediately with a rotated credential"
                    );
                    if let Some(rejected) = credential.as_deref() {
                        self.pool
                            .mark_rate_limited(rejected, auth_rejection_cooldown(retry_after));
                    }
                    if let Some(rejected) = credential.as_ref() {
                        failed_credentials.push(rejected.clone());
                    }
                    rotated_credential = Some(fresh);
                    continue;
                }
            }
            if credentials_judged
                && matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN)
            {
                match self.handle_pooled_auth_failure(
                    status,
                    error,
                    credential,
                    total_attempts,
                    &mut attempt,
                    &mut failed_credentials,
                ) {
                    AuthFailureAction::Rotate => continue,
                    AuthFailureAction::Fatal(error) => return Err(error),
                }
            }
            let mut delay = bounded_retry_delay(&self.retry, retry_after, attempt);
            let rotate_now = self.apply_429_policy(
                status,
                &error,
                credential.as_ref(),
                attempt,
                &mut delay,
                &mut rotated_credential,
                &mut slept_for_429_cooldown,
            );
            if !is_retryable_status(status.as_u16())
                || attempt >= self.retry.max_retries
                || total_attempts >= MAX_TOTAL_REQUEST_ATTEMPTS
                || retry_started.elapsed() >= MAX_RETRY_WALL_CLOCK
            {
                return Err(error);
            }
            if rotate_now {
                attempt = attempt.saturating_add(1);
                continue;
            }
            if !retry_window_allows(retry_started.elapsed(), delay) {
                return Err(error);
            }
            tracing::warn!(
                provider = %self.name,
                status = status.as_u16(),
                attempt,
                delay_ms = delay.as_millis(),
                "retrying provider request"
            );
            sleep_or_cancel(delay, cancel.as_ref()).await?;
            attempt = attempt.saturating_add(1);
        }
    }

    /// Records an HTTP 401/403 against the pooled credential that served the
    /// failed attempt and decides how the retry loop must proceed.
    ///
    /// A 401 without a credential-reload hook poisons the pooled key so no
    /// later call selects it again; with a reload hook the key gets a short
    /// rejection cooldown so the source can heal it. A 403 is request-scoped
    /// (model, organization, permission, or policy) far more often than it is
    /// a revoked key, so the key stays selectable for later requests and is
    /// only excluded from this request's rotation. For either status, when a
    /// distinct usable credential remains within the request-attempt budget,
    /// the loop rotates to it immediately (advancing `attempt`); otherwise the
    /// authentication error is surfaced.
    fn handle_pooled_auth_failure(
        &self,
        status: StatusCode,
        error: ProviderError,
        credential: Option<zeroize::Zeroizing<String>>,
        total_attempts: usize,
        attempt: &mut usize,
        failed_credentials: &mut Vec<zeroize::Zeroizing<String>>,
    ) -> AuthFailureAction {
        if status == StatusCode::UNAUTHORIZED {
            if let Some(key) = credential.as_deref() {
                if self.credential_reload.is_some() {
                    self.pool.mark_rate_limited(key, AUTH_REJECTION_COOLDOWN);
                } else {
                    let reason =
                        format!("provider rejected credential with HTTP {}", status.as_u16());
                    let _ = self.pool.mark_dead_by_key(key, &reason, true);
                }
            }
        } else {
            tracing::warn!(
                provider = %self.name,
                "request-scoped HTTP 403 did not poison the pooled credential"
            );
        }
        if let Some(key) = credential {
            failed_credentials.push(key);
        }
        if matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
            let excluded_keys = failed_credentials
                .iter()
                .map(|key| key.as_str())
                .collect::<Vec<_>>();
            let can_rotate = total_attempts < MAX_TOTAL_REQUEST_ATTEMPTS
                && self
                    .pool
                    .has_usable_key_for_endpoint_excluding(&self.endpoint, &excluded_keys);
            if can_rotate {
                *attempt = attempt.saturating_add(1);
                tracing::warn!(
                    provider = %self.name,
                    status = status.as_u16(),
                    attempt = *attempt,
                    "rotating to a distinct credential after an authentication rejection"
                );
                return AuthFailureAction::Rotate;
            }
        }
        AuthFailureAction::Fatal(error)
    }

    /// Applies the HTTP 429 credential policy for the throttled attempt before
    /// the loop's backoff sleep.
    ///
    /// A first 429 advertising a reset longer than the live wait cap sidelines
    /// the failed key for its advertised reset and either lets the pool pick a
    /// distinct credential on the next selection, or, when no distinct
    /// credential exists, pins the failed key for the immediate retry. Every
    /// other 429 marks the credential rate-limited for the computed backoff so
    /// the next selection prefers a healthy sibling. Attempts that are not
    /// HTTP 429, or that carry no credential, leave all state untouched.
    fn apply_429_policy(
        &self,
        status: StatusCode,
        error: &ProviderError,
        credential: Option<&zeroize::Zeroizing<String>>,
        attempt: usize,
        delay: &mut Duration,
        rotated_credential: &mut Option<zeroize::Zeroizing<String>>,
        slept_for_429_cooldown: &mut bool,
    ) -> bool {
        if status != StatusCode::TOO_MANY_REQUESTS {
            return false;
        }
        let Some(key) = credential else {
            return false;
        };
        let long_first_429 = attempt == 0
            && error
                .retry_after()
                .is_some_and(|reset| reset > LIVE_RETRY_WAIT_CAP);
        if long_first_429 {
            if self
                .pool
                .should_rotate_first_429(key, &self.endpoint, error.retry_after())
            {
                self.pool
                    .mark_rate_limited(key, error.retry_after().unwrap_or(*delay));
                return true;
            }
            // Keep the only usable credential selectable. Spend the bounded
            // configured backoff instead of sleeping through an advertised
            // reset that exceeds the live wait cap.
            *rotated_credential = credential.cloned();
            *delay = compute_backoff(&self.retry, attempt).min(LIVE_RETRY_WAIT_CAP);
        } else {
            self.pool.mark_rate_limited(key, *delay);
            *slept_for_429_cooldown = true;
        }
        false
    }
}

/// How the retry loop proceeds after a pooled-credential HTTP 401/403.
#[derive(Debug)]
enum AuthFailureAction {
    /// Exclude the failed credential and retry immediately with a distinct
    /// pooled key (request-scoped HTTP 403).
    Rotate,
    /// Stop retrying and surface the authentication error to the caller.
    Fatal(ProviderError),
}

#[async_trait]
impl LlmProvider for OpenAiResponsesProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        validate_request_parts(req)?;
        self.chat_inner(req, stream_tx, None)
            .await
            .map_err(Into::into)
    }

    async fn complete_with_cancellation(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ChatResponse> {
        validate_request_parts(req)?;
        self.chat_inner(req, stream_tx, Some(cancel))
            .await
            .map_err(Into::into)
    }
}

const UNSUPPORTED_VIDEO_RULE: &str = "OpenAI Responses does not support raw video parts; route video analysis through a video-capable provider";

const UNSUPPORTED_AUDIO_RULE: &str = "OpenAI Responses does not support raw audio parts; route audio analysis through an audio-capable provider";

fn reject_unsupported_audio(message: &Message) -> Result<(), ProviderError> {
    if message.audio.is_empty() {
        return Ok(());
    }
    Err(ProviderError::Http(UNSUPPORTED_AUDIO_RULE.to_owned()))
}

const IMAGE_DETAIL_RULE: &str = "image detail must be 'auto', 'low', or 'high'";

/// Validate client-supplied attachments before any provider attempt.
///
/// Attachment shape errors are caller mistakes, not provider or transport
/// failures: validating here keeps them out of the retryable provider error
/// path and avoids sending a request that cannot be represented on the wire.
fn validate_request_parts(request: &ChatRequest) -> HermesResult<()> {
    reject_raw_video_parts(request)?;
    for message in &request.messages {
        if message.role == Role::User {
            for image in &message.images {
                validate_image_detail(image.detail.as_deref())?;
                image.validate_declared_label()?;
            }
        } else if !message.images.is_empty() {
            return Err(HermesError::Validation(unsupported_images_message(
                message.role,
            )));
        }
    }
    Ok(())
}

/// Fail closed when a request carries raw video parts.
///
/// This endpoint accepts no raw video wire format, so attachments must never
/// be silently dropped; callers route video analysis through a video-capable
/// provider instead.
fn reject_raw_video_parts(request: &ChatRequest) -> HermesResult<()> {
    if request
        .messages
        .iter()
        .any(|message| !message.videos.is_empty())
    {
        return Err(HermesError::Validation(UNSUPPORTED_VIDEO_RULE.to_owned()));
    }
    Ok(())
}

fn reject_unsupported_videos(message: &Message) -> Result<(), ProviderError> {
    if message.videos.is_empty() {
        return Ok(());
    }
    Err(ProviderError::Http(UNSUPPORTED_VIDEO_RULE.to_owned()))
}

#[cfg(test)]
fn request_body(request: &ChatRequest) -> Result<Value, ProviderError> {
    request_body_with_options(request, None, None)
}

fn request_body_with_options(
    request: &ChatRequest,
    base_url: Option<&str>,
    openrouter_min_coding_score: Option<f64>,
) -> Result<Value, ProviderError> {
    let wire_model = strip_ollama_prefix(&request.model, base_url);
    let openrouter_min_coding_score =
        resolve_openrouter_min_coding_score(&request.extra_body, openrouter_min_coding_score);
    let instructions = request
        .messages
        .iter()
        .filter(|message| message.role == Role::System && !message.content.trim().is_empty())
        .map(|message| message.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut body = Map::new();
    body.insert("model".to_owned(), json!(wire_model));
    if !instructions.is_empty() {
        body.insert("instructions".to_owned(), json!(instructions));
    }
    body.insert(
        "input".to_owned(),
        Value::Array(input_items(request, base_url)?),
    );
    body.insert("stream".to_owned(), Value::Bool(request.stream));
    if let Some(max_tokens) = request.max_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max_tokens));
    }
    if let Some(temperature) = request.temperature {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(effort) = normalized_reasoning_effort(request.reasoning_effort.as_deref()) {
        let wire_effort = responses_reasoning_effort(&request.model, effort.as_str());
        body.insert("reasoning".to_owned(), json!({"effort": wire_effort}));
    }
    if let Some(response_format) = &request.response_format {
        body.insert(
            "text".to_owned(),
            json!({ "format": responses_response_format(response_format) }),
        );
    }
    if !request.tools.is_empty() {
        body.insert(
            "tools".to_owned(),
            Value::Array(request.tools.iter().map(responses_tool).collect()),
        );
        if let Some(choice) = request.tool_choice.as_ref() {
            body.insert("tool_choice".to_owned(), tool_choice_body(choice));
        }
    }
    apply_openrouter_min_coding_score(&mut body, openrouter_min_coding_score);
    Ok(Value::Object(body))
}

fn responses_reasoning_effort(model: &str, effort: &str) -> String {
    crate::provider_discovery_and_errors::clamp_effort(
        effort,
        crate::provider_discovery_and_errors::codex_supported_efforts(model),
    )
}

fn responses_response_format(response_format: &Value) -> Value {
    let Some(schema) = response_format.get("json_schema") else {
        return response_format.clone();
    };
    let mut format = serde_json::Map::new();
    format.insert("type".to_owned(), json!("json_schema"));
    if let Some(name) = schema.get("name") {
        format.insert("name".to_owned(), name.clone());
    }
    if let Some(strict) = schema.get("strict") {
        format.insert("strict".to_owned(), strict.clone());
    }
    if let Some(schema) = schema.get("schema") {
        format.insert("schema".to_owned(), schema.clone());
    }
    Value::Object(format)
}

fn input_items(request: &ChatRequest, base_url: Option<&str>) -> Result<Vec<Value>, ProviderError> {
    let mut input = Vec::new();
    // A stored compound tool id (`call_xxx|fc_yyy`) replays as the one wire
    // `call_id` both sides of the pair share; the `fc_` item ids it produced
    // resolve through this map so a tool result pairs with its call.
    let mut fc_to_call: HashMap<&str, &str> = HashMap::new();
    for message in &request.messages {
        reject_unsupported_videos(message)?;
        reject_unsupported_audio(message)?;
        match message.role {
            Role::System => reject_unsupported_images(message)?,
            Role::User => {
                if message.images.is_empty() {
                    input.push(json!({"role": "user", "content": message.content}));
                } else {
                    input.push(json!({
                        "role": "user",
                        "content": Value::Array(user_content_parts(message)?),
                    }));
                }
            }
            Role::Assistant => {
                reject_unsupported_images(message)?;
                input.extend(replay_reasoning_items(message, base_url));
                if !message.content.is_empty() || message.tool_calls.is_empty() {
                    input.push(json!({"role": "assistant", "content": message.content}));
                }
                for call in &message.tool_calls {
                    input.push(function_call_item(call, &mut fc_to_call));
                }
            }
            Role::Tool => {
                reject_unsupported_images(message)?;
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": tool_output_call_id(message.tool_call_id.as_deref(), &fc_to_call),
                    "output": message.content,
                }));
            }
        }
    }
    Ok(input)
}

fn requires_reasoning_text(base_url: Option<&str>) -> bool {
    base_url
        .and_then(|base| Url::parse(base).ok())
        .and_then(|url| url.host_str().map(str::to_owned))
        .is_some_and(|host| host.eq_ignore_ascii_case("api.deepseek.com"))
}

fn replay_reasoning_items(message: &Message, base_url: Option<&str>) -> Vec<Value> {
    let needs_text = requires_reasoning_text(base_url);
    let issuer_kind = base_url.map(reasoning_issuer_kind);
    message
        .display_metadata
        .as_ref()
        .and_then(|metadata| metadata.get("codex_reasoning_items"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|item| {
            item.get("type").and_then(Value::as_str) == Some("reasoning")
                && item.get("_issuer_kind").and_then(Value::as_str) == issuer_kind.as_deref()
        })
        .map(|item| {
            let mut wire = item.clone();
            if let Some(object) = wire.as_object_mut() {
                for private in ["id", "_issuer_kind", "_issuer_model", "_codex_output_index"] {
                    object.remove(private);
                }
                if needs_text {
                    object.insert(
                        "content".to_owned(),
                        json!([{"type": "reasoning_text", "text": " "}]),
                    );
                }
            }
            wire
        })
        .collect()
}

fn user_content_parts(message: &Message) -> Result<Vec<Value>, ProviderError> {
    let mut parts =
        Vec::with_capacity(message.images.len() + usize::from(!message.content.is_empty()));
    if !message.content.is_empty() {
        parts.push(json!({"type": "input_text", "text": message.content}));
    }
    for image in &message.images {
        let detail = image_detail(image.detail.as_deref())?;
        // The Responses wire keeps a stored label unchanged: another model has
        // already accepted the message, so rewriting it would only invalidate
        // that model's prompt cache. An unsupported label still fails closed.
        image
            .validate_declared_label()
            .map_err(|error| ProviderError::Http(error.to_string()))?;
        parts.push(json!({
            "type": "input_image",
            "image_url": format!(
                "data:{};base64,{}",
                image.media_type, image.data_base64
            ),
            "detail": detail,
        }));
    }
    Ok(parts)
}

/// Resolve the wire `detail` hint for an image, allowing only the values the
/// Responses API defines and defaulting to `auto`.
fn image_detail(detail: Option<&str>) -> Result<&'static str, ProviderError> {
    match detail {
        None | Some("auto") => Ok("auto"),
        Some("low") => Ok("low"),
        Some("high") => Ok("high"),
        Some(_) => Err(ProviderError::Http(IMAGE_DETAIL_RULE.to_owned())),
    }
}

fn validate_image_detail(detail: Option<&str>) -> HermesResult<()> {
    if image_detail(detail).is_err() {
        return Err(HermesError::Validation(IMAGE_DETAIL_RULE.to_owned()));
    }
    Ok(())
}

fn role_label(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn unsupported_images_message(role: Role) -> String {
    format!(
        "OpenAI Responses does not support images on {} messages",
        role_label(role)
    )
}

fn reject_unsupported_images(message: &Message) -> Result<(), ProviderError> {
    if message.images.is_empty() {
        return Ok(());
    }
    Err(ProviderError::Http(unsupported_images_message(
        message.role,
    )))
}

/// Split a stored compound tool id `call_xxx|fc_yyy` into its wire call id and
/// its Responses item id: the id splits once on `|` when the left part is
/// non-empty and the right part starts with `fc_`.
fn compound_tool_call_id(raw: &str) -> Option<(&str, &str)> {
    let (call_id, item_id) = raw.split_once('|')?;
    let call_id = call_id.trim();
    let item_id = item_id.trim();
    if call_id.is_empty() || !item_id.starts_with("fc_") {
        return None;
    }
    Some((call_id, item_id))
}

/// Encode one assistant tool call as a Responses `function_call` item.
///
/// A stored compound id (`call_xxx|fc_yyy`) emits the wire `call_xxx` and
/// records `fc_yyy -> call_xxx`, so the matching tool result resolves to the
/// same `call_id`; a plain id is left untouched.
fn function_call_item<'a>(call: &'a ToolCall, fc_to_call: &mut HashMap<&'a str, &'a str>) -> Value {
    let mut item = json!({
        "type": "function_call",
        "call_id": call.id,
        "name": call.name,
        "arguments": arguments_string(&call.arguments),
    });
    if let Some((call_id, item_id)) = compound_tool_call_id(&call.id) {
        item["call_id"] = Value::String(call_id.to_owned());
        fc_to_call.insert(item_id, call_id);
    }
    item
}

/// Resolve a tool result's `tool_call_id` to the wire `call_id`.
///
/// A compound `call_xxx|fc_yyy` resolves to `call_xxx`; a bare `fc_...` item id
/// (surrounding whitespace ignored) resolves through the map the preceding
/// assistant `function_call` items recorded, falling back to the raw id when
/// unknown.
fn tool_output_call_id(raw: Option<&str>, fc_to_call: &HashMap<&str, &str>) -> String {
    let Some(raw) = raw else {
        return String::new();
    };
    if let Some((call_id, _)) = compound_tool_call_id(raw) {
        return call_id.to_owned();
    }
    let trimmed = raw.trim();
    if trimmed.starts_with("fc_")
        && let Some(call_id) = fc_to_call.get(trimmed)
    {
        return (*call_id).to_owned();
    }
    raw.to_owned()
}

fn arguments_string(arguments: &Value) -> String {
    match arguments {
        Value::String(raw) => raw.clone(),
        other => other.to_string(),
    }
}

fn responses_tool(tool: &ToolDefinition) -> Value {
    json!({
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    })
}

fn tool_choice_body(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Tool { name } => json!({"type": "function", "name": name}),
    }
}

/// `incomplete_details.reason` of a persistent reasoning request whose cutoff
/// passed before the model's next step.
pub const REASONING_DEADLINE_EXCEEDED: &str = "reasoning_deadline_exceeded";

/// `incomplete_details.reason` values meaning the output budget ran out.
pub const OUTPUT_CAP_REASONS: [&str; 2] = ["max_output_tokens", "length"];

/// `incomplete_details.reason` of a provider safety block.
pub const CONTENT_FILTER_REASON: &str = "content_filter";

/// The canonical ways a Responses reply ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamEndKind {
    /// `completed`, missing or unrecognized status: no ending fault reported.
    Complete,
    /// `queued` or `in_progress`: the response had not settled.
    InProgress,
    /// `incomplete` because `max_output_tokens` or `length` ran out.
    LengthCut,
    /// `incomplete` because the provider's safety system blocked the reply.
    ContentFilter,
    /// `incomplete` because a persistent reasoning deadline passed.
    DeadlineExceeded,
    /// `incomplete` for any other (or no) reason.
    Incomplete,
    /// The reply status was `failed`.
    Failed,
    /// The reply status was `cancelled`.
    Cancelled,
    /// No terminal frame arrived while an announced answer was still being
    /// written (the partial-stream stub verdict).
    CutAnswer,
}

impl StreamEndKind {
    /// The canonical wire-token spelling of this ending kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::InProgress => "in_progress",
            Self::LengthCut => "length_cut",
            Self::ContentFilter => "content_filter",
            Self::DeadlineExceeded => "deadline_exceeded",
            Self::Incomplete => "incomplete",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::CutAnswer => "cut_answer",
        }
    }

    /// Whether this ending carries a terminal `incomplete` status.
    #[must_use]
    pub const fn is_incomplete_kind(self) -> bool {
        matches!(
            self,
            Self::LengthCut | Self::ContentFilter | Self::DeadlineExceeded | Self::Incomplete
        )
    }
}

/// Why a [`StreamEnding`] violates the ending invariants.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StreamEndingError {
    /// A token was empty, padded with whitespace, or not lower-case.
    #[error("StreamEnding.{field} must be non-empty, stripped and lower-case: {value:?}")]
    InvalidToken {
        /// The offending field name.
        field: &'static str,
        /// The rejected value.
        value: String,
    },
    /// `incomplete_reason` was supplied without `status == "incomplete"`.
    #[error("StreamEnding.incomplete_reason requires status 'incomplete'")]
    ReasonWithoutIncompleteStatus,
    /// `kind` contradicts the normalized status and incomplete reason.
    #[error(
        "StreamEnding.kind {kind:?} contradicts status={status:?} incomplete_reason={incomplete_reason:?}"
    )]
    KindContradictsStatus {
        /// The requested ending kind.
        kind: StreamEndKind,
        /// The normalized status.
        status: Option<String>,
        /// The normalized incomplete reason.
        incomplete_reason: Option<String>,
    },
}

/// How a Responses reply ended, parsed once at the boundary into one validated fact.
///
/// `status` and `incomplete_details.reason` of a Responses object (streamed or
/// non-streamed) are parsed here once. Consumers read the typed ending instead
/// of re-lowering the same fields at every decision site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamEnding {
    /// The canonical ending kind.
    kind: StreamEndKind,
    /// The normalized terminal status, stripped and lower-cased.
    status: Option<String>,
    /// The normalized `incomplete_details.reason`, kept only when `status == "incomplete"`.
    incomplete_reason: Option<String>,
    /// Answer characters the stream delivered (diagnostics).
    streamed_chars: usize,
}

impl StreamEnding {
    /// The canonical ending kind.
    #[must_use]
    pub const fn kind(&self) -> StreamEndKind {
        self.kind
    }

    /// The normalized terminal status, stripped and lower-cased.
    #[must_use]
    pub fn status(&self) -> Option<&str> {
        self.status.as_deref()
    }

    /// The normalized `incomplete_details.reason`, kept only when `status == "incomplete"`.
    #[must_use]
    pub fn incomplete_reason(&self) -> Option<&str> {
        self.incomplete_reason.as_deref()
    }

    /// Answer characters the stream delivered (diagnostics).
    #[must_use]
    pub const fn streamed_chars(&self) -> usize {
        self.streamed_chars
    }

    /// Construct a validated ending.
    ///
    /// # Errors
    ///
    /// Returns [`StreamEndingError`] when a token is empty, padded with
    /// whitespace, or not lower-case, when `incomplete_reason` is supplied
    /// without `status == Some("incomplete")`, or when `kind` contradicts the
    /// status and reason. [`StreamEndKind::CutAnswer`] outranks the carried
    /// status while the status and reason keep their normalized values.
    pub fn try_new(
        kind: StreamEndKind,
        status: Option<String>,
        incomplete_reason: Option<String>,
        streamed_chars: usize,
    ) -> Result<Self, StreamEndingError> {
        validate_token("status", status.as_deref())?;
        validate_token("incomplete_reason", incomplete_reason.as_deref())?;
        if incomplete_reason.is_some() && status.as_deref() != Some("incomplete") {
            return Err(StreamEndingError::ReasonWithoutIncompleteStatus);
        }
        if kind != StreamEndKind::CutAnswer
            && kind != kind_of(status.as_deref(), incomplete_reason.as_deref())
        {
            return Err(StreamEndingError::KindContradictsStatus {
                kind,
                status,
                incomplete_reason,
            });
        }
        Ok(Self {
            kind,
            status,
            incomplete_reason,
            streamed_chars,
        })
    }

    /// Whether the terminal frame said the output budget ran out, whatever
    /// the stub verdict.
    #[must_use]
    pub fn hit_output_cap(&self) -> bool {
        self.status.as_deref() == Some("incomplete")
            && self
                .incomplete_reason
                .as_deref()
                .is_some_and(|reason| OUTPUT_CAP_REASONS.contains(&reason))
    }
}

fn validate_token(field: &'static str, value: Option<&str>) -> Result<(), StreamEndingError> {
    let Some(value) = value else {
        return Ok(());
    };
    let normalized = value.trim().to_lowercase();
    if value.is_empty() || value != normalized.as_str() {
        return Err(StreamEndingError::InvalidToken {
            field,
            value: value.to_owned(),
        });
    }
    Ok(())
}

fn normalized_token(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(str::to_lowercase)
}

fn kind_of(status: Option<&str>, incomplete_reason: Option<&str>) -> StreamEndKind {
    if status == Some("incomplete") {
        return match incomplete_reason {
            Some(reason) if OUTPUT_CAP_REASONS.contains(&reason) => StreamEndKind::LengthCut,
            Some(CONTENT_FILTER_REASON) => StreamEndKind::ContentFilter,
            Some(REASONING_DEADLINE_EXCEEDED) => StreamEndKind::DeadlineExceeded,
            _ => StreamEndKind::Incomplete,
        };
    }
    match status {
        Some("failed") => StreamEndKind::Failed,
        Some("cancelled") => StreamEndKind::Cancelled,
        Some("queued" | "in_progress") => StreamEndKind::InProgress,
        _ => StreamEndKind::Complete,
    }
}

fn responses_incomplete_reason(response: &Value) -> Option<String> {
    response
        .get("incomplete_details")
        .and_then(Value::as_object)
        .and_then(|details| details.get("reason"))
        .and_then(|reason| match reason {
            Value::Null => None,
            Value::String(reason) => Some(reason.clone()),
            other => Some(other.to_string()),
        })
}

/// Classify the raw ending facts of a Responses reply.
///
/// Total over any status or incomplete reason: surrounding whitespace is
/// trimmed and case is folded before matching. `partial_stub` is the
/// partial-stream stub verdict, which outranks the carried status while the
/// normalized status and incomplete reason are still recorded.
#[must_use]
pub fn classify_stream_ending(
    status: Option<&str>,
    incomplete_details_reason: Option<&str>,
    partial_stub: bool,
    streamed_chars: usize,
) -> StreamEnding {
    let normalized_status = normalized_token(status);
    let incomplete_reason = if normalized_status.as_deref() == Some("incomplete") {
        normalized_token(incomplete_details_reason)
    } else {
        None
    };
    let kind = if partial_stub {
        StreamEndKind::CutAnswer
    } else {
        kind_of(normalized_status.as_deref(), incomplete_reason.as_deref())
    };
    StreamEnding {
        kind,
        status: normalized_status,
        incomplete_reason,
        streamed_chars,
    }
}

/// Classify a Responses JSON payload into a [`StreamEnding`].
///
/// A non-string `status` reads as absent instead of failing. A present non-null
/// `incomplete_details.reason` is coerced to its JSON string form before
/// trimming and case folding, matching upstream Python's
/// `None if reason is None else (str(reason).strip().lower() or None)`.
#[must_use]
pub fn classify_responses_value_ending(
    response: &Value,
    partial_stub: bool,
    streamed_chars: usize,
) -> StreamEnding {
    let status = response.get("status").and_then(Value::as_str);
    let incomplete_details_reason = responses_incomplete_reason(response);
    classify_stream_ending(
        status,
        incomplete_details_reason.as_deref(),
        partial_stub,
        streamed_chars,
    )
}

fn parse_response(default_model: &str, value: &Value) -> Result<ChatResponse, ProviderError> {
    parse_response_impl(default_model, value, false)
}

/// Parse a response snapshot.
///
/// An incomplete response may carry truncated `function_call` items whose
/// arguments or identity were cut off. Those items are never emitted, so the
/// terminal-event path can skip them instead of failing a stream that already
/// reached its terminal event.
fn parse_response_impl(
    default_model: &str,
    value: &Value,
    skip_truncated_tool_calls: bool,
) -> Result<ChatResponse, ProviderError> {
    let partial_stub = value.get("id").and_then(Value::as_str)
        == Some(crate::stream_recovery::PARTIAL_STREAM_STUB_ID);
    let ending = classify_responses_value_ending(value, partial_stub, 0);
    if matches!(
        ending.kind(),
        StreamEndKind::Failed | StreamEndKind::Cancelled
    ) {
        return Err(protocol_error(
            format!(
                "OpenAI Responses request returned {} status",
                ending.kind().as_str()
            ),
            None,
        ));
    }
    let output = value
        .get("output")
        .and_then(Value::as_array)
        .ok_or_else(|| protocol_error("OpenAI Responses response has no output array", None))?;
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    for item in output {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => append_message_text(item, &mut content),
            Some("reasoning") => append_reasoning_text(item, &mut reasoning),
            Some("function_call") => {
                if skip_truncated_tool_calls {
                    continue;
                }
                if tool_calls.len() >= MAX_PENDING_TOOL_CALLS {
                    return Err(ProviderError::Protocol(format!(
                        "OpenAI Responses response exceeded maximum of {MAX_PENDING_TOOL_CALLS} tool calls"
                    )));
                }
                let fallback_index = tool_calls.len();
                let call = if fallback_index == 0 {
                    function_call(item)?
                } else {
                    function_call_at(item, fallback_index)?
                };
                tool_calls.push(call);
            }
            _ => {}
        }
    }
    let reasoning = (!reasoning.is_empty()).then_some(reasoning);
    let finish_reason = response_finish_reason(&ending, !tool_calls.is_empty());
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_owned();
    let mut message = Message::assistant(content, reasoning, tool_calls);
    let reasoning_items = output
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("reasoning"))
        .cloned()
        .collect::<Vec<_>>();
    if !reasoning_items.is_empty() {
        message
            .display_metadata
            .get_or_insert_with(serde_json::Map::new)
            .insert(
                "codex_reasoning_items".to_owned(),
                Value::Array(reasoning_items),
            );
    }
    Ok(ChatResponse {
        message,
        usage: parse_usage(value.get("usage")),
        finish_reason,
        model,
    })
}

fn append_message_text(item: &Value, content: &mut String) {
    let before = content.len();
    match item.get("content") {
        Some(Value::String(text)) => content.push_str(text),
        Some(Value::Array(blocks)) => {
            for block in blocks {
                let text = match block.get("type").and_then(Value::as_str) {
                    Some("output_text" | "text") => block.get("text").and_then(Value::as_str),
                    Some("refusal") => block
                        .get("refusal")
                        .or_else(|| block.get("text"))
                        .and_then(Value::as_str),
                    _ => None,
                };
                if let Some(text) = text {
                    content.push_str(text);
                }
            }
        }
        _ => {}
    }
    if content.len() == before
        && let Some(text) = item.get("output_text").and_then(Value::as_str)
    {
        content.push_str(text);
    }
}

fn append_reasoning_text(item: &Value, reasoning: &mut String) {
    for key in ["summary", "content"] {
        let Some(blocks) = item.get(key).and_then(Value::as_array) else {
            continue;
        };
        for block in blocks {
            if matches!(
                block.get("type").and_then(Value::as_str),
                Some("summary_text" | "reasoning_text" | "text")
            ) && let Some(text) = block.get("text").and_then(Value::as_str)
            {
                reasoning.push_str(text);
            }
        }
    }
}

fn function_call(item: &Value) -> Result<ToolCall, ProviderError> {
    function_call_at(item, 0)
}

fn function_call_at(item: &Value, fallback_index: usize) -> Result<ToolCall, ProviderError> {
    let id = ["call_id", "id", "item_id"]
        .into_iter()
        .find_map(|key| {
            item.get(key)
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
        })
        .map_or_else(
            || format!("call_{fallback_index}"),
            std::string::ToString::to_string,
        );
    let name = item
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            ProviderError::Protocol("OpenAI Responses tool call name must not be empty".to_owned())
        })?
        .to_owned();
    Ok(ToolCall {
        id,
        name,
        arguments: arguments_value(item.get("arguments"))?,
    })
}

fn arguments_value(arguments: Option<&Value>) -> Result<Value, ProviderError> {
    match arguments {
        None => Ok(json!({})),
        Some(Value::String(raw)) => parse_tool_arguments(raw),
        Some(value) if value.is_object() => Ok(value.clone()),
        Some(_) => Err(malformed_tool_arguments_error()),
    }
}

/// Parse a completed tool call's arguments, requiring a JSON object.
fn parse_tool_arguments(raw: &str) -> Result<Value, ProviderError> {
    if raw.trim().is_empty() {
        return Ok(json!({}));
    }
    let value: Value = serde_json::from_str(raw).map_err(|_| malformed_tool_arguments_error())?;
    if value.is_object() {
        Ok(value)
    } else {
        Err(malformed_tool_arguments_error())
    }
}

fn malformed_tool_arguments_error() -> ProviderError {
    ProviderError::Protocol("OpenAI Responses tool call arguments must be a JSON object".to_owned())
}

fn response_finish_reason(ending: &StreamEnding, has_tool_calls: bool) -> String {
    if ending.hit_output_cap() {
        return "length".to_owned();
    }
    match ending.kind() {
        StreamEndKind::Complete if has_tool_calls => "tool_calls".to_owned(),
        StreamEndKind::Complete => "stop".to_owned(),
        StreamEndKind::LengthCut | StreamEndKind::CutAnswer => "length".to_owned(),
        StreamEndKind::ContentFilter => CONTENT_FILTER_REASON.to_owned(),
        StreamEndKind::DeadlineExceeded => REASONING_DEADLINE_EXCEEDED.to_owned(),
        StreamEndKind::InProgress | StreamEndKind::Incomplete => "incomplete".to_owned(),
        StreamEndKind::Failed | StreamEndKind::Cancelled => ending.kind().as_str().to_owned(),
    }
}

fn parse_usage(usage: Option<&Value>) -> TokenUsage {
    let Some(usage) = usage else {
        return TokenUsage::default();
    };
    TokenUsage {
        input_tokens: usage
            .get("input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read_tokens: usage
            .pointer("/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_write_tokens: 0,
        reasoning_tokens: usage
            .pointer("/output_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    }
}

/// The usage a Responses terminal event reports.
///
/// The snapshot usually sits on the nested `response` object, but some relays
/// put it on the terminal event itself. Real counts in the snapshot win; an
/// empty snapshot never hides counts carried by the event.
fn terminal_event_usage(event: &Value, response_usage: TokenUsage) -> TokenUsage {
    if has_stream_usage_counts(&response_usage) {
        return response_usage;
    }
    let event_usage = parse_usage(event.get("usage"));
    if has_stream_usage_counts(&event_usage) {
        event_usage
    } else {
        response_usage
    }
}

const MAX_ITEM_INDEX_ENTRIES: usize = MAX_PENDING_TOOL_CALLS * 2;

const MAX_EVENT_NAME_BYTES: usize = 128;

/// Compact the consumed SSE buffer prefix once it reaches this size and at
/// least half of the buffer is already consumed, keeping compaction amortized
/// O(1) per received byte.
const SSE_COMPACT_THRESHOLD_BYTES: usize = 64 * 1024;

/// Hard cap on raw SSE bytes accepted for one stream, including comments,
/// unknown events, and JSON payloads.
const MAX_SSE_RAW_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

struct ResponsesStreamState {
    content: String,
    reasoning: String,
    pending: BTreeMap<usize, PendingToolCall>,
    item_indices: BTreeMap<String, usize>,
    output_index_slots: BTreeMap<usize, usize>,
    next_slot_index: usize,
    usage: TokenUsage,
    model: String,
    finish_reason: String,
    terminal: bool,
    incomplete: bool,
    terminal_message: Option<Message>,
}

impl ResponsesStreamState {
    fn new(default_model: &str) -> Self {
        Self {
            content: String::new(),
            reasoning: String::new(),
            pending: BTreeMap::new(),
            item_indices: BTreeMap::new(),
            output_index_slots: BTreeMap::new(),
            next_slot_index: 0,
            usage: TokenUsage::default(),
            model: default_model.to_owned(),
            finish_reason: String::new(),
            terminal: false,
            incomplete: false,
            terminal_message: None,
        }
    }

    fn resolve_tool_slot(
        &mut self,
        event: &Value,
        item: Option<&Value>,
        budget: &mut StreamBudget,
    ) -> Result<usize, ProviderError> {
        let event_item_id = event
            .get("item_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let item_id = item
            .and_then(|item| item.get("id"))
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let primary_id = event_item_id.or(item_id);
        let known = event_item_id
            .and_then(|id| self.item_indices.get(id))
            .or_else(|| item_id.and_then(|id| self.item_indices.get(id)))
            .copied();
        let explicit = event
            .get("output_index")
            .and_then(Value::as_u64)
            .map(|index| {
                usize::try_from(index).map_err(|_| {
                    ProviderError::Protocol(
                        "OpenAI Responses output_index does not fit this platform".to_owned(),
                    )
                })
            })
            .transpose()?;
        let explicit_slot = explicit.and_then(|index| self.output_index_slots.get(&index).copied());
        // Distinct provider item IDs sharing one output_index are distinct
        // tool calls. Falling back to the output index here would overwrite
        // and splice the earlier call, so unseen IDs always receive a fresh
        // slot.
        let unseen_primary = primary_id.is_some_and(|id| !self.item_indices.contains_key(id));
        let (slot, is_new_slot) = if unseen_primary {
            (self.next_slot_index, true)
        } else {
            known
                .or(explicit_slot)
                .map_or((self.next_slot_index, true), |slot| (slot, false))
        };
        budget.check_tool_call_count(self.pending.len(), !self.pending.contains_key(&slot))?;
        if is_new_slot && slot >= MAX_PENDING_TOOL_CALLS {
            return Err(ProviderError::Protocol(format!(
                "OpenAI Responses stream exceeded maximum of {MAX_PENDING_TOOL_CALLS} tool calls"
            )));
        }
        let mut new_ids = Vec::with_capacity(2);
        for id in [event_item_id, item_id].into_iter().flatten() {
            if !self.item_indices.contains_key(id) && !new_ids.contains(&id) {
                new_ids.push(id);
            }
        }
        if self.item_indices.len().saturating_add(new_ids.len()) > MAX_ITEM_INDEX_ENTRIES {
            return Err(ProviderError::Protocol(format!(
                "OpenAI Responses stream exceeded maximum of {MAX_ITEM_INDEX_ENTRIES} tool call item IDs"
            )));
        }
        let new_output_index =
            explicit.filter(|index| !self.output_index_slots.contains_key(index));
        if new_output_index.is_some() && self.output_index_slots.len() >= MAX_ITEM_INDEX_ENTRIES {
            return Err(ProviderError::Protocol(format!(
                "OpenAI Responses stream exceeded maximum of {MAX_ITEM_INDEX_ENTRIES} tool call output indices"
            )));
        }
        let id_bytes = new_ids
            .iter()
            .fold(0_usize, |acc, id| acc.saturating_add(id.len()));
        budget.charge(id_bytes)?;
        if is_new_slot {
            self.next_slot_index = slot.saturating_add(1);
        }
        if let Some(out_index) = new_output_index {
            self.output_index_slots.insert(out_index, slot);
        }
        for id in new_ids {
            self.item_indices.insert(id.to_owned(), slot);
        }
        Ok(slot)
    }
}

struct StreamContext<'a> {
    sender: Option<&'a ChunkSender>,
    credential: Option<&'a str>,
    timing: &'a ApiAttemptTiming,
    budget: StreamBudget,
    emitted_any_chunk: &'a AtomicBool,
}

impl StreamContext<'_> {
    /// Deliver one chunk to the live caller, if any, and mark the attempt as
    /// having emitted output so `chat_inner` never retries it.
    async fn emit(&self, chunk: StreamChunk) -> Result<(), ProviderError> {
        if let Some(sender) = self.sender {
            send_stream_chunk(Some(sender), chunk).await?;
            self.emitted_any_chunk.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
}

async fn parse_stream(
    default_model: &str,
    response: reqwest::Response,
    stream_tx: Option<ChunkSender>,
    credential: Option<&str>,
    timing: &ApiAttemptTiming,
    emitted_any_chunk: &AtomicBool,
) -> Result<ChatResponse, ProviderError> {
    parse_stream_with_limits(
        default_model,
        response,
        stream_tx,
        credential,
        timing,
        emitted_any_chunk,
        PROVIDER_STREAM_MAX_DURATION,
        MAX_SSE_LINES_PER_STREAM,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn parse_stream_with_limits(
    default_model: &str,
    response: reqwest::Response,
    stream_tx: Option<ChunkSender>,
    credential: Option<&str>,
    timing: &ApiAttemptTiming,
    emitted_any_chunk: &AtomicBool,
    max_duration: Duration,
    max_lines: usize,
) -> Result<ChatResponse, ProviderError> {
    let mut bytes = response.bytes_stream();
    let stream_deadline = tokio::time::Instant::now() + max_duration;
    let mut line_count = 0_usize;
    let mut raw_bytes_received = 0_usize;
    let mut buffer = Vec::<u8>::new();
    let mut cursor = 0_usize;
    let mut scan_offset = 0_usize;
    let mut state = ResponsesStreamState::new(default_model);
    let mut context = StreamContext {
        sender: stream_tx.as_ref(),
        credential,
        timing,
        budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
        emitted_any_chunk,
    };
    let mut declared_event = None;
    while let Some(item) =
        next_sse_chunk_with_limits(&mut bytes, PROVIDER_STREAM_IDLE_TIMEOUT, stream_deadline)
            .await?
    {
        let incoming = item.map_err(|error| {
            transport_error(
                &format!("OpenAI Responses stream failed: {}", error.without_url()),
                credential,
            )
        })?;
        if !incoming.is_empty() {
            timing.first_chunk();
        }
        charge_sse_raw_bytes(&mut raw_bytes_received, incoming.len(), MAX_SSE_RAW_BYTES)?;
        if buffer
            .len()
            .saturating_sub(cursor)
            .saturating_add(incoming.len())
            > MAX_SSE_BUFFER_BYTES
        {
            return Err(sse_buffer_limit_error());
        }
        buffer.extend_from_slice(&incoming);
        let mut search_from = scan_offset.max(cursor);
        while let Some(line_end) = next_sse_newline(&buffer, search_from) {
            let Some(line_slice) = buffer.get(cursor..line_end) else {
                return Err(sse_buffer_limit_error());
            };
            let mut slice = line_slice;
            cursor = line_end.saturating_add(1);
            charge_sse_line(&mut line_count, max_lines)?;
            if slice.last() == Some(&b'\r')
                && let Some(stripped) = slice.get(..slice.len().saturating_sub(1))
            {
                slice = stripped;
            }
            let line = std::str::from_utf8(slice).map_err(|error| {
                protocol_error(
                    format!("OpenAI Responses stream was not UTF-8: {error}"),
                    credential,
                )
            })?;
            handle_stream_line(line, &mut declared_event, &mut state, &mut context).await?;
            search_from = cursor;
            if state.terminal {
                break;
            }
        }
        scan_offset = if state.terminal { cursor } else { buffer.len() };
        compact_sse_buffer(&mut buffer, &mut cursor, &mut scan_offset);
        if state.terminal {
            break;
        }
    }
    let trailing_bytes = buffer.get(cursor..).ok_or_else(sse_buffer_limit_error)?;
    if !state.terminal && !trailing_bytes.is_empty() {
        charge_sse_line(&mut line_count, max_lines)?;
    }
    let trailing = std::str::from_utf8(trailing_bytes).map_err(|error| {
        protocol_error(
            format!("OpenAI Responses stream was not UTF-8: {error}"),
            credential,
        )
    })?;
    if !state.terminal && !trailing.trim().is_empty() {
        handle_stream_line(
            trailing.trim(),
            &mut declared_event,
            &mut state,
            &mut context,
        )
        .await?;
    }
    if !state.terminal {
        return Err(ProviderError::Protocol(
            "provider SSE stream ended unexpectedly before terminal event".to_owned(),
        ));
    }
    finish_stream(state, context.sender).await
}

async fn handle_stream_line(
    line: &str,
    declared_event: &mut Option<String>,
    state: &mut ResponsesStreamState,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    if line.is_empty() {
        // WHATWG SSE dispatches the buffered event on empty lines, clearing it.
        *declared_event = None;
        return Ok(());
    }
    if let Some(kind) = line.strip_prefix("event:") {
        let kind = kind.trim();
        if kind.len() <= MAX_EVENT_NAME_BYTES {
            *declared_event = Some(kind.to_owned());
        } else {
            *declared_event = None;
        }
        return Ok(());
    }
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        *declared_event = None;
        return Ok(());
    }
    let mut event: Value = serde_json::from_str(data).map_err(|error| {
        protocol_error(
            format!("invalid OpenAI Responses SSE JSON: {error}"),
            context.credential,
        )
    })?;
    let declared_kind = declared_event.take();
    if event.get("type").is_none()
        && let Some(kind) = declared_kind
        && let Some(object) = event.as_object_mut()
    {
        object.insert("type".to_owned(), json!(kind));
    }
    handle_stream_event(&event, state, context).await
}

async fn handle_stream_event(
    event: &Value,
    state: &mut ResponsesStreamState,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    match event.get("type").and_then(Value::as_str) {
        Some("response.output_text.delta") => {
            if let Some(text) = event.get("delta").and_then(Value::as_str) {
                append_stream_text(state, text, false, context).await?;
            }
        }
        Some("response.reasoning_summary_text.delta" | "response.reasoning_text.delta") => {
            if let Some(text) = event.get("delta").and_then(Value::as_str) {
                append_stream_text(state, text, true, context).await?;
            }
        }
        Some("response.output_item.added") => {
            if event.pointer("/item/type").and_then(Value::as_str) == Some("function_call") {
                handle_tool_added(event, state, context).await?;
            }
        }
        Some("response.function_call_arguments.delta") => {
            handle_tool_arguments(event, state, context).await?;
        }
        Some("response.completed" | "response.incomplete") => {
            finish_stream_event(event, state, context)?;
        }
        Some("response.failed" | "error") => {
            let detail = event
                .get("error")
                .or_else(|| event.pointer("/response/error"))
                .unwrap_or(event);
            return Err(protocol_error(detail.to_string(), context.credential));
        }
        _ => {}
    }
    Ok(())
}

async fn append_stream_text(
    state: &mut ResponsesStreamState,
    text: &str,
    is_reasoning: bool,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    if text.is_empty() {
        return Ok(());
    }
    context.budget.charge(text.len())?;
    let chunk = if is_reasoning {
        context.timing.first_output(FirstOutputKind::Reasoning);
        state.reasoning.push_str(text);
        StreamChunk::ReasoningDelta(text.to_owned())
    } else {
        context.timing.first_output(FirstOutputKind::Text);
        state.content.push_str(text);
        StreamChunk::TextDelta(text.to_owned())
    };
    context.emit(chunk).await?;
    Ok(())
}

async fn handle_tool_added(
    event: &Value,
    state: &mut ResponsesStreamState,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    let Some(item) = event.get("item") else {
        return Ok(());
    };
    let index = state.resolve_tool_slot(event, Some(item), &mut context.budget)?;
    let id = ["call_id", "id"]
        .into_iter()
        .find_map(|key| {
            item.get(key)
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
        })
        .unwrap_or_default();
    let name = item.get("name").and_then(Value::as_str).unwrap_or_default();
    let arguments = item
        .get("arguments")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let call = state.pending.entry(index).or_default();
    let replace_arguments = !arguments.is_empty() || call.arguments.is_empty();
    context.budget.replace(call.id.len(), id.len())?;
    context.budget.replace(call.name.len(), name.len())?;
    if replace_arguments {
        context
            .budget
            .replace(call.arguments.len(), arguments.len())?;
    }
    id.clone_into(&mut call.id);
    name.clone_into(&mut call.name);
    if replace_arguments {
        arguments.clone_into(&mut call.arguments);
    }
    if !id.is_empty() || !name.is_empty() || !arguments.is_empty() {
        context.timing.first_output(FirstOutputKind::Tool);
    }
    context
        .emit(StreamChunk::ToolCallDelta {
            index,
            id: (!id.is_empty()).then(|| id.to_owned()),
            name: (!name.is_empty()).then(|| name.to_owned()),
            arguments_delta: arguments.to_owned(),
        })
        .await?;
    Ok(())
}

async fn handle_tool_arguments(
    event: &Value,
    state: &mut ResponsesStreamState,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    let fragment = event
        .get("delta")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let index = state.resolve_tool_slot(event, None, &mut context.budget)?;
    context.budget.charge(fragment.len())?;
    state
        .pending
        .entry(index)
        .or_default()
        .arguments
        .push_str(fragment);
    if !fragment.is_empty() {
        context.timing.first_output(FirstOutputKind::Tool);
    }
    context
        .emit(StreamChunk::ToolCallDelta {
            index,
            id: None,
            name: None,
            arguments_delta: fragment.to_owned(),
        })
        .await?;
    Ok(())
}

fn finish_stream_event(
    event: &Value,
    state: &mut ResponsesStreamState,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    let credential = context.credential;
    let response = event.get("response").ok_or_else(|| {
        protocol_error(
            "OpenAI Responses terminal event has no response object",
            credential,
        )
    })?;
    let default_status = if event.get("type").and_then(Value::as_str) == Some("response.incomplete")
    {
        "incomplete"
    } else {
        "completed"
    };
    let explicit_status = response.get("status").and_then(Value::as_str);
    let partial_stub = response.get("id").and_then(Value::as_str)
        == Some(crate::stream_recovery::PARTIAL_STREAM_STUB_ID);
    let streamed_chars = state.content.chars().count();
    let ending = if explicit_status.is_some() {
        classify_responses_value_ending(response, partial_stub, streamed_chars)
    } else {
        let incomplete_reason = responses_incomplete_reason(response);
        classify_stream_ending(
            Some(default_status),
            incomplete_reason.as_deref(),
            partial_stub,
            streamed_chars,
        )
    };
    if ending.kind().is_incomplete_kind() || ending.kind() == StreamEndKind::Failed {
        tracing::warn!(
            status = ending.status().unwrap_or("unknown"),
            incomplete_reason = ending.incomplete_reason().unwrap_or("unknown"),
            streamed_chars = ending.streamed_chars(),
            "OpenAI Responses stream terminal status"
        );
    }
    if matches!(
        ending.kind(),
        StreamEndKind::Failed | StreamEndKind::Cancelled
    ) {
        let detail = response.get("error").map_or_else(
            || {
                format!(
                    "OpenAI Responses stream returned {} status",
                    ending.kind().as_str()
                )
            },
            Value::to_string,
        );
        return Err(protocol_error(detail, credential));
    }
    let incomplete = default_status == "incomplete" || ending.kind().is_incomplete_kind();
    if response.get("output").and_then(Value::as_array).is_some() {
        let parsed = parse_response_impl(&state.model, response, incomplete)?;
        charge_terminal_output(state, &parsed, &mut context.budget)?;
        let has_tool_calls = !parsed.message.tool_calls.is_empty();
        state.terminal_message = Some(parsed.message);
        state.usage = terminal_event_usage(event, parsed.usage);
        state.model = parsed.model;
        state.finish_reason = if explicit_status.is_some() {
            parsed.finish_reason
        } else {
            response_finish_reason(&ending, has_tool_calls)
        };
    } else {
        state.usage = terminal_event_usage(event, parse_usage(response.get("usage")));
        if let Some(model) = response.get("model").and_then(Value::as_str) {
            model.clone_into(&mut state.model);
        }
        let has_tool_calls = !incomplete && has_pending_tool_calls(&state.pending);
        state.finish_reason = response_finish_reason(&ending, has_tool_calls);
    }
    if !incomplete && has_pending_tool_calls(&state.pending) && state.finish_reason == "stop" {
        "tool_calls".clone_into(&mut state.finish_reason);
    }
    state.incomplete = incomplete;
    state.terminal = true;
    Ok(())
}

/// Charge a terminal response snapshot against the stream budget, crediting
/// output already accumulated (and charged) through streamed deltas so the
/// same bytes are never charged twice.
fn charge_terminal_output(
    state: &ResponsesStreamState,
    parsed: &ChatResponse,
    budget: &mut StreamBudget,
) -> Result<(), ProviderError> {
    budget.charge(
        parsed
            .message
            .content
            .len()
            .saturating_sub(state.content.len()),
    )?;
    let reasoning_len = parsed.message.reasoning.as_deref().map_or(0, str::len);
    budget.charge(reasoning_len.saturating_sub(state.reasoning.len()))?;
    let credited = state
        .pending
        .values()
        .map(|call| {
            call.id
                .len()
                .saturating_add(call.name.len())
                .saturating_add(call.arguments.len())
        })
        .fold(0_usize, usize::saturating_add);
    let terminal = parsed
        .message
        .tool_calls
        .iter()
        .map(|call| {
            call.id
                .len()
                .saturating_add(call.name.len())
                .saturating_add(call.arguments.to_string().len())
        })
        .fold(0_usize, usize::saturating_add);
    budget.charge(terminal.saturating_sub(credited))
}

async fn finish_stream(
    mut state: ResponsesStreamState,
    sender: Option<&ChunkSender>,
) -> Result<ChatResponse, ProviderError> {
    let mut message = state
        .terminal_message
        .take()
        .unwrap_or_else(|| Message::assistant(String::new(), None, Vec::<ToolCall>::new()));
    let tool_calls = if message.tool_calls.is_empty() {
        finish_tool_calls(state.pending, state.incomplete)?
    } else {
        finish_tool_calls_with_terminal(state.pending, state.incomplete, &message.tool_calls)?
    };
    if !state.content.is_empty() {
        message.content = state.content;
    }
    if !state.reasoning.is_empty() {
        message.reasoning = Some(state.reasoning);
    }
    if state.incomplete {
        // A truncated stream can still carry a terminal snapshot whose
        // function-call arguments were cut off. Incomplete tool calls are
        // never safe to execute, regardless of which path assembled them.
        message.tool_calls.clear();
        if state.finish_reason == "tool_calls" {
            "incomplete".clone_into(&mut state.finish_reason);
        }
    } else if !tool_calls.is_empty() {
        message.tool_calls = tool_calls;
    }
    if state.finish_reason.is_empty() {
        state
            .finish_reason
            .push_str(if message.tool_calls.is_empty() {
                "stop"
            } else {
                "tool_calls"
            });
    }
    send_stream_chunk(
        sender,
        StreamChunk::Done {
            finish_reason: state.finish_reason.clone(),
        },
    )
    .await?;
    Ok(ChatResponse {
        message,
        usage: state.usage,
        finish_reason: state.finish_reason,
        model: state.model,
    })
}

/// Whether any delta-assembled tool call carries a usable id or name; used to
/// compute `finish_reason` only after empty entries have been filtered.
fn has_pending_tool_calls(pending: &BTreeMap<usize, PendingToolCall>) -> bool {
    pending
        .values()
        .any(|call| !call.id.is_empty() || !call.name.is_empty())
}

/// Find the terminal snapshot call matching one assembled from deltas,
/// preferring the provider call ID and falling back to a unique tool name.
fn matching_terminal_call<'a>(
    id: &str,
    name: &str,
    terminal_calls: &'a [ToolCall],
) -> Option<&'a ToolCall> {
    if let Some(call) = terminal_calls.iter().find(|call| call.id.as_str() == id) {
        return Some(call);
    }
    let mut matches = terminal_calls
        .iter()
        .filter(|call| call.name.as_str() == name);
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

/// Assemble final tool calls from streamed deltas without a terminal snapshot.
fn finish_tool_calls(
    pending: BTreeMap<usize, PendingToolCall>,
    incomplete: bool,
) -> Result<Vec<ToolCall>, ProviderError> {
    finish_tool_calls_with_terminal(pending, incomplete, &[])
}

/// Assemble final tool calls from streamed deltas. An incomplete stream may
/// have been cut mid-tool-call, so its pending entries are dropped instead of
/// emitted with unverifiable arguments.
///
/// A completed terminal snapshot is authoritative for arguments: providers can
/// announce a function call with empty `arguments` and never stream any delta
/// chunks, then repeat the full arguments only in `response.output`. When the
/// assembled call has no arguments of its own, the matching terminal call's
/// non-empty arguments replace the empty object instead of being overwritten
/// by it.
fn finish_tool_calls_with_terminal(
    pending: BTreeMap<usize, PendingToolCall>,
    incomplete: bool,
    terminal_calls: &[ToolCall],
) -> Result<Vec<ToolCall>, ProviderError> {
    if incomplete {
        return Ok(Vec::new());
    }
    pending
        .into_iter()
        .filter(|(_, call)| !call.id.is_empty() || !call.name.is_empty())
        .map(|(index, call)| {
            if call.name.is_empty() {
                return Err(ProviderError::Protocol(
                    "OpenAI Responses tool call name must not be empty".to_owned(),
                ));
            }
            let id = if call.id.is_empty() {
                format!("call_{index}")
            } else {
                call.id
            };
            let mut arguments = parse_tool_arguments(&call.arguments)?;
            if arguments.as_object().is_some_and(serde_json::Map::is_empty)
                && let Some(terminal) = matching_terminal_call(&id, &call.name, terminal_calls)
                && terminal
                    .arguments
                    .as_object()
                    .is_some_and(|arguments| !arguments.is_empty())
            {
                arguments = terminal.arguments.clone();
            }
            Ok(ToolCall {
                id,
                name: call.name,
                arguments,
            })
        })
        .collect()
}

fn sse_buffer_limit_error() -> ProviderError {
    ProviderError::Protocol("SSE stream frame exceeded maximum buffer size".to_owned())
}

/// Charge raw SSE bytes against the cumulative stream budget before they enter
/// the frame buffer. The output [`StreamBudget`] remains independent.
fn charge_sse_raw_bytes(
    received: &mut usize,
    incoming: usize,
    limit: usize,
) -> Result<(), ProviderError> {
    let total = received
        .checked_add(incoming)
        .ok_or_else(|| sse_raw_limit_error(limit))?;
    if total > limit {
        return Err(sse_raw_limit_error(limit));
    }
    *received = total;
    Ok(())
}

fn sse_raw_limit_error(limit: usize) -> ProviderError {
    ProviderError::Protocol(format!(
        "SSE stream exceeded maximum raw size of {limit} bytes"
    ))
}

/// Find the next SSE line terminator at or after `from` without rescanning the
/// already-searched prefix.
fn next_sse_newline(buffer: &[u8], from: usize) -> Option<usize> {
    buffer
        .get(from..)?
        .iter()
        .position(|byte| *byte == b'\n')
        .map(|relative| from.saturating_add(relative))
}

/// Drop a consumed buffer prefix only when doing so is amortized O(1) per
/// received byte.
fn compact_sse_buffer(buffer: &mut Vec<u8>, cursor: &mut usize, scan_offset: &mut usize) {
    let consumed = *cursor;
    if consumed == 0 {
        return;
    }
    if consumed == buffer.len() {
        buffer.clear();
        *cursor = 0;
        *scan_offset = 0;
    } else if consumed >= SSE_COMPACT_THRESHOLD_BYTES && consumed.saturating_mul(2) >= buffer.len()
    {
        buffer.drain(..consumed);
        *cursor = 0;
        *scan_offset = (*scan_offset).saturating_sub(consumed);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    use axum::{Router, extract::State, http::HeaderMap, response::IntoResponse, routing::post};
    use hermes_core::{ImageInput, VideoInput};
    use zeroize::Zeroizing;

    use crate::catalog::merge_header_layers;
    use crate::credential_reload::FileCredentialReload;
    use crate::pool::CredentialState;

    use super::*;

    const RESPONSES_BODY: &str = concat!(
        "{\"model\":\"test-model\",\"status\":\"completed\",\"output\":[",
        "{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}"
    );

    #[derive(Clone)]
    struct MockResponses {
        replies: Arc<Mutex<VecDeque<StatusCode>>>,
        requests: Arc<AtomicUsize>,
        keys: Arc<Mutex<Vec<String>>>,
    }

    async fn responses_handler(
        State(mock): State<MockResponses>,
        headers: HeaderMap,
    ) -> impl IntoResponse {
        mock.requests.fetch_add(1, Ordering::SeqCst);
        let key = headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        mock.keys.lock().unwrap().push(key.clone());
        let status = mock
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let body = if status == StatusCode::OK {
            RESPONSES_BODY.to_owned()
        } else if status == StatusCode::FORBIDDEN {
            // Echo the credential so tests can prove provider errors redact it.
            format!("rejected {key}")
        } else {
            "rejected".to_owned()
        };
        (status, [("content-type", "application/json")], body)
    }

    async fn mock_responses(replies: Vec<StatusCode>) -> (MockResponses, String) {
        let mock = MockResponses {
            replies: Arc::new(Mutex::new(replies.into())),
            requests: Arc::new(AtomicUsize::new(0)),
            keys: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/v1/responses", post(responses_handler))
            .with_state(mock.clone());
        (mock, spawn_app(app).await)
    }

    fn pool_provider(base_url: &str, keys: &[&str]) -> OpenAiResponsesProvider {
        let pool = CredentialPool::new(
            keys.iter()
                .map(|key| Zeroizing::new((*key).to_owned()))
                .collect(),
        );
        let retry = RetryConfig {
            max_retries: 0,
            base_delay_ms: 1,
            max_delay_ms: 1,
        };
        OpenAiResponsesProvider::new("openai-responses-test", base_url, true, pool, retry).unwrap()
    }

    async fn chat(provider: &OpenAiResponsesProvider) -> Result<ChatResponse, ProviderError> {
        provider.chat_inner(&request(false), None, None).await
    }

    #[derive(Debug)]
    struct RotatedCredential;

    #[async_trait::async_trait]
    impl CredentialReload for RotatedCredential {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Ok(Some(Zeroizing::new("key-2".to_owned())))
        }
    }

    fn request(stream: bool) -> ChatRequest {
        ChatRequest {
            model: "test-model".to_owned(),
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            max_tokens: Some(256),
            temperature: None,
            stream,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
            service_tier: None,
            response_format: None,
            extra_body: std::collections::BTreeMap::new(),
            auxiliary_metadata: None,
            watched_turn_fast_retry: None,
        }
    }

    fn provider(base_url: &str) -> OpenAiResponsesProvider {
        OpenAiResponsesProvider::new(
            "openai-responses-test",
            base_url,
            true,
            CredentialPool::new(Vec::new()),
            RetryConfig {
                max_retries: 0,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap()
    }

    async fn spawn_app(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{address}/v1")
    }

    async fn spawn_server(body: &'static str) -> String {
        let app = Router::new().route(
            "/v1/responses",
            post(move || async move { ([("content-type", "text/event-stream")], body) }),
        );
        spawn_app(app).await
    }

    fn stream_state_and_context<'a>(
        timing: &'a ApiAttemptTiming,
        emitted_any_chunk: &'a AtomicBool,
        max_budget_bytes: usize,
    ) -> (ResponsesStreamState, StreamContext<'a>) {
        (
            ResponsesStreamState::new("test-model"),
            StreamContext {
                sender: None,
                credential: None,
                timing,
                budget: StreamBudget::new(max_budget_bytes, MAX_PENDING_TOOL_CALLS),
                emitted_any_chunk,
            },
        )
    }

    async fn feed_lines(
        lines: &[&str],
        declared_event: &mut Option<String>,
        state: &mut ResponsesStreamState,
        context: &mut StreamContext<'_>,
    ) -> Result<(), ProviderError> {
        for line in lines {
            handle_stream_line(line, declared_event, state, context).await?;
        }
        Ok(())
    }

    #[test]
    fn request_body_translates_messages_controls_and_tools() {
        let mut req = request(false);
        req.messages = vec![
            Message::system("first"),
            Message::system(" "),
            Message::system("second"),
            Message::user("question"),
            Message::assistant(
                "checking",
                None,
                vec![ToolCall {
                    id: "call_1".to_owned(),
                    name: "lookup".to_owned(),
                    arguments: json!({"q": "rust"}),
                }],
            ),
            Message::tool_result("call_1", "lookup", "answer"),
        ];
        req.tools.push(ToolDefinition {
            name: "lookup".to_owned(),
            description: "Look up a value".to_owned(),
            parameters: json!({"type": "object"}),
        });
        req.reasoning_effort = Some(" XHIGH ".to_owned());
        req.tool_choice = Some(ToolChoice::Tool {
            name: "lookup".to_owned(),
        });
        req.temperature = Some(0.4);
        req.stream = true;
        let body = request_body(&req).unwrap();
        assert_eq!(body["instructions"], "first\n\nsecond");
        assert_eq!(body["stream"], true);
        assert_eq!(body["max_output_tokens"], 256);
        assert_eq!(body["reasoning"], json!({"effort": "xhigh"}));
        assert_eq!(
            body["tool_choice"],
            json!({"type": "function", "name": "lookup"})
        );
        assert_eq!(body["tools"][0]["name"], "lookup");
        assert!(body["tools"][0].get("function").is_none());
        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 4);
        assert_eq!(input[0], json!({"role": "user", "content": "question"}));
        assert_eq!(
            input[1],
            json!({"role": "assistant", "content": "checking"})
        );
        assert_eq!(input[2]["type"], "function_call");
        assert_eq!(input[2]["arguments"], "{\"q\":\"rust\"}");
        assert_eq!(input[3]["type"], "function_call_output");
        assert_eq!(input[3]["call_id"], "call_1");
        assert_eq!(input[3]["output"], "answer");

        for (choice, expected) in [
            (ToolChoice::Auto, json!("auto")),
            (ToolChoice::None, json!("none")),
            (ToolChoice::Required, json!("required")),
        ] {
            req.tool_choice = Some(choice);
            let body = request_body(&req).unwrap();
            assert_eq!(body["tool_choice"], expected);
        }
        req.tools.clear();
        req.stream = false;
        let body = request_body(&req).unwrap();
        assert!(body.get("tool_choice").is_none());
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn compound_call_ids_replay_the_shared_wire_call_id() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("run it"),
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: "call_abc|fc_123".to_owned(),
                    name: "lookup".to_owned(),
                    arguments: json!({"q": "rust"}),
                }],
            ),
            Message::tool_result("fc_123", "lookup", "answer"),
            // A `Role::Tool` result id with stray whitespace still resolves
            // through the recorded `fc_` map to the shared wire `call_id`.
            Message::tool_result(" fc_123 ", "lookup", "answer"),
        ];
        let body = request_body(&req).unwrap();
        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 4);
        assert_eq!(input[0], json!({"role": "user", "content": "run it"}));
        assert_eq!(input[1]["type"], "function_call");
        assert_eq!(input[1]["call_id"], "call_abc");
        assert_eq!(input[2]["type"], "function_call_output");
        assert_eq!(input[2]["call_id"], "call_abc");
        assert_eq!(input[2]["output"], "answer");
        assert_eq!(input[3]["call_id"], "call_abc");
        assert_eq!(input[3]["output"], "answer");
    }

    #[test]
    fn reasoning_replay_precedes_the_next_tool_step_and_host_placeholder_is_scoped() {
        let mut req = request(false);
        let mut assistant = Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "call-reasoned".to_owned(),
                name: "lookup".to_owned(),
                arguments: json!({}),
            }],
        );
        let reasoning_item = |base_url: &str| {
            json!({
                "type": "reasoning",
                "id": "reasoning-item",
                "encrypted_content": "opaque",
                "summary": [],
                "_issuer_kind": reasoning_issuer_kind(base_url)
            })
        };
        assistant.display_metadata = Some(serde_json::Map::from_iter([(
            "codex_reasoning_items".to_owned(),
            json!([
                reasoning_item("https://api.deepseek.com"),
                reasoning_item("https://api.openai.com/v1"),
                reasoning_item("https://tenant.openai.azure.us/openai/v1"),
                reasoning_item("https://relay.invalid/deepseek/v1"),
                {
                    "type": "reasoning",
                    "id": "foreign-item",
                    "encrypted_content": "foreign",
                    "summary": [],
                    "_issuer_kind": "https://foreign.invalid"
                },
                {
                    "type": "reasoning",
                    "id": "legacy-unscoped-item",
                    "encrypted_content": "legacy",
                    "summary": []
                }
            ]),
        )]));
        req.messages = vec![
            Message::user("run it"),
            assistant,
            Message::tool_result("call-reasoned", "lookup", "answer"),
            Message::user("continue"),
        ];
        for (base_url, expected_content) in [
            (
                "https://api.deepseek.com",
                Some(json!([{"type": "reasoning_text", "text": " "}])),
            ),
            ("https://api.openai.com/v1", None),
            ("https://tenant.openai.azure.us/openai/v1", None),
            ("https://relay.invalid/deepseek/v1", None),
        ] {
            let body = request_body_with_options(&req, Some(base_url), None).unwrap();
            let input = body["input"].as_array().unwrap();
            assert_eq!(input.len(), 5);
            assert_eq!(input[0]["role"], "user");
            assert_eq!(input[1]["type"], "reasoning");
            assert_eq!(input[1]["encrypted_content"], "opaque");
            assert_eq!(input[1].get("id"), None);
            assert_eq!(input[1].get("_issuer_kind"), None);
            assert_eq!(input[1].get("content"), expected_content.as_ref());
            assert_eq!(input[2]["type"], "function_call");
            assert_eq!(input[3]["type"], "function_call_output");
            assert_eq!(input[4]["role"], "user");
        }
    }

    #[test]
    fn captured_reasoning_items_receive_the_current_endpoint_issuer() {
        let mut message = Message::assistant("answer", None, Vec::new());
        message.display_metadata = Some(serde_json::Map::from_iter([(
            "codex_reasoning_items".to_owned(),
            json!([{
                "type": "reasoning",
                "id": "private-item",
                "summary": [],
                "_issuer_kind": "https://stale.invalid"
            }]),
        )]));
        stamp_reasoning_issuer(&mut message, "https://api.openai.com");
        let items = message.display_metadata.as_ref().unwrap()["codex_reasoning_items"]
            .as_array()
            .unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["_issuer_kind"], "https://api.openai.com");
    }

    #[test]
    fn plain_call_ids_replay_unchanged() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("run it"),
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: "call_1".to_owned(),
                    name: "lookup".to_owned(),
                    arguments: json!({}),
                }],
            ),
            Message::tool_result("call_1", "lookup", "answer"),
            // An `fc_` id with no preceding compound call falls back to itself.
            Message::tool_result("fc_unknown", "lookup", "orphan"),
            // A whitespace-only call part is not a compound id: the raw id is
            // replayed instead of an empty wire `call_id`, and the paired
            // `fc_` result stays unresolvable through the map.
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: " |fc_123".to_owned(),
                    name: "lookup".to_owned(),
                    arguments: json!({}),
                }],
            ),
            Message::tool_result("fc_123", "lookup", "orphan"),
        ];
        let body = request_body(&req).unwrap();
        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 6);
        assert_eq!(input[0], json!({"role": "user", "content": "run it"}));
        assert_eq!(input[1]["call_id"], "call_1");
        assert_eq!(input[2]["call_id"], "call_1");
        assert_eq!(input[3]["call_id"], "fc_unknown");
        assert_eq!(input[4]["call_id"], " |fc_123");
        assert_eq!(input[5]["call_id"], "fc_123");
    }

    #[test]
    fn request_body_serializes_output_limit_and_reasoning_effort() {
        let mut req = request(false);
        req.max_tokens = Some(8_192);
        req.reasoning_effort = Some("high".to_owned());
        let body = request_body(&req).unwrap();
        assert_eq!(body["max_output_tokens"], 8_192);
        assert_eq!(body["reasoning"], json!({"effort": "high"}));
    }

    #[test]
    fn request_body_clamps_narrow_openai_ladders_and_preserves_codex_ladders() {
        let mut req = request(false);
        for (model, requested, expected) in [
            ("o3", "xhigh", "high"),
            ("gpt-5", "xhigh", "high"),
            ("gpt-5.1", "xhigh", "high"),
            ("o3", "ultra", "high"),
            ("gpt-5.1", "persistent", "high"),
            ("gpt-5.2", "xhigh", "xhigh"),
            ("gpt-5.1-codex-max", "xhigh", "xhigh"),
            ("gpt-5.2-pro", "xhigh", "xhigh"),
            ("gpt-5.5-pro", "ultra", "xhigh"),
        ] {
            req.model = model.to_owned();
            req.reasoning_effort = Some(requested.to_owned());
            let body = request_body(&req).unwrap();
            assert_eq!(
                body["reasoning"],
                json!({"effort": expected}),
                "{model}: {requested}"
            );
        }
        assert_eq!(responses_reasoning_effort("o3", "max"), "high");
        assert_eq!(responses_reasoning_effort("gpt-5", "max"), "high");
        assert_eq!(responses_reasoning_effort("gpt-5.1", "max"), "high");
        assert_eq!(
            responses_reasoning_effort("gpt-5.1-codex-max", "max"),
            "xhigh"
        );
    }

    #[test]
    fn request_body_preserves_plain_user_message_wire_shape() {
        let body = request_body(&request(false)).unwrap();
        assert_eq!(body["input"], json!([{"role": "user", "content": "hello"}]));
    }

    #[test]
    fn request_body_serializes_user_images_as_responses_input_parts() {
        let image =
            ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", Some("high".to_owned()))
                .unwrap();
        let mut req = request(false);
        req.messages = vec![Message::with_images("describe", vec![image])];
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["input"],
            json!([{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "describe"},
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,iVBORw0KGgo=",
                        "detail": "high"
                    }
                ]
            }])
        );

        let image = ImageInput::from_bytes("image/jpeg", b"\xff\xd8\xff", None).unwrap();
        req.messages = vec![Message::with_images("", vec![image])];
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["input"][0]["content"],
            json!([{
                "type": "input_image",
                "image_url": "data:image/jpeg;base64,/9j/",
                "detail": "auto"
            }])
        );
    }

    #[test]
    fn request_body_rejects_invalid_user_images() {
        let mut req = request(false);
        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/png".to_owned(),
                data_base64: "not-base64".to_owned(),
                detail: None,
            }],
        )];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(message) if message.contains("base64")),
            "{error}"
        );

        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/bmp".to_owned(),
                data_base64: "iVBORw0KGgo".to_owned(),
                detail: None,
            }],
        )];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(message)
                if message.contains("unsupported image media type")),
            "{error}"
        );
    }

    #[test]
    fn request_body_keeps_stored_inline_image_labels() {
        // JPEG bytes stored under a PNG label stay as stored: non-Claude routes
        // do not rewrite a message another model has already accepted.
        let mut req = request(false);
        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/png".to_owned(),
                data_base64: "/9j/".to_owned(),
                detail: None,
            }],
        )];
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["input"][0]["content"][1]["image_url"],
            "data:image/png;base64,/9j/"
        );

        // Unrecognized bytes under a supported label are carried unchanged too.
        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/jpeg".to_owned(),
                data_base64: "AAAA".to_owned(),
                detail: None,
            }],
        )];
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["input"][0]["content"][1]["image_url"],
            "data:image/jpeg;base64,AAAA"
        );
    }

    #[test]
    fn request_body_rejects_unknown_image_detail_values() {
        let image_with_detail = |detail: Option<&str>| {
            Message::with_images(
                "describe",
                vec![ImageInput {
                    media_type: "image/png".to_owned(),
                    data_base64: "iVBORw0KGgo=".to_owned(),
                    detail: detail.map(str::to_owned),
                }],
            )
        };

        let mut req = request(false);
        req.messages = vec![image_with_detail(Some("ultra"))];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(text) if text.contains("detail")),
            "{error}"
        );

        for (detail, expected) in [
            (Some("auto"), json!("auto")),
            (Some("low"), json!("low")),
            (Some("high"), json!("high")),
            (None, json!("auto")),
        ] {
            let mut req = request(false);
            req.messages = vec![image_with_detail(detail)];
            let body = request_body(&req).unwrap();
            assert_eq!(body["input"][0]["content"][1]["detail"], expected);
        }
    }

    #[test]
    fn request_body_rejects_raw_video_parts_on_every_role() {
        let video =
            VideoInput::from_bytes("video/mp4", b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")
                .unwrap();
        for message in [
            Message::system("system"),
            Message::user("describe"),
            Message::assistant("assistant", None, Vec::new()),
            Message::tool_result("call_1", "lookup", "result"),
        ] {
            let mut message = message;
            message.videos = vec![video.clone()];
            let mut req = request(false);
            req.messages = vec![message];
            let error = request_body(&req).unwrap_err();
            assert!(
                matches!(
                    &error,
                    ProviderError::Http(text) if text.contains("does not support raw video parts")
                ),
                "{error}"
            );
        }

        let mut req = request(false);
        req.messages = vec![Message::with_videos("describe", vec![video])];
        let error = reject_raw_video_parts(&req).unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Validation(ref text) if text.contains("raw video parts")),
            "{error}"
        );
    }

    #[test]
    fn request_body_rejects_images_on_non_user_messages() {
        let image = ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();
        for (mut message, role) in [
            (Message::system("system"), "system"),
            (
                Message::assistant("assistant", None, Vec::new()),
                "assistant",
            ),
            (Message::tool_result("call_1", "lookup", "result"), "tool"),
        ] {
            message.images = vec![image.clone()];
            let mut req = request(false);
            req.messages = vec![message];
            let error = request_body(&req).unwrap_err();
            assert!(
                matches!(
                    &error,
                    ProviderError::Http(text)
                        if text.contains(role) && text.contains("does not support images")
                ),
                "{role}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn invalid_user_image_fails_closed_before_sending() {
        let (server, base_url) = mock_responses(vec![StatusCode::OK]).await;
        let provider = pool_provider(&base_url, &[]);
        let mut req = request(false);
        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/png".to_owned(),
                data_base64: "not-base64".to_owned(),
                detail: None,
            }],
        )];
        let error = provider.chat_inner(&req, None, None).await.unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(message) if message.contains("base64")),
            "{error}"
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn complete_validates_attachments_as_validation_before_sending() {
        let (server, base_url) = mock_responses(vec![StatusCode::OK]).await;
        let provider = pool_provider(&base_url, &[]);

        let mut req = request(false);
        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/png".to_owned(),
                data_base64: "not-base64".to_owned(),
                detail: None,
            }],
        )];
        let error = provider.complete(&req, None).await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("base64")),
            "{error}"
        );

        let valid_image = ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();
        let mut system_message = Message::system("system");
        system_message.images = vec![valid_image.clone()];
        req.messages = vec![system_message];
        let error = provider.complete(&req, None).await.unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Validation(message)
                    if message.contains("system") && message.contains("does not support images")
            ),
            "{error}"
        );

        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/png".to_owned(),
                data_base64: "iVBORw0KGgo=".to_owned(),
                detail: Some("ultra".to_owned()),
            }],
        )];
        let error = provider.complete(&req, None).await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("detail")),
            "{error}"
        );

        let video =
            VideoInput::from_bytes("video/mp4", b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")
                .unwrap();
        req.messages = vec![Message::with_videos("describe", vec![video])];
        let error = provider.complete(&req, None).await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("raw video parts")),
            "{error}"
        );

        assert_eq!(server.requests.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn complete_with_cancellation_validates_attachments_as_validation() {
        let (server, base_url) = mock_responses(vec![StatusCode::OK]).await;
        let provider = pool_provider(&base_url, &[]);
        let mut req = request(false);
        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/png".to_owned(),
                data_base64: "not-base64".to_owned(),
                detail: None,
            }],
        )];
        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let error = provider
            .complete_with_cancellation(&req, None, cancel_rx)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("base64")),
            "{error}"
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn constructor_appends_responses_without_duplicating_it() {
        let base = provider("https://example.com/v1/");
        assert_eq!(base.endpoint(), "https://example.com/v1/responses");
        let full = provider("https://example.com/v1/responses");
        assert_eq!(full.endpoint(), "https://example.com/v1/responses");
    }

    #[test]
    fn parse_response_extracts_text_reasoning_tools_usage_and_status() {
        let value = json!({
            "model": "response-model",
            "status": "completed",
            "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": "answer"},
                    {"type": "output_text", "text": "!"}
                ]},
                {"type": "reasoning", "summary": [
                    {"type": "summary_text", "text": "plan"}
                ], "content": [
                    {"type": "reasoning_text", "text": " more"}
                ]},
                {"type": "function_call", "call_id": "call_1", "name": "lookup",
                 "arguments": "{\"q\":\"rust\"}"}
            ],
            "usage": {
                "input_tokens": 20,
                "output_tokens": 8,
                "input_tokens_details": {"cached_tokens": 5},
                "output_tokens_details": {"reasoning_tokens": 3}
            }
        });
        let response = parse_response("fallback", &value).unwrap();
        assert_eq!(response.message.content, "answer!");
        assert_eq!(response.message.reasoning.as_deref(), Some("plan more"));
        assert_eq!(response.message.tool_calls.len(), 1);
        assert_eq!(response.message.tool_calls[0].id, "call_1");
        assert_eq!(
            response.message.tool_calls[0].arguments,
            json!({"q": "rust"})
        );
        assert_eq!(response.finish_reason, "tool_calls");
        assert_eq!(response.model, "response-model");
        assert_eq!(response.usage.input_tokens, 20);
        assert_eq!(response.usage.output_tokens, 8);
        assert_eq!(response.usage.cache_read_tokens, 5);
        assert_eq!(response.usage.reasoning_tokens, 3);

        let incomplete = json!({
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": []
        });
        assert_eq!(
            parse_response("fallback", &incomplete)
                .unwrap()
                .finish_reason,
            "length"
        );
    }

    #[test]
    fn stream_end_kind_spellings_and_incomplete_flags_cover_every_variant() {
        let cases = [
            (StreamEndKind::Complete, "complete", false),
            (StreamEndKind::InProgress, "in_progress", false),
            (StreamEndKind::LengthCut, "length_cut", true),
            (StreamEndKind::ContentFilter, "content_filter", true),
            (StreamEndKind::DeadlineExceeded, "deadline_exceeded", true),
            (StreamEndKind::Incomplete, "incomplete", true),
            (StreamEndKind::Failed, "failed", false),
            (StreamEndKind::Cancelled, "cancelled", false),
            (StreamEndKind::CutAnswer, "cut_answer", false),
        ];
        for (kind, spelling, incomplete) in cases {
            assert_eq!(kind.as_str(), spelling);
            assert_eq!(kind.is_incomplete_kind(), incomplete);
        }
    }

    #[test]
    fn classify_stream_ending_maps_every_wire_ending() {
        let cases = [
            (None, None, false, StreamEndKind::Complete, false),
            (
                Some("completed"),
                None,
                false,
                StreamEndKind::Complete,
                false,
            ),
            (
                Some("queued"),
                None,
                false,
                StreamEndKind::InProgress,
                false,
            ),
            (
                Some("in_progress"),
                None,
                false,
                StreamEndKind::InProgress,
                false,
            ),
            (
                Some("incomplete"),
                Some("max_output_tokens"),
                false,
                StreamEndKind::LengthCut,
                true,
            ),
            (
                Some("incomplete"),
                Some("length"),
                false,
                StreamEndKind::LengthCut,
                true,
            ),
            (
                Some("incomplete"),
                Some("content_filter"),
                false,
                StreamEndKind::ContentFilter,
                false,
            ),
            (
                Some("incomplete"),
                Some("reasoning_deadline_exceeded"),
                false,
                StreamEndKind::DeadlineExceeded,
                false,
            ),
            (
                Some("incomplete"),
                None,
                false,
                StreamEndKind::Incomplete,
                false,
            ),
            (
                Some("incomplete"),
                Some("other_reason"),
                false,
                StreamEndKind::Incomplete,
                false,
            ),
            (Some("failed"), None, false, StreamEndKind::Failed, false),
            (
                Some("cancelled"),
                None,
                false,
                StreamEndKind::Cancelled,
                false,
            ),
            (
                Some("completed"),
                None,
                true,
                StreamEndKind::CutAnswer,
                false,
            ),
            (
                Some("incomplete"),
                Some("max_output_tokens"),
                true,
                StreamEndKind::CutAnswer,
                true,
            ),
            (Some("unknown"), None, false, StreamEndKind::Complete, false),
        ];
        for (status, reason, partial_stub, kind, output_cap) in cases {
            let ending = classify_stream_ending(status, reason, partial_stub, 11);
            let expected_reason = if status == Some("incomplete") {
                reason
            } else {
                None
            };
            assert_eq!(ending.kind(), kind, "{status:?} {reason:?} {partial_stub}");
            assert_eq!(
                ending.status(),
                status,
                "{status:?} {reason:?} {partial_stub}"
            );
            assert_eq!(
                ending.incomplete_reason(),
                expected_reason,
                "{status:?} {reason:?} {partial_stub}"
            );
            assert_eq!(ending.streamed_chars(), 11);
            assert_eq!(
                ending.hit_output_cap(),
                output_cap,
                "{status:?} {reason:?} {partial_stub}"
            );
            assert_eq!(
                ending.kind().is_incomplete_kind(),
                kind.is_incomplete_kind(),
                "{status:?} {reason:?} {partial_stub}"
            );
        }
    }

    #[test]
    fn partial_stub_outranks_status_while_preserving_output_cap() {
        let completed = classify_stream_ending(Some("completed"), None, true, 7);
        assert_eq!(completed.kind(), StreamEndKind::CutAnswer);
        assert_eq!(completed.status(), Some("completed"));
        assert_eq!(completed.incomplete_reason(), None);
        assert_eq!(completed.streamed_chars(), 7);
        assert!(!completed.hit_output_cap());

        let capped =
            classify_stream_ending(Some("incomplete"), Some("max_output_tokens"), true, 12);
        assert_eq!(capped.kind(), StreamEndKind::CutAnswer);
        assert_eq!(capped.status(), Some("incomplete"));
        assert_eq!(capped.incomplete_reason(), Some("max_output_tokens"));
        assert_eq!(capped.streamed_chars(), 12);
        assert!(capped.hit_output_cap());

        let payload = json!({
            "status": "incomplete",
            "incomplete_details": {"reason": "length"}
        });
        let value_ending = classify_responses_value_ending(&payload, true, 5);
        assert_eq!(value_ending.kind(), StreamEndKind::CutAnswer);
        assert_eq!(value_ending.status(), Some("incomplete"));
        assert_eq!(value_ending.incomplete_reason(), Some("length"));
        assert_eq!(value_ending.streamed_chars(), 5);
        assert!(value_ending.hit_output_cap());
    }

    #[test]
    fn stream_ending_try_new_enforces_invariants() {
        let valid = StreamEnding::try_new(
            StreamEndKind::Complete,
            Some("completed".to_owned()),
            None,
            3,
        )
        .unwrap();
        assert_eq!(valid.kind(), StreamEndKind::Complete);
        assert_eq!(valid.status(), Some("completed"));
        assert_eq!(valid.incomplete_reason(), None);
        assert_eq!(valid.streamed_chars(), 3);

        for status in ["", "Completed", " completed", "completed ", "COMPLETED"] {
            assert_eq!(
                StreamEnding::try_new(StreamEndKind::Complete, Some(status.to_owned()), None, 0),
                Err(StreamEndingError::InvalidToken {
                    field: "status",
                    value: status.to_owned(),
                }),
                "{status:?}"
            );
        }
        for reason in ["", "Length", " length", "length "] {
            assert_eq!(
                StreamEnding::try_new(
                    StreamEndKind::LengthCut,
                    Some("incomplete".to_owned()),
                    Some(reason.to_owned()),
                    0,
                ),
                Err(StreamEndingError::InvalidToken {
                    field: "incomplete_reason",
                    value: reason.to_owned(),
                }),
                "{reason:?}"
            );
        }
        assert_eq!(
            StreamEnding::try_new(
                StreamEndKind::Complete,
                Some("completed".to_owned()),
                Some("length".to_owned()),
                0,
            ),
            Err(StreamEndingError::ReasonWithoutIncompleteStatus)
        );
        assert_eq!(
            StreamEnding::try_new(
                StreamEndKind::LengthCut,
                Some("incomplete".to_owned()),
                Some("content_filter".to_owned()),
                0,
            ),
            Err(StreamEndingError::KindContradictsStatus {
                kind: StreamEndKind::LengthCut,
                status: Some("incomplete".to_owned()),
                incomplete_reason: Some("content_filter".to_owned()),
            })
        );
        assert_eq!(
            StreamEnding::try_new(StreamEndKind::Incomplete, None, None, 0),
            Err(StreamEndingError::KindContradictsStatus {
                kind: StreamEndKind::Incomplete,
                status: None,
                incomplete_reason: None,
            })
        );
        let cut = StreamEnding::try_new(
            StreamEndKind::CutAnswer,
            Some("incomplete".to_owned()),
            Some("max_output_tokens".to_owned()),
            9,
        )
        .unwrap();
        assert_eq!(cut.kind(), StreamEndKind::CutAnswer);
        assert_eq!(cut.streamed_chars(), 9);
        assert!(cut.hit_output_cap());
    }

    #[test]
    fn classify_normalizes_whitespace_and_case_and_drops_non_incomplete_reason() {
        let padded = classify_stream_ending(
            Some("  INCOMPLETE \t"),
            Some(" MAX_OUTPUT_TOKENS \n"),
            false,
            4,
        );
        assert_eq!(padded.kind(), StreamEndKind::LengthCut);
        assert_eq!(padded.status(), Some("incomplete"));
        assert_eq!(padded.incomplete_reason(), Some("max_output_tokens"));
        assert_eq!(padded.streamed_chars(), 4);
        assert!(padded.hit_output_cap());

        let filter =
            classify_stream_ending(Some(" Incomplete "), Some(" Content_Filter "), false, 0);
        assert_eq!(filter.kind(), StreamEndKind::ContentFilter);
        assert_eq!(filter.incomplete_reason(), Some("content_filter"));

        let deadline = classify_stream_ending(
            Some("INCOMPLETE"),
            Some(" Reasoning_Deadline_Exceeded "),
            false,
            0,
        );
        assert_eq!(deadline.kind(), StreamEndKind::DeadlineExceeded);
        assert_eq!(
            deadline.incomplete_reason(),
            Some("reasoning_deadline_exceeded")
        );

        let whitespace = classify_stream_ending(Some("   "), Some("length"), false, 0);
        assert_eq!(whitespace.kind(), StreamEndKind::Complete);
        assert_eq!(whitespace.status(), None);
        assert_eq!(whitespace.incomplete_reason(), None);

        let completed_with_reason =
            classify_stream_ending(Some(" Completed "), Some("max_output_tokens"), false, 0);
        assert_eq!(completed_with_reason.kind(), StreamEndKind::Complete);
        assert_eq!(completed_with_reason.status(), Some("completed"));
        assert_eq!(completed_with_reason.incomplete_reason(), None);
        assert!(!completed_with_reason.hit_output_cap());

        let failed_with_reason =
            classify_stream_ending(Some("FAILED"), Some("content_filter"), false, 0);
        assert_eq!(failed_with_reason.kind(), StreamEndKind::Failed);
        assert_eq!(failed_with_reason.status(), Some("failed"));
        assert_eq!(failed_with_reason.incomplete_reason(), None);
    }

    #[test]
    fn classify_responses_value_ending_is_total_over_odd_payloads() {
        let non_string_status =
            json!({"status": 7, "incomplete_details": {"reason": "max_output_tokens"}});
        let ending = classify_responses_value_ending(&non_string_status, false, 0);
        assert_eq!(ending.kind(), StreamEndKind::Complete);
        assert_eq!(ending.status(), None);
        assert_eq!(ending.incomplete_reason(), None);

        let missing_details = json!({"status": "incomplete"});
        let ending = classify_responses_value_ending(&missing_details, false, 0);
        assert_eq!(ending.kind(), StreamEndKind::Incomplete);
        assert_eq!(ending.incomplete_reason(), None);

        let junk_details = json!({"status": "incomplete", "incomplete_details": "junk"});
        let ending = classify_responses_value_ending(&junk_details, false, 0);
        assert_eq!(ending.kind(), StreamEndKind::Incomplete);
        assert_eq!(ending.status(), Some("incomplete"));

        let non_string_reason =
            json!({"status": "incomplete", "incomplete_details": {"reason": 42}});
        let ending = classify_responses_value_ending(&non_string_reason, false, 0);
        assert_eq!(ending.kind(), StreamEndKind::Incomplete);
        assert_eq!(ending.incomplete_reason(), Some("42"));

        let empty = json!({});
        let ending = classify_responses_value_ending(&empty, false, 0);
        assert_eq!(ending.kind(), StreamEndKind::Complete);
        assert_eq!(ending.status(), None);
    }

    #[test]
    fn responses_payload_ending_kinds_cover_known_statuses() {
        let content_filter = json!({
            "status": "incomplete",
            "incomplete_details": {"reason": "content_filter"},
            "output": []
        });
        assert_eq!(
            classify_responses_value_ending(&content_filter, false, 0).kind(),
            StreamEndKind::ContentFilter
        );

        let deadline = json!({
            "status": "incomplete",
            "incomplete_details": {"reason": "reasoning_deadline_exceeded"},
            "output": []
        });
        assert_eq!(
            classify_responses_value_ending(&deadline, false, 0).kind(),
            StreamEndKind::DeadlineExceeded
        );

        for reason in ["max_output_tokens", "length"] {
            let capped = json!({
                "status": "incomplete",
                "incomplete_details": {"reason": reason},
                "output": []
            });
            let ending = classify_responses_value_ending(&capped, false, 0);
            assert_eq!(ending.kind(), StreamEndKind::LengthCut, "{reason}");
            assert!(ending.hit_output_cap(), "{reason}");
        }

        let failed = json!({"status": "failed", "error": {"message": "boom"}, "output": []});
        assert_eq!(
            classify_responses_value_ending(&failed, false, 0).kind(),
            StreamEndKind::Failed
        );
        let cancelled = json!({"status": "cancelled", "output": []});
        assert_eq!(
            classify_responses_value_ending(&cancelled, false, 0).kind(),
            StreamEndKind::Cancelled
        );

        for status in ["queued", "in_progress"] {
            let pending = json!({"status": status, "output": []});
            assert_eq!(
                classify_responses_value_ending(&pending, false, 0).kind(),
                StreamEndKind::InProgress,
                "{status}"
            );
        }

        let unknown = json!({"status": "mystery", "output": []});
        assert_eq!(
            classify_responses_value_ending(&unknown, false, 0).kind(),
            StreamEndKind::Complete
        );
    }

    #[test]
    fn parse_response_normalizes_incomplete_and_pending_endings() {
        let content_filter = json!({
            "status": "incomplete",
            "incomplete_details": {"reason": "content_filter"},
            "output": []
        });
        assert_eq!(
            parse_response("fallback", &content_filter)
                .unwrap()
                .finish_reason,
            "content_filter"
        );

        let deadline = json!({
            "status": "incomplete",
            "incomplete_details": {"reason": "reasoning_deadline_exceeded"},
            "output": []
        });
        assert_eq!(
            parse_response("fallback", &deadline).unwrap().finish_reason,
            REASONING_DEADLINE_EXCEEDED
        );

        for reason in ["max_output_tokens", "length"] {
            let without_tools = json!({
                "status": "incomplete",
                "incomplete_details": {"reason": reason},
                "output": []
            });
            assert_eq!(
                parse_response("fallback", &without_tools)
                    .unwrap()
                    .finish_reason,
                "length",
                "{reason}"
            );
            let with_tools = json!({
                "status": "incomplete",
                "incomplete_details": {"reason": reason},
                "output": [{
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": "{}"
                }]
            });
            let parsed = parse_response("fallback", &with_tools).unwrap();
            assert_eq!(parsed.message.tool_calls.len(), 1, "{reason}");
            assert_eq!(parsed.finish_reason, "length", "{reason}");
        }

        for status in ["queued", "in_progress"] {
            let pending = json!({"status": status, "output": []});
            assert_eq!(
                parse_response("fallback", &pending).unwrap().finish_reason,
                "incomplete",
                "{status}"
            );
        }

        let unknown = json!({"status": "mystery", "output": []});
        assert_eq!(
            parse_response("fallback", &unknown).unwrap().finish_reason,
            "stop"
        );
        let unknown_tools = json!({
            "status": "mystery",
            "output": [{
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": "{}"
            }]
        });
        assert_eq!(
            parse_response("fallback", &unknown_tools)
                .unwrap()
                .finish_reason,
            "tool_calls"
        );
    }

    #[test]
    fn parse_response_rejects_failed_and_cancelled_statuses() {
        for (status, expected) in [
            ("failed", "failed status"),
            ("cancelled", "cancelled status"),
        ] {
            let payload = json!({"status": status, "error": {"message": "boom"}, "output": []});
            let error = parse_response("fallback", &payload).unwrap_err();
            assert!(
                matches!(&error, ProviderError::InvalidResponse(message) if message.contains(expected)),
                "{status}: {error}"
            );
        }
    }

    #[test]
    fn parse_response_treats_partial_stream_stub_as_cut_answer() {
        let payload = json!({
            "id": crate::stream_recovery::PARTIAL_STREAM_STUB_ID,
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "cut"}]
            }]
        });
        assert_eq!(
            parse_response("fallback", &payload).unwrap().finish_reason,
            "length"
        );

        let capped_stub = json!({
            "id": crate::stream_recovery::PARTIAL_STREAM_STUB_ID,
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": []
        });
        let ending = classify_responses_value_ending(&capped_stub, true, 3);
        assert_eq!(ending.kind(), StreamEndKind::CutAnswer);
        assert!(ending.hit_output_cap());
        assert_eq!(
            parse_response("fallback", &capped_stub)
                .unwrap()
                .finish_reason,
            "length"
        );
    }

    #[tokio::test]
    async fn streaming_terminal_events_use_the_classified_ending() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        for (reason, expected_finish) in [
            (CONTENT_FILTER_REASON, "content_filter"),
            (REASONING_DEADLINE_EXCEEDED, REASONING_DEADLINE_EXCEEDED),
            ("max_output_tokens", "length"),
            ("length", "length"),
        ] {
            let (mut state, mut context) =
                stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
            handle_stream_event(
                &json!({"type": "response.output_text.delta", "delta": "partial text"}),
                &mut state,
                &mut context,
            )
            .await
            .unwrap();
            finish_stream_event(
                &json!({
                    "type": "response.incomplete",
                    "response": {
                        "status": "incomplete",
                        "incomplete_details": {"reason": reason}
                    }
                }),
                &mut state,
                &mut context,
            )
            .unwrap();
            assert_eq!(state.finish_reason, expected_finish, "{reason}");
            assert!(state.incomplete, "{reason}");
            assert!(state.terminal, "{reason}");
        }

        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        finish_stream_event(
            &json!({
                "type": "response.incomplete",
                "response": {"incomplete_details": {"reason": "max_output_tokens"}}
            }),
            &mut state,
            &mut context,
        )
        .unwrap();
        assert_eq!(state.finish_reason, "length");
        assert!(state.incomplete);
    }

    #[tokio::test]
    async fn streaming_cancelled_terminal_status_is_rejected() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        let error = finish_stream_event(
            &json!({
                "type": "response.completed",
                "response": {"status": "cancelled", "output": []}
            }),
            &mut state,
            &mut context,
        )
        .unwrap_err();
        assert!(
            matches!(&error, ProviderError::InvalidResponse(message) if message.contains("cancelled status")),
            "{error}"
        );
    }

    #[test]
    fn parse_response_enforces_max_pending_tool_calls() {
        let make_response = |count: usize| {
            let output = (0..count)
                .map(|index| {
                    json!({
                        "type": "function_call",
                        "call_id": format!("call_{index}"),
                        "name": "lookup",
                        "arguments": "{}"
                    })
                })
                .collect::<Vec<_>>();
            json!({"status": "completed", "output": output})
        };
        let ok = parse_response("test-model", &make_response(MAX_PENDING_TOOL_CALLS)).unwrap();
        assert_eq!(ok.message.tool_calls.len(), MAX_PENDING_TOOL_CALLS);
        let error =
            parse_response("test-model", &make_response(MAX_PENDING_TOOL_CALLS + 1)).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Protocol(message) if message.contains("256 tool calls")),
            "{error}"
        );
    }

    #[test]
    fn parse_response_reads_output_text_only_when_content_yields_no_text() {
        for item in [
            json!({"type": "message", "output_text": "Hello", "content": [
                {"type": "output_text", "text": "Hello"}
            ]}),
            json!({"type": "message", "output_text": "Hello"}),
            json!({"type": "message", "output_text": "Hello", "content": []}),
        ] {
            let value = json!({"status": "completed", "output": [item]});
            assert_eq!(
                parse_response("test-model", &value)
                    .unwrap()
                    .message
                    .content,
                "Hello"
            );
        }
    }

    #[test]
    fn parse_response_preserves_refusal_content_blocks() {
        let value = json!({
            "status": "completed",
            "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": "before "},
                    {"type": "refusal", "refusal": "I cannot help with that."},
                    {"type": "refusal", "text": " Refused again."}
                ]}
            ]
        });
        let response = parse_response("test-model", &value).unwrap();
        assert_eq!(
            response.message.content,
            "before I cannot help with that. Refused again."
        );
    }

    #[test]
    fn parse_response_rejects_empty_tool_call_names_and_synthesizes_ids() {
        let empty_name = json!({
            "status": "completed",
            "output": [
                {"type": "function_call", "call_id": "call_1", "name": "", "arguments": "{}"}
            ]
        });
        let error = parse_response("test-model", &empty_name).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Protocol(message) if message.contains("name") && message.contains("empty")),
            "{error}"
        );

        let missing_id = json!({
            "status": "completed",
            "output": [
                {"type": "function_call", "name": "lookup", "arguments": "{}"}
            ]
        });
        let response = parse_response("test-model", &missing_id).unwrap();
        assert_eq!(response.message.tool_calls.len(), 1);
        assert_eq!(response.message.tool_calls[0].id, "call_0");
        assert_ne!(response.message.tool_calls[0].id, "");
    }

    #[test]
    fn finish_tool_calls_rejects_empty_names_and_synthesizes_ids() {
        let mut pending = BTreeMap::new();
        pending.insert(
            0_usize,
            PendingToolCall {
                id: "call_1".to_owned(),
                name: String::new(),
                arguments: "{}".to_owned(),
            },
        );
        let error = finish_tool_calls(pending, false).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Protocol(message) if message.contains("name") && message.contains("empty")),
            "{error}"
        );

        let mut pending = BTreeMap::new();
        pending.insert(
            7_usize,
            PendingToolCall {
                id: String::new(),
                name: "lookup".to_owned(),
                arguments: "{}".to_owned(),
            },
        );
        let calls = finish_tool_calls(pending, false).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_7");
        assert_eq!(calls[0].name, "lookup");
    }

    #[test]
    fn parse_response_rejects_malformed_tool_call_arguments() {
        let response_with = |arguments: Value| {
            json!({
                "status": "completed",
                "output": [
                    {"type": "function_call", "call_id": "call_1", "name": "lookup",
                     "arguments": arguments}
                ]
            })
        };
        for arguments in [json!("{\"q\":"), json!("[1, 2]")] {
            let error = parse_response("test-model", &response_with(arguments)).unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains("JSON object")),
                "{error}"
            );
        }
        for (arguments, expected) in [
            (json!("{\"q\":\"rust\"}"), json!({"q": "rust"})),
            (json!({"q": "rust"}), json!({"q": "rust"})),
            (json!(""), json!({})),
        ] {
            assert_eq!(
                parse_response("test-model", &response_with(arguments))
                    .unwrap()
                    .message
                    .tool_calls[0]
                    .arguments,
                expected
            );
        }
    }

    #[tokio::test]
    async fn streaming_deltas_and_tool_calls_assemble_until_completed() {
        let body = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hel\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"lo\"}\n\n",
            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"plan\"}\n\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"item_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"\"}}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"item_1\",\"output_index\":0,\"delta\":\"{\\\"q\\\":\"}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"item_1\",\"output_index\":0,\"delta\":\"\\\"rust\\\"}\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"response-model\",\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":7,\"output_tokens\":3}}}\n\n"
        );
        let provider = provider(&spawn_server(body).await);
        let (sender, mut receiver) = tokio::sync::mpsc::channel(32);
        let response = provider
            .complete(&request(true), Some(sender))
            .await
            .unwrap();
        assert_eq!(response.message.content, "Hello");
        assert_eq!(response.message.reasoning.as_deref(), Some("plan"));
        assert_eq!(response.message.tool_calls.len(), 1);
        assert_eq!(response.message.tool_calls[0].id, "call_1");
        assert_eq!(response.message.tool_calls[0].name, "lookup");
        assert_eq!(
            response.message.tool_calls[0].arguments,
            json!({"q": "rust"})
        );
        assert_eq!(response.usage.input_tokens, 7);
        assert_eq!(response.usage.output_tokens, 3);
        assert_eq!(response.model, "response-model");

        let mut text = String::new();
        let mut reasoning = String::new();
        let mut arguments = String::new();
        let mut saw_done = false;
        while let Ok(chunk) = receiver.try_recv() {
            match chunk {
                StreamChunk::TextDelta(delta) => text.push_str(&delta),
                StreamChunk::ReasoningDelta(delta) => reasoning.push_str(&delta),
                StreamChunk::ToolCallDelta {
                    arguments_delta, ..
                } => arguments.push_str(&arguments_delta),
                StreamChunk::Done { .. } => saw_done = true,
                StreamChunk::Usage(_) => {}
            }
        }
        assert_eq!(text, "Hello");
        assert_eq!(reasoning, "plan");
        assert_eq!(arguments, "{\"q\":\"rust\"}");
        assert!(saw_done);
    }

    fn test_response<S>(stream: S) -> reqwest::Response
    where
        S: futures_util::Stream<Item = Result<Vec<u8>, std::convert::Infallible>> + Send + 'static,
    {
        axum::http::Response::new(reqwest::Body::wrap_stream(stream)).into()
    }

    #[test]
    fn raw_sse_byte_budget_is_cumulative_and_fail_closed() {
        assert_eq!(MAX_SSE_RAW_BYTES, 64 * 1024 * 1024);
        let mut received = 0_usize;
        charge_sse_raw_bytes(&mut received, 3, 8).unwrap();
        assert_eq!(received, 3);
        charge_sse_raw_bytes(&mut received, 5, 8).unwrap();
        assert_eq!(received, 8);

        let error = charge_sse_raw_bytes(&mut received, 1, 8).unwrap_err();
        assert_eq!(received, 8);
        assert!(
            matches!(&error, ProviderError::Protocol(message) if message.contains("raw size")),
            "{error}"
        );

        let mut near_overflow = usize::MAX;
        assert!(charge_sse_raw_bytes(&mut near_overflow, 1, MAX_SSE_RAW_BYTES).is_err());
    }

    #[tokio::test]
    async fn chunked_sse_stream_frames_partial_lines_across_many_small_chunks() {
        const EVENTS: usize = 4_096;
        let mut body = String::new();
        for _ in 0..EVENTS {
            body.push_str("data: {\"type\":\"response.output_text.delta\",\"delta\":\"x\"}\n\n");
        }
        body.push_str(
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n",
        );
        let chunks = body
            .as_bytes()
            .chunks(17)
            .map(|chunk| Ok::<Vec<u8>, std::convert::Infallible>(chunk.to_vec()))
            .collect::<Vec<_>>();
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let response = parse_stream_with_limits(
            "test-model",
            test_response(futures_util::stream::iter(chunks)),
            None,
            None,
            &timing,
            &AtomicBool::new(false),
            Duration::from_secs(10),
            EVENTS.saturating_mul(2).saturating_add(10),
        )
        .await
        .unwrap();
        assert_eq!(response.message.content.len(), EVENTS);
        assert!(response.message.content.bytes().all(|byte| byte == b'x'));
    }

    #[tokio::test]
    async fn stream_rejects_keepalive_and_empty_line_flood() {
        let body = ": keepalive\n\n".repeat(3).into_bytes();
        let response = test_response(futures_util::stream::iter([Ok::<
            Vec<u8>,
            std::convert::Infallible,
        >(body)]));
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let error = parse_stream_with_limits(
            "test-model",
            response,
            None,
            None,
            &timing,
            &AtomicBool::new(false),
            Duration::from_secs(5),
            4,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&error, ProviderError::Protocol(message) if message.as_str()
                == "provider SSE stream exceeded maximum line limit"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn stream_rejects_keepalive_drips_at_total_deadline() {
        let stream = futures_util::stream::unfold((), |()| async {
            tokio::time::sleep(Duration::from_millis(5)).await;
            Some((
                Ok::<Vec<u8>, std::convert::Infallible>(b": keepalive\n\n".to_vec()),
                (),
            ))
        });
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let error = parse_stream_with_limits(
            "test-model",
            test_response(stream),
            None,
            None,
            &timing,
            &AtomicBool::new(false),
            Duration::from_millis(50),
            usize::MAX,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(message) if message.as_str()
                == "provider stream exceeded maximum total duration"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn dropped_receiver_stops_upstream_consumption() {
        let chunks = Arc::new([
            b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"first\"}\n\n".to_vec(),
            b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"second\"}\n\n".to_vec(),
            b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"third\"}\n\n".to_vec(),
        ]);
        let release_second = Arc::new(tokio::sync::Notify::new());
        let poll_count = Arc::new(AtomicUsize::new(0));
        let stream = futures_util::stream::unfold(0_usize, {
            let chunks = Arc::clone(&chunks);
            let release_second = Arc::clone(&release_second);
            let poll_count = Arc::clone(&poll_count);
            move |index| {
                let chunks = Arc::clone(&chunks);
                let release_second = Arc::clone(&release_second);
                let poll_count = Arc::clone(&poll_count);
                async move {
                    if index >= chunks.len() {
                        return None;
                    }
                    if index == 1 {
                        release_second.notified().await;
                    }
                    poll_count.fetch_add(1, Ordering::SeqCst);
                    Some((
                        Ok::<Vec<u8>, std::convert::Infallible>(chunks[index].clone()),
                        index + 1,
                    ))
                }
            }
        });
        let (sender, mut receiver) = tokio::sync::mpsc::channel(8);
        let task = tokio::spawn(async move {
            let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
            parse_stream_with_limits(
                "test-model",
                test_response(stream),
                Some(sender),
                None,
                &timing,
                &AtomicBool::new(false),
                Duration::from_secs(5),
                100,
            )
            .await
        });
        let first = receiver.recv().await.unwrap();
        assert_eq!(first, StreamChunk::TextDelta("first".to_owned()));
        drop(receiver);
        release_second.notify_one();
        let result = tokio::time::timeout(Duration::from_millis(90), task)
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(&result, Err(ProviderError::Cancelled(message)) if message.as_str()
                == "provider stream receiver closed"),
            "{result:?}"
        );
        assert_eq!(poll_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn streaming_rejects_abrupt_eof_without_terminal_event() {
        let body = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"truncated\"}\n\n";
        let provider = provider(&spawn_server(body).await);
        let (sender, _receiver) = tokio::sync::mpsc::channel(8);
        let error = provider
            .complete(&request(true), Some(sender))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, hermes_core::HermesError::Protocol(message) if message.contains(
                "provider SSE stream ended unexpectedly before terminal event"
            )),
            "{error}"
        );
    }

    #[tokio::test]
    async fn streaming_caps_item_indices_and_charges_budget_before_insert() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        for index in 0..MAX_PENDING_TOOL_CALLS {
            // Two distinct item IDs land on one slot: the event-level ID and
            // the item ID, both previously unseen.
            let event = json!({
                "type": "response.output_item.added",
                "output_index": index,
                "item_id": format!("event_item_{index}"),
                "item": {
                    "type": "function_call",
                    "id": format!("item_{index}"),
                    "name": format!("tool_{index}"),
                    "arguments": "{}"
                }
            });
            handle_stream_event(&event, &mut state, &mut context)
                .await
                .unwrap();
        }
        assert_eq!(state.item_indices.len(), MAX_ITEM_INDEX_ENTRIES);
        assert_eq!(state.pending.len(), MAX_PENDING_TOOL_CALLS);
        let overflow = json!({
            "type": "response.output_item.added",
            "output_index": MAX_PENDING_TOOL_CALLS,
            "item_id": "event_item_overflow",
            "item": {
                "type": "function_call",
                "id": "item_overflow",
                "name": "overflow",
                "arguments": "{}"
            }
        });
        let error = handle_stream_event(&overflow, &mut state, &mut context)
            .await
            .unwrap_err();
        assert!(matches!(error, ProviderError::Protocol(_)), "{error}");
        assert_eq!(state.item_indices.len(), MAX_ITEM_INDEX_ENTRIES);

        let (mut full_state, mut full_context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        for index in 0..MAX_PENDING_TOOL_CALLS {
            let event = json!({
                "type": "response.function_call_arguments.delta",
                "item_id": format!("call_{index}"),
                "delta": ""
            });
            handle_stream_event(&event, &mut full_state, &mut full_context)
                .await
                .unwrap();
        }
        let extra = json!({
            "type": "response.function_call_arguments.delta",
            "item_id": "call_too_many",
            "delta": ""
        });
        assert!(
            handle_stream_event(&extra, &mut full_state, &mut full_context)
                .await
                .is_err()
        );
        assert!(!full_state.item_indices.contains_key("call_too_many"));

        let (mut tight_state, mut tight_context) = stream_state_and_context(&timing, &emitted, 8);
        let huge_id = json!({
            "type": "response.function_call_arguments.delta",
            "item_id": "item_exceeding_budget",
            "delta": ""
        });
        let budget_err = handle_stream_event(&huge_id, &mut tight_state, &mut tight_context)
            .await
            .unwrap_err();
        assert!(
            matches!(budget_err, ProviderError::Protocol(_)),
            "{budget_err}"
        );
        assert_eq!(tight_state.item_indices.len(), 0);
    }

    #[tokio::test]
    async fn streaming_handles_out_of_order_tool_delta_and_usize_max_output_index() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        let events = [
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "late_item",
                "delta": "{\"q\":"
            }),
            json!({
                "type": "response.output_item.added",
                "output_index": usize::MAX,
                "item": {
                    "type": "function_call",
                    "id": "max_item",
                    "call_id": "call_max",
                    "name": "ping",
                    "arguments": "{}"
                }
            }),
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "late_item",
                    "call_id": "call_late",
                    "name": "lookup",
                    "arguments": ""
                }
            }),
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "late_item",
                "output_index": 0,
                "delta": "\"rust\"}"
            }),
            json!({
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "id": "anon_item",
                    "call_id": "call_anon",
                    "name": "status",
                    "arguments": "{\"ok\":true}"
                }
            }),
            json!({
                "type": "response.completed",
                "response": {"status": "completed", "output": []}
            }),
        ];
        for event in &events {
            handle_stream_event(event, &mut state, &mut context)
                .await
                .unwrap();
        }
        let response = finish_stream(state, None).await.unwrap();
        assert_eq!(response.finish_reason, "tool_calls");
        assert_eq!(response.message.tool_calls.len(), 3);
        assert_eq!(response.message.tool_calls[0].id, "call_late");
        assert_eq!(
            response.message.tool_calls[0].arguments,
            json!({"q": "rust"})
        );
        assert_eq!(response.message.tool_calls[1].id, "call_max");
        assert_eq!(response.message.tool_calls[2].id, "call_anon");
    }

    #[tokio::test]
    async fn streaming_distinct_item_ids_sharing_output_index_keep_distinct_slots() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        let events = [
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "item_1",
                    "call_id": "call_1",
                    "name": "first",
                    "arguments": "{\"a\":1}"
                }
            }),
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "item_2",
                    "call_id": "call_2",
                    "name": "second",
                    "arguments": "{\"b\":2}"
                }
            }),
            json!({
                "type": "response.completed",
                "response": {"status": "completed", "output": []}
            }),
        ];
        for event in &events {
            handle_stream_event(event, &mut state, &mut context)
                .await
                .unwrap();
        }
        assert_eq!(state.pending.len(), 2);
        assert_ne!(
            state.item_indices.get("item_1"),
            state.item_indices.get("item_2")
        );
        let response = finish_stream(state, None).await.unwrap();
        assert_eq!(response.message.tool_calls.len(), 2);
        assert_eq!(response.message.tool_calls[0].id, "call_1");
        assert_eq!(response.message.tool_calls[0].arguments, json!({"a": 1}));
        assert_eq!(response.message.tool_calls[1].id, "call_2");
        assert_eq!(response.message.tool_calls[1].arguments, json!({"b": 2}));
    }

    #[tokio::test]
    async fn terminal_snapshot_is_charged_against_stream_budget() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);

        // Snapshots that never streamed are charged in full: once for text,
        // once for tool call id, name, and arguments bytes.
        for (max_budget_bytes, snapshot) in [
            (
                8_usize,
                json!({
                    "type": "response.completed",
                    "response": {"status": "completed", "output": [
                        {"type": "message", "content": [
                            {"type": "output_text", "text": "0123456789abcdef"}
                        ]}
                    ]}
                }),
            ),
            (
                4_usize,
                json!({
                    "type": "response.completed",
                    "response": {"status": "completed", "output": [
                        {"type": "function_call", "call_id": "call_1", "name": "lookup",
                         "arguments": "{\"query\":\"value\"}"}
                    ]}
                }),
            ),
        ] {
            let (mut state, mut context) =
                stream_state_and_context(&timing, &emitted, max_budget_bytes);
            let error = finish_stream_event(&snapshot, &mut state, &mut context).unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains("exceeded maximum size")),
                "{error}"
            );
        }

        // Text already charged through streamed deltas is not charged again.
        let (mut state, mut context) = stream_state_and_context(&timing, &emitted, 8);
        for delta in ["0123", "4567"] {
            handle_stream_event(
                &json!({"type": "response.output_text.delta", "delta": delta}),
                &mut state,
                &mut context,
            )
            .await
            .unwrap();
        }
        let terminal = json!({
            "type": "response.completed",
            "response": {"status": "completed", "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": "01234567"}
                ]}
            ]}
        });
        finish_stream_event(&terminal, &mut state, &mut context).unwrap();
        assert!(state.terminal);
    }

    #[tokio::test]
    async fn declared_event_resets_on_empty_lines_and_rejects_oversized_names() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        let mut declared_event = None;

        // An event: line aborted by an empty line must not leak into the next
        // type-less data event.
        feed_lines(
            &[
                "event: response.output_text.delta",
                "",
                "data: {\"delta\":\"Hello\"}",
            ],
            &mut declared_event,
            &mut state,
            &mut context,
        )
        .await
        .unwrap();
        assert_eq!(state.content, "");

        // A declared event still applies to the following data event.
        feed_lines(
            &[
                "event: response.output_text.delta",
                "data: {\"delta\":\"Hi\"}",
            ],
            &mut declared_event,
            &mut state,
            &mut context,
        )
        .await
        .unwrap();
        assert_eq!(state.content, "Hi");

        // An overly long event name is cleared instead of buffered.
        let oversized = format!("event: {}", "x".repeat(MAX_EVENT_NAME_BYTES + 1));
        feed_lines(
            &[oversized.as_str(), "data: {\"delta\":\"X\"}"],
            &mut declared_event,
            &mut state,
            &mut context,
        )
        .await
        .unwrap();
        assert_eq!(declared_event, None);
        assert_eq!(state.content, "Hi");
    }

    #[tokio::test]
    async fn declared_event_clears_on_empty_data_and_done() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        let mut declared_event = None;

        for terminator in ["data:", "data: [DONE]"] {
            feed_lines(
                &["event: response.output_text.delta", terminator],
                &mut declared_event,
                &mut state,
                &mut context,
            )
            .await
            .unwrap();
            assert_eq!(declared_event, None, "{terminator}");

            feed_lines(
                &["data: {\"delta\":\"leaked\"}"],
                &mut declared_event,
                &mut state,
                &mut context,
            )
            .await
            .unwrap();
            assert_eq!(state.content, "", "{terminator}");
        }
    }

    #[tokio::test]
    async fn emitting_stream_chunks_marks_the_attempt_as_having_emitted() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (sender, mut receiver) = tokio::sync::mpsc::channel(8);
        let mut state = ResponsesStreamState::new("test-model");
        let mut context = StreamContext {
            sender: Some(&sender),
            credential: None,
            timing: &timing,
            budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
            emitted_any_chunk: &emitted,
        };
        handle_stream_event(
            &json!({"type": "response.output_text.delta", "delta": "Hi"}),
            &mut state,
            &mut context,
        )
        .await
        .unwrap();
        assert_eq!(
            receiver.try_recv().unwrap(),
            StreamChunk::TextDelta("Hi".to_owned())
        );
        assert!(emitted.load(Ordering::SeqCst));

        // Without a live sender nothing is emitted, so the attempt stays retryable.
        let silent = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &silent, MAX_SSE_ACCUMULATED_BYTES);
        handle_stream_event(
            &json!({"type": "response.output_text.delta", "delta": "Hi"}),
            &mut state,
            &mut context,
        )
        .await
        .unwrap();
        assert!(!silent.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn streaming_incomplete_drops_partial_tool_calls() {
        let body = concat!(
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"item_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"\"}}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"item_1\",\"output_index\":0,\"delta\":\"{\\\"q\\\":\"}\n\n",
            "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"partial\"}]},{\"type\":\"function_call\",\"call_id\":\"call_truncated\",\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\\\"\"}]}}\n\n"
        );
        let provider = provider(&spawn_server(body).await);
        let (sender, mut receiver) = tokio::sync::mpsc::channel(32);
        let response = provider
            .complete(&request(true), Some(sender))
            .await
            .unwrap();
        assert_eq!(response.message.content, "partial");
        assert_eq!(response.message.tool_calls.len(), 0);
        assert_eq!(response.finish_reason, "length");

        let mut done_finish_reason = String::new();
        while let Ok(chunk) = receiver.try_recv() {
            if let StreamChunk::Done { finish_reason } = chunk {
                done_finish_reason = finish_reason;
            }
        }
        assert_eq!(done_finish_reason, "length");
    }

    #[tokio::test]
    async fn incomplete_finish_stream_clears_terminal_message_tool_calls() {
        let mut state = ResponsesStreamState::new("test-model");
        state.incomplete = true;
        state.terminal_message = Some(Message::assistant(
            "partial",
            None,
            vec![ToolCall {
                id: "call_1".to_owned(),
                name: "lookup".to_owned(),
                arguments: json!({"q": "rust"}),
            }],
        ));
        let response = finish_stream(state, None).await.unwrap();
        assert_eq!(
            response.message.tool_calls,
            Vec::<hermes_core::ToolCall>::new()
        );
        assert_eq!(response.message.content, "partial");
        assert_eq!(response.finish_reason, "stop");
    }

    #[tokio::test]
    async fn streaming_completed_uses_terminal_arguments_when_no_deltas_arrived() {
        // The terminal snapshot is authoritative when no argument deltas arrived.
        let body = concat!(
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"item_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"\"}}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\\\"rust\\\"}\"}]}}\n\n"
        );
        let provider = provider(&spawn_server(body).await);
        let response = provider.complete(&request(true), None).await.unwrap();
        assert_eq!(response.message.tool_calls.len(), 1);
        assert_eq!(response.message.tool_calls[0].id, "call_1");
        assert_eq!(response.message.tool_calls[0].name, "lookup");
        assert_eq!(
            response.message.tool_calls[0].arguments,
            json!({"q": "rust"})
        );
        assert_eq!(response.finish_reason, "tool_calls");
    }

    #[tokio::test]
    async fn streaming_completed_tool_call_requires_json_object_arguments() {
        let body = concat!(
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"item_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"\"}}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"item_1\",\"output_index\":0,\"delta\":\"not-json\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n"
        );
        let provider = provider(&spawn_server(body).await);
        let error = provider.complete(&request(true), None).await.unwrap_err();
        assert!(
            matches!(&error, hermes_core::HermesError::Protocol(message) if message.contains("JSON object")),
            "{error}"
        );
    }

    #[tokio::test]
    async fn streaming_finish_reason_never_claims_tool_calls_without_real_entries() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        let events = [
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "ghost_item",
                "delta": ""
            }),
            json!({
                "type": "response.completed",
                "response": {"status": "completed", "output": []}
            }),
        ];
        for event in &events {
            handle_stream_event(event, &mut state, &mut context)
                .await
                .unwrap();
        }
        assert_eq!(state.pending.len(), 1);
        let response = finish_stream(state, None).await.unwrap();
        assert_eq!(response.message.tool_calls.len(), 0);
        assert_eq!(response.finish_reason, "stop");
    }

    #[tokio::test]
    async fn complete_uses_request_stream_flag_and_rejects_failed_terminal_status() {
        let json_body = r#"{"model":"resp-json","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"plain"}]}]}"#;
        let provider_json = provider(&spawn_server(json_body).await);
        let (sender, mut receiver) = tokio::sync::mpsc::channel(4);
        let response = provider_json
            .complete(&request(false), Some(sender))
            .await
            .unwrap();
        assert_eq!(response.message.content, "plain");
        assert!(receiver.try_recv().is_err());

        let failed_sse = "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"failed\",\"error\":{\"message\":\"boom\"}}}\n\n";
        let provider_failed = provider(&spawn_server(failed_sse).await);
        let error = provider_failed
            .complete(&request(true), None)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, hermes_core::HermesError::Provider(msg) if msg.contains("boom")),
            "{error}"
        );

        let trailing_garbage = concat!(
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"done\"}]}]}}\n",
            "data: {not-valid-json\n"
        );
        let provider_done = provider(&spawn_server(trailing_garbage).await);
        let done = provider_done.complete(&request(true), None).await.unwrap();
        assert_eq!(done.message.content, "done");
    }

    #[tokio::test]
    async fn static_pool_rotates_after_401_and_skips_dead_keys() {
        const FIRST_KEY: &str = "key-1";
        const SECOND_KEY: &str = "key-2";

        let (server, base_url) = mock_responses(vec![
            StatusCode::UNAUTHORIZED,
            StatusCode::OK,
            StatusCode::UNAUTHORIZED,
        ])
        .await;
        let provider = pool_provider(&base_url, &[FIRST_KEY, SECOND_KEY]);

        // The first 401 rotates to the sibling key within the same request.
        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
        assert_eq!(provider.pool.dead_count(), 1);
        assert!(
            provider
                .pool
                .last_auth_error_of(0)
                .unwrap()
                .relogin_required
        );
        assert_eq!(
            provider.pool.state_of(1, Instant::now()),
            Some(CredentialState::Active)
        );

        // The next request selects the second key, which is then rejected.
        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(provider.pool.dead_count(), 2);
        assert!(
            provider
                .pool
                .last_auth_error_of(1)
                .unwrap()
                .relogin_required
        );
        assert!(provider.pool.summary().relogin_required);

        let error = chat(&provider).await.unwrap_err();
        assert!(
            matches!(&error, ProviderError::Auth(message) if message.contains("re-login")),
            "{error}"
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 3);
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys.len(), 3);
        assert_eq!(keys[0], format!("Bearer {FIRST_KEY}"));
        assert_eq!(keys[1], format!("Bearer {SECOND_KEY}"));
        assert_eq!(keys[2], format!("Bearer {SECOND_KEY}"));
    }

    #[tokio::test]
    async fn forbidden_static_credential_rotates_without_poisoning_the_pool() {
        const FIRST_KEY: &str = "key-1";
        const SECOND_KEY: &str = "key-2";

        let (server, base_url) =
            mock_responses(vec![StatusCode::FORBIDDEN, StatusCode::OK, StatusCode::OK]).await;
        let provider = pool_provider(&base_url, &[FIRST_KEY, SECOND_KEY]);

        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
        assert_eq!(provider.pool.dead_count(), 0);
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 0);
        assert_eq!(summary.active, 2);

        // The next request selects the first key again: the 403 only excluded
        // it for the request that received it.
        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
        assert_eq!(provider.pool.dead_count(), 0);

        let keys = server.keys.lock().unwrap();
        assert_eq!(keys.len(), 3);
        assert_eq!(keys[0], format!("Bearer {FIRST_KEY}"));
        assert_eq!(keys[1], format!("Bearer {SECOND_KEY}"));
        assert_eq!(keys[2], format!("Bearer {FIRST_KEY}"));
    }

    #[tokio::test]
    async fn forbidden_errors_do_not_leak_pooled_credentials() {
        const FIRST_KEY: &str = "key-1";
        const SECOND_KEY: &str = "key-2";

        let (server, base_url) =
            mock_responses(vec![StatusCode::FORBIDDEN, StatusCode::FORBIDDEN]).await;
        let provider = pool_provider(&base_url, &[FIRST_KEY, SECOND_KEY]);

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        let rendered = error.to_string();
        assert!(!rendered.contains(FIRST_KEY), "{rendered}");
        assert!(!rendered.contains(SECOND_KEY), "{rendered}");
        assert_eq!(provider.pool.dead_count(), 0);
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn reloadable_pool_keeps_rejected_key_selectable() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("openai-responses-key");
        std::fs::write(&path, "key-1").unwrap();
        let (server, base_url) = mock_responses(vec![StatusCode::UNAUTHORIZED]).await;
        let provider = pool_provider(&base_url, &["key-1"]).with_credential_reload(Arc::new(
            FileCredentialReload::new(&path, "OPENAI_API_KEY").unwrap(),
        ));

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(provider.pool.dead_count(), 0);
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(CredentialState::Exhausted)
        );
        assert!(provider.pool.has_non_dead());
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn reloadable_pool_keeps_fresh_rejected_key_alive() {
        let (server, base_url) =
            mock_responses(vec![StatusCode::UNAUTHORIZED, StatusCode::UNAUTHORIZED]).await;
        let provider = pool_provider(&base_url, &["key-1", "key-2"])
            .with_credential_reload(Arc::new(RotatedCredential));

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(provider.pool.dead_count(), 0);
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(CredentialState::Exhausted)
        );
        assert_eq!(
            provider.pool.state_of(1, Instant::now()),
            Some(CredentialState::Exhausted)
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0], "Bearer key-1");
        assert_eq!(keys[1], "Bearer key-2");
    }

    #[tokio::test]
    async fn non_auth_terminal_status_keeps_static_key_alive() {
        let (server, base_url) = mock_responses(vec![StatusCode::BAD_REQUEST]).await;
        let provider = pool_provider(&base_url, &["key-1"]);

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Http(_)), "{error}");
        assert_eq!(provider.pool.dead_count(), 0);
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(CredentialState::Active)
        );
        assert!(provider.pool.last_auth_error_of(0).is_none());
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn responses_provider_reports_http_observer_events() {
        let (_server, base_url) = mock_responses(vec![StatusCode::OK]).await;
        let events: Arc<Mutex<Vec<crate::llm_http_response::LlmHttpResponseEvent>>> =
            Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&events);
        let provider = pool_provider(&base_url, &["key-1"]).with_llm_http_response_observer(
            LlmHttpResponseObserver::new(move |event| {
                recorded.lock().unwrap().push(event.clone());
            }),
        );

        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 1, "{events:?}");
        assert_eq!(events[0].provider, "openai-responses-test");
        assert_eq!(events[0].model, "test-model");
        assert_eq!(events[0].status_code, 200);
    }

    #[test]
    fn retry_after_is_capped_and_wall_clock_ceiling_fails_closed() {
        let retry = RetryConfig {
            max_retries: 3,
            base_delay_ms: 100,
            max_delay_ms: 1_000,
        };
        assert!(bounded_retry_delay(&retry, None, 0) >= Duration::from_millis(100));
        assert_eq!(
            bounded_retry_delay(&retry, Some(Duration::from_secs(5)), 0),
            Duration::from_secs(5)
        );
        assert_eq!(
            bounded_retry_delay(&retry, Some(Duration::from_secs(600)), 0),
            LIVE_RETRY_WAIT_CAP
        );
        assert!(!retry_window_allows(MAX_RETRY_WALL_CLOCK, Duration::ZERO));
        assert!(!retry_window_allows(
            MAX_RETRY_WALL_CLOCK.saturating_sub(Duration::from_secs(1)),
            Duration::from_secs(2)
        ));
    }

    #[test]
    fn terminal_event_usage_reads_the_event_when_the_snapshot_is_empty() {
        let event = json!({
            "type": "response.completed",
            "usage": {"input_tokens": 7, "output_tokens": 3},
            "response": {
                "status": "completed",
                "output": [],
                "usage": {}
            }
        });
        let response = event.get("response").unwrap();
        let usage = terminal_event_usage(&event, parse_usage(response.get("usage")));
        assert_eq!(usage.input_tokens, 7);
        assert_eq!(usage.output_tokens, 3);

        let counted = json!({
            "type": "response.completed",
            "usage": {"input_tokens": 99, "output_tokens": 99},
            "response": {
                "status": "completed",
                "output": [],
                "usage": {"input_tokens": 11, "output_tokens": 5}
            }
        });
        let response = counted.get("response").unwrap();
        let usage = terminal_event_usage(&counted, parse_usage(response.get("usage")));
        assert_eq!(usage.input_tokens, 11);
        assert_eq!(usage.output_tokens, 5);
    }

    #[test]
    fn responses_body_carries_the_quality_floor_and_endpoint_aware_model() {
        let mut req = request(false);
        req.model = "ollama/qwen3-coder".to_owned();
        let body =
            request_body_with_options(&req, Some("http://127.0.0.1:11434/v1/responses"), Some(0.0))
                .unwrap();
        assert_eq!(body["model"], "qwen3-coder");
        assert_eq!(
            body[crate::catalog::OPENROUTER_MIN_CODING_SCORE_FIELD]
                .as_f64()
                .map(f64::to_bits),
            Some(0.0_f64.to_bits())
        );
        let relay = request_body_with_options(
            &req,
            Some("https://relay.example.invalid/v1/responses"),
            None,
        )
        .unwrap();
        assert_eq!(relay["model"], "ollama/qwen3-coder");
        assert!(
            relay
                .get(crate::catalog::OPENROUTER_MIN_CODING_SCORE_FIELD)
                .is_none()
        );
        req.extra_body.insert(
            crate::catalog::OPENROUTER_MIN_CODING_SCORE_FIELD.to_owned(),
            json!(0.5),
        );
        let from_options =
            request_body_with_options(&req, Some("https://openrouter.ai/api/v1/responses"), None)
                .unwrap();
        assert_eq!(
            from_options[crate::catalog::OPENROUTER_MIN_CODING_SCORE_FIELD]
                .as_f64()
                .map(f64::to_bits),
            Some(0.5_f64.to_bits())
        );
    }

    #[test]
    fn configured_sdk_headers_replace_responses_defaults() {
        let mut built_in = BTreeMap::new();
        let _ = built_in.insert("X-Api-Key".to_owned(), "sdk-key".to_owned());
        let _ = built_in.insert("User-Agent".to_owned(), "sdk-agent".to_owned());
        let mut configured = BTreeMap::new();
        let _ = configured.insert("x-api-key".to_owned(), "configured-key".to_owned());
        let _ = configured.insert("user-agent".to_owned(), "configured-agent".to_owned());
        let merged = merge_header_layers(&[&built_in, &configured]);
        assert_eq!(
            merged.get("X-Api-Key").map(String::as_str),
            Some("configured-key")
        );
        assert_eq!(
            merged.get("User-Agent").map(String::as_str),
            Some("configured-agent")
        );
        assert_eq!(merged.len(), 2);
    }

    #[test]
    fn responses_request_carries_exactly_one_content_type_header() {
        let mut built_in = BTreeMap::new();
        let _ = built_in.insert("Content-Type".to_owned(), "application/json".to_owned());
        let configured = BTreeMap::new();
        let headers = crate::catalog::validated_header_layers(&[&built_in, &configured])
            .expect("valid headers");
        let request = json_request_with_headers(
            &reqwest::Client::new(),
            reqwest::Url::parse("https://api.example.invalid/v1/responses")
                .expect("valid request URL"),
            &headers,
            &json!({"model": "test-model"}),
        )
        .build()
        .expect("request builds");
        assert_eq!(
            request
                .headers()
                .get_all(reqwest::header::CONTENT_TYPE)
                .iter()
                .count(),
            1
        );
    }
}
