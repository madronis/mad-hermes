//! OpenAI-compatible Chat Completions transport.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::replay_ids::{
    ReplayMessage, ReplayToolCall, coalesce_tool_call_id, reconcile_chat_tool_ids,
};
use hermes_core::{HermesError, HermesResult, Message, Role, TokenUsage, ToolCall};
use reqwest::{Client, StatusCode};
use serde_json::{Map, Value, json};
use tokio::sync::watch;
use url::Url;

use crate::catalog::{
    apply_openrouter_min_coding_score, resolve_openrouter_min_coding_score, strip_ollama_prefix,
    validated_header_layers,
};
use crate::credential_reload::{
    CredentialReload, ensure_not_cancelled, reload_rotated_credential, sleep_or_cancel,
};
use crate::diagnostics::{ApiAttemptTiming, FirstOutputKind, is_refusal_finish};
use crate::failure::{credential_was_judged, is_cdn_error_page, should_fast_retry_cdn_error};
use crate::fast_mode::resolve_service_tier_eligibility;
use crate::llm_http_response::{LlmHttpResponseObserver, notify_llm_http_response};
use crate::pool::{
    CredentialPool, LIVE_RETRY_WAIT_CAP, RetryConfig, compute_backoff, is_retryable_status,
    retry_after_delay,
};
use crate::prompt_caching::{
    CacheControlOptions, CacheRoute, apply_anthropic_cache_control, is_one_shot_request,
};
use crate::reasoning::{
    coerce_content_text, has_kept_tool_call, is_gpt6_family, merge_reasoning_text,
    recovered_refusal, strip_refusal_copy, typed_block_reasoning, typed_fragment_reasoning,
};
use crate::types::{
    ChatRequest, ChatResponse, ChunkSender, CompletionMetadata, LlmProvider, ProviderCompletion,
    ProviderError, StreamChunk, ToolChoice, normalized_reasoning_effort,
};
use crate::{
    MAX_PENDING_TOOL_CALLS, MAX_SSE_ACCUMULATED_BYTES, MAX_SSE_BUFFER_BYTES,
    MAX_SSE_EVENT_ERROR_CHARS, MAX_SSE_LINES_PER_STREAM, PROVIDER_STREAM_IDLE_TIMEOUT,
    PROVIDER_STREAM_MAX_DURATION, StreamBudget, build_hardened_client,
    build_hardened_streaming_client, charge_sse_line, exhausted_pool_error,
    next_sse_chunk_with_limits, protocol_error, read_bounded_json, read_error_body,
    resolve_and_pin_provider_client, scrub_and_truncate, send_request_with_timeout,
    send_stream_chunk, transport_error, validate_provider_base_url,
};

/// Hard cap on HTTP sends, including credential rotations and live reloads.
const MAX_TOTAL_REQUEST_ATTEMPTS: usize = 8;
/// Hard wall-clock window in which retries are allowed after the first attempt.
const MAX_RETRY_WALL_CLOCK: Duration = Duration::from_secs(120);
/// Short cooldown applied to a rejected credential while live reload may heal it.
const AUTH_REJECTION_COOLDOWN: Duration = Duration::from_secs(30);

/// A provider for OpenAI and APIs implementing OpenAI Chat Completions.
#[derive(Debug, Clone)]
pub struct OpenAiCompatibleProvider {
    name: String,
    endpoint: String,
    allow_private: bool,
    client: Client,
    streaming_client: Client,
    pool: Arc<CredentialPool>,
    retry: RetryConfig,
    credential_reload: Option<Arc<dyn CredentialReload>>,
    http_response_observer: Option<LlmHttpResponseObserver>,
    service_tier_base_url: Option<String>,
    /// Prompt-cache family this route reaches.
    ///
    /// An explicit OpenRouter or Nous Portal slug names the family even when
    /// the configured `base_url` is a gateway or local proxy, so Claude-family
    /// prompts keep their cache breakpoints there.
    cache_route: CacheRoute,
    /// Configured headers merged over the transport's own defaults.
    extra_headers: BTreeMap<String, String>,
    /// OpenRouter quality floor carried as a request option.
    openrouter_min_coding_score: Option<f64>,
}

/// HTTP failure plus the response metadata needed by the per-turn CDN retry.
struct AttemptFailure {
    error: ProviderError,
    status: Option<StatusCode>,
    content_type: Option<String>,
    body: String,
    retry_after: Option<Duration>,
}

impl AttemptFailure {
    fn from_error(error: ProviderError) -> Self {
        Self {
            error,
            status: None,
            content_type: None,
            body: String::new(),
            retry_after: None,
        }
    }
}

/// One endpoint resolution pinned under a specific active credential,
/// reused by every attempt that carries that same credential.
///
/// Each attempt resolves its client and URL through
/// [`resolve_and_pin_provider_client`] with its own active credential, so a
/// credential that appears or rotates mid-call - an initially empty static
/// pool reloaded after HTTP 401 - is only ever sent over a client and URL
/// that passed credential-bearing SSRF, TLS, and host-isolation checks,
/// with resolution errors scrubbed against that credential. The resolution
/// is cached per credential value so retries of an unchanged credential do
/// not resolve again; the pre-serialized request body is shared across all
/// attempts and never re-encoded.
struct EndpointResolution {
    credential: Option<zeroize::Zeroizing<String>>,
    url: Url,
    client: Client,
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

fn retry_window_allows(elapsed: Duration, delay: Duration) -> bool {
    elapsed < MAX_RETRY_WALL_CLOCK
        && elapsed
            .checked_add(delay)
            .is_some_and(|total| total < MAX_RETRY_WALL_CLOCK)
}

impl OpenAiCompatibleProvider {
    /// Construct a provider after validating `base_url` against the SSRF policy.
    pub fn new(
        name: impl Into<String>,
        base_url: &str,
        allow_private: bool,
        pool: CredentialPool,
        retry: RetryConfig,
    ) -> HermesResult<Self> {
        let validated = validate_provider_base_url(base_url, allow_private, !pool.is_empty())?;
        let base = validated.as_str().trim_end_matches('/');
        let endpoint = if base.ends_with("/chat/completions") {
            base.to_owned()
        } else {
            format!("{base}/chat/completions")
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
            service_tier_base_url: None,
            cache_route: CacheRoute::Direct,
            extra_headers: BTreeMap::new(),
            openrouter_min_coding_score: None,
        })
    }

    /// Merge configured headers over this transport's defaults.
    ///
    /// The merge is case-insensitive, and SDK-owned names keep their SDK
    /// spelling, so a configured `user-agent` replaces the default instead of
    /// being sent beside it. An `Anthropic-Beta` spelling adds to the built-in
    /// beta list on Anthropic-wire routes.
    #[must_use]
    pub fn with_extra_headers(mut self, headers: BTreeMap<String, String>) -> Self {
        self.extra_headers = headers;
        self
    }

    /// Carry the OpenRouter quality floor as a request option.
    ///
    /// Callers pass [`crate::catalog::effective_openrouter_min_coding_score`] so
    /// interactive chat, worker, and auto-resume turns all read the same
    /// profile value.
    #[must_use]
    pub fn with_openrouter_min_coding_score(mut self, score: Option<f64>) -> Self {
        self.openrouter_min_coding_score = score;
        self
    }

    /// Record the prompt-cache family this route reaches.
    ///
    /// The router resolves it from the configured provider slug and base URL,
    /// so an explicit `openrouter`/`or`/`nous` route keeps the Claude envelope
    /// cache breakpoints even behind a custom proxy host.
    #[must_use]
    pub fn with_cache_route(mut self, cache_route: CacheRoute) -> Self {
        self.cache_route = cache_route;
        self
    }

    /// Prompt-cache family this route resolves to.
    pub fn cache_route(&self) -> CacheRoute {
        self.cache_route
    }

    /// Use a separate route URL when deciding OpenAI service-tier eligibility.
    ///
    /// The transport endpoint is unchanged; this only names the route whose
    /// official-host and regional gates decide whether `service_tier` is sent.
    /// The route passes the same SSRF, TLS, credential-isolation, query, and
    /// fragment validation as the primary endpoint. An invalid value is ignored
    /// fail-closed rather than weakening the tiers gate.
    #[must_use]
    pub fn with_service_tier_base_url(mut self, base_url: impl Into<String>) -> Self {
        let raw = base_url.into();
        self.service_tier_base_url = None;
        match validate_provider_base_url(raw.trim(), self.allow_private, !self.pool.is_empty()) {
            Ok(validated) => {
                self.service_tier_base_url =
                    Some(validated.as_str().trim_end_matches('/').to_owned());
            }
            Err(error) => {
                tracing::warn!(
                    provider = %self.name,
                    %error,
                    "ignoring invalid service-tier base URL"
                );
            }
        }
        self
    }

    /// Provider identifier supplied at construction time.
    pub fn provider_name(&self) -> &str {
        &self.name
    }

    /// Fully resolved Chat Completions endpoint.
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
        serialized: &[u8],
        streaming: bool,
        credential: Option<&str>,
        stream_tx: Option<ChunkSender>,
        auth_after_rotation: bool,
        resolution: &mut Option<EndpointResolution>,
    ) -> Result<ProviderCompletion, AttemptFailure> {
        let timing = ApiAttemptTiming::new(&self.name, model, streaming);
        let result = self
            .send_once_inner(
                model, serialized, streaming, credential, stream_tx, &timing, resolution,
            )
            .await;
        match &result {
            Ok(_) => timing.record_refusal_if_present(),
            Err(failure) => {
                if auth_after_rotation
                    && provider_status(&failure.error) == Some(StatusCode::UNAUTHORIZED)
                {
                    timing.failure_as(
                        &failure.error,
                        crate::diagnostics::ProviderFailureClass::AuthPermanent,
                    );
                } else {
                    timing.failure(&failure.error);
                }
            }
        }
        drop(timing);
        result
    }

    async fn send_once_inner(
        &self,
        model: &str,
        serialized: &[u8],
        streaming: bool,
        credential: Option<&str>,
        stream_tx: Option<ChunkSender>,
        timing: &ApiAttemptTiming,
        resolution: &mut Option<EndpointResolution>,
    ) -> Result<ProviderCompletion, AttemptFailure> {
        let active_credential = credential.filter(|value| !value.is_empty());
        // Resolve and pin the endpoint with this attempt's own credential,
        // so credential-bearing SSRF, TLS, and host-isolation checks always
        // match the credential actually attached to the request, instead of
        // the pool's state when the turn started. The cached resolution is
        // reused only while the active credential is unchanged.
        let cached = resolution
            .as_ref()
            .filter(|cached| cached.credential.as_deref().map(String::as_str) == active_credential)
            .map(|cached| (cached.url.clone(), cached.client.clone()));
        let (url, client) = if let Some(resolved) = cached {
            resolved
        } else {
            let resolved = resolve_and_pin_provider_client(
                &self.endpoint,
                self.allow_private,
                active_credential.is_some(),
                &self.client,
                &self.streaming_client,
                active_credential,
                streaming,
            )
            .await
            .map_err(AttemptFailure::from_error)?;
            *resolution = Some(EndpointResolution {
                credential: active_credential
                    .map(|value| zeroize::Zeroizing::new(value.to_owned())),
                url: resolved.0.clone(),
                client: resolved.1.clone(),
            });
            resolved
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
            .map_err(ProviderError::Http)
            .map_err(AttemptFailure::from_error)?;
        let mut request = client.post(url).body(serialized.to_vec());
        for (name, value) in &headers {
            request = request.header(name, value);
        }
        let request_started = Instant::now();
        timing.mark_dispatched_at(request_started);
        let response = send_request_with_timeout(request, |error| {
            transport_error(
                &format!("{} request failed: {}", self.name, error.without_url()),
                active_credential,
            )
        })
        .await
        .map_err(AttemptFailure::from_error)?;
        timing.headers();
        let status = response.status();
        // Fired before body consumption and the status check so observers see error
        // statuses and every retry; hook failures never abort the call.
        notify_llm_http_response(
            self.http_response_observer.as_ref(),
            &self.name,
            model,
            status.as_u16(),
            request_started,
            response.headers(),
            active_credential.as_slice(),
        );
        if !status.is_success() {
            if matches!(status.as_u16(), 429 | 503 | 529) {
                timing.advertised_reset(response.headers());
            }
            let content_type = response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            let header_retry_after = retry_after_delay(response.headers());
            let retry_after = if status == StatusCode::TOO_MANY_REQUESTS {
                header_retry_after
            } else {
                None
            };
            let err_body = read_error_body(response, active_credential, timing).await;
            return Err(AttemptFailure {
                error: status_error(status, &err_body, retry_after),
                status: Some(status),
                content_type,
                body: err_body,
                retry_after: header_retry_after,
            });
        }
        if streaming {
            parse_stream_metadata(model, response, stream_tx, active_credential, timing)
                .await
                .map_err(AttemptFailure::from_error)
        } else {
            let value = read_bounded_json(response, "OpenAI", active_credential, timing)
                .await
                .map_err(AttemptFailure::from_error)?;
            let parsed = parse_response_metadata(model, &value);
            if let Ok(completion) = &parsed {
                timing.response_output(&completion.response);
            }
            if value
                .pointer("/choices/0/message/refusal")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.is_empty())
                || value
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                    == Some("content_filter")
            {
                timing.refusal_finish("refusal");
            }
            parsed.map_err(AttemptFailure::from_error)
        }
    }

    async fn select_credential(
        &self,
        rotated_credential: &mut Option<zeroize::Zeroizing<String>>,
        slept_for_429_cooldown: &mut bool,
        cooldown_threshold: Duration,
        excluded_keys: &[&str],
        auth_excluded_keys: &[&str],
        cancel: Option<&watch::Receiver<bool>>,
    ) -> Result<Option<zeroize::Zeroizing<String>>, ProviderError> {
        let mut credential = rotated_credential
            .take()
            .filter(|key| !excluded_keys.contains(&key.as_str()))
            .or_else(|| {
                self.pool
                    .next_key_for_endpoint_excluding(&self.endpoint, excluded_keys)
            });
        if credential.is_none()
            && *slept_for_429_cooldown
            && let Some(remaining) = self
                .pool
                .next_cooldown_remaining_excluding(&self.endpoint, excluded_keys)
            && remaining <= cooldown_threshold
        {
            sleep_or_cancel(remaining.saturating_add(Duration::from_millis(1)), cancel).await?;
            credential = self
                .pool
                .next_key_for_endpoint_excluding(&self.endpoint, excluded_keys);
        }
        if credential.is_none() && !excluded_keys.is_empty() {
            // Fall back only across transiently failed keys. Authentication
            // rejections remain excluded so a 401/403 key is never retried in
            // this call merely because every other key also failed.
            credential = self
                .pool
                .next_key_for_endpoint_excluding(&self.endpoint, auth_excluded_keys);
        }
        *slept_for_429_cooldown = false;
        if credential.is_none() && !self.pool.is_empty() {
            return Err(exhausted_pool_error(&self.pool, &self.endpoint));
        }
        Ok(credential)
    }

    fn retry_delay(
        &self,
        request: &ChatRequest,
        status: StatusCode,
        content_type: Option<&str>,
        body: &str,
        retry_after: Option<Duration>,
        attempt: usize,
    ) -> (Duration, bool) {
        let fast_retry = request
            .watched_turn_fast_retry
            .as_ref()
            .is_some_and(|state| {
                should_fast_retry_cdn_error(
                    state,
                    status.as_u16(),
                    content_type,
                    body,
                    retry_after,
                    true,
                )
            });
        if fast_retry {
            tracing::info!(
                provider = %self.name,
                status = status.as_u16(),
                "fast retrying a CDN error page once this turn"
            );
            (Duration::ZERO, true)
        } else {
            (
                bounded_retry_delay(&self.retry, retry_after, attempt),
                false,
            )
        }
    }

    async fn chat_inner(
        &self,
        request: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: Option<watch::Receiver<bool>>,
    ) -> Result<ChatResponse, ProviderError> {
        self.chat_inner_metadata(request, stream_tx, cancel)
            .await
            .map(ProviderCompletion::into_response)
    }

    #[allow(clippy::too_many_lines)]
    async fn chat_inner_metadata(
        &self,
        request: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: Option<watch::Receiver<bool>>,
    ) -> Result<ProviderCompletion, ProviderError> {
        let mut body = request_body_with_quality_floor(
            request,
            &self.name,
            &self.endpoint,
            self.openrouter_min_coding_score,
            None,
        )?;
        apply_service_tier(
            &mut body,
            request,
            &self.name,
            self.service_tier_base_url
                .as_deref()
                .unwrap_or(&self.endpoint),
        );
        // A proxied OpenRouter/Nous route relays Claude's envelope cache
        // breakpoints even when the configured base URL is a gateway or a local
        // proxy; the route the router resolved decides, never the host alone.
        apply_envelope_cache_markers(&mut body, &request.model, self.cache_route);
        let streaming = body.get("stream").and_then(Value::as_bool) == Some(true);
        // Serialize once; every attempt reuses these exact bytes, never
        // re-encoding the base64 payload or the JSON envelope anew. Each
        // attempt resolves and pins its own client and URL under its active
        // credential (see `EndpointResolution`).
        let serialized = serialize_request_body(&body)?;
        drop(body);
        let mut resolution: Option<EndpointResolution> = None;

        let retry_started = tokio::time::Instant::now();
        let mut attempt = 0_usize;
        let mut total_attempts = 0_usize;
        let mut immediate_401_retry_used = false;
        let mut rotated_credential = None;
        let mut failed_credentials: Vec<zeroize::Zeroizing<String>> = Vec::new();
        let mut auth_excluded_credentials: Vec<zeroize::Zeroizing<String>> = Vec::new();
        let mut slept_for_429_cooldown = false;
        loop {
            ensure_not_cancelled(cancel.as_ref())?;
            let excluded_keys = failed_credentials
                .iter()
                .map(|key| key.as_str())
                .collect::<Vec<_>>();
            let auth_excluded_keys = auth_excluded_credentials
                .iter()
                .map(|key| key.as_str())
                .collect::<Vec<_>>();
            let credential = self
                .select_credential(
                    &mut rotated_credential,
                    &mut slept_for_429_cooldown,
                    Duration::from_millis(5),
                    &excluded_keys,
                    &auth_excluded_keys,
                    cancel.as_ref(),
                )
                .await?;
            total_attempts = total_attempts.saturating_add(1);
            let result = if let Some(cancel) = cancel.as_ref() {
                let mut rx = cancel.clone();
                tokio::select! {
                    biased;
                    Ok(_) = rx.wait_for(|cancelled| *cancelled) => {
                        return Err(ProviderError::Cancelled(
                            "provider turn cancelled during request".to_owned(),
                        ));
                    }
                    result = self.send_once(
                        &request.model,
                        &serialized,
                        streaming,
                        credential.as_deref().map(String::as_str),
                        stream_tx.clone(),
                        immediate_401_retry_used,
                        &mut resolution,
                    ) => result,
                }
            } else {
                self.send_once(
                    &request.model,
                    &serialized,
                    streaming,
                    credential.as_deref().map(String::as_str),
                    stream_tx.clone(),
                    immediate_401_retry_used,
                    &mut resolution,
                )
                .await
            };
            let failure = match result {
                Ok(response) => return Ok(response),
                Err(failure) => failure,
            };
            let Some(status) = failure.status else {
                return Err(failure.error);
            };
            let error = failure.error;
            let content_type = failure.content_type.as_deref();
            let advertised_retry_after = failure.retry_after;
            // A 401 that relays an upstream outage never judged the
            // credential. Never reload, rotate, or bench that credential for
            // such a response; the retry loop and outer router treat it as a
            // transient provider outage instead.
            let credentials_judged = credential_was_judged(status.as_u16(), &failure.body);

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
                    if let Some(rejected) = credential.as_deref() {
                        self.pool.mark_rate_limited(
                            rejected,
                            auth_rejection_cooldown(advertised_retry_after),
                        );
                    }
                    if let Some(rejected) = credential {
                        auth_excluded_credentials.push(rejected.clone());
                        failed_credentials.push(rejected);
                    }
                    tracing::info!(
                        provider = %self.name,
                        "retrying HTTP 401 immediately with a rotated credential"
                    );
                    rotated_credential = Some(fresh);
                    continue;
                }
            }

            if credentials_judged
                && matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN)
            {
                if status == StatusCode::UNAUTHORIZED {
                    if let Some(key) = credential.as_deref() {
                        let reason =
                            format!("provider rejected credential with HTTP {}", status.as_u16());
                        if self.credential_reload.is_some() {
                            self.pool.mark_rate_limited(
                                key,
                                auth_rejection_cooldown(advertised_retry_after),
                            );
                        } else {
                            let _ = self.pool.mark_dead_by_key(key, &reason, true);
                        }
                    }
                } else {
                    // A 403 is request-scoped (model, organization, permission,
                    // or policy) far more often than it is a revoked key. Keep
                    // the pooled credential selectable for later requests and
                    // only avoid it within this request's rotation.
                    tracing::warn!(
                        provider = %self.name,
                        "request-scoped HTTP 403 did not poison the pooled credential"
                    );
                }
                if let Some(key) = credential {
                    auth_excluded_credentials.push(key.clone());
                    failed_credentials.push(key);
                }
                let excluded_keys = failed_credentials
                    .iter()
                    .map(|key| key.as_str())
                    .collect::<Vec<_>>();
                let can_rotate = (attempt < self.retry.max_retries
                    || (status == StatusCode::FORBIDDEN && attempt == 0)
                    || (self.credential_reload.is_some() && attempt == 0))
                    && total_attempts < MAX_TOTAL_REQUEST_ATTEMPTS
                    && retry_window_allows(retry_started.elapsed(), Duration::ZERO)
                    && self
                        .pool
                        .has_usable_key_for_endpoint_excluding(&self.endpoint, &excluded_keys);
                if can_rotate {
                    attempt = attempt.saturating_add(1);
                    tracing::warn!(
                        provider = %self.name,
                        status = status.as_u16(),
                        attempt,
                        "rotating to a distinct credential after authentication rejection"
                    );
                    continue;
                }
                return Err(error);
            }

            let cdn_error_page = is_cdn_error_page(status.as_u16(), content_type, &failure.body);
            if !is_retryable_status(status.as_u16()) && !cdn_error_page {
                return Err(error);
            }

            let advertised_over_cap =
                advertised_retry_after.is_some_and(|delay| delay > LIVE_RETRY_WAIT_CAP);
            let has_usable_sibling = credential.as_deref().is_some_and(|failed_key| {
                let mut excluded_keys = failed_credentials
                    .iter()
                    .map(|key| key.as_str())
                    .collect::<Vec<_>>();
                excluded_keys.push(failed_key.as_str());
                self.pool
                    .has_usable_key_for_endpoint_excluding(&self.endpoint, &excluded_keys)
            });
            // A long 429 with no distinct healthy sibling must keep the only
            // usable key selectable and spend the configured retry budget.
            let long_429_without_sibling = status == StatusCode::TOO_MANY_REQUESTS
                && advertised_over_cap
                && !has_usable_sibling;

            if attempt >= self.retry.max_retries || total_attempts >= MAX_TOTAL_REQUEST_ATTEMPTS {
                if status == StatusCode::TOO_MANY_REQUESTS
                    && !long_429_without_sibling
                    && let Some(key) = credential.as_deref()
                {
                    let cooldown = advertised_retry_after
                        .unwrap_or_else(|| bounded_retry_delay(&self.retry, None, attempt));
                    self.pool.mark_rate_limited(key, cooldown);
                }
                return Err(error);
            }

            let (mut delay, fast_retry) = self.retry_delay(
                request,
                status,
                content_type,
                &failure.body,
                advertised_retry_after,
                attempt,
            );
            let advertised_too_long = !fast_retry && advertised_over_cap;
            if status == StatusCode::TOO_MANY_REQUESTS {
                if advertised_too_long && !long_429_without_sibling {
                    if let Some(key) = credential.as_deref() {
                        let cooldown = advertised_retry_after.unwrap_or(delay);
                        self.pool.mark_rate_limited(key, cooldown);
                    }
                    if let Some(key) = credential {
                        failed_credentials.push(key);
                    }
                    if retry_window_allows(retry_started.elapsed(), Duration::ZERO) {
                        attempt = attempt.saturating_add(1);
                        tracing::warn!(
                            provider = %self.name,
                            status = status.as_u16(),
                            attempt,
                            advertised_ms = advertised_retry_after
                                .map_or(0, |delay| delay.as_millis()),
                            "rotating to a healthy credential instead of waiting past the retry cap"
                        );
                        continue;
                    }
                    return Err(error);
                }
                if advertised_too_long {
                    // Do not poison the only usable key with a cooldown it can
                    // never escape within this call. Retry it after bounded
                    // backoff instead of sleeping through the advertised reset.
                    rotated_credential = credential.clone();
                    delay = bounded_retry_delay(&self.retry, None, attempt);
                } else if let Some(key) = credential.as_deref() {
                    self.pool.mark_rate_limited(key, delay);
                }
            }
            if !retry_window_allows(retry_started.elapsed(), delay) {
                return Err(error);
            }
            if status == StatusCode::TOO_MANY_REQUESTS {
                slept_for_429_cooldown = true;
            } else if let Some(key) = credential {
                failed_credentials.push(key);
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
}

#[async_trait]
impl LlmProvider for OpenAiCompatibleProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.chat_inner(req, stream_tx, None)
            .await
            .map_err(Into::into)
    }

    async fn complete_metadata(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ProviderCompletion> {
        self.chat_inner_metadata(req, stream_tx, None)
            .await
            .map_err(Into::into)
    }

    async fn complete_with_cancellation(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ChatResponse> {
        self.chat_inner(req, stream_tx, Some(cancel))
            .await
            .map_err(Into::into)
    }

    async fn complete_with_cancellation_metadata(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ProviderCompletion> {
        self.chat_inner_metadata(req, stream_tx, Some(cancel))
            .await
            .map_err(Into::into)
    }
}

#[cfg(test)]
std::thread_local! {
    static REQUEST_BODY_SERIALIZATIONS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

fn serialize_request_body(body: &Value) -> Result<Vec<u8>, ProviderError> {
    #[cfg(test)]
    REQUEST_BODY_SERIALIZATIONS.with(|count| count.set(count.get().saturating_add(1)));
    serde_json::to_vec(body)
        .map_err(|error| ProviderError::Http(format!("failed to serialize OpenAI body: {error}")))
}

fn assistant_wire_tool_call_id(id: &str) -> Result<String, ProviderError> {
    if id.contains('|') {
        coalesce_tool_call_id(Some(id), None)
            .map_err(|error| ProviderError::Http(error.to_string()))
    } else {
        Ok(id.to_owned())
    }
}

fn replay_message_for_request(message: &Message) -> Result<ReplayMessage, ProviderError> {
    match message.role {
        Role::Assistant => {
            let mut orig_tool_calls = Vec::with_capacity(message.tool_calls.len());
            let mut cur_tool_calls = Vec::with_capacity(message.tool_calls.len());
            for call in &message.tool_calls {
                orig_tool_calls.push(ReplayToolCall {
                    call_id: None,
                    id: Some(call.id.clone()),
                    response_item_id: None,
                });
                cur_tool_calls.push(ReplayToolCall {
                    call_id: None,
                    id: Some(assistant_wire_tool_call_id(&call.id)?),
                    response_item_id: None,
                });
            }
            Ok(ReplayMessage::Assistant {
                orig_tool_calls,
                cur_tool_calls,
            })
        }
        Role::Tool => Ok(ReplayMessage::Tool {
            orig_tool_call_id: message.tool_call_id.clone(),
            cur_tool_call_id: message.tool_call_id.clone(),
        }),
        Role::System | Role::User => Ok(ReplayMessage::Other),
    }
}

/// The reasoning effort a Chat Completions request carries for a model, or
/// `None` when the request leaves the field out.
///
/// The Kimi K3 endpoint accepts only `low`, `high`, and `max` and rejects
/// every other level with HTTP 400, so a request for it is clamped onto the
/// nearest accepted level. `medium` is sent as `high`, the middle level and
/// the server default, and `xhigh`, `ultra`, and `persistent` as `max`. The
/// endpoint cannot switch reasoning off, so `none` and `minimal` are sent as
/// `low`, its lightest level, which stays closer to the request than the
/// `high` an omitted field selects. Any other level is left out instead of
/// being sent to be rejected. Every other model keeps the effort it was given.
fn wire_reasoning_effort<'a>(model: &str, effort: &'a str) -> Option<&'a str> {
    if !is_kimi_k3_model(model) {
        return Some(effort);
    }
    match effort {
        "none" | "minimal" | "low" => Some("low"),
        "medium" | "high" => Some("high"),
        "xhigh" | "ultra" | "persistent" | "max" => Some("max"),
        _ => None,
    }
}

fn route_reasoning_effort(
    model: &str,
    provider: &str,
    base_url: &str,
    effort: &str,
    openrouter_catalog: Option<&Value>,
) -> Option<String> {
    let effort = wire_reasoning_effort(model, effort)?;
    if crate::prompt_caching::resolve_cache_route(provider, base_url)
        == crate::prompt_caching::CacheRoute::OpenRouter
    {
        return Some(
            crate::provider_discovery_and_errors::clamp_openrouter_reasoning_effort(
                model,
                effort,
                openrouter_catalog,
            ),
        );
    }
    let direct_openai = matches!(
        provider.trim().to_ascii_lowercase().as_str(),
        "openai" | "openai-api" | "openai-codex"
    ) || base_url_host_matches(base_url, "api.openai.com");
    if direct_openai {
        return Some(crate::provider_discovery_and_errors::clamp_effort(
            effort,
            crate::provider_discovery_and_errors::codex_supported_efforts(model),
        ));
    }
    Some(effort.to_owned())
}

/// Whether a model belongs to the Kimi K3 family.
///
/// The family is recognized by its bare slug, the last `/`-separated segment
/// in lowercase: `kimi-k3` alone, with a version or variant suffix that
/// starts with `.`, `-`, `_`, or `:`, or in the compact `kimi-k31` spelling
/// with its own suffixes, as in `kimi-k3.1`, `kimi-k3.1-pro`, `kimi-k3:free`,
/// and `kimi-k31-pro`. A different number (`kimi-k30`) and K2-era names such
/// as `kimi-k2.5` never match.
fn is_kimi_k3_model(model: &str) -> bool {
    let slug = crate::provider_discovery_and_errors::bare_model_slug(model);
    for family in ["kimi-k3", "kimi-k31"] {
        if slug
            .strip_prefix(family)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(['.', '-', '_', ':']))
        {
            return true;
        }
    }
    false
}

/// Whether a route reads `reasoning_content` on an assistant message.
///
/// Mistral is its own row in the reasoning-carrier table: the `mistral`
/// provider slug and every `mistral.ai` host read the key, on the native
/// `/v1` route and on the OpenAI-compatible `/openai/v1` route alike.
fn reads_reasoning_content_route(provider: &str, base_url: &str) -> bool {
    provider.trim().eq_ignore_ascii_case("mistral") || base_url_host_matches(base_url, "mistral.ai")
}

/// Whether a route that reads `reasoning_content` speaks Mistral's native
/// schema rather than its OpenAI-compatible one.
///
/// Native Mistral rejects the key itself and takes the same text as a leading
/// ThinkChunk, so every matching route that is not on the `/openai/*`
/// compatibility path is re-shaped before it is sent. The `/openai/*` path is
/// the exception on any host because it reads the chat-completions shape.
fn is_mistral_native_route(provider: &str, base_url: &str) -> bool {
    reads_reasoning_content_route(provider, base_url)
        && base_url_path_head(base_url).as_deref() != Some("openai")
}

fn base_url_host_matches(base_url: &str, domain: &str) -> bool {
    let Ok(url) = Url::parse(base_url.trim()) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    let domain = domain.trim().trim_end_matches('.').to_ascii_lowercase();
    if host == domain {
        return true;
    }
    host.strip_suffix(domain.as_str())
        .is_some_and(|label| label.len() > 1 && label.ends_with('.'))
}

fn base_url_path_head(base_url: &str) -> Option<String> {
    let url = Url::parse(base_url.trim()).ok()?;
    let mut segments = url.path_segments()?;
    segments.next().map(str::to_ascii_lowercase)
}

/// Rewrite an assistant `reasoning_content` as the leading `thinking` part of
/// the message content, the shape Mistral's native schema reads.
///
/// Native Mistral rejects the key itself, so it is always dropped; a blank
/// value adds no part. Existing list content keeps its order after the
/// thinking part, string content becomes one text part, and every other message
/// is returned unchanged.
fn mistral_native_think_chunk(message: Value) -> Value {
    shaped_mistral_message(&message).unwrap_or(message)
}

/// The rewritten message, or `None` when it already has the native shape.
fn shaped_mistral_message(message: &Value) -> Option<Value> {
    let fields = message.as_object()?;
    if fields.get("role").and_then(Value::as_str) != Some("assistant") {
        return None;
    }
    let reasoning = fields.get("reasoning_content")?;
    let mut shaped = fields.clone();
    shaped.remove("reasoning_content");
    if let Some(text) = reasoning.as_str().filter(|text| !text.trim().is_empty()) {
        let mut parts = vec![json!({
            "type": "thinking",
            "thinking": [{"type": "text", "text": text}],
        })];
        match fields.get("content") {
            Some(Value::Array(items)) => parts.extend(items.iter().cloned()),
            Some(Value::String(content)) if !content.is_empty() => {
                parts.push(json!({"type": "text", "text": content}));
            }
            _ => {}
        }
        shaped.insert("content".to_owned(), Value::Array(parts));
    }
    Some(Value::Object(shaped))
}

/// Whether a model takes the GPT-6 request shape on every route.
///
/// GPT-6 reasoning models reject the legacy `max_tokens` field and any
/// non-default sampling temperature. OpenAI's own endpoint, Azure Foundry
/// deployments, and third-party gateways that relay the family all accept
/// `max_completion_tokens`, so the field name follows the model rather than
/// the configured host.
fn uses_gpt6_request_shape(model: &str) -> bool {
    is_gpt6_family(model)
}

#[cfg(test)]
fn request_body(
    request: &ChatRequest,
    provider: &str,
    base_url: &str,
) -> Result<Value, ProviderError> {
    request_body_with_quality_floor(request, provider, base_url, None, None)
}

fn request_body_with_quality_floor(
    request: &ChatRequest,
    provider: &str,
    base_url: &str,
    openrouter_min_coding_score: Option<f64>,
    openrouter_catalog: Option<&Value>,
) -> Result<Value, ProviderError> {
    let wire_model = strip_ollama_prefix(&request.model, Some(base_url));
    let openrouter_min_coding_score =
        resolve_openrouter_min_coding_score(&request.extra_body, openrouter_min_coding_score);
    let replay_messages = request
        .messages
        .iter()
        .map(replay_message_for_request)
        .collect::<Result<Vec<_>, _>>()?;
    let mistral_tool_ids = request.model.to_ascii_lowercase().contains("mistral");
    // Claude rejects a stored label that disagrees with the payload bytes on
    // every replay; other models accept it, so only Claude routes correct it.
    let correct_mislabelled_images =
        crate::inline_image::model_corrects_mislabelled_images(&request.model);
    let reconciled_tool_call_ids = reconcile_chat_tool_ids(&replay_messages, mistral_tool_ids)
        .map_err(|error| ProviderError::Http(error.to_string()))?;
    let last_user_position = request
        .messages
        .iter()
        .rposition(|message| message.role == Role::User);
    // Mistral is its own row in the reasoning-carrier table: it reads the
    // reasoning of an active-turn tool call, and its native schema takes that
    // text as the leading ThinkChunk the shaping below writes instead of the
    // `reasoning_content` key it rejects.
    let mistral_reasoning = reads_reasoning_content_route(provider, base_url);
    let mistral_native = is_mistral_native_route(provider, base_url);
    let replay_reasoning = supports_reasoning_content_replay(&request.model) || mistral_reasoning;
    let mut messages = request
        .messages
        .iter()
        .zip(reconciled_tool_call_ids.iter())
        .enumerate()
        .map(|(position, (message, reconciled_tool_call_id))| {
            message_body(
                message,
                reconciled_tool_call_id.as_deref(),
                correct_mislabelled_images,
                replay_reasoning && replays_reasoning(message, position, last_user_position),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    if mistral_native {
        messages = messages
            .into_iter()
            .map(mistral_native_think_chunk)
            .collect();
    }
    if auxiliary_reasoning_echo_pad(request, provider, base_url) {
        pad_auxiliary_reasoning_echo(&mut messages);
    }
    let mut body = Map::new();
    body.insert("model".to_owned(), json!(wire_model));
    body.insert("messages".to_owned(), Value::Array(messages));
    body.insert("stream".to_owned(), Value::Bool(request.stream));
    if request.stream {
        body.insert("stream_options".to_owned(), json!({"include_usage": true}));
    }
    if let Some(temperature) = request.temperature
        && !uses_gpt6_request_shape(&request.model)
    {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(max_tokens) = request.max_tokens {
        let key = if uses_gpt6_request_shape(&request.model) {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        body.insert(key.to_owned(), json!(max_tokens));
    }
    if let Some(effort) = normalized_reasoning_effort(request.reasoning_effort.as_deref())
        && let Some(wire_effort) = route_reasoning_effort(
            &request.model,
            provider,
            base_url,
            effort.as_str(),
            openrouter_catalog,
        )
    {
        body.insert("reasoning_effort".to_owned(), json!(wire_effort));
    }
    if let Some(response_format) = &request.response_format {
        body.insert("response_format".to_owned(), response_format.clone());
    }
    if !request.tools.is_empty() {
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                })
            })
            .collect();
        body.insert("tools".to_owned(), Value::Array(tools));
        if let Some(choice) = request.tool_choice.as_ref() {
            body.insert("tool_choice".to_owned(), tool_choice_body(choice));
        }
    }
    apply_openrouter_min_coding_score(&mut body, openrouter_min_coding_score);
    Ok(Value::Object(body))
}

/// Kimi/Moonshot family model prefixes, matched after any `vendor/` prefix.
///
/// OpenRouter and Nous Portal relay Claude's envelope `cache_control` markers
/// for the Kimi family too; without them the models serve almost no cache
/// hits on long prompts.
const KIMI_ENVELOPE_CACHE_PREFIXES: [&str; 12] = [
    "kimi-",
    "kimi_",
    "moonshot-",
    "moonshot_",
    "k1.",
    "k1-",
    "k2.",
    "k2-",
    "k25",
    "k2.5",
    "k3.",
    "k3-",
];

/// Bare Kimi/Moonshot release slug with no separator suffix (`k3`).
const KIMI_ENVELOPE_CACHE_EXACT: &str = "k3";

/// Whether a model reads Anthropic envelope `cache_control` markers through an
/// OpenRouter-family proxy.
///
/// Only the Claude and Kimi/Moonshot families do: a strict OpenAI-compatible
/// relay rejects the content-block shape the markers produce, so no other
/// model is ever decorated.
fn relays_envelope_cache_markers(model: &str) -> bool {
    let slug = crate::provider_discovery_and_errors::bare_model_slug(model);
    slug.contains("claude")
        || slug == KIMI_ENVELOPE_CACHE_EXACT
        || KIMI_ENVELOPE_CACHE_PREFIXES
            .iter()
            .any(|prefix| slug.starts_with(prefix))
}

/// Apply the Claude envelope prompt-cache breakpoints to one Chat Completions
/// request that an OpenRouter or Nous Portal proxy relays.
///
/// The router resolves the route from the configured provider slug and base
/// URL, so an explicit `openrouter`/`or`/`nous` route keeps its markers even
/// when `base_url` names a gateway or a local proxy. A direct route, a
/// non-Claude/Kimi model, and a one-shot request (no later call can read the
/// entry back) are left untouched, and the tools array is never decorated: the
/// OpenAI function shape has no legal marker position there.
fn apply_envelope_cache_markers(body: &mut Value, model: &str, cache_route: CacheRoute) {
    if cache_route == CacheRoute::Direct || !relays_envelope_cache_markers(model) {
        return;
    }
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return;
    };
    let tools: &[Value] = match body.get("tools").and_then(Value::as_array) {
        Some(tools) => tools,
        None => &[],
    };
    if is_one_shot_request(messages, tools) {
        return;
    }
    let planned = apply_anthropic_cache_control(
        messages,
        &CacheControlOptions {
            // An OpenAI-wire proxy honors markers inside content parts, never
            // a top-level marker on a tool row.
            native_anthropic: false,
            tool_part_markers: false,
            direct_native_tool_cache: false,
            ..CacheControlOptions::default()
        },
    );
    if let Some(object) = body.as_object_mut() {
        object.insert("messages".to_owned(), Value::Array(planned));
    }
}

fn normalized_service_tier(value: &str) -> Option<&'static str> {
    let tier = value.trim();
    if !tier.is_ascii() {
        return None;
    }
    if tier.eq_ignore_ascii_case("auto") {
        Some("auto")
    } else if tier.eq_ignore_ascii_case("default") {
        Some("default")
    } else if tier.eq_ignore_ascii_case("flex") {
        Some("flex")
    } else if tier.eq_ignore_ascii_case("priority") {
        Some("priority")
    } else {
        None
    }
}

fn apply_service_tier(body: &mut Value, request: &ChatRequest, provider: &str, base_url: &str) {
    let Some(tier) = request
        .service_tier
        .as_deref()
        .and_then(normalized_service_tier)
    else {
        return;
    };
    if resolve_service_tier_eligibility(provider, Some(base_url), &request.model).is_none() {
        return;
    }
    if let Value::Object(map) = body {
        map.insert("service_tier".to_owned(), json!(tier));
    }
}

pub(crate) fn tool_choice_body(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Tool { name } => {
            json!({"type": "function", "function": {"name": name}})
        }
    }
}

fn wire_role(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn message_content(
    message: &Message,
    correct_mislabelled_images: bool,
) -> Result<Value, ProviderError> {
    if message.images.is_empty() && message.videos.is_empty() && message.audio.is_empty() {
        return Ok(json!(message.content));
    }
    if message.role == Role::Tool && message.videos.is_empty() && message.audio.is_empty() {
        // Chat-completions routes that accept list-type tool content carry the
        // native tool image beside its text on the same tool row. The replay
        // gate only attaches these images where the route supports them.
        let mut blocks = Vec::with_capacity(message.images.len() + 1);
        blocks.push(json!({"type": "text", "text": message.content}));
        blocks.extend(image_part_values(
            &message.images,
            correct_mislabelled_images,
        )?);
        return Ok(Value::Array(blocks));
    }
    if message.role != Role::User {
        return Err(ProviderError::Http(format!(
            "OpenAI chat completions does not support images, video, or audio on {} messages",
            wire_role(message.role)
        )));
    }
    let mut blocks =
        Vec::with_capacity(message.images.len() + message.videos.len() + message.audio.len() + 1);
    blocks.push(json!({"type": "text", "text": message.content}));
    blocks.extend(image_part_values(
        &message.images,
        correct_mislabelled_images,
    )?);
    for video in &message.videos {
        video
            .validate()
            .map_err(|error| ProviderError::Http(error.to_string()))?;
        blocks.push(json!({
            "type": "video_url",
            "video_url": {
                "url": format!("data:{};base64,{}", video.media_type, video.data_base64),
            }
        }));
    }
    for audio in &message.audio {
        audio
            .validate()
            .map_err(|error| ProviderError::Http(error.to_string()))?;
        blocks.push(json!({
            "type": "input_audio",
            "input_audio": {
                "data": audio.data_base64,
                "format": input_audio_format(&audio.media_type),
            }
        }));
    }
    Ok(Value::Array(blocks))
}

/// Serialize raster images as OpenAI `image_url` content parts.
///
/// A Claude route declares each part as the image bytes' type: the API checks
/// the two against each other and refuses a mismatch on every replay. Other
/// models accept the stored label, so their parts keep it unchanged instead of
/// rewriting a message already in history.
fn image_part_values(
    images: &[hermes_core::ImageInput],
    correct_mislabelled_images: bool,
) -> Result<Vec<Value>, ProviderError> {
    let mut parts = Vec::with_capacity(images.len());
    for image in images {
        let image = if correct_mislabelled_images {
            crate::inline_image::validated_inline_image(image)
                .map_err(|error| ProviderError::Http(error.to_string()))?
        } else {
            image
                .validate_declared_label()
                .map_err(|error| ProviderError::Http(error.to_string()))?;
            std::borrow::Cow::Borrowed(image)
        };
        let mut image_url = Map::new();
        image_url.insert(
            "url".to_owned(),
            json!(format!(
                "data:{};base64,{}",
                image.media_type, image.data_base64
            )),
        );
        if let Some(detail) = &image.detail {
            image_url.insert("detail".to_owned(), json!(detail));
        }
        parts.push(json!({
            "type": "image_url",
            "image_url": Value::Object(image_url),
        }));
    }
    Ok(parts)
}

fn input_audio_format(media_type: &str) -> &'static str {
    match media_type {
        "audio/mpeg" => "mp3",
        "audio/ogg" => "ogg",
        "audio/flac" => "flac",
        "audio/mp4" => "m4a",
        "audio/webm" => "webm",
        _ => "wav",
    }
}

/// `auxiliary_metadata` key of an auxiliary request that opted into reasoning echo
/// (upstream `reasoning_echo` on the route's config entry).
const AUXILIARY_REASONING_ECHO_PAD_KEY: &str = "reasoning_echo_pad";

/// Whether an auxiliary request needs the reasoning-echo pad, either because
/// its route opted in or because the route requires reasoning on assistant rows.
fn auxiliary_reasoning_echo_pad(request: &ChatRequest, provider: &str, base_url: &str) -> bool {
    let Some(metadata) = request.auxiliary_metadata.as_ref() else {
        return false;
    };
    let echo_opt_in = metadata
        .get(AUXILIARY_REASONING_ECHO_PAD_KEY)
        .and_then(Value::as_bool)
        .unwrap_or(false);
    echo_opt_in || needs_reasoning_echo(provider, &request.model, base_url)
}

/// Whether a route requires a reasoning placeholder on its assistant rows.
fn needs_reasoning_echo(provider: &str, model: &str, base_url: &str) -> bool {
    let slug = crate::provider_discovery_and_errors::bare_model_slug(model);
    let model_lower = model.trim().to_ascii_lowercase();
    if slug.starts_with("deepseek-")
        || slug.starts_with("kimi-k2-thinking")
        || slug.starts_with("kimi-k2.5")
        || slug.starts_with("mimo-")
        || is_kimi_k3_model(&slug)
        || provider.trim().eq_ignore_ascii_case("xiaomi")
    {
        return true;
    }
    provider.trim().eq_ignore_ascii_case("reflection")
        || base_url_host_matches(base_url, "api.reflection.ai")
        || [
            "reflection/beam",
            "reflection-ai/beam",
            "reflection-beam",
            "beam-1.0",
            "beam-free",
        ]
        .iter()
        .any(|name| model_lower.contains(name))
}

/// Pad every assistant row of an auxiliary request with `reasoning_content`.
///
/// A summary replays no reasoning of its own, and an endpoint that echoes
/// reasoning answers 400 to an assistant row without the key. The pad is one
/// space; a row that already carries reasoning is left alone. Returns the
/// number of rows changed.
fn pad_auxiliary_reasoning_echo(messages: &mut [Value]) -> usize {
    let mut changed = 0_usize;
    for message in messages.iter_mut().filter_map(Value::as_object_mut) {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let present = message
            .get("reasoning_content")
            .and_then(Value::as_str)
            .is_some_and(|text| !text.is_empty());
        if !present {
            message.insert("reasoning_content".to_owned(), json!(" "));
            changed += 1;
        }
    }
    changed
}

/// Bare-slug prefixes of the model families whose Chat Completions endpoint
/// reads `reasoning_content` on an assistant message.
const REASONING_CONTENT_REPLAY_PREFIXES: [&str; 9] = [
    "deepseek-",
    "kimi-k2-thinking",
    "kimi-k2.5",
    "qwen3",
    "qwen4",
    "qwq",
    "glm-4.5",
    "glm-4.6",
    "glm-5",
];

/// Whether the model serving a request reads `reasoning_content` on an
/// assistant message.
///
/// Only the thinking model families that document the field accept it: the
/// DeepSeek, Kimi thinking, Qwen 3 and 4, and GLM 4.5 and later lines, with
/// the Kimi K3 family recognized by its own boundary rule. Any other model
/// leaves the field out. A strict endpoint rejects a field it does not know,
/// and the reasoning a fallback route receives was produced by the primary
/// model, so it is never sent to a model outside these families.
fn supports_reasoning_content_replay(model: &str) -> bool {
    let slug = crate::provider_discovery_and_errors::bare_model_slug(model);
    for prefix in REASONING_CONTENT_REPLAY_PREFIXES {
        if slug.starts_with(prefix) {
            return true;
        }
    }
    is_kimi_k3_model(&slug)
}

/// Whether an assistant message carries its reasoning back to the provider.
///
/// Only an assistant tool-call message inside the active turn, the messages
/// that follow the last user message, replays its reasoning: a thinking model
/// expects the reasoning it produced beside a tool call once the result is
/// returned. Assistant messages from earlier turns omit it, so their
/// serialized bytes stay stable and the provider can reuse the cached prefix
/// of the conversation.
fn replays_reasoning(
    message: &Message,
    position: usize,
    last_user_position: Option<usize>,
) -> bool {
    message.role == Role::Assistant
        && !message.tool_calls.is_empty()
        && last_user_position.is_some_and(|last_user| position > last_user)
}

fn message_body(
    message: &Message,
    reconciled_tool_call_id: Option<&str>,
    correct_mislabelled_images: bool,
    replay_reasoning: bool,
) -> Result<Value, ProviderError> {
    let role = wire_role(message.role);
    let mut value = Map::new();
    value.insert("role".to_owned(), json!(role));
    value.insert(
        "content".to_owned(),
        message_content(message, correct_mislabelled_images)?,
    );
    if !message.tool_calls.is_empty() {
        let calls = message
            .tool_calls
            .iter()
            .map(|call| {
                Ok(json!({
                    "id": assistant_wire_tool_call_id(&call.id)?,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": arguments_string(&call.arguments),
                    }
                }))
            })
            .collect::<Result<Vec<_>, ProviderError>>()?;
        value.insert("tool_calls".to_owned(), Value::Array(calls));
    }
    if replay_reasoning
        && let Some(reasoning) = message
            .reasoning
            .as_deref()
            .filter(|reasoning| !reasoning.is_empty())
    {
        value.insert("reasoning_content".to_owned(), json!(reasoning));
    }
    if message.role == Role::Tool {
        if let Some(id) = reconciled_tool_call_id.or(message.tool_call_id.as_deref()) {
            value.insert("tool_call_id".to_owned(), json!(id));
        }
        if let Some(name) = &message.name {
            value.insert("name".to_owned(), json!(name));
        }
    }
    Ok(Value::Object(value))
}

fn arguments_string(arguments: &Value) -> String {
    match arguments {
        Value::String(raw) => raw.clone(),
        other => other.to_string(),
    }
}

#[derive(Debug, Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

// Vertex/Google OpenAI-compatible thought deltas flag `content` with
// `extra_content.google.thought: true` (or flat `extra_content.thought: true`).
fn is_google_thought_delta(obj: &Value) -> bool {
    let Some(extra) = obj.get("extra_content").and_then(Value::as_object) else {
        return false;
    };
    if let Some(google) = extra.get("google").and_then(Value::as_object) {
        return google.get("thought") == Some(&Value::Bool(true));
    }
    extra.get("thought") == Some(&Value::Bool(true))
}

fn nonblank_refusal(obj: &Value) -> Option<&str> {
    obj.get("refusal")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
}

fn content_is_refusal(obj: &Value, content: &str) -> bool {
    nonblank_refusal(obj).is_some_and(|refusal| refusal.trim() == content.trim())
}

/// A content payload split into visible answer text and Google thought text.
#[derive(Debug, Default, PartialEq, Eq)]
struct GoogleContent {
    content: String,
    thought: String,
    thought_marked: bool,
}

/// Return whether a content part itself carries a Google thought marker.
fn is_google_thought_part(part: &Value) -> bool {
    part.get("thought") == Some(&Value::Bool(true)) || is_google_thought_delta(part)
}

/// Split a content payload into visible answer text and Google thought text.
///
/// A message or delta marked as a thought is entirely thought. Otherwise each
/// text part carrying its own marker is thought and every remaining part is
/// visible answer text. Both sides are decoded with [`coerce_content_text`],
/// which preserves part order and skips typed reasoning blocks.
fn split_google_content(obj: &Value, raw_content: &Value) -> GoogleContent {
    let whole_thought = is_google_thought_delta(obj);
    let Some(parts) = raw_content.as_array() else {
        let text = coerce_content_text(raw_content);
        return if whole_thought {
            GoogleContent {
                content: String::new(),
                thought: text,
                thought_marked: true,
            }
        } else {
            GoogleContent {
                content: text,
                thought: String::new(),
                thought_marked: false,
            }
        };
    };
    let mut visible = Vec::new();
    let mut thought = Vec::new();
    let mut thought_marked = whole_thought;
    for part in parts {
        if whole_thought || is_google_thought_part(part) {
            thought_marked = true;
            thought.push(part.clone());
        } else {
            visible.push(part.clone());
        }
    }
    GoogleContent {
        content: coerce_content_text(&Value::Array(visible)),
        thought: coerce_content_text(&Value::Array(thought)),
        thought_marked,
    }
}

/// Drop content that merely repeats the delta's structured refusal.
fn without_refusal_copy(obj: &Value, content: String) -> String {
    if content.is_empty() || content_is_refusal(obj, &content) {
        String::new()
    } else {
        content
    }
}

/// Merge thought text onto a prior reasoning carrier unless it repeats the
/// delta's structured refusal.
fn merge_thought_text(obj: &Value, prior: Option<String>, thought: &str) -> Option<String> {
    if thought.is_empty() || content_is_refusal(obj, thought) {
        return prior;
    }
    merge_reasoning_text(prior, thought)
}

/// Metered usage carried by a completed Chat reply whose `choices` array is empty.
///
/// A nonempty router timeout shim is a different shape and stays a protocol
/// error, as does an empty reply without positive prompt or completion tokens.
fn metered_empty_completion_usage(value: &Value) -> Option<TokenUsage> {
    let choices = value.get("choices")?.as_array()?;
    if !choices.is_empty() {
        return None;
    }
    let usage = value.get("usage")?;
    let usage = parse_openai_usage_snapshot(usage)?;
    (usage.input_tokens > 0 || usage.output_tokens > 0).then_some(usage)
}

/// Whether a Chat reply is empty-but-metered rather than a protocol failure.
fn is_metered_empty_completion(value: &Value) -> bool {
    metered_empty_completion_usage(value).is_some()
}

#[cfg(test)]
fn parse_response(default_model: &str, value: &Value) -> Result<ChatResponse, ProviderError> {
    parse_response_metadata(default_model, value).map(ProviderCompletion::into_response)
}

fn parse_response_metadata(
    default_model: &str,
    value: &Value,
) -> Result<ProviderCompletion, ProviderError> {
    // A provider can complete a metered Chat request with no choices at all. The
    // caller must book that usage before retry/fallback changes routes, so return
    // an empty assistant reply instead of an unbilled protocol error. The blank
    // stop keeps the reply out of the next request's context.
    let metered_empty_usage = metered_empty_completion_usage(value);
    if is_metered_empty_completion(value)
        && let Some(usage) = metered_empty_usage
    {
        let model = value
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(default_model)
            .to_owned();
        return Ok(ProviderCompletion::with_metadata(
            ChatResponse {
                message: Message::assistant(String::new(), None, Vec::new()),
                usage,
                finish_reason: "stop".to_owned(),
                model,
            },
            CompletionMetadata::default(),
        ));
    }
    let message = value
        .pointer("/choices/0/message")
        .ok_or_else(|| protocol_error("OpenAI response has no choices[0].message", None))?;
    let raw_content = message.get("content").cloned().unwrap_or(Value::Null);
    let mut metadata = CompletionMetadata::default();
    metadata.record_content_blocks(&raw_content);
    let GoogleContent {
        content: visible_content,
        thought,
        thought_marked,
    } = split_google_content(message, &raw_content);
    let separate_reasoning = message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .filter(|text| !text.is_empty());
    metadata.record_separate_reasoning(separate_reasoning.is_some());
    let typed_reasoning = typed_block_reasoning(&raw_content, false);
    let reasoning =
        separate_reasoning.or_else(|| (!typed_reasoning.is_empty()).then_some(typed_reasoning));
    if thought_marked {
        metadata.record_google_thought();
    }
    let mut content = without_refusal_copy(message, visible_content);
    let mut reasoning = merge_thought_text(message, reasoning, &thought);

    let mut pending = BTreeMap::new();
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        if calls.len() > MAX_PENDING_TOOL_CALLS {
            return Err(ProviderError::Protocol(format!(
                "OpenAI response exceeded maximum of {MAX_PENDING_TOOL_CALLS} tool calls"
            )));
        }
        for (position, call) in calls.iter().enumerate() {
            accumulate_tool_call(&mut pending, position as u64, call, None)?;
        }
    }
    let tool_calls = finish_tool_calls(pending);
    let structured_refusal = nonblank_refusal(message);
    if let Some(refusal) = structured_refusal {
        // A refusal can be split from the text it duplicates: a thought part
        // may arrive in `content` while the terminal refusal arrives in its
        // own field. Compare the completed carriers, not just one part, so a
        // duplicated refusal never survives as visible text or reasoning.
        content = strip_refusal_copy(&content, refusal);
        if let Some(existing) = reasoning.take() {
            let stripped = strip_refusal_copy(&existing, refusal);
            reasoning = (!stripped.is_empty()).then_some(stripped);
        }
    }
    let has_kept_call = has_kept_tool_call(&tool_calls);
    // Thought-flagged content is not visible, so it cannot stop a structured
    // refusal from being the whole reply. A genuine thought that arrived beside
    // the refusal stays reasoning; only the refusal text itself is discarded.
    let refusal_replaces_content =
        recovered_refusal(&raw_content, structured_refusal, has_kept_call).is_some()
            || (metadata.google_thought() && structured_refusal.is_some() && !has_kept_call);
    if refusal_replaces_content {
        // The refusal is a terminal signal, not visible assistant content.
        // Callers decide what to persist; keeping the response content empty
        // preserves the refusal-only contract for every existing consumer.
        metadata.record_refusal_replaces_content();
        content.clear();
        if !metadata.google_thought()
            && metadata.typed_reasoning()
            && !metadata.separate_reasoning()
        {
            // The transport replaced the content list with the refusal, so
            // intake never saw its typed thinking. A separate reasoning field
            // and Google thought text still survive.
            reasoning = None;
        }
    }
    let finish_reason = if structured_refusal.is_some() {
        "refusal".to_owned()
    } else {
        value
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .unwrap_or("stop")
            .to_owned()
    };
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_owned();
    Ok(ProviderCompletion::with_metadata(
        ChatResponse {
            message: Message::assistant(content, reasoning, tool_calls),
            usage: reported_usage_object(value)
                .and_then(parse_openai_usage_snapshot)
                .unwrap_or_default(),
            finish_reason,
            model,
        },
        metadata,
    ))
}

/// Chat Completions usage counters read from a usage object.
///
/// Every counter listed here is validated as one snapshot: a value that is
/// present and non-null but is not a non-negative integer discards the whole
/// reading. A null or missing counter counts as absent.
const OPENAI_USAGE_COUNTER_PATHS: [&str; 11] = [
    "/prompt_tokens",
    "/input_tokens",
    "/completion_tokens",
    "/output_tokens",
    "/prompt_tokens_details/cached_tokens",
    "/prompt_tokens_details/cache_write_tokens",
    "/prompt_cache_hit_tokens",
    "/cache_creation_input_tokens",
    "/cache_creation/ephemeral_5m_input_tokens",
    "/cache_creation/ephemeral_1h_input_tokens",
    "/completion_tokens_details/reasoning_tokens",
];

fn openai_usage_counter(usage: &Value, path: &str) -> Option<u64> {
    usage
        .pointer(path)
        .filter(|value| !value.is_null())
        .and_then(Value::as_u64)
}

fn has_openai_usage_counter(usage: &Value, path: &str) -> bool {
    usage.pointer(path).is_some_and(|value| !value.is_null())
}

fn openai_usage_alias(usage: &Value, paths: &[&str]) -> u64 {
    paths
        .iter()
        .find_map(|path| openai_usage_counter(usage, path))
        .unwrap_or(0)
}

fn parse_openai_usage_snapshot(usage: &Value) -> Option<TokenUsage> {
    if !usage.is_object() {
        return None;
    }
    for key in [
        "cache_creation",
        "prompt_tokens_details",
        "input_tokens_details",
        "completion_tokens_details",
        "output_tokens_details",
    ] {
        if usage
            .get(key)
            .is_some_and(|value| !value.is_null() && !value.is_object())
        {
            return None;
        }
    }
    let mut counters = 0_usize;
    for path in OPENAI_USAGE_COUNTER_PATHS {
        if has_openai_usage_counter(usage, path) {
            counters = counters.saturating_add(1);
            openai_usage_counter(usage, path)?;
        }
    }
    if counters == 0 {
        return None;
    }
    let split_cache_write = [
        "/cache_creation/ephemeral_1h_input_tokens",
        "/cache_creation/ephemeral_5m_input_tokens",
    ]
    .into_iter()
    .filter_map(|path| openai_usage_counter(usage, path))
    .fold(None, |total, value| {
        Some(total.map_or(value, |current: u64| current.saturating_add(value)))
    });
    let prompt_total = openai_usage_alias(usage, &["/prompt_tokens", "/input_tokens"]);
    let output_tokens = openai_usage_alias(usage, &["/completion_tokens", "/output_tokens"]);
    // OpenAI nests the cache read under `prompt_tokens_details`; DeepSeek
    // reports it as a top-level `prompt_cache_hit_tokens`. The OpenAI spelling
    // wins when an endpoint carries both.
    let cache_read_tokens = openai_usage_alias(
        usage,
        &[
            "/prompt_tokens_details/cached_tokens",
            "/prompt_cache_hit_tokens",
        ],
    );
    let cache_write_tokens = split_cache_write
        .or_else(|| openai_usage_counter(usage, "/prompt_tokens_details/cache_write_tokens"))
        .or_else(|| openai_usage_counter(usage, "/cache_creation_input_tokens"))
        .unwrap_or(0);
    let reasoning_tokens =
        openai_usage_counter(usage, "/completion_tokens_details/reasoning_tokens").unwrap_or(0);
    let cached = cache_read_tokens.saturating_add(cache_write_tokens);
    // Some OpenAI-compatible gateways report the uncached input alone as
    // `prompt_tokens` and the real sum as `total_tokens`. When that total proves
    // the reading, the cached tokens belong to the prompt again. Only the cache
    // read is folded into the prompt figure: the cache write stays in its own
    // field, where a whole-prompt reader adds it once, so folding it in here as
    // well would count it twice. `input_tokens` plus `cache_write_tokens` is
    // then the whole prompt with every bucket counted once.
    let input_tokens = if total_proves_exclusive_prompt(
        usage,
        prompt_total,
        output_tokens,
        cached,
        reasoning_tokens,
    ) {
        prompt_total.saturating_add(cache_read_tokens)
    } else {
        prompt_total
    };
    Some(TokenUsage {
        input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write_tokens,
        reasoning_tokens,
    })
}

/// The usage object a Chat reply or stream chunk actually reports.
///
/// Moonshot/Kimi and gateways copying them sometimes put the metered counts
/// inside `choices[0].usage` while the top-level `usage` is absent or empty.
/// Real counts at the top level win; otherwise the choice object is read, so a
/// running count inside a choice never hides a genuine usage trailer and an
/// empty top-level report never hides counts in another spot.
fn reported_usage_object(value: &Value) -> Option<&Value> {
    let top = value.get("usage").filter(|usage| !usage.is_null());
    if top.and_then(parse_openai_usage_snapshot).is_some() {
        return top;
    }
    let inner = value
        .pointer("/choices/0/usage")
        .filter(|usage| !usage.is_null());
    if inner.and_then(parse_openai_usage_snapshot).is_some() {
        inner
    } else {
        top
    }
}

/// Whether a Chat usage total proves that `prompt_tokens` leaves the cache out.
///
/// Only a `total_tokens` exactly equal to prompt + cache read + cache write +
/// output proves that the gateway reported the uncached input alone. A server
/// that adds reasoning tokens to the total alone keeps the OpenAI reading, and
/// so does a cumulative cache counter larger than the prompt: its total never
/// matches, so the count stays as reported.
fn total_proves_exclusive_prompt(
    usage: &Value,
    prompt_total: u64,
    output_tokens: u64,
    cached: u64,
    reasoning_tokens: u64,
) -> bool {
    if cached == 0 || cached == reasoning_tokens {
        return false;
    }
    let expected = prompt_total
        .saturating_add(cached)
        .saturating_add(output_tokens);
    openai_usage_counter(usage, "/total_tokens").is_some_and(|total| total == expected)
}

fn merge_openai_stream_usage(state: &mut OpenAiStreamState, update: &Value) {
    if let Some(usage) = parse_openai_usage_snapshot(update) {
        state.usage = usage;
        state.has_usage_snapshot = true;
    } else if !state.has_usage_snapshot {
        state.usage = TokenUsage::default();
        state.has_usage_snapshot = true;
    }
}

#[derive(Default)]
#[allow(clippy::struct_excessive_bools)]
struct OpenAiStreamState {
    content: String,
    reasoning: String,
    refusal: String,
    pending: BTreeMap<u64, PendingToolCall>,
    metadata: CompletionMetadata,
    usage: TokenUsage,
    has_usage_snapshot: bool,
    metered_empty_choices: bool,
    finish_reason: Option<String>,
    finished: bool,
    saw_terminal_event: bool,
}

struct OpenAiStreamContext<'a> {
    sender: Option<&'a ChunkSender>,
    credential: Option<&'a str>,
    timing: &'a ApiAttemptTiming,
    budget: StreamBudget,
}

async fn parse_stream_metadata(
    default_model: &str,
    response: reqwest::Response,
    stream_tx: Option<ChunkSender>,
    credential: Option<&str>,
    timing: &ApiAttemptTiming,
) -> Result<ProviderCompletion, ProviderError> {
    parse_stream_with_limits_metadata(
        default_model,
        response,
        stream_tx,
        credential,
        timing,
        PROVIDER_STREAM_MAX_DURATION,
        MAX_SSE_LINES_PER_STREAM,
    )
    .await
}

#[cfg(test)]
async fn parse_stream_with_limits(
    default_model: &str,
    response: reqwest::Response,
    stream_tx: Option<ChunkSender>,
    credential: Option<&str>,
    timing: &ApiAttemptTiming,
    max_duration: Duration,
    max_lines: usize,
) -> Result<ChatResponse, ProviderError> {
    parse_stream_with_limits_metadata(
        default_model,
        response,
        stream_tx,
        credential,
        timing,
        max_duration,
        max_lines,
    )
    .await
    .map(ProviderCompletion::into_response)
}

async fn parse_stream_with_limits_metadata(
    default_model: &str,
    response: reqwest::Response,
    stream_tx: Option<ChunkSender>,
    credential: Option<&str>,
    timing: &ApiAttemptTiming,
    max_duration: Duration,
    max_lines: usize,
) -> Result<ProviderCompletion, ProviderError> {
    let mut bytes = response.bytes_stream();
    let stream_deadline = tokio::time::Instant::now() + max_duration;
    let mut line_count = 0_usize;
    let mut buffer = Vec::<u8>::new();
    let mut cursor = 0_usize;
    let mut state = OpenAiStreamState::default();
    let mut context = OpenAiStreamContext {
        sender: stream_tx.as_ref(),
        credential,
        timing,
        budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
    };
    while let Some(item) =
        next_sse_chunk_with_limits(&mut bytes, PROVIDER_STREAM_IDLE_TIMEOUT, stream_deadline)
            .await?
    {
        let incoming = item.map_err(|error| {
            transport_error(
                &format!("OpenAI stream failed: {}", error.without_url()),
                credential,
            )
        })?;
        if !incoming.is_empty() {
            timing.first_chunk();
        }
        if buffer
            .len()
            .saturating_sub(cursor)
            .saturating_add(incoming.len())
            > MAX_SSE_BUFFER_BYTES
        {
            return Err(sse_buffer_limit_error());
        }
        buffer.extend_from_slice(&incoming);
        while let Some(relative) = buffer[cursor..].iter().position(|byte| *byte == b'\n') {
            let line_end = cursor + relative;
            let mut slice = &buffer[cursor..line_end];
            cursor = line_end + 1;
            charge_sse_line(&mut line_count, max_lines)?;
            if slice.last() == Some(&b'\r') {
                slice = &slice[..slice.len() - 1];
            }
            let line = std::str::from_utf8(slice).map_err(|error| {
                protocol_error(format!("OpenAI stream was not UTF-8: {error}"), credential)
            })?;
            handle_stream_line(line, &mut state, &mut context).await?;
            if state.finished {
                break;
            }
        }
        if cursor > 0 {
            if cursor == buffer.len() {
                buffer.clear();
            } else {
                buffer.drain(..cursor);
            }
            cursor = 0;
        }
        if state.finished {
            break;
        }
    }
    if !state.finished && !buffer[cursor..].is_empty() {
        charge_sse_line(&mut line_count, max_lines)?;
        handle_trailing_line(&buffer[cursor..], &mut state, &context)?;
    }
    if !state.saw_terminal_event {
        return Err(ProviderError::Protocol(
            "provider SSE stream ended unexpectedly before terminal event".to_owned(),
        ));
    }
    finish_stream(default_model, state, stream_tx.as_ref(), timing).await
}

async fn handle_stream_line(
    line: &str,
    state: &mut OpenAiStreamState,
    context: &mut OpenAiStreamContext<'_>,
) -> Result<(), ProviderError> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(());
    }
    if data == "[DONE]" {
        state.finished = true;
        state.saw_terminal_event = true;
        return Ok(());
    }
    let value: Value = serde_json::from_str(data).map_err(|error| {
        protocol_error(
            format!("invalid OpenAI SSE JSON: {error}"),
            context.credential,
        )
    })?;
    if metered_empty_completion_usage(&value).is_some() {
        state.metered_empty_choices = true;
    }
    if let Some(stream_usage) = reported_usage_object(&value) {
        merge_openai_stream_usage(state, stream_usage);
    }
    if let Some(error) = value.get("error") {
        return Err(protocol_error(error.to_string(), context.credential));
    }
    if let Some(reason) = value.pointer("/choices/0/finish_reason")
        && !reason.is_null()
    {
        state.saw_terminal_event = true;
        if let Some(reason) = reason.as_str().filter(|reason| !reason.is_empty()) {
            state.finish_reason = Some(reason.to_owned());
        }
    }
    let Some(delta) = value.pointer("/choices/0/delta") else {
        stamp_finish_reason(&value, context.timing);
        return Ok(());
    };
    let empty_content = Value::Null;
    let raw_content = delta.get("content").unwrap_or(&empty_content);
    state.metadata.record_content_blocks(raw_content);
    let separate_reasoning = delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .filter(|text| !text.is_empty());
    state
        .metadata
        .record_separate_reasoning(separate_reasoning.is_some());
    // Mistral's native `/v1` stream delivers its reasoning as typed `thinking`
    // parts of `delta.content`. A delta is a fragment, so it is read exactly:
    // trimming or paragraph-joining would corrupt the streamed reasoning.
    let typed_reasoning = typed_fragment_reasoning(raw_content);
    let base_reasoning =
        separate_reasoning.or_else(|| (!typed_reasoning.is_empty()).then_some(typed_reasoning));
    let GoogleContent {
        content: visible_delta,
        thought,
        thought_marked,
    } = split_google_content(delta, raw_content);
    if thought_marked {
        state.metadata.record_google_thought();
    }
    let content_delta = without_refusal_copy(delta, visible_delta);
    let reasoning_delta = merge_thought_text(delta, base_reasoning, &thought);
    let refusal_fragment = delta
        .get("refusal")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty());
    // Refusal mode engages the moment a chunk carries a structured refusal,
    // follows an already-accumulated refusal, or follows a refusal finish
    // reason. A refusal is terminal: it is never assistant text and never
    // replayable reasoning, so a refusal-mode chunk still accumulates its
    // carriers for the terminal completion but never emits live TextDelta or
    // ReasoningDelta events. Text or thought flushed before the first refusal
    // signal cannot be un-sent without buffering the entire stream; the
    // terminal completion strips any copy of the refusal from both carriers.
    let refusal_mode = refusal_fragment.is_some()
        || !state.refusal.is_empty()
        || state
            .finish_reason
            .as_deref()
            .is_some_and(is_refusal_finish);
    if !content_delta.is_empty() {
        context.budget.charge(content_delta.len())?;
        state.content.push_str(&content_delta);
        if !refusal_mode {
            context.timing.first_output(FirstOutputKind::Text);
            emit_chunk(
                context.sender,
                context.timing,
                &content_delta,
                None,
                false,
                None,
            )
            .await?;
        }
    }
    if let Some(refusal) = refusal_fragment {
        // A structured refusal can arrive split from the thought or answer
        // text it duplicates. Keep the accumulated refusal so finish_stream
        // can compare both finalized carriers, and charge it against the
        // stream budget like every other accumulated carrier so oversized
        // refusal fragments fail closed instead of bypassing memory bounds.
        context.budget.charge(refusal.len())?;
        state.refusal.push_str(refusal);
        context.timing.refusal_finish("refusal");
    }
    if let Some(text) = reasoning_delta.as_deref().filter(|text| !text.is_empty()) {
        context.budget.charge(text.len())?;
        state.reasoning.push_str(text);
        if !refusal_mode {
            context.timing.first_output(FirstOutputKind::Reasoning);
            emit_chunk(context.sender, context.timing, "", Some(text), false, None).await?;
        }
    }
    if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
        if calls.iter().any(tool_call_delta_has_output) {
            context.timing.first_output(FirstOutputKind::Tool);
        }
        for (position, call) in calls.iter().enumerate() {
            let index = call
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(position as u64);
            accumulate_tool_call(&mut state.pending, index, call, Some(&mut context.budget))?;
        }
    }
    stamp_finish_reason(&value, context.timing);
    Ok(())
}

fn handle_trailing_line(
    trailing_bytes: &[u8],
    state: &mut OpenAiStreamState,
    context: &OpenAiStreamContext<'_>,
) -> Result<(), ProviderError> {
    let line = std::str::from_utf8(trailing_bytes)
        .map_err(|error| {
            protocol_error(
                format!("OpenAI stream was not UTF-8: {error}"),
                context.credential,
            )
        })?
        .trim();
    if let Some(data) = line.strip_prefix("data:") {
        let data = data.trim();
        if data == "[DONE]" {
            state.saw_terminal_event = true;
        } else if !data.is_empty() {
            let value: Value = serde_json::from_str(data).map_err(|error| {
                protocol_error(
                    format!("invalid trailing OpenAI SSE JSON: {error}"),
                    context.credential,
                )
            })?;
            return Err(ProviderError::InvalidResponse(format!(
                "OpenAI stream ended with an unprocessed event: {}",
                scrub_and_truncate(
                    &value.to_string(),
                    context.credential,
                    MAX_SSE_EVENT_ERROR_CHARS,
                )
            )));
        }
    }
    Ok(())
}

async fn finish_stream(
    default_model: &str,
    state: OpenAiStreamState,
    sender: Option<&ChunkSender>,
    timing: &ApiAttemptTiming,
) -> Result<ProviderCompletion, ProviderError> {
    let has_kept_call = state
        .pending
        .values()
        .any(|call| !call.name.trim().is_empty());
    // A stream that ends on a metered usage event with no choices at all still
    // completed: report the normal stop so the caller books the usage and keeps
    // the blank reply out of the next request's context.
    let metered_empty = state.metered_empty_choices
        && state.content.trim().is_empty()
        && state.reasoning.trim().is_empty()
        && !has_kept_call;
    let finish_reason = timing
        .refusal_reason()
        .or_else(|| state.finish_reason.clone())
        .unwrap_or_else(|| {
            if metered_empty {
                "stop".to_owned()
            } else {
                String::new()
            }
        });
    emit_chunk(sender, timing, "", None, true, Some(finish_reason.as_str())).await?;
    let mut metadata = state.metadata;
    let mut content = state.content;
    let mut reasoning = state.reasoning;
    let refusal_active = timing.refusal_reason().is_some() || is_refusal_finish(&finish_reason);
    if refusal_active {
        // A structured refusal can arrive in a later delta than the thought or
        // answer text it duplicates. `handle_stream_line` never emits live
        // TextDelta or ReasoningDelta on a chunk that carries or follows a
        // refusal signal, but text or thought flushed before that first
        // signal cannot be un-sent without buffering the entire stream.
        // Compare the accumulated refusal with both finalized carriers so the
        // terminal completion - the replayable truth - never retains a
        // duplicated refusal.
        if !state.refusal.trim().is_empty() {
            content = strip_refusal_copy(&content, &state.refusal);
            reasoning = strip_refusal_copy(&reasoning, &state.refusal);
        }
        if content.trim().is_empty() && !has_kept_call {
            metadata.record_refusal_replaces_content();
            if !metadata.google_thought() && !metadata.separate_reasoning() {
                // Typed thinking in content the transport replaced with a
                // refusal must not survive replay. Google thought text and a
                // separate reasoning field do survive beside the refusal.
                reasoning.clear();
            }
        }
    }
    let signed_only =
        metadata.signed_thinking() && !metadata.separate_reasoning() && !metadata.google_thought();
    let reasoning_opt = if reasoning.is_empty() || signed_only {
        None
    } else {
        Some(reasoning)
    };
    Ok(ProviderCompletion::with_metadata(
        ChatResponse {
            message: Message::assistant(content, reasoning_opt, finish_tool_calls(state.pending)),
            usage: state.usage,
            finish_reason,
            model: default_model.to_owned(),
        },
        metadata,
    ))
}

fn accumulate_tool_call(
    pending: &mut BTreeMap<u64, PendingToolCall>,
    index: u64,
    call: &Value,
    mut budget: Option<&mut StreamBudget>,
) -> Result<(), ProviderError> {
    if let Some(budget) = budget.as_deref() {
        budget.check_tool_call_count(pending.len(), !pending.contains_key(&index))?;
    }
    let builder = pending.entry(index).or_default();
    if let Some(id) = call.get("id").and_then(Value::as_str)
        && !id.is_empty()
    {
        if let Some(budget) = budget.as_deref_mut() {
            budget.replace(builder.id.len(), id.len())?;
        }
        id.clone_into(&mut builder.id);
    }
    let function = call.get("function").unwrap_or(call);
    if let Some(name) = function.get("name").and_then(Value::as_str) {
        if let Some(budget) = budget.as_deref_mut() {
            budget.charge(name.len())?;
        }
        builder.name.push_str(name);
    }
    if let Some(arguments) = function.get("arguments") {
        match arguments {
            Value::String(fragment) => {
                if let Some(budget) = budget.as_deref_mut() {
                    budget.charge(fragment.len())?;
                }
                builder.arguments.push_str(fragment);
            }
            Value::Null => {}
            complete => {
                if builder.arguments.is_empty() {
                    let serialized = complete.to_string();
                    if let Some(budget) = budget {
                        budget.charge(serialized.len())?;
                    }
                    builder.arguments = serialized;
                }
            }
        }
    }
    Ok(())
}

fn finish_tool_calls(pending: BTreeMap<u64, PendingToolCall>) -> Vec<ToolCall> {
    pending
        .into_iter()
        .filter(|(_, call)| !call.id.is_empty() || !call.name.is_empty())
        .map(|(index, call)| ToolCall {
            id: if call.id.is_empty() {
                format!("call_{index}")
            } else {
                call.id
            },
            name: call.name,
            arguments: if call.arguments.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&call.arguments).unwrap_or(Value::String(call.arguments))
            },
        })
        .collect()
}

async fn emit_chunk(
    sender: Option<&ChunkSender>,
    timing: &ApiAttemptTiming,
    delta: &str,
    reasoning: Option<&str>,
    done: bool,
    finish_reason: Option<&str>,
) -> Result<(), ProviderError> {
    if !delta.is_empty() {
        send_stream_chunk(sender, StreamChunk::TextDelta(delta.to_owned())).await?;
    }
    if let Some(text) = reasoning
        && !text.is_empty()
    {
        send_stream_chunk(sender, StreamChunk::ReasoningDelta(text.to_owned())).await?;
    }
    if done {
        let finish_reason = finish_reason
            .map(str::to_owned)
            .or_else(|| timing.refusal_reason())
            .unwrap_or_default();
        send_stream_chunk(sender, StreamChunk::Done { finish_reason }).await?;
    }
    Ok(())
}

fn stamp_finish_reason(value: &Value, timing: &ApiAttemptTiming) {
    if let Some(reason) = value
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
    {
        timing.refusal_finish(reason);
    }
}

fn tool_call_delta_has_output(call: &Value) -> bool {
    let non_empty_str = |value: Option<&Value>| {
        value
            .and_then(Value::as_str)
            .is_some_and(|text| !text.is_empty())
    };
    non_empty_str(call.get("id"))
        || non_empty_str(call.pointer("/function/name"))
        || non_empty_str(call.pointer("/function/arguments"))
        || non_empty_str(call.get("name"))
        || non_empty_str(call.get("arguments"))
}

pub(crate) fn status_error(
    status: StatusCode,
    body: &str,
    retry_after: Option<std::time::Duration>,
) -> ProviderError {
    let code = status.as_u16();
    let msg = format!("HTTP {code}: {body}");
    if status == StatusCode::TOO_MANY_REQUESTS {
        ProviderError::RateLimited {
            message: msg,
            retry_after,
        }
    } else if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        ProviderError::Auth(msg)
    } else {
        ProviderError::Http(msg)
    }
}

pub(crate) fn provider_status(error: &ProviderError) -> Option<StatusCode> {
    let msg = match error {
        ProviderError::Http(msg) | ProviderError::Auth(msg) => msg,
        ProviderError::RateLimited { message, .. } => message,
        _ => return None,
    };
    let rest = msg.strip_prefix("HTTP ")?;
    let code_str = rest.split(':').next()?.trim();
    let code = code_str.parse::<u16>().ok()?;
    StatusCode::from_u16(code).ok()
}

fn sse_buffer_limit_error() -> ProviderError {
    ProviderError::Protocol("SSE stream frame exceeded maximum buffer size".to_owned())
}

#[allow(dead_code)]
fn _timeout_constructible(_: Duration) -> Option<HermesError> {
    None
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::http::HeaderValue;
    use axum::{Router, extract::State, http::HeaderMap, response::IntoResponse, routing::post};
    use tokio::sync::Notify;
    use zeroize::Zeroizing;

    use crate::catalog::merge_header_layers;
    use crate::credential_reload::FileCredentialReload;
    use crate::failure::TurnFastRetryState;
    use crate::llm_http_response::{
        LLM_HTTP_RESPONSE_HOOK, LlmHttpResponseEvent, MAX_RESPONSE_HEADER_VALUE_BYTES,
        MAX_RESPONSE_HEADERS, register_llm_http_response_observer,
    };

    use super::*;

    const CHAT_COMPLETION_BODY: &str = concat!(
        "{\"model\":\"test-model\",\"choices\":[",
        "{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},",
        "\"finish_reason\":\"stop\"}]}"
    );

    #[derive(Clone)]
    struct MockPool {
        replies: Arc<Mutex<VecDeque<StatusCode>>>,
        retry_after: Arc<Mutex<VecDeque<Option<String>>>>,
        requests: Arc<AtomicUsize>,
        keys: Arc<Mutex<Vec<String>>>,
        bodies: Arc<Mutex<Vec<String>>>,
    }

    async fn pool_handler(
        State(mock): State<MockPool>,
        headers: HeaderMap,
        body: String,
    ) -> impl IntoResponse {
        mock.requests.fetch_add(1, Ordering::SeqCst);
        mock.bodies.lock().unwrap().push(body);
        let key = headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        mock.keys.lock().unwrap().push(key);
        let status = mock
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let retry_after = mock.retry_after.lock().unwrap().pop_front().flatten();
        let response_body = if status == StatusCode::OK {
            CHAT_COMPLETION_BODY
        } else {
            "rejected"
        };
        let mut response_headers = HeaderMap::new();
        response_headers.insert("content-type", HeaderValue::from_static("application/json"));
        if let Some(retry_after) = retry_after {
            response_headers.insert("retry-after", HeaderValue::from_str(&retry_after).unwrap());
        }
        (status, response_headers, response_body)
    }

    async fn mock_pool(replies: Vec<StatusCode>) -> (MockPool, String) {
        mock_pool_with_retry_after(
            replies
                .into_iter()
                .map(|status| (status, None))
                .collect::<Vec<_>>(),
        )
        .await
    }

    async fn mock_pool_with_retry_after(
        replies: Vec<(StatusCode, Option<&str>)>,
    ) -> (MockPool, String) {
        let (replies, retry_after): (Vec<_>, Vec<_>) = replies
            .into_iter()
            .map(|(status, retry_after)| (status, retry_after.map(str::to_owned)))
            .unzip();
        let mock = MockPool {
            replies: Arc::new(Mutex::new(replies.into())),
            retry_after: Arc::new(Mutex::new(retry_after.into())),
            requests: Arc::new(AtomicUsize::new(0)),
            keys: Arc::new(Mutex::new(Vec::new())),
            bodies: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/v1/chat/completions", post(pool_handler))
            .with_state(mock.clone());
        (mock, spawn_server(app).await)
    }

    #[derive(Clone)]
    struct RetryMock {
        replies: Arc<Mutex<VecDeque<StatusCode>>>,
        requests: Arc<AtomicUsize>,
    }

    const CLOUDFLARE_EDGE_PAGE: &str = "<!DOCTYPE html><html><head><title>520 Web server is down</title></head>\
<body><h1>520 Web server is down</h1><p>cloudflare</p></body></html>";

    async fn retry_handler(State(mock): State<RetryMock>) -> impl IntoResponse {
        mock.requests.fetch_add(1, Ordering::SeqCst);
        let status = mock
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        if status == StatusCode::OK {
            (
                status,
                [("content-type", "application/json")],
                CHAT_COMPLETION_BODY,
            )
        } else {
            (
                status,
                [("content-type", "text/html")],
                CLOUDFLARE_EDGE_PAGE,
            )
        }
    }

    async fn retry_mock(replies: Vec<StatusCode>) -> (RetryMock, String) {
        let mock = RetryMock {
            replies: Arc::new(Mutex::new(replies.into())),
            requests: Arc::new(AtomicUsize::new(0)),
        };
        let app = Router::new()
            .route("/v1/chat/completions", post(retry_handler))
            .with_state(mock.clone());
        (mock, spawn_server(app).await)
    }

    fn retry_provider(base_url: &str, base_delay_ms: u64) -> OpenAiCompatibleProvider {
        OpenAiCompatibleProvider::new(
            "openai-test",
            base_url,
            true,
            CredentialPool::new(Vec::new()),
            RetryConfig {
                max_retries: 5,
                base_delay_ms,
                max_delay_ms: base_delay_ms,
            },
        )
        .unwrap()
    }

    fn pool_provider(base_url: &str, keys: &[&str]) -> OpenAiCompatibleProvider {
        pool_provider_with_retry(base_url, keys, 0, 1)
    }

    fn pool_provider_with_retry(
        base_url: &str,
        keys: &[&str],
        max_retries: usize,
        base_delay_ms: u64,
    ) -> OpenAiCompatibleProvider {
        let pool = CredentialPool::new(
            keys.iter()
                .map(|key| Zeroizing::new((*key).to_owned()))
                .collect(),
        );
        let retry = RetryConfig {
            max_retries,
            base_delay_ms,
            max_delay_ms: base_delay_ms,
        };
        OpenAiCompatibleProvider::new("openai-test", base_url, true, pool, retry).unwrap()
    }

    fn reset_request_body_serializations() {
        REQUEST_BODY_SERIALIZATIONS.with(|count| count.set(0));
    }

    fn request_body_serializations() -> usize {
        REQUEST_BODY_SERIALIZATIONS.with(std::cell::Cell::get)
    }

    async fn chat(provider: &OpenAiCompatibleProvider) -> Result<ChatResponse, ProviderError> {
        provider.chat_inner(&request(false), None, None).await
    }

    fn request(stream: bool) -> ChatRequest {
        ChatRequest {
            model: "test-model".to_owned(),
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            max_tokens: Some(16),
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

    fn provider(base_url: &str) -> OpenAiCompatibleProvider {
        OpenAiCompatibleProvider::new(
            "openai-test",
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

    async fn spawn_server(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{address}/v1")
    }

    fn test_response<S>(stream: S) -> reqwest::Response
    where
        S: futures_util::Stream<Item = Result<Vec<u8>, std::convert::Infallible>> + Send + 'static,
    {
        axum::http::Response::new(reqwest::Body::wrap_stream(stream)).into()
    }

    #[tokio::test]
    async fn stream_rejects_keepalive_and_empty_line_flood() {
        let body = ": keepalive\n\n".repeat(3).into_bytes();
        let response = test_response(futures_util::stream::iter([Ok::<
            Vec<u8>,
            std::convert::Infallible,
        >(body)]));
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
        let error = parse_stream_with_limits(
            "test-model",
            response,
            None,
            None,
            &timing,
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
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
        let error = parse_stream_with_limits(
            "test-model",
            test_response(stream),
            None,
            None,
            &timing,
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
            b"data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n".to_vec(),
            b"data: {\"choices\":[{\"delta\":{\"content\":\"second\"}}]}\n\n".to_vec(),
            b"data: {\"choices\":[{\"delta\":{\"content\":\"third\"}}]}\n\n".to_vec(),
        ]);
        let release_second = Arc::new(Notify::new());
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
            let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
            parse_stream_with_limits(
                "test-model",
                test_response(stream),
                Some(sender),
                None,
                &timing,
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
    async fn parse_stream_rejects_abrupt_eof_after_partial_delta() {
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"truncated\"}}]}\n\n";
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || async move { ([("content-type", "text/event-stream")], body) }),
        );
        let provider = provider(&spawn_server(app).await);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        drop(cancel_tx);

        let error = provider
            .chat_inner(&request(true), None, Some(cancel_rx))
            .await
            .unwrap_err();

        assert!(
            matches!(&error, ProviderError::Protocol(message) if message.contains(
                "provider SSE stream ended unexpectedly before terminal event"
            )),
            "{error}"
        );
    }

    #[tokio::test]
    async fn chat_inner_cancels_in_flight_request_promptly() {
        let started = Arc::new(Notify::new());
        let request_started = Arc::clone(&started);
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let started = Arc::clone(&request_started);
                async move {
                    started.notify_one();
                    std::future::pending::<()>().await;
                }
            }),
        );
        let provider = provider(&spawn_server(app).await);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let task = tokio::spawn(async move {
            provider
                .chat_inner(&request(false), None, Some(cancel_rx))
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();

        cancel_tx.send(true).unwrap();
        let result = tokio::time::timeout(Duration::from_millis(500), task)
            .await
            .expect("in-flight request was not cancelled promptly")
            .unwrap();

        assert!(
            matches!(&result, Err(ProviderError::Cancelled(_))),
            "{result:?}"
        );
    }

    #[tokio::test]
    async fn stream_retains_signed_google_veto_until_finish() {
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
        let mut state = OpenAiStreamState::default();
        let mut context = OpenAiStreamContext {
            sender: None,
            credential: None,
            timing: &timing,
            budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
        };
        let line = format!(
            "data: {}",
            json!({
                "choices": [{
                    "delta": {
                        "content": [
                            {"type": "thinking", "thinking": "signed plan", "signature": "SIG"},
                            {"type": "text", "text": "private thought"}
                        ],
                        "extra_content": {"google": {"thought": true}}
                    }
                }]
            })
        );
        handle_stream_line(&line, &mut state, &mut context)
            .await
            .unwrap();
        assert_eq!(state.content, "");
        assert_eq!(state.reasoning, "private thought");
        assert!(state.metadata.typed_reasoning());
        assert!(state.metadata.signed_thinking());
        assert!(state.metadata.google_thought());

        let completion = finish_stream("test-model", state, None, &timing)
            .await
            .unwrap();
        assert_eq!(completion.response.message.content, "");
        assert_eq!(
            completion.response.message.reasoning.as_deref(),
            Some("private thought")
        );
        assert!(completion.metadata.reasoning_promotion_veto());
    }

    #[tokio::test]
    async fn streamed_mistral_thinking_parts_concatenate_exactly() {
        let timing = ApiAttemptTiming::new("openai-test", "mistral-large-latest", true);
        let mut state = OpenAiStreamState::default();
        let mut context = OpenAiStreamContext {
            sender: None,
            credential: None,
            timing: &timing,
            budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
        };
        // Native Mistral streams its reasoning as typed thinking parts of
        // `delta.content`; each delta is a fragment, so the exact bytes must
        // concatenate without trimming or a paragraph separator.
        for fragment in ["Weigh ", "the units", " again."] {
            let line = format!(
                "data: {}",
                json!({"choices": [{"delta": {"content": [{
                    "type": "thinking",
                    "thinking": [{"type": "text", "text": fragment}]
                }]}}]})
            );
            handle_stream_line(&line, &mut state, &mut context)
                .await
                .unwrap();
        }
        let answer = format!(
            "data: {}",
            json!({"choices": [{"delta": {"content": [
                {"type": "text", "text": "The answer."}
            ]}}]})
        );
        handle_stream_line(&answer, &mut state, &mut context)
            .await
            .unwrap();

        assert_eq!(state.reasoning, "Weigh the units again.");
        assert_eq!(state.content, "The answer.");
        // Typed thinking is not a separate reasoning field on the wire, so the
        // signed-thinking veto must not engage.
        assert!(!state.metadata.separate_reasoning());
        assert!(!state.metadata.signed_thinking());

        let completion = finish_stream("test-model", state, None, &timing)
            .await
            .unwrap();
        assert_eq!(completion.response.message.content, "The answer.");
        assert_eq!(
            completion.response.message.reasoning.as_deref(),
            Some("Weigh the units again.")
        );
    }

    #[tokio::test]
    async fn split_google_thought_refusal_never_survives_in_final_reasoning() {
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let mut state = OpenAiStreamState::default();
        let mut context = OpenAiStreamContext {
            sender: Some(&tx),
            credential: None,
            timing: &timing,
            budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
        };
        let refusal = "I cannot assist with that.";
        for event in [
            json!({"choices": [{"delta": {
                "content": refusal,
                "extra_content": {"google": {"thought": true}}
            }}]}),
            json!({"choices": [{"delta": {"refusal": refusal}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ] {
            let line = format!("data: {event}");
            handle_stream_line(&line, &mut state, &mut context)
                .await
                .unwrap();
        }
        assert_eq!(state.content, "");
        assert_eq!(state.reasoning, refusal);
        assert_eq!(state.refusal, refusal);
        assert!(state.metadata.google_thought());

        let completion = finish_stream("test-model", state, Some(&tx), &timing)
            .await
            .unwrap();
        assert_eq!(completion.response.message.content, "");
        assert_eq!(completion.response.message.reasoning, None);
        assert_eq!(completion.response.finish_reason, "refusal");
        assert!(completion.metadata.refusal_replaces_content());

        drop(tx);
        let mut events = Vec::new();
        while let Some(event) = rx.recv().await {
            events.push(event);
        }
        // The thought delta is flushed before any refusal signal exists and
        // cannot be un-sent; the chunk carrying the refusal and every chunk
        // after it emit nothing, and the terminal event names the refusal.
        assert_eq!(
            events,
            vec![
                StreamChunk::ReasoningDelta(refusal.to_owned()),
                StreamChunk::Done {
                    finish_reason: "refusal".to_owned(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn split_structured_refusal_never_survives_in_visible_content() {
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let mut state = OpenAiStreamState::default();
        let mut context = OpenAiStreamContext {
            sender: Some(&tx),
            credential: None,
            timing: &timing,
            budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
        };
        let refusal = "I cannot assist with that.";
        for event in [
            json!({"choices": [{"delta": {"content": refusal}}]}),
            json!({"choices": [{"delta": {"refusal": refusal}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ] {
            let line = format!("data: {event}");
            handle_stream_line(&line, &mut state, &mut context)
                .await
                .unwrap();
        }
        assert_eq!(state.content, refusal);
        assert_eq!(state.reasoning, "");

        let completion = finish_stream("test-model", state, Some(&tx), &timing)
            .await
            .unwrap();
        assert_eq!(completion.response.message.content, "");
        assert_eq!(completion.response.message.reasoning, None);
        assert_eq!(completion.response.finish_reason, "refusal");
        assert!(completion.metadata.refusal_replaces_content());

        drop(tx);
        let mut events = Vec::new();
        while let Some(event) = rx.recv().await {
            events.push(event);
        }
        // The answer-text delta is flushed before any refusal signal exists
        // and cannot be un-sent; the chunk carrying the refusal and every
        // chunk after it emit nothing, and the terminal event names the
        // refusal instead of a false success.
        assert_eq!(
            events,
            vec![
                StreamChunk::TextDelta(refusal.to_owned()),
                StreamChunk::Done {
                    finish_reason: "refusal".to_owned(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn refusal_chunk_never_emits_duplicates_carried_on_the_same_chunk() {
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let mut state = OpenAiStreamState::default();
        let mut context = OpenAiStreamContext {
            sender: Some(&tx),
            credential: None,
            timing: &timing,
            budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
        };
        let refusal = "I cannot assist with that.";
        for event in [
            // Content and reasoning duplicate the refusal on the very chunk
            // that carries the structured refusal field.
            json!({"choices": [{"delta": {
                "content": refusal,
                "reasoning": refusal,
                "refusal": refusal
            }}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "refusal"}]}),
        ] {
            let line = format!("data: {event}");
            handle_stream_line(&line, &mut state, &mut context)
                .await
                .unwrap();
        }
        assert_eq!(state.content, "");
        assert_eq!(state.refusal, refusal);

        let completion = finish_stream("test-model", state, Some(&tx), &timing)
            .await
            .unwrap();
        assert_eq!(completion.response.message.content, "");
        assert_eq!(completion.response.message.reasoning, None);
        assert_eq!(completion.response.finish_reason, "refusal");
        assert!(completion.metadata.refusal_replaces_content());

        drop(tx);
        let mut events = Vec::new();
        while let Some(event) = rx.recv().await {
            events.push(event);
        }
        // Zero duplicate refusal text leaks via TextDelta or ReasoningDelta,
        // and the terminal event carries the refusal finish reason.
        assert_eq!(
            events,
            vec![StreamChunk::Done {
                finish_reason: "refusal".to_owned(),
            }]
        );
    }

    #[tokio::test]
    async fn refusal_finish_reason_suppresses_live_text_on_the_terminating_chunk() {
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let mut state = OpenAiStreamState::default();
        let mut context = OpenAiStreamContext {
            sender: Some(&tx),
            credential: None,
            timing: &timing,
            budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
        };
        let refusal = "I cannot assist with that.";
        // A provider can deliver the refusal text as plain content on the
        // very chunk that terminates with a refusal finish reason and no
        // structured refusal field. The text must never reach the stream
        // channel, and the terminal completion keeps the provider's own
        // carriers while naming the refusal instead of a false success.
        let event = json!({"choices": [{
            "delta": {"content": refusal},
            "finish_reason": "content_filter"
        }]});
        let line = format!("data: {event}");
        handle_stream_line(&line, &mut state, &mut context)
            .await
            .unwrap();
        assert_eq!(state.content, refusal);
        assert_eq!(state.refusal, "");

        let completion = finish_stream("test-model", state, Some(&tx), &timing)
            .await
            .unwrap();
        assert_eq!(completion.response.message.content, refusal);
        assert_eq!(completion.response.finish_reason, "content_filter");

        drop(tx);
        let mut events = Vec::new();
        while let Some(event) = rx.recv().await {
            events.push(event);
        }
        assert_eq!(
            events,
            vec![StreamChunk::Done {
                finish_reason: "content_filter".to_owned(),
            }]
        );
    }

    #[tokio::test]
    async fn chunks_following_a_refusal_never_emit_text_or_reasoning() {
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let mut state = OpenAiStreamState::default();
        let mut context = OpenAiStreamContext {
            sender: Some(&tx),
            credential: None,
            timing: &timing,
            budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
        };
        let refusal = "I cannot assist with that.";
        for event in [
            json!({"choices": [{"delta": {"refusal": refusal}}]}),
            // The provider repeats the refusal as answer text and as thought
            // after the refusal has started; neither may reach the channel.
            json!({"choices": [{"delta": {"content": refusal}}]}),
            json!({"choices": [{"delta": {"reasoning": refusal}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "refusal"}]}),
        ] {
            let line = format!("data: {event}");
            handle_stream_line(&line, &mut state, &mut context)
                .await
                .unwrap();
        }
        assert_eq!(state.refusal, refusal);

        let completion = finish_stream("test-model", state, Some(&tx), &timing)
            .await
            .unwrap();
        assert_eq!(completion.response.message.content, "");
        assert_eq!(completion.response.message.reasoning, None);
        assert_eq!(completion.response.finish_reason, "refusal");
        assert!(completion.metadata.refusal_replaces_content());

        drop(tx);
        let mut events = Vec::new();
        while let Some(event) = rx.recv().await {
            events.push(event);
        }
        assert_eq!(
            events,
            vec![StreamChunk::Done {
                finish_reason: "refusal".to_owned(),
            }]
        );
    }

    #[tokio::test]
    async fn oversized_refusal_stream_fails_closed_against_the_stream_budget() {
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
        let mut state = OpenAiStreamState::default();
        let mut context = OpenAiStreamContext {
            sender: None,
            credential: None,
            timing: &timing,
            budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
        };
        let fragment = "a".repeat(MAX_SSE_ACCUMULATED_BYTES / 8);
        let mut failure = None;
        for index in 0..9 {
            let event = json!({"choices": [{"delta": {"refusal": fragment}}]});
            let line = format!("data: {event}");
            if let Err(error) = handle_stream_line(&line, &mut state, &mut context).await {
                failure = Some((index, error));
                break;
            }
        }
        let (index, error) = failure.expect("oversized refusal stream must fail closed");
        assert_eq!(index, 8, "the ninth fragment must exceed the budget");
        assert!(
            matches!(&error, ProviderError::Protocol(message) if message.contains(&format!(
                "exceeded maximum size of {MAX_SSE_ACCUMULATED_BYTES} bytes"
            ))),
            "{error}"
        );
        // The charge happens before accumulation, so the failing fragment is
        // never retained and the refusal stays within the budget.
        assert_eq!(state.refusal.len(), (MAX_SSE_ACCUMULATED_BYTES / 8) * 8);
    }

    fn usage_after(updates: &[Value]) -> TokenUsage {
        let mut state = OpenAiStreamState::default();
        for update in updates {
            merge_openai_stream_usage(&mut state, update);
        }
        state.usage
    }

    #[test]
    fn stream_usage_empty_objects_preserve_counts_and_explicit_zeroes_supersede() {
        for (updates, expected_input) in [
            (vec![json!(101), json!({})], 101),
            (vec![json!(0), json!({})], 0),
            (vec![json!(75), json!(101), json!(0)], 0),
        ] {
            let snapshots: Vec<Value> = updates
                .into_iter()
                .map(|value| {
                    if value.is_object() {
                        value
                    } else {
                        json!({
                            "prompt_tokens": value,
                            "completion_tokens": 2,
                        })
                    }
                })
                .collect();
            assert_eq!(usage_after(&snapshots).input_tokens, expected_input);
        }

        assert_eq!(
            usage_after(&[
                json!({}),
                json!({"input_tokens": 11, "output_tokens": 2}),
                json!({}),
            ]),
            TokenUsage {
                input_tokens: 11,
                output_tokens: 2,
                ..TokenUsage::default()
            }
        );
        assert_eq!(
            usage_after(&[json!({}), json!({"prompt_tokens": 11})]).input_tokens,
            11
        );
        assert_eq!(
            usage_after(&[
                json!({"prompt_tokens": 11, "completion_tokens": 2}),
                json!({"prompt_tokens": 99, "completion_tokens": -1}),
            ])
            .input_tokens,
            11
        );
    }

    #[test]
    fn usage_snapshot_validates_every_bucket_atomically() {
        assert_eq!(
            parse_openai_usage_snapshot(&json!({"prompt_tokens": null, "input_tokens": 11})),
            Some(TokenUsage {
                input_tokens: 11,
                ..TokenUsage::default()
            })
        );
        let baseline = json!({
            "prompt_tokens": 11,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 7},
            "completion_tokens_details": {"reasoning_tokens": 3},
            "cache_creation": {"ephemeral_1h_input_tokens": 5}
        });
        for malformed in [
            json!({"prompt_tokens": 99, "cache_creation": "bad"}),
            json!({"prompt_tokens": 99, "prompt_tokens_details": []}),
            json!({"prompt_tokens": 99, "input_tokens_details": true}),
            json!({"prompt_tokens": 99, "completion_tokens_details": 3}),
            json!({"prompt_tokens": 99, "output_tokens_details": "bad"}),
            json!({"cache_creation": {"ephemeral_1h_input_tokens": -1}}),
            json!({"cache_creation": {"ephemeral_5m_input_tokens": true}}),
            json!({"cache_creation_input_tokens": "7"}),
            json!({"prompt_tokens_details": {"cached_tokens": -1}}),
            json!({"prompt_tokens_details": {"cache_write_tokens": 1.5}}),
            json!({"completion_tokens_details": {"reasoning_tokens": false}}),
        ] {
            assert_eq!(
                usage_after(&[baseline.clone(), malformed.clone()]),
                TokenUsage {
                    input_tokens: 11,
                    output_tokens: 2,
                    cache_read_tokens: 7,
                    cache_write_tokens: 5,
                    reasoning_tokens: 3,
                },
                "{malformed}"
            );
        }
    }

    #[test]
    fn usage_reads_prompt_cache_hit_tokens_as_the_cache_read() {
        let report = json!({
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "prompt_cache_hit_tokens": 64
        });
        let expected = TokenUsage {
            input_tokens: 100,
            output_tokens: 10,
            cache_read_tokens: 64,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
        };
        assert_eq!(parse_openai_usage_snapshot(&report), Some(expected));
        assert_eq!(usage_after(std::slice::from_ref(&report)), expected);
        let reply = json!({
            "choices": [{
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"
            }],
            "usage": report
        });
        assert_eq!(
            parse_response("test-model", &reply).unwrap().usage,
            expected
        );

        // A prompt total that proves the hits were reported beside it folds
        // the read back into the input, exactly like the OpenAI spelling.
        assert_eq!(
            parse_openai_usage_snapshot(&json!({
                "prompt_tokens": 60_000,
                "completion_tokens": 100,
                "total_tokens": 110_100,
                "prompt_cache_hit_tokens": 50_000
            }))
            .map(|usage| usage.input_tokens),
            Some(110_000)
        );

        // The OpenAI spelling wins when an endpoint carries both.
        assert_eq!(
            parse_openai_usage_snapshot(&json!({
                "prompt_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 7},
                "prompt_cache_hit_tokens": 64
            }))
            .map(|usage| usage.cache_read_tokens),
            Some(7)
        );

        // A null alias is an absent counter, not a zero.
        assert_eq!(
            parse_openai_usage_snapshot(&json!({
                "prompt_tokens": 100,
                "prompt_cache_hit_tokens": null
            }))
            .map(|usage| usage.cache_read_tokens),
            Some(0)
        );
    }

    #[test]
    fn usage_rejects_a_malformed_prompt_cache_hit_tokens_atomically() {
        let baseline = json!({
            "prompt_tokens": 11,
            "completion_tokens": 2,
            "prompt_cache_hit_tokens": 7
        });
        let expected = TokenUsage {
            input_tokens: 11,
            output_tokens: 2,
            cache_read_tokens: 7,
            cache_write_tokens: 0,
            reasoning_tokens: 0,
        };
        for malformed in [
            json!({"prompt_tokens": 99, "prompt_cache_hit_tokens": -1}),
            json!({"prompt_tokens": 99, "prompt_cache_hit_tokens": "7"}),
            json!({"prompt_tokens": 99, "prompt_cache_hit_tokens": 1.5}),
            json!({"prompt_tokens": 99, "prompt_cache_hit_tokens": true}),
        ] {
            assert_eq!(
                usage_after(&[baseline.clone(), malformed.clone()]),
                expected,
                "{malformed}"
            );
        }
    }

    #[test]
    fn usage_adds_cache_only_when_the_total_proves_it_was_left_out() {
        let cases = [
            // An OpenAI-compatible gateway that reports the uncached input alone
            // as prompt_tokens and the real sum as total_tokens.
            (
                json!({
                    "prompt_tokens": 60_000,
                    "completion_tokens": 100,
                    "total_tokens": 110_100,
                    "prompt_tokens_details": {"cached_tokens": 50_000}
                }),
                110_000_u64,
            ),
            // The same reading with a cache write on top of the cache read:
            // only the read is folded back in.
            (
                json!({
                    "prompt_tokens": 7,
                    "completion_tokens": 5,
                    "total_tokens": 10_539,
                    "prompt_tokens_details": {"cached_tokens": 10_427},
                    "cache_creation_input_tokens": 100
                }),
                10_434_u64,
            ),
            // The alias counters carry the same proof.
            (
                json!({
                    "input_tokens": 60_000,
                    "output_tokens": 100,
                    "total_tokens": 110_100,
                    "prompt_tokens_details": {"cached_tokens": 50_000}
                }),
                110_000_u64,
            ),
            // OpenAI itself counts cached tokens inside prompt_tokens.
            (
                json!({
                    "prompt_tokens": 60_000,
                    "completion_tokens": 100,
                    "total_tokens": 60_100,
                    "prompt_tokens_details": {"cached_tokens": 50_000}
                }),
                60_000_u64,
            ),
            // Reasoning tokens added to the total alone are not a cache proof.
            (
                json!({
                    "prompt_tokens": 60_000,
                    "completion_tokens": 100,
                    "total_tokens": 60_600,
                    "prompt_tokens_details": {"cached_tokens": 500},
                    "completion_tokens_details": {"reasoning_tokens": 500}
                }),
                60_000_u64,
            ),
            // A cumulative cache counter: the total does not vouch for it.
            (
                json!({
                    "prompt_tokens": 1_689,
                    "completion_tokens": 10,
                    "total_tokens": 1_699,
                    "prompt_tokens_details": {"cached_tokens": 106_240}
                }),
                1_689_u64,
            ),
            // A sum off by one token, or a missing or unreadable total, proves nothing.
            (
                json!({
                    "prompt_tokens": 60_000,
                    "completion_tokens": 100,
                    "total_tokens": 110_099,
                    "prompt_tokens_details": {"cached_tokens": 50_000}
                }),
                60_000_u64,
            ),
            (
                json!({
                    "prompt_tokens": 60_000,
                    "completion_tokens": 100,
                    "total_tokens": "110100",
                    "prompt_tokens_details": {"cached_tokens": 50_000}
                }),
                60_000_u64,
            ),
            (
                json!({
                    "prompt_tokens": 60_000,
                    "completion_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 50_000}
                }),
                60_000_u64,
            ),
        ];
        for (usage, expected_input) in cases {
            let parsed = parse_openai_usage_snapshot(&usage).unwrap();
            assert_eq!(parsed.input_tokens, expected_input, "{usage}");
            // The cache counters stay exactly as reported for every reading.
            let reported_read = usage
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            assert_eq!(parsed.cache_read_tokens, reported_read, "{usage}");
        }
        let exclusive = usage_after(&[
            json!({"prompt_tokens": 60_000, "completion_tokens": 100}),
            json!({
                "prompt_tokens": 60_000,
                "completion_tokens": 100,
                "total_tokens": 110_100,
                "prompt_tokens_details": {"cached_tokens": 50_000}
            }),
        ]);
        assert_eq!(exclusive.input_tokens, 110_000);
        assert_eq!(exclusive.total(), 110_100);
    }

    #[test]
    fn a_proven_cache_write_stays_in_its_own_field_and_is_counted_once() {
        // The reading above with a cache write on top of the cache read.
        let report = json!({
            "prompt_tokens": 7,
            "completion_tokens": 5,
            "total_tokens": 10_539,
            "prompt_tokens_details": {"cached_tokens": 10_427},
            "cache_creation_input_tokens": 100
        });
        let written = parse_openai_usage_snapshot(&report).unwrap();
        assert_eq!(
            written,
            TokenUsage {
                input_tokens: 10_434,
                output_tokens: 5,
                cache_read_tokens: 10_427,
                cache_write_tokens: 100,
                reasoning_tokens: 0,
            }
        );
        // The whole prompt is 7 + 10,427 + 100 = 10,534. The read sits inside
        // `input_tokens` and the write stays beside it, so a reader that adds
        // the write once reaches exactly that figure, never 10,634.
        assert_eq!(
            written
                .input_tokens
                .saturating_add(written.cache_write_tokens),
            10_534
        );
        // The stream path keeps the same split.
        assert_eq!(usage_after(std::slice::from_ref(&report)), written);
        // A prompt written to the cache with nothing read yet: the total still
        // proves the reading, the fold has nothing to add, and the write stays
        // in its own field.
        let cold = parse_openai_usage_snapshot(&json!({
            "prompt_tokens": 10_434,
            "completion_tokens": 5,
            "total_tokens": 10_539,
            "cache_creation_input_tokens": 100
        }))
        .unwrap();
        assert_eq!(cold.input_tokens, 10_434);
        assert_eq!(cold.cache_read_tokens, 0);
        assert_eq!(cold.cache_write_tokens, 100);
    }

    #[tokio::test]
    async fn completed_stream_preserves_counts_and_one_hour_cache_writes_before_empty_usage() {
        let events = [
            json!({"choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}]}),
            json!({
                "choices": [],
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 2,
                    "cache_creation": {"ephemeral_1h_input_tokens": 1_000_000}
                }
            }),
            json!({"choices": [], "usage": {}}),
        ];
        let mut payload = String::new();
        for event in events {
            let _ = std::fmt::Write::write_fmt(&mut payload, format_args!("data: {event}\n\n"));
        }
        payload.push_str("data: [DONE]\n\n");
        let stream = futures_util::stream::iter([Ok::<Vec<u8>, std::convert::Infallible>(
            payload.into_bytes(),
        )]);
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);

        let response = parse_stream_with_limits(
            "test-model",
            test_response(stream),
            None,
            None,
            &timing,
            Duration::from_secs(5),
            100,
        )
        .await
        .unwrap();

        assert_eq!(response.message.content, "Hi");
        assert_eq!(response.usage.input_tokens, 11);
        assert_eq!(response.usage.output_tokens, 2);
        assert_eq!(response.usage.cache_write_tokens, 1_000_000);
    }

    #[tokio::test]
    async fn stream_preserves_true_finish_reason_or_leaves_it_empty() {
        for (finish_reason, expected) in [(Some("length"), "length"), (None, "")] {
            let delta = match finish_reason {
                Some(reason) => {
                    json!({"choices": [{"delta": {"content": "partial"}, "finish_reason": reason}]})
                }
                None => json!({"choices": [{"delta": {"content": "partial"}}]}),
            };
            let payload = format!("data: {delta}\n\ndata: [DONE]\n\n");
            let stream = futures_util::stream::iter([Ok::<Vec<u8>, std::convert::Infallible>(
                payload.into_bytes(),
            )]);
            let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
            let (tx, mut rx) = tokio::sync::mpsc::channel(8);
            let response = parse_stream_with_limits(
                "test-model",
                test_response(stream),
                Some(tx),
                None,
                &timing,
                Duration::from_secs(5),
                100,
            )
            .await
            .unwrap();

            assert_eq!(response.finish_reason, expected, "{finish_reason:?}");
            let mut done = None;
            while let Some(chunk) = rx.recv().await {
                if let StreamChunk::Done { finish_reason } = chunk {
                    done = Some(finish_reason);
                }
            }
            assert_eq!(done.as_deref(), Some(expected), "{finish_reason:?}");
        }
    }

    #[tokio::test]
    async fn stream_metered_empty_choices_report_normal_stop_and_usage() {
        let payload = concat!(
            "data: {\"choices\": [], \"usage\": {\"prompt_tokens\": 9000, ",
            "\"completion_tokens\": 3}}\n\n",
            "data: [DONE]\n\n"
        );
        let stream = futures_util::stream::iter([Ok::<Vec<u8>, std::convert::Infallible>(
            payload.as_bytes().to_vec(),
        )]);
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let response = parse_stream_with_limits(
            "test-model",
            test_response(stream),
            Some(tx),
            None,
            &timing,
            Duration::from_secs(5),
            100,
        )
        .await
        .unwrap();

        assert_eq!(response.message.content, "");
        assert_eq!(response.message.tool_calls.len(), 0);
        assert!(response.message.reasoning.is_none());
        assert_eq!(response.usage.input_tokens, 9_000);
        assert_eq!(response.usage.output_tokens, 3);
        assert_eq!(response.finish_reason, "stop");
        let mut done = None;
        while let Some(chunk) = rx.recv().await {
            if let StreamChunk::Done { finish_reason } = chunk {
                done = Some(finish_reason);
            }
        }
        assert_eq!(done.as_deref(), Some("stop"));
    }

    #[test]
    fn parse_response_enforces_max_pending_tool_calls() {
        let make_response = |count: usize| {
            let calls: Vec<Value> = (0..count)
                .map(|idx| {
                    json!({
                        "id": format!("call_{idx}"),
                        "type": "function",
                        "function": { "name": "lookup", "arguments": "{}" },
                    })
                })
                .collect();
            json!({
                "model": "test-model",
                "choices": [{
                    "message": { "role": "assistant", "content": "", "tool_calls": calls },
                    "finish_reason": "tool_calls",
                }],
            })
        };

        let ok = parse_response("test-model", &make_response(MAX_PENDING_TOOL_CALLS)).unwrap();
        assert_eq!(ok.message.tool_calls.len(), MAX_PENDING_TOOL_CALLS);

        let err =
            parse_response("test-model", &make_response(MAX_PENDING_TOOL_CALLS + 1)).unwrap_err();
        assert!(
            matches!(&err, ProviderError::Protocol(message) if message.contains("256 tool calls")),
            "{err}"
        );
    }

    fn response_with_message(message: &Value, finish_reason: &str) -> Value {
        json!({
            "model": "test-model",
            "choices": [{"message": message, "finish_reason": finish_reason}],
        })
    }

    #[test]
    fn metered_empty_choices_book_usage_instead_of_a_protocol_error() {
        let response = parse_response(
            "test-model",
            &json!({
                "model": "served-model",
                "choices": [],
                "usage": {
                    "prompt_tokens": 9_000,
                    "completion_tokens": 3,
                    "total_tokens": 9_003,
                },
            }),
        )
        .unwrap();
        assert_eq!(response.message.content, "");
        assert_eq!(response.message.tool_calls.len(), 0);
        assert!(response.message.reasoning.is_none());
        assert_eq!(response.usage.input_tokens, 9_000);
        assert_eq!(response.usage.output_tokens, 3);
        assert_eq!(response.finish_reason, "stop");
        assert_eq!(response.model, "served-model");
    }

    #[test]
    fn empty_choices_without_metered_usage_stay_protocol_errors() {
        for value in [
            json!({"model": "test-model", "choices": []}),
            json!({"model": "test-model", "choices": [], "usage": null}),
            json!({"model": "test-model", "choices": [], "usage": {}}),
            json!({
                "model": "test-model",
                "choices": [],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            }),
            json!({
                "model": "test-model",
                "choices": [],
                "usage": {"prompt_tokens": "9000", "completion_tokens": 3},
            }),
            json!({
                "model": "test-model",
                "choices": [{"finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9_000, "completion_tokens": 3},
            }),
        ] {
            let error = parse_response("test-model", &value).unwrap_err();
            assert!(
                matches!(&error, ProviderError::InvalidResponse(message)
                    if message.contains("no choices[0].message")),
                "{error}"
            );
            assert_eq!(metered_empty_completion_usage(&value), None, "{value}");
        }
    }

    #[test]
    fn metered_empty_completion_usage_accepts_alias_counters() {
        let value = json!({
            "choices": [],
            "usage": {"input_tokens": 7, "output_tokens": 0},
        });
        let usage = metered_empty_completion_usage(&value).unwrap();
        assert_eq!(usage.input_tokens, 7);
        assert_eq!(usage.output_tokens, 0);
        assert!(is_metered_empty_completion(&value));
        assert!(metered_empty_completion_usage(&json!({"choices": [{}]})).is_none());
        assert!(!is_metered_empty_completion(&json!({"choices": [{}]})));
        assert!(metered_empty_completion_usage(&json!({"choices": []})).is_none());
        assert!(!is_metered_empty_completion(&json!({"choices": []})));
    }

    #[test]
    fn typed_thinking_is_separated_before_history_normalization() {
        let response = response_with_message(
            &json!({
                "content": [
                    {"type": "thinking", "thinking": "private plan"},
                    {"type": "text", "text": "answer"}
                ]
            }),
            "stop",
        );
        let parsed = parse_response_metadata("test-model", &response).unwrap();
        assert_eq!(parsed.response.message.content, "answer");
        assert_eq!(
            parsed.response.message.reasoning.as_deref(),
            Some("private plan")
        );
        assert!(parsed.metadata.typed_reasoning());
        assert!(!parsed.metadata.signed_thinking());
        assert!(!parsed.metadata.reasoning_promotion_veto());
    }

    #[test]
    fn signed_google_thought_keeps_veto_until_intake() {
        let response = response_with_message(
            &json!({
                "content": [
                    {"type": "thinking", "thinking": "signed plan", "signature": "SIG"},
                    {"type": "text", "text": "private thought"}
                ],
                "reasoning_content": "kept notes ",
                "extra_content": {"google": {"thought": true}}
            }),
            "stop",
        );
        let parsed = parse_response_metadata("test-model", &response).unwrap();
        assert_eq!(parsed.response.message.content, "");
        assert_eq!(
            parsed.response.message.reasoning.as_deref(),
            Some("kept notes private thought")
        );
        assert!(parsed.metadata.typed_reasoning());
        assert!(parsed.metadata.signed_thinking());
        assert!(parsed.metadata.google_thought());
        assert!(parsed.metadata.separate_reasoning());
        assert!(parsed.metadata.reasoning_promotion_veto());
        assert!(!parsed.metadata.reasoning_promotion_allowed(true));
    }

    #[test]
    fn google_thought_does_not_promote_a_duplicated_refusal() {
        let delta = json!({
            "content": "declined",
            "refusal": "declined",
            "extra_content": {"google": {"thought": true}}
        });
        let GoogleContent {
            content,
            thought,
            thought_marked,
        } = split_google_content(&delta, &delta["content"]);
        assert!(thought_marked);
        assert_eq!(content, "");
        assert_eq!(thought, "declined");
        assert_eq!(without_refusal_copy(&delta, content), "");
        assert_eq!(
            merge_thought_text(&delta, Some("kept ".to_owned()), &thought).as_deref(),
            Some("kept ")
        );
        assert_eq!(merge_thought_text(&delta, None, &thought), None);
    }

    #[test]
    fn mixed_google_thought_and_answer_preserves_visible_content() {
        let response = response_with_message(
            &json!({
                "content": [
                    {"type": "text", "text": "plan", "extra_content": {"google": {"thought": true}}},
                    {"type": "text", "text": "answer"}
                ]
            }),
            "stop",
        );
        let parsed = parse_response_metadata("test-model", &response).unwrap();
        assert_eq!(parsed.response.message.content, "answer");
        assert_eq!(parsed.response.message.reasoning.as_deref(), Some("plan"));
        assert_eq!(parsed.response.finish_reason, "stop");
        assert!(parsed.metadata.google_thought());
    }

    #[test]
    fn google_thought_beside_a_refusal_stays_reasoning() {
        let response = response_with_message(
            &json!({
                "content": [{"type": "text", "text": "secret plan"}],
                "refusal": "I can't help with that.",
                "extra_content": {"google": {"thought": true}}
            }),
            "stop",
        );
        let parsed = parse_response_metadata("test-model", &response).unwrap();
        assert_eq!(parsed.response.message.content, "");
        assert_eq!(
            parsed.response.message.reasoning.as_deref(),
            Some("secret plan")
        );
        assert!(parsed.metadata.refusal_replaces_content());
    }

    #[test]
    fn structured_refusal_strips_a_duplicate_separate_reasoning_field() {
        let refusal = "I cannot assist with that.";
        let response = response_with_message(
            &json!({
                "content": "",
                "reasoning_content": refusal,
                "refusal": refusal
            }),
            "stop",
        );
        let parsed = parse_response_metadata("test-model", &response).unwrap();
        assert_eq!(parsed.response.message.content, "");
        assert_eq!(parsed.response.message.reasoning, None);
        assert_eq!(parsed.response.finish_reason, "refusal");
        assert!(parsed.metadata.refusal_replaces_content());
        assert!(parsed.metadata.separate_reasoning());
    }

    #[test]
    fn non_string_text_blocks_still_recover_a_structured_refusal() {
        let response = response_with_message(
            &json!({
                "content": [{"type": "text", "text": null}],
                "refusal": "I can't help with that."
            }),
            "stop",
        );
        let parsed = parse_response_metadata("test-model", &response).unwrap();
        assert_eq!(parsed.response.message.content, "");
        assert_eq!(parsed.response.finish_reason, "refusal");
        assert!(parsed.metadata.refusal_replaces_content());
    }

    #[test]
    fn a_kept_tool_call_keeps_text_beside_a_refusal_visible() {
        let response = response_with_message(
            &json!({
                "content": [{"type": "text", "text": "partial"}],
                "refusal": "I can't help with that.",
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "todo", "arguments": "{}"}
                }]
            }),
            "tool_calls",
        );
        let parsed = parse_response_metadata("test-model", &response).unwrap();
        assert_eq!(parsed.response.message.content, "partial");
        assert_eq!(parsed.response.message.tool_calls.len(), 1);
        assert!(!parsed.metadata.refusal_replaces_content());
    }

    #[test]
    fn request_body_reconciles_variant_tool_result_ids_to_assistant_wire_ids() {
        let composite_call = ToolCall {
            id: "call_abc|fc_123".to_owned(),
            name: "lookup".to_owned(),
            arguments: json!({}),
        };
        let mut req = request(false);
        req.messages = vec![
            Message::user("hello"),
            Message::assistant("", None, vec![composite_call]),
            Message::tool_result("fc_123", "lookup", "result"),
        ];
        let body = request_body(&req, "", "").unwrap();
        assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call_abc");
        assert_eq!(body["messages"][2]["tool_call_id"], "call_abc");

        let canonical_call = ToolCall {
            id: "call_abc".to_owned(),
            name: "lookup".to_owned(),
            arguments: json!({}),
        };
        for model in ["test-model", "mistral-small"] {
            let mut req = request(false);
            req.model = model.to_owned();
            req.messages = vec![
                Message::user("hello"),
                Message::assistant("", None, vec![canonical_call.clone()]),
                Message::tool_result("call_abc|fc_123", "lookup", "result"),
            ];
            let body = request_body(&req, "", "").unwrap();
            assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call_abc");
            assert_eq!(body["messages"][2]["tool_call_id"], "call_abc");
        }
    }

    #[test]
    fn request_body_preserves_matching_tool_call_ids_byte_for_byte() {
        let call = ToolCall {
            id: "call_normal_123".to_owned(),
            name: "lookup".to_owned(),
            arguments: json!({}),
        };
        let expected_messages = json!([
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_normal_123",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"}
                }]
            },
            {
                "role": "tool",
                "content": "ok",
                "tool_call_id": "call_normal_123",
                "name": "lookup"
            }
        ]);
        for model in ["test-model", "mistral-small"] {
            let mut req = request(false);
            req.model = model.to_owned();
            req.messages = vec![
                Message::user("hi"),
                Message::assistant("", None, vec![call.clone()]),
                Message::tool_result("call_normal_123", "lookup", "ok"),
            ];
            let body = request_body(&req, "", "").unwrap();
            assert_eq!(body["messages"], expected_messages);
        }
    }

    fn lookup_call(id: &str) -> ToolCall {
        ToolCall {
            id: id.to_owned(),
            name: "lookup".to_owned(),
            arguments: json!({}),
        }
    }

    #[test]
    fn request_body_replays_reasoning_content_on_active_turn_tool_calls() {
        let mut req = request(false);
        req.model = "deepseek-reasoner".to_owned();
        req.messages = vec![
            Message::user("first question"),
            Message::assistant(
                "",
                Some("stale plan".to_owned()),
                vec![lookup_call("call_1")],
            ),
            Message::tool_result("call_1", "lookup", "first result"),
            Message::user("second question"),
            Message::assistant("", Some("plan".to_owned()), vec![lookup_call("call_2")]),
            Message::tool_result("call_2", "lookup", "second result"),
            Message::assistant(
                "",
                Some("follow-up".to_owned()),
                vec![lookup_call("call_3")],
            ),
        ];
        let body = request_body(&req, "", "").unwrap();
        // An assistant tool-call message from an earlier turn keeps its bytes
        // unchanged so the provider can reuse the cached prefix.
        assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call_1");
        assert!(body["messages"][1].get("reasoning_content").is_none());
        assert_eq!(body["messages"][4]["reasoning_content"], "plan");
        assert_eq!(body["messages"][6]["reasoning_content"], "follow-up");
        assert_eq!(
            body["messages"][4],
            json!({
                "role": "assistant",
                "content": "",
                "reasoning_content": "plan",
                "tool_calls": [{
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"}
                }]
            })
        );
    }

    #[test]
    fn auxiliary_reasoning_echo_opt_in_pads_even_a_non_replay_family() {
        let mut req = request(false);
        req.model = "test-model".to_owned();
        req.messages = vec![
            Message::user("summarize"),
            Message::assistant("", None, vec![lookup_call("call_1")]),
            Message::tool_result("call_1", "lookup", "result"),
            Message::assistant("", Some("kept".to_owned()), Vec::new()),
            Message::user("pointer"),
        ];
        req.auxiliary_metadata = Some(json!({"reasoning_echo_pad": true}));
        let body = request_body(&req, "", "").unwrap();
        assert_eq!(body["messages"][1]["reasoning_content"], " ");
        assert!(body["messages"][2].get("reasoning_content").is_none());
        // A text row outside the active turn replays no reasoning of its own,
        // so the pad fills it too.
        assert_eq!(body["messages"][3]["reasoning_content"], " ");
        assert!(body["messages"][4].get("reasoning_content").is_none());

        req.auxiliary_metadata = Some(json!({"reasoning_echo_pad": false}));
        let body = request_body(&req, "", "").unwrap();
        assert!(body["messages"][1].get("reasoning_content").is_none());
        assert!(body["messages"][3].get("reasoning_content").is_none());
    }

    #[test]
    fn must_echo_auxiliary_routes_pad_without_explicit_opt_in() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("summarize"),
            Message::assistant("", None, vec![lookup_call("call_1")]),
            Message::tool_result("call_1", "lookup", "result"),
            Message::assistant("", Some("kept".to_owned()), Vec::new()),
            Message::user("pointer"),
        ];
        req.auxiliary_metadata = Some(json!({"reasoning_echo_pad": false}));
        for (model, provider, base_url) in [
            ("deepseek-reasoner", "custom", "https://example.invalid/v1"),
            ("kimi-k2.5", "custom", "https://example.invalid/v1"),
            ("kimi-k3.1-pro", "custom", "https://example.invalid/v1"),
            ("mimo-v2.5", "custom", "https://example.invalid/v1"),
            ("custom-alias", "xiaomi", "https://example.invalid/v1"),
            ("beam-free", "custom", "https://example.invalid/v1"),
            ("custom-alias", "custom", "https://api.reflection.ai/v1"),
        ] {
            req.model = model.to_owned();
            let body = request_body(&req, provider, base_url).unwrap();
            assert_eq!(body["messages"][1]["reasoning_content"], " ", "{model}");
            assert_eq!(body["messages"][3]["reasoning_content"], " ", "{model}");
            assert!(body["messages"][2].get("reasoning_content").is_none());
            assert!(body["messages"][4].get("reasoning_content").is_none());
        }

        // A primary request carries no auxiliary marker and keeps its old path.
        req.model = "deepseek-reasoner".to_owned();
        req.auxiliary_metadata = None;
        let body = request_body(&req, "custom", "https://example.invalid/v1").unwrap();
        assert!(body["messages"][1].get("reasoning_content").is_none());
        assert!(body["messages"][3].get("reasoning_content").is_none());
    }

    #[test]
    fn request_body_omits_reasoning_content_outside_the_active_turn_or_without_tool_calls() {
        let mut req = request(false);
        req.model = "deepseek-reasoner".to_owned();
        req.messages = vec![
            Message::user("question"),
            // Reasoning beside no tool call is never replayed.
            Message::assistant("draft", Some("thought".to_owned()), Vec::new()),
            // Empty reasoning has nothing to replay.
            Message::assistant("", Some(String::new()), vec![lookup_call("call_1")]),
            Message::tool_result("call_1", "lookup", "result"),
            // Absent reasoning leaves the serialized message unchanged.
            Message::assistant("", None, vec![lookup_call("call_2")]),
        ];
        let body = request_body(&req, "", "").unwrap();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 5);
        for message in messages {
            assert!(message.get("reasoning_content").is_none(), "{message}");
        }
        assert_eq!(
            body["messages"][4],
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"}
                }]
            })
        );

        // Without a user message there is no active turn to replay into.
        let mut req = request(false);
        req.messages = vec![
            Message::system("system"),
            Message::assistant("", Some("thought".to_owned()), vec![lookup_call("call_1")]),
            Message::tool_result("call_1", "lookup", "result"),
        ];
        let body = request_body(&req, "", "").unwrap();
        assert!(body["messages"][1].get("reasoning_content").is_none());
    }

    #[test]
    fn parsed_tool_call_reasoning_is_replayed_on_the_next_request() {
        let reply = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "check the ledger",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let parsed = parse_response("test-model", &reply).unwrap();
        let mut req = request(false);
        req.model = "deepseek-reasoner".to_owned();
        req.messages = vec![
            Message::user("question"),
            parsed.message,
            Message::tool_result("call_1", "lookup", "result"),
        ];
        let body = request_body(&req, "", "").unwrap();
        assert_eq!(body["messages"][1]["reasoning_content"], "check the ledger");
        assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(body["messages"][2]["tool_call_id"], "call_1");
    }

    #[test]
    fn supports_reasoning_content_replay_covers_thinking_families_only() {
        for model in [
            "deepseek-reasoner",
            "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "deepseek/deepseek-v4.1-flash-1214",
            "relay/DeepSeek-R1",
            "kimi-k2-thinking",
            "kimi-k2.5",
            "relay/kimi-k3",
            "moonshotai/Kimi-K3.1-Pro",
            "qwen3-235b-a22b",
            "vllm/qwen4-max",
            "qwq-32b",
            "glm-4.5-air",
            "glm-4.6",
            "glm-5",
        ] {
            assert!(supports_reasoning_content_replay(model), "{model}");
        }
        for model in [
            "mistral-small",
            "llama-3.3-70b-versatile",
            "gpt-4o",
            "gpt-5",
            "claude-sonnet-4-5",
            "kimi-k2",
            "not-kimi-k3",
            "qwen-plus",
            "qwen2.5-72b-instruct",
            "glm-4",
            "test-model",
        ] {
            assert!(!supports_reasoning_content_replay(model), "{model}");
        }
    }

    #[test]
    fn request_body_replays_reasoning_only_on_a_model_that_reads_it() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("question"),
            Message::assistant("", Some("plan".to_owned()), vec![lookup_call("call_1")]),
            Message::tool_result("call_1", "lookup", "result"),
        ];
        for model in [
            "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "moonshotai/Kimi-K3.1-Pro",
        ] {
            req.model = model.to_owned();
            let body = request_body(&req, "", "").unwrap();
            assert_eq!(body["messages"][1]["reasoning_content"], "plan", "{model}");
        }
        // A fallback route serves the same messages under its own model: the
        // tool call survives and the primary model's reasoning stays behind.
        for model in ["mistral-small", "llama-3.3-70b-versatile"] {
            req.model = model.to_owned();
            let body = request_body(&req, "", "").unwrap();
            assert_eq!(body["model"], model);
            assert_eq!(
                body["messages"][1]["tool_calls"][0]["id"], "call_1",
                "{model}"
            );
            assert_eq!(body["messages"][2]["tool_call_id"], "call_1", "{model}");
            assert!(
                body["messages"][1].get("reasoning_content").is_none(),
                "{model}"
            );
        }
    }

    #[test]
    fn mistral_reasoning_survives_a_tool_call_on_both_routes() {
        let mut req = request(false);
        req.model = "mistral-large-latest".to_owned();
        req.messages = vec![
            Message::user("question"),
            Message::assistant(
                "",
                Some("check the ledger".to_owned()),
                vec![lookup_call("call_1")],
            ),
            Message::tool_result("call_1", "lookup", "result"),
        ];

        // The OpenAI-compatible `/openai/v1` route reads the key exactly like
        // any other chat-completions route.
        let compatible = request_body(&req, "mistral", "https://api.mistral.ai/openai/v1").unwrap();
        assert_eq!(
            compatible["messages"][1]["reasoning_content"],
            "check the ledger"
        );
        assert_eq!(compatible["messages"][1]["content"], "");
        assert_eq!(compatible["messages"][1]["tool_calls"][0]["id"], "call_1");

        // The native `/v1` route rejects the key, so the same reasoning rides
        // along as the leading ThinkChunk of the assistant content.
        let native = request_body(&req, "mistral", "https://api.mistral.ai/v1").unwrap();
        assert!(native["messages"][1].get("reasoning_content").is_none());
        assert_eq!(
            native["messages"][1]["content"],
            json!([{
                "type": "thinking",
                "thinking": [{"type": "text", "text": "check the ledger"}]
            }])
        );
        assert_eq!(native["messages"][1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(native["messages"][2]["tool_call_id"], "call_1");

        // Blank reasoning drops the key without inventing a thinking part.
        req.messages[1].reasoning = Some("   ".to_owned());
        let blank = request_body(&req, "mistral", "https://api.mistral.ai/v1").unwrap();
        assert!(blank["messages"][1].get("reasoning_content").is_none());
        assert_eq!(blank["messages"][1]["content"], "");

        // Text content stays after the thinking part, in order.
        let mut text = req.clone();
        text.messages[1].reasoning = Some("plan".to_owned());
        text.messages[1].content = "answer".to_owned();
        let shaped = request_body(&text, "mistral", "https://api.mistral.ai/v1").unwrap();
        assert_eq!(
            shaped["messages"][1]["content"],
            json!([
                {"type": "thinking", "thinking": [{"type": "text", "text": "plan"}]},
                {"type": "text", "text": "answer"}
            ])
        );
    }

    #[test]
    fn mistral_native_replay_shapes_on_exactly_the_routes_the_carrier_row_matches() {
        let mut req = request(false);
        // The model alone is not a thinking family here: only the route can
        // make the reasoning a carrier.
        req.model = "test-model".to_owned();
        req.messages = vec![
            Message::user("question"),
            Message::assistant("", Some("plan".to_owned()), vec![lookup_call("call_1")]),
            Message::tool_result("call_1", "lookup", "result"),
        ];
        for (provider, base_url) in [
            ("mistral", "https://api.mistral.ai/v1"),
            (" Mistral ", "https://relay.example.com/v1"),
            ("custom", "https://api.mistral.ai/v1"),
            ("custom", "https://eu.api.mistral.ai/v1"),
            ("custom", "https://api.mistral.ai/"),
        ] {
            assert!(
                reads_reasoning_content_route(provider, base_url),
                "{provider} {base_url}"
            );
            assert!(
                is_mistral_native_route(provider, base_url),
                "{provider} {base_url}"
            );
            let body = request_body(&req, provider, base_url).unwrap();
            assert!(body["messages"][1].get("reasoning_content").is_none());
            assert_eq!(
                body["messages"][1]["content"],
                json!([{
                    "type": "thinking",
                    "thinking": [{"type": "text", "text": "plan"}]
                }]),
                "{provider} {base_url}"
            );
        }

        // The `/openai/*` compatibility path is the one matching route that
        // keeps the key and its plain string content.
        for (provider, base_url) in [
            ("mistral", "https://api.mistral.ai/openai/v1"),
            ("custom", "https://api.mistral.ai/OPENAI/v1"),
            ("custom", "https://us.api.mistral.ai/openai/v1"),
        ] {
            assert!(
                reads_reasoning_content_route(provider, base_url),
                "{provider} {base_url}"
            );
            assert!(
                !is_mistral_native_route(provider, base_url),
                "{provider} {base_url}"
            );
            let body = request_body(&req, provider, base_url).unwrap();
            assert_eq!(
                body["messages"][1]["reasoning_content"], "plan",
                "{provider} {base_url}"
            );
            assert_eq!(body["messages"][1]["content"], "");
        }

        // A route the carrier row does not match never receives the reasoning.
        for (provider, base_url) in [
            ("openai", "https://api.openai.com/v1"),
            ("custom", "https://relay.example.com/v1"),
            ("custom", "https://not-mistral.ai/v1"),
            ("custom", "https://mistral.ai.evil.example/v1"),
            ("custom", ""),
        ] {
            assert!(
                !reads_reasoning_content_route(provider, base_url),
                "{provider} {base_url}"
            );
            assert!(
                !is_mistral_native_route(provider, base_url),
                "{provider} {base_url}"
            );
            let body = request_body(&req, provider, base_url).unwrap();
            assert!(body["messages"][1].get("reasoning_content").is_none());
            assert_eq!(body["messages"][1]["content"], "", "{provider} {base_url}");
        }
    }

    #[test]
    fn request_body_rejects_oversized_and_segmented_replay_tool_ids() {
        let oversized = "x".repeat(hermes_core::MAX_REPLAY_ID_BYTES + 1);
        let mut req = request(false);
        req.messages = vec![
            Message::user("hi"),
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: oversized.clone(),
                    name: "lookup".to_owned(),
                    arguments: json!({}),
                }],
            ),
            Message::tool_result(oversized, "lookup", "ok"),
        ];
        let error = request_body(&req, "", "").unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(text) if text.contains("byte limit")),
            "{error}"
        );

        let segmented = (0..=hermes_core::MAX_REPLAY_ID_SEGMENTS)
            .map(|_| "segment")
            .collect::<Vec<_>>()
            .join("|");
        let mut req = request(false);
        req.messages = vec![
            Message::user("hi"),
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: segmented.clone(),
                    name: "lookup".to_owned(),
                    arguments: json!({}),
                }],
            ),
            Message::tool_result("segment", "lookup", "ok"),
        ];
        let error = request_body(&req, "", "").unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(text) if text.contains("segment limit")),
            "{error}"
        );
    }

    /// A multi-turn request whose cache breakpoints a later call can read back.
    fn cacheable_request(model: &str) -> ChatRequest {
        ChatRequest {
            model: model.to_owned(),
            messages: vec![
                Message::system("you are a careful engineer"),
                Message::user("first question"),
                Message::assistant("first answer", None, Vec::new()),
                Message::user("second question"),
            ],
            tools: vec![crate::types::ToolDefinition {
                name: "lookup".to_owned(),
                description: "Look a value up".to_owned(),
                parameters: json!({"type": "object", "properties": {}}),
            }],
            ..request(false)
        }
    }

    fn marker_count(body: &Value) -> usize {
        let messages = body["messages"].as_array().unwrap();
        let tools: &[Value] = match body.get("tools").and_then(Value::as_array) {
            Some(tools) => tools,
            None => &[],
        };
        crate::prompt_caching::count_cache_markers(messages, tools)
    }

    #[test]
    fn envelope_cache_markers_follow_the_resolved_route_and_model_family() {
        for model in [
            "anthropic/claude-sonnet-4.5",
            "moonshotai/kimi-k2.5",
            "moonshot-v1-8k",
            "k3",
        ] {
            for route in [CacheRoute::OpenRouter, CacheRoute::NousPortal] {
                let mut body = request_body(&cacheable_request(model), "", "").unwrap();
                assert_eq!(marker_count(&body), 0, "{model} starts undecorated");
                apply_envelope_cache_markers(&mut body, model, route);
                assert!(
                    marker_count(&body) > 0,
                    "{model} on {} must keep its cache breakpoints",
                    route.as_str()
                );
                // The OpenAI function-tool shape has no legal marker position,
                // so the tools array is never decorated.
                assert!(
                    !body["tools"].to_string().contains("cache_control"),
                    "the OpenAI function-tool shape must stay undecorated"
                );
            }
        }

        // A direct route stays strict even for a Claude model.
        let mut direct =
            request_body(&cacheable_request("anthropic/claude-sonnet-4.5"), "", "").unwrap();
        let direct_expected = direct.clone();
        apply_envelope_cache_markers(
            &mut direct,
            "anthropic/claude-sonnet-4.5",
            CacheRoute::Direct,
        );
        assert_eq!(direct, direct_expected);

        // A prose model on a proxied route keeps the plain string content a
        // strict OpenAI relay expects.
        let mut prose_body = request_body(&cacheable_request("openai/gpt-4o"), "", "").unwrap();
        let prose_expected = prose_body.clone();
        apply_envelope_cache_markers(&mut prose_body, "openai/gpt-4o", CacheRoute::OpenRouter);
        assert_eq!(prose_body, prose_expected);

        // A one-shot prompt buys a cache write nothing reads back.
        let mut one_shot = request_body(&request(false), "", "").unwrap();
        let one_shot_expected = one_shot.clone();
        apply_envelope_cache_markers(&mut one_shot, "claude-sonnet-4.5", CacheRoute::OpenRouter);
        assert_eq!(one_shot, one_shot_expected);
    }

    #[test]
    fn request_body_serializes_multimodal_content_and_preserves_plain_text() {
        let mut req = request(false);
        let plain = request_body(&req, "", "").unwrap();
        assert_eq!(plain["messages"][0]["content"], json!("hello"));

        let image = hermes_core::ImageInput::from_bytes(
            "image/png",
            b"\x89PNG\r\n\x1a\n",
            Some("high".to_owned()),
        )
        .unwrap();
        req.messages = vec![Message::with_images("describe", vec![image])];
        let body = request_body(&req, "", "").unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {"type": "text", "text": "describe"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,iVBORw0KGgo=",
                        "detail": "high"
                    }
                }
            ])
        );
    }

    #[test]
    fn request_body_serializes_videos_as_video_url_parts() {
        let mut req = request(false);
        let image =
            hermes_core::ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();
        let video = hermes_core::VideoInput::from_bytes(
            "video/mp4",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",
        )
        .unwrap();
        let expected_video_url = format!("data:video/mp4;base64,{}", video.data_base64);
        let mut message = Message::with_images("describe", vec![image]);
        message.videos = vec![video];
        req.messages = vec![message];
        let body = request_body(&req, "", "").unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {"type": "text", "text": "describe"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}
                },
                {
                    "type": "video_url",
                    "video_url": {
                        "url": expected_video_url
                    }
                }
            ])
        );
    }

    #[test]
    fn request_body_serializes_audio_as_input_audio_parts() {
        let mut req = request(false);
        let audio =
            hermes_core::AudioInput::from_bytes("audio/wav", b"RIFF\x24\x00\x00\x00WAVEfmt ")
                .unwrap();
        let expected = audio.data_base64.clone();
        req.messages = vec![Message::with_audio("describe", vec![audio])];
        let body = request_body(&req, "", "").unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {"type": "text", "text": "describe"},
                {
                    "type": "input_audio",
                    "input_audio": {"data": expected, "format": "wav"}
                }
            ])
        );
    }

    #[test]
    fn request_body_rejects_invalid_videos_on_user_messages() {
        let mut req = request(false);
        let video = hermes_core::VideoInput {
            media_type: "video/mp4".to_owned(),
            data_base64: "not*base64".to_owned(),
        };
        req.messages = vec![Message::with_videos("describe", vec![video])];
        let error = request_body(&req, "", "").unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(text) if text.contains("base64")),
            "{error}"
        );
    }

    #[test]
    fn request_body_rejects_videos_on_non_user_messages() {
        let video = hermes_core::VideoInput::from_bytes(
            "video/mp4",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",
        )
        .unwrap();
        for (mut message, role) in [
            (Message::system("system"), "system"),
            (
                Message::assistant("assistant", None, Vec::new()),
                "assistant",
            ),
            (Message::tool_result("call_1", "lookup", "result"), "tool"),
        ] {
            message.videos = vec![video.clone()];
            let mut req = request(false);
            req.messages = vec![message];
            let error = request_body(&req, "", "").unwrap_err();
            assert!(
                matches!(&error, ProviderError::Http(text) if text.contains(role)),
                "{role}: {error}"
            );
        }
    }

    #[test]
    fn request_body_rejects_images_on_system_and_assistant_messages() {
        let image =
            hermes_core::ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();
        for (mut message, role) in [
            (Message::system("system"), "system"),
            (
                Message::assistant("assistant", None, Vec::new()),
                "assistant",
            ),
        ] {
            message.images = vec![image.clone()];
            let mut req = request(false);
            req.messages = vec![message];
            let error = request_body(&req, "", "").unwrap_err();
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

    #[test]
    fn request_body_serializes_tool_images_as_content_parts() {
        let image =
            hermes_core::ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();
        let mut message = Message::tool_result("call_1", "vision_analyze", "native image");
        message.images = vec![image];
        let mut req = request(false);
        req.messages = vec![message];
        let body = request_body(&req, "", "").unwrap();
        assert_eq!(body["messages"][0]["role"], "tool");
        assert_eq!(body["messages"][0]["tool_call_id"], "call_1");
        assert_eq!(body["messages"][0]["content"][0]["type"], "text");
        assert_eq!(
            body["messages"][0]["content"][1]["image_url"]["url"],
            "data:image/png;base64,iVBORw0KGgo="
        );
    }

    #[test]
    fn request_body_normalizes_reasoning_effort_and_omits_invalid_values() {
        let mut req = request(false);
        req.reasoning_effort = Some(" \tHiGh\n".to_owned());
        let body = request_body(&req, "", "").unwrap();
        assert_eq!(body["reasoning_effort"], "high");

        for invalid in ["", " \t\n", "héllo"] {
            req.reasoning_effort = Some(invalid.to_owned());
            let body = request_body(&req, "", "").unwrap();
            assert!(body.get("reasoning_effort").is_none());
        }
    }

    #[test]
    fn request_body_clamps_openai_and_openrouter_narrow_reasoning_ladders() {
        let silent_catalog = json!({"supports_reasoning": true, "supported_efforts": null});
        let populated_catalog = json!({"supports_reasoning": true, "supported_efforts": ["low"]});
        for (model, provider, base_url, catalog, expected) in [
            ("o3", "openai", "https://api.openai.com/v1", None, "high"),
            ("gpt-5", "openai", "https://api.openai.com/v1", None, "high"),
            (
                "gpt-5.1",
                "openai",
                "https://api.openai.com/v1",
                None,
                "high",
            ),
            (
                "openai/o3",
                "openrouter",
                "https://openrouter.ai/api/v1",
                None,
                "high",
            ),
            (
                "openai/o3",
                "openrouter",
                "https://openrouter.ai/api/v1",
                Some(&silent_catalog),
                "high",
            ),
            (
                "openai/o3",
                "openrouter",
                "https://openrouter.ai/api/v1",
                Some(&populated_catalog),
                "low",
            ),
            (
                "gpt-5.2",
                "openai",
                "https://api.openai.com/v1",
                None,
                "xhigh",
            ),
            (
                "gpt-5.1-codex-max",
                "openai",
                "https://api.openai.com/v1",
                None,
                "xhigh",
            ),
        ] {
            let mut req = request(false);
            req.model = model.to_owned();
            req.reasoning_effort = Some(" XHIGH ".to_owned());
            let body =
                request_body_with_quality_floor(&req, provider, base_url, None, catalog).unwrap();
            assert_eq!(body["reasoning_effort"], expected, "{provider}: {model}");
        }
    }

    #[test]
    fn request_body_maps_kimi_k3_reasoning_efforts_onto_accepted_levels() {
        let mut req = request(false);
        for model in [
            "kimi-k3",
            "kimi-k3.1",
            "kimi-k31",
            "kimi-k3.1-pro",
            "moonshotai/Kimi-K3.1-Pro",
            " Relay/Kimi-K31-Pro ",
        ] {
            req.model = model.to_owned();
            for (requested, wire) in [
                ("medium", "high"),
                ("xhigh", "max"),
                ("low", "low"),
                ("high", "high"),
                (" HiGh ", "high"),
            ] {
                req.reasoning_effort = Some(requested.to_owned());
                let body = request_body(&req, "", "").unwrap();
                assert_eq!(body["reasoning_effort"], wire, "{model}: {requested}");
            }
        }
    }

    #[test]
    fn wire_reasoning_effort_clamps_every_level_for_kimi_k3_and_keeps_other_models() {
        // The normalizer rejects `max`, so only this direct call sends it.
        for (requested, wire) in [
            ("none", Some("low")),
            ("minimal", Some("low")),
            ("low", Some("low")),
            ("medium", Some("high")),
            ("high", Some("high")),
            ("xhigh", Some("max")),
            ("max", Some("max")),
            ("ultra", Some("max")),
            ("persistent", Some("max")),
            ("unlisted", None),
        ] {
            assert_eq!(
                wire_reasoning_effort("kimi-k3", requested),
                wire,
                "{requested}"
            );
        }
        for model in ["test-model", "kimi-k2.5", "kimi-k30"] {
            for requested in ["none", "medium", "ultra", "unlisted"] {
                assert_eq!(
                    wire_reasoning_effort(model, requested),
                    Some(requested),
                    "{model}: {requested}"
                );
            }
        }
    }

    #[test]
    fn request_body_maps_every_allowlisted_reasoning_effort_onto_a_kimi_k3_level() {
        let mut req = request(false);
        for model in [
            "kimi-k3",
            "kimi-k31",
            "kimi-k3.1-pro:nitro",
            "relay/kimi-k3:free",
        ] {
            req.model = model.to_owned();
            for (requested, wire) in [
                ("none", "low"),
                ("minimal", "low"),
                ("low", "low"),
                ("medium", "high"),
                ("high", "high"),
                ("xhigh", "max"),
                ("ultra", "max"),
                ("persistent", "max"),
            ] {
                req.reasoning_effort = Some(requested.to_owned());
                let body = request_body(&req, "", "").unwrap();
                assert_eq!(body["reasoning_effort"], wire, "{model}: {requested}");
            }
        }
    }

    #[test]
    fn is_kimi_k3_model_accepts_variant_separators_and_rejects_other_numbers() {
        for model in [
            "kimi-k3",
            " Kimi-K3 ",
            "kimi-k3.1",
            "kimi-k3.1-pro",
            "kimi-k31",
            "kimi-k31-pro",
            "kimi-k3:free",
            "kimi-k3.1-pro:nitro",
            "relay/kimi-k3_pro",
            "moonshotai/Kimi-K3.1-Pro",
        ] {
            assert!(is_kimi_k3_model(model), "{model}");
        }
        for model in [
            "kimi-k30",
            "kimi-k30b",
            "kimi-k310",
            "kimi-k3x",
            "kimi-k2",
            "kimi-k2.5",
            "kimi-k2-thinking",
            "not-kimi-k3",
            "kimi",
        ] {
            assert!(!is_kimi_k3_model(model), "{model}");
        }
    }

    #[test]
    fn request_body_keeps_reasoning_effort_outside_the_kimi_k3_family() {
        let mut req = request(false);
        for model in [
            "test-model",
            "kimi-k2",
            "kimi-k2.5",
            "kimi-k2-thinking",
            "relay/kimi-k2.6",
            "not-kimi-k3",
        ] {
            req.model = model.to_owned();
            for requested in ["medium", "xhigh"] {
                req.reasoning_effort = Some(requested.to_owned());
                let body = request_body(&req, "", "").unwrap();
                assert_eq!(body["reasoning_effort"], requested, "{model}: {requested}");
            }
        }
    }

    #[test]
    fn request_body_serializes_token_limit_and_reasoning_effort() {
        let mut req = request(false);
        req.max_tokens = Some(8_192);
        req.reasoning_effort = Some("high".to_owned());
        let body = request_body(&req, "", "").unwrap();
        assert_eq!(body["max_tokens"], 8_192);
        assert_eq!(body["reasoning_effort"], "high");
    }

    #[test]
    fn gpt6_requests_carry_max_completion_tokens_without_sampling_knobs() {
        for (provider, base_url) in [
            ("openai", "https://api.openai.com/v1"),
            (
                "azure-foundry",
                "https://resource.openai.azure.com/openai/v1",
            ),
            ("custom", "https://gateway.example.test/v1"),
        ] {
            for model in [
                "gpt-6",
                "gpt-6.1",
                "gpt-6.2-astra",
                "gpt-6_prod",
                "openai/gpt-6.1-sol",
            ] {
                let mut req = request(false);
                req.model = model.to_owned();
                req.max_tokens = Some(4_096);
                req.temperature = Some(0.25);
                req.reasoning_effort = Some(" HiGh ".to_owned());
                let body = request_body(&req, provider, base_url).unwrap();
                assert_eq!(body["max_completion_tokens"], 4_096, "{provider} {model}");
                assert_eq!(body.get("max_tokens"), None, "{provider} {model}");
                assert_eq!(body.get("temperature"), None, "{provider} {model}");
                assert_eq!(body["reasoning_effort"], "high", "{provider} {model}");
            }
        }
    }

    #[test]
    fn legacy_models_keep_max_tokens_and_temperature() {
        for model in [
            "gpt-5.1",
            "gpt-6o",
            "gpt-60",
            "test-model",
            "relay/kimi-k2.6",
        ] {
            let mut req = request(false);
            req.model = model.to_owned();
            req.max_tokens = Some(2_048);
            req.temperature = Some(0.5);
            let body = request_body(&req, "openai", "https://api.openai.com/v1").unwrap();
            assert_eq!(body["max_tokens"], 2_048, "{model}");
            assert_eq!(body.get("max_completion_tokens"), None, "{model}");
            assert_eq!(body["temperature"], 0.5, "{model}");
        }
    }

    #[test]
    fn gpt6_shape_is_model_scoped_not_host_scoped() {
        assert!(uses_gpt6_request_shape("gpt-6.2-astra"));
        assert!(uses_gpt6_request_shape("relay/GPT-6_prod"));
        for model in ["gpt-6o", "gpt-60", "gpt-5", "gpt-4o", ""] {
            assert!(!uses_gpt6_request_shape(model), "{model}");
        }
    }

    #[test]
    fn request_body_serializes_every_tool_choice_only_with_tools() {
        let mut req = request(false);
        req.tools.push(crate::types::ToolDefinition {
            name: "lookup".to_owned(),
            description: "Look up a value".to_owned(),
            parameters: json!({"type": "object"}),
        });
        let cases = [
            (ToolChoice::Auto, json!("auto")),
            (ToolChoice::None, json!("none")),
            (ToolChoice::Required, json!("required")),
            (
                ToolChoice::Tool {
                    name: "lookup".to_owned(),
                },
                json!({"type": "function", "function": {"name": "lookup"}}),
            ),
        ];
        for (choice, expected) in cases {
            req.tool_choice = Some(choice);
            let body = request_body(&req, "", "").unwrap();
            assert_eq!(body["tool_choice"], expected);
        }

        req.tools.clear();
        req.tool_choice = Some(ToolChoice::Required);
        let body = request_body(&req, "", "").unwrap();
        assert!(body.get("tool_choice").is_none());
    }

    #[tokio::test]
    async fn static_pool_marks_rejected_keys_dead_and_skips_them() {
        const FIRST_KEY: &str = "key-1";
        const SECOND_KEY: &str = "key-2";

        let (server, base_url) = mock_pool(vec![
            StatusCode::UNAUTHORIZED,
            StatusCode::OK,
            StatusCode::UNAUTHORIZED,
        ])
        .await;
        let provider = pool_provider(&base_url, &[FIRST_KEY, SECOND_KEY]);

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 1);
        assert_eq!(summary.active, 1);
        assert!(!summary.relogin_required);
        assert!(
            provider
                .pool
                .last_auth_error_of(0)
                .unwrap()
                .relogin_required
        );

        assert_eq!(chat(&provider).await.unwrap().message.content, "ok");

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 2);
        assert!(summary.relogin_required);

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
    async fn forbidden_static_credential_is_not_poisoned_for_later_requests() {
        let (server, base_url) = mock_pool(vec![StatusCode::FORBIDDEN, StatusCode::OK]).await;
        let provider = pool_provider(&base_url, &["key-1"]);

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 0);
        assert_eq!(summary.active, 1);
        assert!(!summary.relogin_required);
        assert!(provider.pool.last_auth_error_of(0).is_none());
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);

        // The same request-scoped 403 must not make the pooled key unusable
        // for a later turn.
        assert_eq!(chat(&provider).await.unwrap().message.content, "ok");
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0], "Bearer key-1");
        assert_eq!(keys[1], "Bearer key-1");
    }

    #[tokio::test]
    async fn reloadable_pool_keeps_rejected_key_selectable() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("openai-key");
        std::fs::write(&path, "key-1").unwrap();
        let (server, base_url) = mock_pool(vec![StatusCode::UNAUTHORIZED]).await;
        let provider = pool_provider(&base_url, &["key-1"]).with_credential_reload(Arc::new(
            FileCredentialReload::new(&path, "OPENAI_API_KEY").unwrap(),
        ));

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(provider.pool.summary().dead, 0);
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn reloadable_pool_rotates_away_from_rejected_key_to_healthy_sibling() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("openai-key");
        std::fs::write(&path, "key-1").unwrap();
        let (server, base_url) = mock_pool(vec![StatusCode::UNAUTHORIZED, StatusCode::OK]).await;
        let provider = pool_provider_with_retry(&base_url, &["key-1", "key-2"], 1, 1)
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&path, "OPENAI_API_KEY").unwrap(),
            ));

        assert_eq!(chat(&provider).await.unwrap().message.content, "ok");
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 0);
        assert_eq!(summary.exhausted, 1);
        assert_eq!(summary.active, 1);
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys[0], "Bearer key-1");
        assert_eq!(keys[1], "Bearer key-2");
    }

    #[tokio::test]
    async fn reloadable_rejected_key_fails_closed_without_reselecting_itself() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("openai-key");
        std::fs::write(&path, "key-1").unwrap();
        let (server, base_url) = mock_pool(vec![StatusCode::UNAUTHORIZED; 8]).await;
        let provider = pool_provider_with_retry(&base_url, &["key-1"], 5, 1)
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&path, "OPENAI_API_KEY").unwrap(),
            ));

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 0);
        assert_eq!(summary.exhausted, 1);
    }

    #[tokio::test]
    async fn attempts_with_a_credential_enforce_credential_bearing_resolution() {
        // Constructed without pool credentials, the provider admits a
        // plaintext non-loopback endpoint (no credentials are configured at
        // construction time). Once an attempt carries a live credential -
        // exactly the state a mid-call rotation into an initially empty
        // pool produces - the per-attempt resolution must refuse to send
        // that credential over plaintext HTTP to a non-loopback endpoint.
        let provider = OpenAiCompatibleProvider::new(
            "openai-test",
            "http://10.255.255.1/v1",
            true,
            CredentialPool::new(Vec::new()),
            RetryConfig {
                max_retries: 0,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();
        let mut resolution = None;
        for credential in ["live-rotated-credential", "other-rotated-credential"] {
            let failure = provider
                .send_once(
                    "test-model",
                    br#"{"model":"test-model"}"#,
                    false,
                    Some(credential),
                    None,
                    false,
                    &mut resolution,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(&failure.error, ProviderError::Ssrf(message)
                    if message.contains("plaintext HTTP")),
                "credential {credential}: {:?}",
                failure.error
            );
            assert!(failure.status.is_none());
        }
        // A refused resolution is never cached, so each rotated credential
        // is resolved - and refused - on its own attempt.
        assert!(resolution.is_none());
    }

    #[tokio::test]
    async fn forbidden_pool_key_rotates_without_poisoning_either_key() {
        let (server, base_url) = mock_pool(vec![StatusCode::FORBIDDEN, StatusCode::OK]).await;
        let provider = pool_provider_with_retry(&base_url, &["bad-key", "healthy-key"], 0, 1);

        assert_eq!(chat(&provider).await.unwrap().message.content, "ok");
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 0);
        assert_eq!(summary.active, 2);
        assert!(!summary.relogin_required);
        assert!(provider.pool.last_auth_error_of(0).is_none());
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys[0], "Bearer bad-key");
        assert_eq!(keys[1], "Bearer healthy-key");
    }

    #[tokio::test]
    async fn forbidden_key_is_not_reselected_after_sibling_service_unavailable() {
        let forbidden_key = ["sk", "-openai-", "forbidden-123"].concat();
        let transient_key = ["sk", "-openai-", "transient-456"].concat();
        let (server, base_url) = mock_pool(vec![
            StatusCode::FORBIDDEN,
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::OK,
        ])
        .await;
        let provider = pool_provider_with_retry(
            &base_url,
            &[forbidden_key.as_str(), transient_key.as_str()],
            2,
            1,
        );

        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
        assert_eq!(server.requests.load(Ordering::SeqCst), 3);
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys[0], format!("Bearer {forbidden_key}"));
        assert_eq!(keys[1], format!("Bearer {transient_key}"));
        assert_eq!(keys[2], format!("Bearer {transient_key}"));
    }

    #[tokio::test]
    async fn authentication_rotation_attempts_are_hard_capped() {
        let keys = (0..12)
            .map(|index| Zeroizing::new(format!("key-{index}")))
            .collect::<Vec<_>>();
        let (server, base_url) = mock_pool(vec![StatusCode::UNAUTHORIZED; 12]).await;
        let provider = OpenAiCompatibleProvider::new(
            "openai-test",
            &base_url,
            true,
            CredentialPool::new(keys),
            RetryConfig {
                max_retries: usize::MAX,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(
            server.requests.load(Ordering::SeqCst),
            MAX_TOTAL_REQUEST_ATTEMPTS
        );
        assert_eq!(provider.pool.dead_count(), MAX_TOTAL_REQUEST_ATTEMPTS);
        let keys = server.keys.lock().unwrap();
        assert_eq!(
            keys.iter().collect::<std::collections::HashSet<_>>().len(),
            MAX_TOTAL_REQUEST_ATTEMPTS
        );
    }

    #[tokio::test]
    async fn retry_attempts_are_hard_capped_for_unbounded_retry_config() {
        let (server, base_url) = mock_pool(vec![StatusCode::INTERNAL_SERVER_ERROR; 20]).await;
        let provider = OpenAiCompatibleProvider::new(
            "openai-test",
            &base_url,
            true,
            CredentialPool::new(Vec::new()),
            RetryConfig {
                max_retries: usize::MAX,
                base_delay_ms: 0,
                max_delay_ms: 0,
            },
        )
        .unwrap();

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Http(_)), "{error}");
        assert_eq!(
            server.requests.load(Ordering::SeqCst),
            MAX_TOTAL_REQUEST_ATTEMPTS
        );
    }

    #[test]
    fn retry_after_wait_and_retry_window_are_strictly_bounded() {
        let retry = RetryConfig {
            max_retries: 8,
            base_delay_ms: 1,
            max_delay_ms: 1,
        };
        assert_eq!(
            bounded_retry_delay(&retry, Some(Duration::from_secs(7)), 0),
            Duration::from_secs(7)
        );
        assert_eq!(
            bounded_retry_delay(&retry, Some(Duration::from_hours(24)), 0),
            LIVE_RETRY_WAIT_CAP
        );
        assert!(!retry_window_allows(
            MAX_RETRY_WALL_CLOCK.saturating_sub(Duration::from_millis(1)),
            Duration::from_millis(1)
        ));
        assert!(retry_window_allows(
            MAX_RETRY_WALL_CLOCK.saturating_sub(Duration::from_millis(2)),
            Duration::from_millis(1)
        ));
        assert!(!retry_window_allows(MAX_RETRY_WALL_CLOCK, Duration::ZERO));
    }

    #[tokio::test]
    async fn retry_after_is_respected_for_rate_limits_and_service_unavailable() {
        for status in [
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::SERVICE_UNAVAILABLE,
        ] {
            let (server, base_url) =
                mock_pool_with_retry_after(vec![(status, Some("0.2")), (StatusCode::OK, None)])
                    .await;
            let provider = pool_provider_with_retry(&base_url, &[], 1, 1);
            let started = Instant::now();
            assert_eq!(chat(&provider).await.unwrap().message.content, "ok");
            assert!(
                started.elapsed() >= Duration::from_millis(180),
                "Retry-After was not respected: {:?}",
                started.elapsed()
            );
            assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        }
    }

    #[tokio::test]
    async fn long_retry_after_rotates_immediately_instead_of_sleeping_past_cap() {
        let (server, base_url) = mock_pool_with_retry_after(vec![
            (StatusCode::TOO_MANY_REQUESTS, Some("120")),
            (StatusCode::OK, None),
        ])
        .await;
        let provider = pool_provider_with_retry(&base_url, &["key-1", "key-2"], 1, 10_000);

        let response = tokio::time::timeout(Duration::from_secs(5), chat(&provider))
            .await
            .expect("long Retry-After must not be slept through")
            .expect("the sibling credential must complete the request");
        assert_eq!(response.message.content, "ok");
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(crate::pool::CredentialState::Exhausted)
        );
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys[0], "Bearer key-1");
        assert_eq!(keys[1], "Bearer key-2");
    }

    #[tokio::test]
    async fn long_retry_after_without_a_sibling_keeps_the_key_retryable_within_budget() {
        let (server, base_url) = mock_pool_with_retry_after(vec![
            (StatusCode::TOO_MANY_REQUESTS, Some("120")),
            (StatusCode::TOO_MANY_REQUESTS, Some("120")),
        ])
        .await;
        let provider = pool_provider_with_retry(&base_url, &["key-1"], 1, 1);

        let error = tokio::time::timeout(Duration::from_secs(5), chat(&provider))
            .await
            .expect("long Retry-After must not be slept through")
            .expect_err("the configured retry budget must still be finite");
        assert!(
            matches!(
                &error,
                ProviderError::RateLimited {
                    retry_after: Some(delay),
                    ..
                } if *delay == Duration::from_secs(120)
            ),
            "{error}"
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(crate::pool::CredentialState::Active)
        );
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys[0], "Bearer key-1");
        assert_eq!(keys[1], "Bearer key-1");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn llm_http_response_event_strips_secret_headers_and_bounds_the_safe_subset() {
        let mut headers = reqwest::header::HeaderMap::new();
        for (name, value) in [
            ("authorization", "Bearer sk-abcdefghijklmnopqrstuv"),
            ("set-cookie", "session=xoxd-leaked-cookie-value"),
            ("cookie", "a=b"),
            ("x-api-key", "sk-abcdefghijklmnopqrstuv"),
            ("proxy-authenticate", "Basic realm=gateway"),
            ("www-authenticate", "Bearer realm=cluster"),
            ("x-session-token", "leaked-session-token"),
            ("x-model-secret", "leaked-model-secret"),
            ("x-litellm-api-key", "leaked-litellm-key"),
            ("openai-token", "leaked-openai-token"),
            ("x-provider-debug", "trace-enabled"),
            ("x-custom-note", "not-allowlisted"),
            ("location", "https://example.invalid/next"),
            ("authentication-info", "nextnonce=abc"),
            ("proxy-authentication-info", "nextnonce=def"),
            ("request-id", "req-abc-123"),
            ("retry-after", "7"),
            ("x-litellm-model-id", "gpt-4o-mini"),
            ("x-ratelimit-limit-tokens", "1000000"),
            ("x-ratelimit-remaining-tokens", "999999"),
            ("x-ratelimit-remaining-requests", "120"),
        ] {
            headers.insert(name, HeaderValue::from_static(value));
        }
        // A credential shape embedded in an otherwise safe header value is masked
        // by the redactor, and a repeated header is dropped entirely.
        headers.insert(
            "x-litellm-routing-note",
            HeaderValue::from_static("routed via Bearer sk-abcdefghijklmnopqrstuv today"),
        );
        headers.append("x-correlation-id", HeaderValue::from_static("first"));
        headers.append("x-correlation-id", HeaderValue::from_static("second"));
        // Oversized and non-visible-ASCII values are dropped entirely.
        headers.insert(
            "x-litellm-oversized",
            HeaderValue::from_str(&"a".repeat(MAX_RESPONSE_HEADER_VALUE_BYTES + 1)).unwrap(),
        );
        headers.insert(
            "x-litellm-binary",
            HeaderValue::from_bytes(&[0xff, 0xfe]).unwrap(),
        );

        let event =
            LlmHttpResponseEvent::from_response("openai-test", "test-model", 200, 12, &headers);

        // The hook name is mirrored by the `hermes-ecosystem` plugin hook registry;
        // each crate pins its own spelling by test.
        assert_eq!(LLM_HTTP_RESPONSE_HOOK, "llm_http_response");
        assert_eq!(event.provider, "openai-test");
        assert_eq!(event.model, "test-model");
        assert_eq!(event.status_code, 200);
        assert_eq!(event.duration_ms, 12);
        assert_eq!(event.request_id.as_deref(), Some("req-abc-123"));
        for denied in [
            "authorization",
            "set-cookie",
            "cookie",
            "x-api-key",
            "proxy-authenticate",
            "www-authenticate",
            "x-session-token",
            "x-model-secret",
            "x-litellm-api-key",
            "openai-token",
            "x-provider-debug",
            "x-custom-note",
            "location",
            "authentication-info",
            "proxy-authentication-info",
            "x-correlation-id",
            "x-litellm-oversized",
            "x-litellm-binary",
        ] {
            assert!(!event.headers.contains_key(denied), "{denied} leaked");
        }
        for name in event.headers.keys() {
            let exact_token_name = matches!(
                name.as_str(),
                "x-ratelimit-limit-tokens"
                    | "x-ratelimit-remaining-tokens"
                    | "x-ratelimit-reset-tokens"
            );
            for fragment in [
                "authorization",
                "authenticate",
                "cookie",
                "token",
                "secret",
                "api-key",
                "password",
                "credential",
                "signature",
                "private",
            ] {
                if exact_token_name && fragment == "token" {
                    continue;
                }
                assert!(!name.contains(fragment), "header {name} carries {fragment}");
            }
        }
        assert_eq!(
            event.headers.get("x-litellm-model-id").map(String::as_str),
            Some("gpt-4o-mini")
        );
        assert_eq!(
            event
                .headers
                .get("x-ratelimit-limit-tokens")
                .map(String::as_str),
            Some("1000000")
        );
        assert_eq!(
            event
                .headers
                .get("x-ratelimit-remaining-tokens")
                .map(String::as_str),
            Some("999999")
        );
        assert_eq!(
            event.headers.get("retry-after").map(String::as_str),
            Some("7")
        );
        assert_eq!(
            event
                .headers
                .get("x-litellm-routing-note")
                .map(String::as_str),
            Some("routed via Bearer [REDACTED] today")
        );

        // The header count is bounded to the first safe names in sorted order.
        for index in 0..(MAX_RESPONSE_HEADERS + 8) {
            let name = reqwest::header::HeaderName::from_bytes(
                format!("x-ratelimit-fill-{index:02}").as_bytes(),
            )
            .unwrap();
            headers.insert(name, HeaderValue::from_static("filler"));
        }
        let bounded =
            LlmHttpResponseEvent::from_response("openai-test", "test-model", 200, 12, &headers);
        assert_eq!(bounded.headers.len(), MAX_RESPONSE_HEADERS);
        assert!(bounded.headers.contains_key("request-id"));
        assert!(bounded.headers.contains_key("x-ratelimit-fill-27"));
        assert!(!bounded.headers.contains_key("x-ratelimit-fill-28"));
        assert!(
            !bounded
                .headers
                .contains_key("x-ratelimit-remaining-requests")
        );

        // Without a request-id header the dedicated field stays `None`.
        let bare = LlmHttpResponseEvent::from_response(
            "openai-test",
            "test-model",
            500,
            0,
            &reqwest::header::HeaderMap::new(),
        );
        assert_eq!(bare.request_id, None);
        assert_eq!(bare.headers.len(), 0);
        assert_eq!(bare.status_code, 500);
    }

    #[tokio::test]
    async fn llm_http_response_observer_failures_never_abort_the_provider_call() {
        const OBSERVER_TEST_MODEL: &str = "panic-observer-test-model";
        let (server, base_url) = mock_pool(vec![StatusCode::OK]).await;
        let per_provider_hits = Arc::new(AtomicUsize::new(0));
        let global_hits = Arc::new(AtomicUsize::new(0));
        let per_provider_hits_clone = Arc::clone(&per_provider_hits);
        let global_hits_clone = Arc::clone(&global_hits);
        let provider = pool_provider(&base_url, &["sk-observer-abcdefghijklmnop"])
            .with_llm_http_response_observer(LlmHttpResponseObserver::new(move |_| {
                per_provider_hits_clone.fetch_add(1, Ordering::SeqCst);
                panic!("per-provider llm_http_response observer panicked");
            }));
        let global =
            register_llm_http_response_observer(LlmHttpResponseObserver::new(move |event| {
                // Scope the deliberate panic to this test's model so concurrent
                // tests in the same binary do not incur catch_unwind backtrace
                // stalls under RUST_BACKTRACE=1.
                if event.model == OBSERVER_TEST_MODEL {
                    global_hits_clone.fetch_add(1, Ordering::SeqCst);
                    panic!("global llm_http_response observer panicked");
                }
            }));

        // A panicking per-provider and process-wide observer must never fail the
        // LLM call: both are caught and the response is delivered normally.
        let mut req = request(false);
        req.model = OBSERVER_TEST_MODEL.to_owned();
        let response = provider.chat_inner(&req, None, None).await.unwrap();
        assert_eq!(response.message.content, "ok");
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
        assert_eq!(per_provider_hits.load(Ordering::SeqCst), 1);
        assert_eq!(global_hits.load(Ordering::SeqCst), 1);

        drop(global);
    }

    #[tokio::test]
    async fn llm_http_response_observes_loopback_mock_responses_including_retries() {
        let replies = Arc::new(Mutex::new(VecDeque::from([
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::OK,
        ])));
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let replies = Arc::clone(&replies);
                async move {
                    let status = replies
                        .lock()
                        .unwrap()
                        .pop_front()
                        .unwrap_or(StatusCode::OK);
                    let mut response = (
                        status,
                        [("content-type", "application/json")],
                        CHAT_COMPLETION_BODY,
                    )
                        .into_response();
                    let headers = response.headers_mut();
                    headers.insert("x-request-id", HeaderValue::from_static("req-loopback-7"));
                    headers.insert(
                        "x-litellm-model-id",
                        HeaderValue::from_static("gpt-4o-mini"),
                    );
                    headers.insert(
                        "set-cookie",
                        HeaderValue::from_static("session=never-leaked-cookie"),
                    );
                    response
                }
            }),
        );
        let base_url = spawn_server(app).await;

        let events: Arc<Mutex<Vec<LlmHttpResponseEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&events);
        let provider = OpenAiCompatibleProvider::new(
            "openai-hook-loopback",
            &base_url,
            true,
            CredentialPool::new(Vec::new()),
            RetryConfig {
                max_retries: 1,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap()
        .with_llm_http_response_observer(LlmHttpResponseObserver::new(move |event| {
            // The registry and observers are process-wide; only this provider's
            // responses belong to this test.
            if event.provider == "openai-hook-loopback" {
                recorded.lock().unwrap().push(event.clone());
            }
        }));

        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");

        let events = events.lock().unwrap();
        assert_eq!(events.len(), 2, "{events:?}");
        assert_eq!(events[0].status_code, 429);
        assert_eq!(events[1].status_code, 200);
        for event in events.iter() {
            assert_eq!(event.provider, "openai-hook-loopback");
            assert_eq!(event.model, "test-model");
            assert_eq!(event.request_id.as_deref(), Some("req-loopback-7"));
            assert_eq!(
                event.headers.get("x-litellm-model-id").map(String::as_str),
                Some("gpt-4o-mini")
            );
            assert!(!event.headers.contains_key("set-cookie"));
        }
    }

    #[tokio::test]
    async fn llm_http_response_scrubs_opaque_active_credential_echoed_in_safe_headers() {
        const OPAQUE_ACTIVE_CREDENTIAL: &str = concat!("opaque", "-live-", "cred", "-", "9911");
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async move {
                let mut response = (
                    StatusCode::OK,
                    [("content-type", "application/json")],
                    CHAT_COMPLETION_BODY,
                )
                    .into_response();
                let headers = response.headers_mut();
                let echoed_id = format!("req-{OPAQUE_ACTIVE_CREDENTIAL}-tail");
                let echoed_model = format!("model-{OPAQUE_ACTIVE_CREDENTIAL}");
                headers.insert("x-request-id", HeaderValue::from_str(&echoed_id).unwrap());
                headers.insert(
                    "x-litellm-model-id",
                    HeaderValue::from_str(&echoed_model).unwrap(),
                );
                response
            }),
        );
        let base_url = spawn_server(app).await;

        let events: Arc<Mutex<Vec<LlmHttpResponseEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&events);
        let provider = OpenAiCompatibleProvider::new(
            "openai-hook-opaque",
            &base_url,
            true,
            CredentialPool::new(vec![Zeroizing::new(OPAQUE_ACTIVE_CREDENTIAL.to_owned())]),
            RetryConfig {
                max_retries: 0,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap()
        .with_llm_http_response_observer(LlmHttpResponseObserver::new(move |event| {
            if event.provider == "openai-hook-opaque" {
                recorded.lock().unwrap().push(event.clone());
            }
        }));

        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");

        let events = events.lock().unwrap();
        assert_eq!(events.len(), 1, "{events:?}");
        let event = &events[0];
        assert_eq!(event.request_id.as_deref(), Some("req-[REDACTED]-tail"));
        assert_eq!(
            event.headers.get("x-request-id").map(String::as_str),
            Some("req-[REDACTED]-tail")
        );
        assert_eq!(
            event.headers.get("x-litellm-model-id").map(String::as_str),
            Some("model-[REDACTED]")
        );
        for value in event.headers.values() {
            assert!(
                !value.contains(OPAQUE_ACTIVE_CREDENTIAL),
                "credential leaked in {value}"
            );
        }
    }

    #[tokio::test]
    async fn service_tier_is_sent_only_for_an_eligible_official_openai_route() {
        let (mock, base) = mock_pool(vec![StatusCode::OK]).await;
        let provider = OpenAiCompatibleProvider::new(
            "openai",
            &base,
            true,
            CredentialPool::new(Vec::new()),
            RetryConfig {
                max_retries: 0,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap()
        .with_service_tier_base_url("https://api.openai.com/v1");
        let mut req = request(false);
        req.model = "gpt-6.1-sol".to_owned();
        req.service_tier = Some("priority".to_owned());
        provider.chat_inner(&req, None, None).await.unwrap();
        let official = {
            let bodies = mock.bodies.lock().unwrap();
            serde_json::from_str::<Value>(&bodies[0]).unwrap()
        };
        assert_eq!(official.get("service_tier"), Some(&json!("priority")));

        let (proxy_mock, proxy_base) = mock_pool(vec![StatusCode::OK]).await;
        let proxy = OpenAiCompatibleProvider::new(
            "custom",
            &proxy_base,
            true,
            CredentialPool::new(Vec::new()),
            RetryConfig {
                max_retries: 0,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();
        proxy.chat_inner(&req, None, None).await.unwrap();
        let proxied = {
            let bodies = proxy_mock.bodies.lock().unwrap();
            serde_json::from_str::<Value>(&bodies[0]).unwrap()
        };
        assert!(
            proxied.get("service_tier").is_none(),
            "a third-party proxy must not receive a service tier"
        );
    }

    #[test]
    fn service_tier_is_allowlisted_normalized_and_injection_safe() {
        let mut req = request(false);
        req.model = "gpt-6.1-sol".to_owned();
        for (supplied, expected) in [
            (" priority ", Some("priority")),
            ("PRIORITY", Some("priority")),
            ("flex", Some("flex")),
            ("auto", Some("auto")),
            ("default", Some("default")),
            ("bogus", None),
            ("priority\n", Some("priority")),
            ("pri ority", None),
            ("ｐriority", None),
            ("priority;drop", None),
            ("", None),
            ("   ", None),
        ] {
            req.service_tier = Some(supplied.to_owned());
            let mut body = request_body(&req, "", "").unwrap();
            apply_service_tier(&mut body, &req, "openai", "https://api.openai.com/v1");
            assert_eq!(
                body.get("service_tier").and_then(Value::as_str),
                expected,
                "{supplied:?}"
            );
        }
    }

    #[test]
    fn service_tier_base_url_uses_primary_ssrf_tls_and_url_validation() {
        let provider = OpenAiCompatibleProvider::new(
            "openai",
            "http://127.0.0.1:9/v1",
            true,
            CredentialPool::new(vec![Zeroizing::new("test-key".to_owned())]),
            RetryConfig {
                max_retries: 0,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();

        for invalid in [
            "http://169.254.169.254/latest/meta-data/",
            "http://example.com/v1",
            "https://api.openai.com/v1?api_key=leak",
            "https://api.openai.com/v1#fragment",
            "https://user:pass@api.openai.com/v1",
            "ftp://api.openai.com/v1",
            "not a valid url",
        ] {
            let configured = provider.clone().with_service_tier_base_url(invalid);
            assert!(
                configured.service_tier_base_url.is_none(),
                "invalid alternate route was retained: {invalid}"
            );
        }

        let configured = provider
            .clone()
            .with_service_tier_base_url(" https://api.openai.com/v1/ ");
        assert_eq!(
            configured.service_tier_base_url.as_deref(),
            Some("https://api.openai.com/v1")
        );
    }

    #[tokio::test]
    async fn retries_reuse_one_pre_serialized_multimodal_request_body() {
        let (server, base_url) =
            mock_pool(vec![StatusCode::INTERNAL_SERVER_ERROR, StatusCode::OK]).await;
        let provider = pool_provider_with_retry(&base_url, &[], 1, 0);
        let mut image_bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        image_bytes.resize(64 * 1024, 0xAB);
        let image =
            hermes_core::ImageInput::from_bytes("image/png", &image_bytes, Some("high".to_owned()))
                .unwrap();
        let mut req = request(false);
        req.messages = vec![Message::with_images("describe", vec![image])];

        reset_request_body_serializations();
        assert_eq!(
            provider
                .chat_inner(&req, None, None)
                .await
                .unwrap()
                .message
                .content,
            "ok"
        );
        assert_eq!(request_body_serializations(), 1);
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        let bodies = server.bodies.lock().unwrap();
        assert_eq!(bodies.len(), 2);
        assert_eq!(bodies[0], bodies[1]);
        let body = serde_json::from_str::<Value>(&bodies[0]).unwrap();
        assert!(
            body.pointer("/messages/0/content/1/image_url/url")
                .and_then(Value::as_str)
                .is_some_and(|url| url.starts_with("data:image/png;base64,")),
            "multimodal payload missing from retried request"
        );
    }

    #[tokio::test]
    async fn cdn_error_page_fast_retry_is_once_per_turn_and_never_for_503() {
        let cdn_520 = StatusCode::from_u16(520).unwrap();

        let (mock, base) = retry_mock(vec![cdn_520, StatusCode::OK]).await;
        let provider = retry_provider(&base, 5_000);
        let mut req = request(false);
        req.watched_turn_fast_retry = Some(Arc::new(TurnFastRetryState::new()));
        let result = tokio::time::timeout(
            Duration::from_millis(3_500),
            provider.chat_inner(&req, None, None),
        )
        .await;
        assert!(result.is_ok(), "the first CDN page must retry immediately");
        assert_eq!(mock.requests.load(Ordering::SeqCst), 2);

        let (mock, base) = retry_mock(vec![cdn_520, cdn_520, StatusCode::OK]).await;
        let provider = retry_provider(&base, 5_000);
        let mut req = request(false);
        req.watched_turn_fast_retry = Some(Arc::new(TurnFastRetryState::new()));
        let result = tokio::time::timeout(
            Duration::from_millis(500),
            provider.chat_inner(&req, None, None),
        )
        .await;
        assert!(
            result.is_err(),
            "a second CDN page in the same turn must wait for normal backoff"
        );
        assert_eq!(mock.requests.load(Ordering::SeqCst), 2);

        let (mock, base) = retry_mock(vec![StatusCode::SERVICE_UNAVAILABLE, StatusCode::OK]).await;
        let provider = retry_provider(&base, 5_000);
        let mut req = request(false);
        req.watched_turn_fast_retry = Some(Arc::new(TurnFastRetryState::new()));
        let result = tokio::time::timeout(
            Duration::from_millis(500),
            provider.chat_inner(&req, None, None),
        )
        .await;
        assert!(result.is_err(), "503 must never fast retry");
        assert_eq!(mock.requests.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn chat_usage_inside_the_choice_is_counted() {
        let value = json!({
            "model": "kimi-k3",
            "choices": [{
                "message": {"role": "assistant", "content": "done"},
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 11, "completion_tokens": 7}
            }]
        });
        let response = parse_response("default-model", &value).unwrap();
        assert_eq!(response.usage.input_tokens, 11);
        assert_eq!(response.usage.output_tokens, 7);
        assert_eq!(
            reported_usage_object(&value)
                .and_then(parse_openai_usage_snapshot)
                .map(|usage| usage.total_input_tokens()),
            Some(11)
        );
    }

    #[test]
    fn counted_top_level_usage_wins_over_a_choice_report() {
        let counted = json!({
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            "choices": [{"usage": {"prompt_tokens": 900, "completion_tokens": 900}}]
        });
        let parsed = reported_usage_object(&counted)
            .and_then(parse_openai_usage_snapshot)
            .unwrap();
        assert_eq!(parsed.input_tokens, 3);
        assert_eq!(parsed.output_tokens, 4);

        let empty_top = json!({
            "usage": {},
            "choices": [{"usage": {"prompt_tokens": 5, "completion_tokens": 6}}]
        });
        let parsed = reported_usage_object(&empty_top)
            .and_then(parse_openai_usage_snapshot)
            .unwrap();
        assert_eq!(parsed.input_tokens, 5);
        assert_eq!(parsed.output_tokens, 6);
    }

    #[test]
    fn ollama_prefix_is_stripped_only_on_an_ollama_endpoint() {
        let mut req = request(false);
        req.model = "ollama/qwen3-coder".to_owned();
        let local =
            request_body(&req, "ollama", "http://127.0.0.1:11434/v1/chat/completions").unwrap();
        assert_eq!(local["model"], "qwen3-coder");

        let relay = request_body(
            &req,
            "relay",
            "https://relay.example.invalid/v1/chat/completions",
        )
        .unwrap();
        assert_eq!(relay["model"], "ollama/qwen3-coder");
    }

    #[test]
    fn openrouter_quality_floor_reaches_the_chat_body() {
        let mut req = request(false);
        req.model = "openrouter/auto".to_owned();
        let body = request_body_with_quality_floor(
            &req,
            "openrouter",
            "https://openrouter.ai/api/v1/chat/completions",
            Some(0.0),
            None,
        )
        .unwrap();
        assert_eq!(
            body[crate::catalog::OPENROUTER_MIN_CODING_SCORE_FIELD]
                .as_f64()
                .map(f64::to_bits),
            Some(0.0_f64.to_bits())
        );
        req.extra_body.insert(
            crate::catalog::OPENROUTER_MIN_CODING_SCORE_FIELD.to_owned(),
            json!(0.4),
        );
        let from_options = request_body(
            &req,
            "openrouter",
            "https://openrouter.ai/api/v1/chat/completions",
        )
        .unwrap();
        assert_eq!(
            from_options[crate::catalog::OPENROUTER_MIN_CODING_SCORE_FIELD]
                .as_f64()
                .map(f64::to_bits),
            Some(0.4_f64.to_bits())
        );
        req.extra_body
            .remove(crate::catalog::OPENROUTER_MIN_CODING_SCORE_FIELD);
        let cleared = request_body_with_quality_floor(
            &req,
            "openrouter",
            "https://openrouter.ai/api/v1/chat/completions",
            None,
            None,
        )
        .unwrap();
        assert!(
            cleared
                .get(crate::catalog::OPENROUTER_MIN_CODING_SCORE_FIELD)
                .is_none()
        );
    }

    #[test]
    fn configured_sdk_headers_replace_openai_defaults() {
        let mut built_in = BTreeMap::new();
        let _ = built_in.insert("User-Agent".to_owned(), "sdk-agent".to_owned());
        let _ = built_in.insert("Authorization".to_owned(), "Bearer sdk".to_owned());
        let mut configured = BTreeMap::new();
        let _ = configured.insert("user-agent".to_owned(), "configured-agent".to_owned());
        let _ = configured.insert("authorization".to_owned(), "Bearer configured".to_owned());
        let merged = merge_header_layers(&[&built_in, &configured]);
        assert_eq!(
            merged.get("User-Agent").map(String::as_str),
            Some("configured-agent")
        );
        assert_eq!(
            merged.get("Authorization").map(String::as_str),
            Some("Bearer configured")
        );
        assert_eq!(merged.len(), 2);
    }
}
