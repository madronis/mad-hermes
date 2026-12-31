//! Anthropic Messages API transport.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, Message, Role, TokenUsage, ToolCall};
use reqwest::{Client, StatusCode};
use serde_json::{Map, Value, json};
use tokio::sync::watch;
use url::Url;
use zeroize::Zeroizing;

use crate::catalog::{ModelCatalog, validated_anthropic_headers};
use crate::claude_code_auth::CLAUDE_CODE_OAUTH_BETA;
use crate::credential_reload::{
    CredentialReload, ensure_not_cancelled, reload_rotated_credential, sleep_or_cancel,
};
use crate::diagnostics::{ApiAttemptTiming, FirstOutputKind};
use crate::failure::{ProviderFailureClass, is_cdn_error_page, should_fast_retry_cdn_error};
use crate::llm_http_response::{LlmHttpResponseObserver, notify_llm_http_response};
use crate::pool::{
    CredentialPool, LIVE_RETRY_WAIT_CAP, RetryConfig, compute_backoff, is_retryable_status,
    retry_after_delay,
};
use crate::prompt_caching::{
    CacheRoute, CacheTtl, apply_trailing_message_marker, build_cache_marker, mark_cache_control,
};
use crate::reasoning::is_signed_thinking_block;
use crate::route_output_reservation_parity::plan_anthropic_thinking_for_host;
use crate::types::{
    ChatRequest, ChatResponse, ChunkSender, CompletionMetadata, LlmProvider, ProviderCompletion,
    ProviderError, StreamChunk, ToolChoice, has_stream_usage_counts,
};
use crate::{
    MAX_PENDING_TOOL_CALLS, MAX_SSE_ACCUMULATED_BYTES, MAX_SSE_BUFFER_BYTES,
    MAX_SSE_LINES_PER_STREAM, PROVIDER_STREAM_IDLE_TIMEOUT, PROVIDER_STREAM_MAX_DURATION,
    StreamBudget, build_hardened_client, build_hardened_streaming_client, charge_sse_line,
    exhausted_pool_error, next_sse_chunk_with_limits, protocol_error, read_bounded_json,
    read_error_body, resolve_and_pin_provider_client, send_request_with_timeout, send_stream_chunk,
    transport_error, validate_provider_base_url,
};

/// Hard ceiling for `max_tokens` sent to the Anthropic Messages API.
///
/// Anthropic rejects `max_tokens` above the model's output limit, so absurd
/// configured ceilings (such as `u32::MAX`) are clamped to the largest output
/// budget any catalogued Claude model supports instead of being serialized into
/// a request the API must reject.
const MAX_OUTPUT_TOKENS_CEILING: u32 = 128_000;

/// Default output budget when an Anthropic model has no catalogued limit and
/// the request does not opt into extended thinking.
const DEFAULT_OUTPUT_TOKENS: u32 = 4_096;

/// Anthropic's documented floor for `budget_tokens`, in the request's `u32`.
const ANTHROPIC_MIN_THINKING_BUDGET_U32: u32 = 1_024;

/// Whether `endpoint` is Anthropic's own Messages host, whose documented
/// per-model output limits the thinking plan may clamp against. A custom host
/// sets its own limits and keeps the request's own validation.
fn anthropic_owned_host(endpoint: &str) -> bool {
    url::Url::parse(endpoint)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
        .is_some_and(|host| host == "api.anthropic.com")
}

/// Hard ceiling on in-call retry attempts for one Anthropic request,
/// independent of the configured [`RetryConfig`].
///
/// The initial send and at most one immediate HTTP 401 credential rotation sit
/// outside this counter, so a single call performs at most
/// `MAX_LIVE_RETRY_ATTEMPTS + 2` HTTP sends regardless of how large the
/// configured retry budget is.
const MAX_LIVE_RETRY_ATTEMPTS: usize = 8;

/// Hard wall-clock ceiling on the in-call retry window for one request.
///
/// Bounds the cumulative backoff and advertised-reset waits for one call even
/// when a server keeps answering with long `Retry-After` values; each individual
/// wait is additionally capped by [`LIVE_RETRY_WAIT_CAP`].
const MAX_LIVE_RETRY_WINDOW: Duration = Duration::from_secs(120);

/// Short cooldown applied to a pooled credential rejected by HTTP 401 while
/// live reload may heal it.
const AUTH_REJECTION_COOLDOWN: Duration = Duration::from_secs(30);

/// A provider implementing Anthropic's `/messages` JSON and SSE protocols.
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    endpoint: String,
    allow_private: bool,
    client: Client,
    streaming_client: Client,
    pool: Arc<CredentialPool>,
    retry: RetryConfig,
    cache_ttl: CacheTtl,
    /// Prompt-cache family this route reaches.
    cache_route: CacheRoute,
    credential_reload: Option<Arc<dyn CredentialReload>>,
    /// Whether every credential this provider serves is an OAuth grant.
    oauth_bearer: bool,
    /// The credential a live 401 reload produced, kept for later turns.
    serving_rotation: ServingRotation,
    http_response_observer: Option<LlmHttpResponseObserver>,
    /// Configured headers merged over the transport's own defaults.
    extra_headers: BTreeMap<String, String>,
}

/// The credential a live 401 reload rotated to, shared across turns and clones.
///
/// A reloaded credential used to live only in the call that hit the 401, so the
/// next turn selected the rejected credential again and hit a second 401. This
/// slot persists the rotation for the lifetime of the provider. Its `Debug`
/// output comes from this type and never renders the token.
#[derive(Clone, Default)]
struct ServingRotation {
    state: Arc<std::sync::Mutex<ServingRotationState>>,
}

#[derive(Default)]
struct ServingRotationState {
    current: Option<Zeroizing<String>>,
    cooldown_until: Option<Instant>,
    dead: bool,
}

impl std::fmt::Debug for ServingRotation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.state.lock();
        formatter
            .debug_struct("ServingRotation")
            .field(
                "current",
                &state.as_ref().is_ok_and(|state| state.current.is_some()),
            )
            .field("dead", &state.as_ref().is_ok_and(|state| state.dead))
            .field(
                "cooling_down",
                &state.as_ref().is_ok_and(|state| {
                    state
                        .cooldown_until
                        .is_some_and(|until| until > Instant::now())
                }),
            )
            .finish()
    }
}

impl ServingRotation {
    /// Records the credential a reload produced for later turns.
    fn remember(&self, credential: &str) {
        if let Ok(mut state) = self.state.lock() {
            state.current = Some(Zeroizing::new(credential.to_owned()));
            state.cooldown_until = None;
            state.dead = false;
        }
    }

    /// The stored credential, unless this call already rejected it.
    fn take_usable(&self, excluded_keys: &[&str]) -> Option<Zeroizing<String>> {
        self.take_usable_at(Instant::now(), excluded_keys)
    }

    fn take_usable_at(&self, now: Instant, excluded_keys: &[&str]) -> Option<Zeroizing<String>> {
        let mut state = self.state.lock().ok()?;
        if state.dead {
            return None;
        }
        if let Some(until) = state.cooldown_until {
            if until > now {
                return None;
            }
            state.cooldown_until = None;
        }
        state
            .current
            .as_ref()
            .filter(|key| !excluded_keys.contains(&key.as_str()))
            .map(|key| Zeroizing::new(key.as_str().to_owned()))
    }

    /// Whether another usable rotated credential remains after exclusions.
    fn has_usable(&self, excluded_keys: &[&str]) -> bool {
        let Ok(state) = self.state.lock() else {
            return false;
        };
        !state.dead
            && state
                .cooldown_until
                .is_none_or(|until| until <= Instant::now())
            && state
                .current
                .as_ref()
                .is_some_and(|key| !excluded_keys.contains(&key.as_str()))
    }

    /// Sidelined a rotated credential after a rejection.
    ///
    /// `None` marks it permanently dead. `Some(cooldown)` keeps it available
    /// for a later turn after the cooldown, matching the pooled-key contract
    /// for a live credential-reload source.
    fn mark_rejected(&self, credential: &str, cooldown: Option<Duration>) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if state
            .current
            .as_ref()
            .is_none_or(|key| key.as_str() != credential)
        {
            return;
        }
        if let Some(until) = cooldown.and_then(|duration| Instant::now().checked_add(duration)) {
            state.cooldown_until = Some(until);
        } else {
            state.current = None;
            state.dead = true;
            state.cooldown_until = None;
        }
    }
}

/// Whether `credential` is an Anthropic OAuth access token rather than an API key.
///
/// Mirrors the upstream classifier: OAuth/setup tokens (`sk-ant-oat*`, JWTs,
/// `cc-`) authenticate as `Authorization: Bearer` and must never be sent as
/// `x-api-key`; the Console API-key families (`sk-ant-api*`, `sk-ant-usr*`,
/// `sk-ant-svc*`, `sk-ant-admin*`) keep `x-api-key`.
fn is_anthropic_oauth_token(credential: &str) -> bool {
    if credential.is_empty()
        || credential.starts_with("sk-ant-api")
        || credential.starts_with("sk-ant-usr")
        || credential.starts_with("sk-ant-svc")
        || credential.starts_with("sk-ant-admin")
    {
        return false;
    }
    credential.starts_with("sk-ant-")
        || credential.starts_with("eyJ")
        || credential.starts_with("cc-")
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

impl AnthropicProvider {
    /// Construct a provider after validating `base_url` against the SSRF policy.
    pub fn new(
        base_url: &str,
        allow_private: bool,
        pool: CredentialPool,
        retry: RetryConfig,
    ) -> HermesResult<Self> {
        let validated = validate_provider_base_url(base_url, allow_private, !pool.is_empty())?;
        if validated.query().is_some() || validated.fragment().is_some() {
            return Err(HermesError::Validation(
                "provider base_url must not contain a query string or fragment".to_owned(),
            ));
        }
        let mut endpoint = validated;
        let already_messages = endpoint
            .path_segments()
            .and_then(|segments| segments.rev().find(|segment| !segment.is_empty()))
            .is_some_and(|segment| segment == "messages");
        let trailing_slashes = endpoint
            .path()
            .len()
            .saturating_sub(endpoint.path().trim_end_matches('/').len());
        {
            let mut segments = endpoint.path_segments_mut().map_err(|()| {
                HermesError::Validation("provider base_url must be hierarchical".to_owned())
            })?;
            for _ in 0..trailing_slashes {
                segments.pop_if_empty();
            }
            if !already_messages {
                segments.push("messages");
            }
        }
        let endpoint = endpoint.to_string();
        Ok(Self {
            endpoint,
            allow_private,
            client: build_hardened_client()?,
            streaming_client: build_hardened_streaming_client()?,
            pool: Arc::new(pool),
            retry,
            cache_ttl: CacheTtl::Default,
            cache_route: CacheRoute::Direct,
            credential_reload: None,
            oauth_bearer: false,
            serving_rotation: ServingRotation::default(),
            http_response_observer: None,
            extra_headers: BTreeMap::new(),
        })
    }

    /// Merge configured headers over the built-in Anthropic headers.
    ///
    /// A configured `Anthropic-Beta` adds to the built-in beta list,
    /// deduplicated and in order; only the exact lowercase `anthropic-beta`
    /// replaces it. A configured `x-api-key` or `user-agent` replaces the SDK
    /// default instead of going out beside it.
    #[must_use]
    pub fn with_extra_headers(mut self, headers: BTreeMap<String, String>) -> Self {
        self.extra_headers = headers;
        self
    }

    /// Fully resolved Messages endpoint.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Select the ephemeral cache TTL tier used by produced requests.
    #[must_use]
    pub fn with_cache_ttl(mut self, cache_ttl: CacheTtl) -> Self {
        self.cache_ttl = cache_ttl;
        self
    }

    /// Declare the prompt-cache family this route reaches.
    ///
    /// A proxied OpenRouter or Nous Portal destination must not be planned with
    /// the native tool-cache layout: only a direct endpoint honors a top-level
    /// `cache_control` on a tools entry, while an OpenRouter-family proxy
    /// relocates that marker. The default is [`CacheRoute::Direct`], so a
    /// provider constructed without this declaration keeps the native layout.
    #[must_use]
    pub fn with_cache_route(mut self, cache_route: CacheRoute) -> Self {
        self.cache_route = cache_route;
        self
    }

    /// Declare that this provider's credentials are Anthropic OAuth grants.
    ///
    /// An adopted Claude Code login is an OAuth access token: it must travel as
    /// `Authorization: Bearer` with the Claude Code identity beta, never as
    /// `x-api-key`.
    #[must_use]
    pub fn with_oauth_bearer(mut self, oauth_bearer: bool) -> Self {
        self.oauth_bearer = oauth_bearer;
        self
    }

    /// Whether `credential` is presented as an OAuth bearer.
    fn presents_oauth(&self, credential: &str) -> bool {
        self.oauth_bearer || is_anthropic_oauth_token(credential)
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
        pinned_endpoint: &mut Option<(Url, Client)>,
    ) -> Result<ProviderCompletion, AttemptFailure> {
        let timing = ApiAttemptTiming::new(
            "anthropic",
            model,
            body.get("stream").and_then(Value::as_bool) == Some(true),
        );
        let result = self
            .send_once_inner(model, body, credential, stream_tx, &timing, pinned_endpoint)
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
        body: &Value,
        credential: Option<&str>,
        stream_tx: Option<ChunkSender>,
        timing: &ApiAttemptTiming,
        pinned_endpoint: &mut Option<(Url, Client)>,
    ) -> Result<ProviderCompletion, AttemptFailure> {
        let active_credential = credential.filter(|value| !value.is_empty());
        let streaming = body.get("stream").and_then(Value::as_bool) == Some(true);
        // The endpoint is resolved and the HTTP client pinned to its addresses
        // once per call; every retry reuses the pin so a mid-call DNS change
        // cannot re-route later attempts (DNS-rebinding TOCTOU).
        let (validated_url, client) = if let Some(pinned) = pinned_endpoint.clone() {
            pinned
        } else {
            // A configured credential reload can introduce a key mid-call,
            // so the call is treated as credential-bearing even when the
            // pool started empty and this attempt carries no key yet: a
            // reloaded credential must never travel over plaintext
            // non-loopback HTTP.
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
            .await
            .map_err(AttemptFailure::from_error)?;
            *pinned_endpoint = Some(pinned.clone());
            pinned
        };
        let mut built_in = BTreeMap::new();
        let _ = built_in.insert("anthropic-version".to_owned(), "2023-06-01".to_owned());
        if let Some(credential) = active_credential {
            // An OAuth grant authenticates as a bearer and additionally needs
            // the Claude Code identity beta; only a Console API key goes out as
            // `x-api-key`.
            if self.presents_oauth(credential) {
                let _ = built_in.insert("Authorization".to_owned(), format!("Bearer {credential}"));
                let _ = built_in.insert(
                    "anthropic-beta".to_owned(),
                    CLAUDE_CODE_OAUTH_BETA.to_owned(),
                );
            } else {
                let _ = built_in.insert("X-Api-Key".to_owned(), credential.to_owned());
            }
        }
        // Failing closed: a header HTTP cannot carry is an error instead of a
        // silent drop, and a configured credential replaces the built-in one
        // instead of riding beside it.
        let headers = validated_anthropic_headers(&built_in, &self.extra_headers)
            .map_err(ProviderError::Http)
            .map_err(AttemptFailure::from_error)?;
        let mut request = client.post(validated_url);
        for (name, value) in &headers {
            request = request.header(name, value);
        }
        let request = request.json(body);
        let request_started = Instant::now();
        timing.mark_dispatched_at(request_started);
        let response = send_request_with_timeout(request, |error| {
            transport_error(
                &format!("Anthropic request failed: {}", error.without_url()),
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
            "anthropic",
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
            let value = read_bounded_json(response, "Anthropic", active_credential, timing)
                .await
                .map_err(AttemptFailure::from_error)?;
            let parsed = parse_response_metadata(model, &value);
            if let Ok(completion) = &parsed {
                timing.response_output(&completion.response);
            }
            parsed.map_err(AttemptFailure::from_error)
        }
    }

    /// Sends one attempt, racing the provider call against turn cancellation.
    ///
    /// Without a cancellation channel this is a plain [`Self::send_once`].
    /// With one, a `true` flip wins the race and drops the in-flight request
    /// future; the returned failure carries no HTTP status, so the retry loop
    /// surfaces [`ProviderError::Cancelled`] for the attempt instead of
    /// retrying it.
    async fn send_once_cancellable(
        &self,
        model: &str,
        body: &Value,
        credential: Option<&str>,
        stream_tx: Option<ChunkSender>,
        auth_after_rotation: bool,
        pinned_endpoint: &mut Option<(Url, Client)>,
        cancel: Option<&watch::Receiver<bool>>,
    ) -> Result<ProviderCompletion, AttemptFailure> {
        let Some(cancel) = cancel else {
            return self
                .send_once(
                    model,
                    body,
                    credential,
                    stream_tx,
                    auth_after_rotation,
                    pinned_endpoint,
                )
                .await;
        };
        let mut rx = cancel.clone();
        tokio::select! {
            biased;
            Ok(_) = rx.wait_for(|cancelled| *cancelled) => {
                Err(AttemptFailure::from_error(ProviderError::Cancelled(
                    "provider turn cancelled during request".to_owned(),
                )))
            }
            result = self.send_once(
                model,
                body,
                credential,
                stream_tx,
                auth_after_rotation,
                pinned_endpoint,
            ) => result,
        }
    }

    async fn rotated_401_credential(
        &self,
        status: StatusCode,
        credentials_judged: bool,
        immediate_401_retry_used: &mut bool,
        credential: Option<&zeroize::Zeroizing<String>>,
        cancel: Option<&watch::Receiver<bool>>,
    ) -> Result<Option<zeroize::Zeroizing<String>>, ProviderError> {
        if status != StatusCode::UNAUTHORIZED || !credentials_judged || *immediate_401_retry_used {
            return Ok(None);
        }
        *immediate_401_retry_used = true;
        let Some(fresh) =
            reload_rotated_credential(self.credential_reload.as_ref(), credential, cancel).await?
        else {
            return Ok(None);
        };
        // Persist the rotation into the serving pool: later turns must select
        // the fresh credential instead of the rejected one and hit a second 401.
        self.serving_rotation.remember(fresh.as_str());
        tracing::info!(
            provider = "anthropic",
            "retrying HTTP 401 immediately with a rotated credential"
        );
        Ok(Some(fresh))
    }

    async fn select_credential(
        &self,
        rotated_credential: &mut Option<zeroize::Zeroizing<String>>,
        slept_for_429_cooldown: &mut bool,
        cooldown_threshold: Duration,
        excluded_keys: &[&str],
        cancel: Option<&watch::Receiver<bool>>,
    ) -> Result<Option<zeroize::Zeroizing<String>>, ProviderError> {
        let mut credential = rotated_credential
            .take()
            .filter(|key| !excluded_keys.contains(&key.as_str()))
            .or_else(|| self.serving_rotation.take_usable(excluded_keys))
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
        *slept_for_429_cooldown = false;
        if credential.is_none() && !self.pool.is_empty() {
            return Err(exhausted_pool_error(&self.pool, &self.endpoint));
        }
        Ok(credential)
    }

    fn should_stop_retrying(
        &self,
        status: StatusCode,
        content_type: Option<&str>,
        body: &str,
        attempt: usize,
    ) -> bool {
        let cdn_error_page = is_cdn_error_page(status.as_u16(), content_type, body);
        !((is_retryable_status(status.as_u16()) || cdn_error_page)
            && attempt < self.retry.max_retries)
    }

    fn retry_delay(
        &self,
        request: &ChatRequest,
        status: StatusCode,
        content_type: Option<&str>,
        body: &str,
        retry_after: Option<Duration>,
        attempt: usize,
    ) -> Duration {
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
                provider = "anthropic",
                status = status.as_u16(),
                "fast retrying a CDN error page once this turn"
            );
            return Duration::ZERO;
        }
        // The live retry wait cap bounds the final effective wait, so it also
        // clamps the configured backoff: an oversized `base_delay_ms` /
        // `max_delay_ms` must not stretch a single in-call wait past the cap.
        let backoff = compute_backoff(&self.retry, attempt).min(LIVE_RETRY_WAIT_CAP);
        if matches!(status.as_u16(), 429 | 529)
            && let Some(retry_after) = retry_after
        {
            // Honor an advertised reset for throttling and overload replies,
            // clamped to the live retry wait cap so a hostile or absurd header
            // cannot stall the call; the configured backoff still floors the
            // wait so a zero-valued reset never hammers the provider. Both
            // terms are capped already, so the `max` cannot exceed the cap.
            return backoff.max(retry_after.min(LIVE_RETRY_WAIT_CAP));
        }
        backoff
    }

    /// Records an HTTP 401/403 against the pooled credential that served the
    /// failed attempt and decides how the retry loop must proceed.
    ///
    /// A 401 without a credential-reload hook poisons the pooled key so no
    /// later call selects it again; a 403 is request-scoped (model,
    /// organization, permission, or policy) far more often than it is a
    /// revoked key, so the key stays selectable for later requests and is only
    /// excluded from this request's rotation. Both responses rotate to a
    /// distinct usable credential while one remains within the live attempt
    /// budget; otherwise the authentication error is surfaced.
    fn handle_pooled_auth_failure(
        &self,
        status: StatusCode,
        error: ProviderError,
        credential: Option<zeroize::Zeroizing<String>>,
        total_attempts: usize,
        failed_credentials: &mut Vec<zeroize::Zeroizing<String>>,
    ) -> AuthFailureAction {
        if status == StatusCode::UNAUTHORIZED {
            if let Some(key) = credential.as_deref() {
                if self.credential_reload.is_some() {
                    // The reload hook may heal the credential, so match the
                    // pooled-key contract with a short rejection cooldown
                    // rather than pinning the rotated key forever.
                    self.serving_rotation
                        .mark_rejected(key, Some(AUTH_REJECTION_COOLDOWN));
                    self.pool.mark_rate_limited(key, AUTH_REJECTION_COOLDOWN);
                } else {
                    self.serving_rotation.mark_rejected(key, None);
                    let reason =
                        format!("provider rejected credential with HTTP {}", status.as_u16());
                    let _ = self.pool.mark_dead_by_key(key, &reason, true);
                }
            }
        } else {
            tracing::warn!(
                provider = "anthropic",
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
            let can_rotate = total_attempts < MAX_LIVE_RETRY_ATTEMPTS
                && self
                    .pool
                    .has_usable_key_for_endpoint_excluding(&self.endpoint, &excluded_keys);
            if can_rotate {
                tracing::warn!(
                    provider = "anthropic",
                    status = status.as_u16(),
                    total_attempts,
                    "rotating to a distinct credential after an authentication rejection"
                );
                return AuthFailureAction::Rotate;
            }
        }
        AuthFailureAction::Fatal(error)
    }

    /// Applies the HTTP 429 credential policy for the throttled attempt.
    ///
    /// A first 429 advertising a reset longer than the live wait cap rotates
    /// to a fresh credential when one exists (sidelining the failed key for
    /// its advertised reset and advancing `attempt`) and otherwise stops the
    /// call after sidelining the failed key. Every other 429 marks the
    /// credential rate-limited for `pool_cooldown` and lets the loop sleep
    /// `sleep_delay` before retrying. Attempts that are not HTTP 429, or that
    /// carry no credential, keep the loop's default sleep-and-retry path.
    fn throttle_action(
        &self,
        status: StatusCode,
        error: ProviderError,
        credential: Option<&str>,
        attempt: &mut usize,
        pool_cooldown: Duration,
        slept_for_429_cooldown: &mut bool,
    ) -> ThrottleAction {
        if status != StatusCode::TOO_MANY_REQUESTS {
            return ThrottleAction::RetryAfterSleep;
        }
        let Some(key) = credential else {
            return ThrottleAction::RetryAfterSleep;
        };
        let long_first_429 = *attempt == 0
            && error
                .retry_after()
                .is_some_and(|reset| reset > LIVE_RETRY_WAIT_CAP);
        if long_first_429 {
            let cooldown = error.retry_after().unwrap_or(pool_cooldown);
            let has_sibling =
                self.pool
                    .should_rotate_first_429(key, &self.endpoint, error.retry_after())
                    || self.serving_rotation.has_usable(&[key]);
            if has_sibling {
                self.serving_rotation.mark_rejected(key, Some(cooldown));
                self.pool.mark_rate_limited(key, cooldown);
                tracing::warn!(
                    provider = "anthropic",
                    status = status.as_u16(),
                    attempt = *attempt,
                    cooldown_ms = cooldown.as_millis(),
                    "rotating to a fresh credential after long HTTP 429"
                );
                *attempt = attempt.saturating_add(1);
                return ThrottleAction::RotateNow;
            }
            // No distinct credential exists. Fail closed without poisoning the
            // only key for an advertised reset it cannot escape within this
            // call, so a later turn can still use that credential.
            *slept_for_429_cooldown = false;
            return ThrottleAction::Fatal(error);
        }
        self.serving_rotation
            .mark_rejected(key, Some(pool_cooldown));
        self.pool.mark_rate_limited(key, pool_cooldown);
        *slept_for_429_cooldown = true;
        ThrottleAction::RetryAfterSleep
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
        let mut body = request_body_with_route(
            request,
            self.cache_ttl,
            self.cache_route,
            anthropic_owned_host(&self.endpoint),
        )?;
        let mut pinned_endpoint: Option<(Url, Client)> = None;
        let mut attempt = 0_usize;
        let mut total_attempts = 0_usize;
        let mut immediate_401_retry_used = false;
        let mut schema_refusal_retry_used = false;
        let mut rotated_credential = None;
        let mut slept_for_429_cooldown = false;
        let mut failed_credentials: Vec<zeroize::Zeroizing<String>> = Vec::new();
        let retry_window_started = Instant::now();
        loop {
            ensure_not_cancelled(cancel.as_ref())?;
            let excluded_keys = failed_credentials
                .iter()
                .map(|key| key.as_str())
                .collect::<Vec<_>>();
            let credential = self
                .select_credential(
                    &mut rotated_credential,
                    &mut slept_for_429_cooldown,
                    Duration::from_millis(50),
                    &excluded_keys,
                    cancel.as_ref(),
                )
                .await?;
            drop(excluded_keys);
            total_attempts = total_attempts.saturating_add(1);
            let result = self
                .send_once_cancellable(
                    &request.model,
                    &body,
                    credential.as_deref().map(String::as_str),
                    stream_tx.clone(),
                    immediate_401_retry_used,
                    &mut pinned_endpoint,
                    cancel.as_ref(),
                )
                .await;
            let failure = match result {
                Ok(response) => return Ok(response),
                Err(failure) => failure,
            };
            let Some(status) = failure.status else {
                return Err(failure.error);
            };
            if !schema_refusal_retry_used
                && is_schema_refusal(status, &failure.body)
                && remove_output_format(&mut body)
            {
                schema_refusal_retry_used = true;
                tracing::warn!(
                    provider = "anthropic",
                    status = status.as_u16(),
                    "retrying once without the refused structured-output schema"
                );
                continue;
            }
            let error = failure.error;
            // A 401 that relays an upstream outage never judged the
            // credential. Never reload, rotate, or bench that credential for
            // such a response; the retry loop and outer router treat it as a
            // transient provider outage instead.
            let credentials_judged = status != StatusCode::UNAUTHORIZED
                || ProviderFailureClass::from_provider_error(&error).credential_was_judged();
            if let Some(fresh) = self
                .rotated_401_credential(
                    status,
                    credentials_judged,
                    &mut immediate_401_retry_used,
                    credential.as_ref(),
                    cancel.as_ref(),
                )
                .await?
                && !failed_credentials
                    .iter()
                    .any(|failed| failed.as_str() == fresh.as_str())
            {
                if self.credential_reload.is_some()
                    && let Some(rejected) = credential.as_deref()
                {
                    self.pool
                        .mark_rate_limited(rejected, AUTH_REJECTION_COOLDOWN);
                }
                if let Some(rejected) = credential.as_ref() {
                    failed_credentials.push(rejected.clone());
                }
                rotated_credential = Some(fresh);
                continue;
            }
            if credentials_judged
                && matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN)
            {
                match self.handle_pooled_auth_failure(
                    status,
                    error,
                    credential,
                    total_attempts,
                    &mut failed_credentials,
                ) {
                    AuthFailureAction::Rotate => continue,
                    AuthFailureAction::Fatal(error) => return Err(error),
                }
            }
            let content_type = failure.content_type.as_deref();
            let stop_retrying =
                self.should_stop_retrying(status, content_type, &failure.body, attempt);
            if stop_retrying || live_retry_budget_exhausted(attempt, retry_window_started) {
                return Err(error);
            }
            let live_delay = self.retry_delay(
                request,
                status,
                content_type,
                &failure.body,
                failure.retry_after,
                attempt,
            );
            // The remaining per-call window bounds only the in-call sleep; the
            // pool cooldown keeps the full live-capped delay so a throttling
            // reply near the window boundary still sidelines the credential
            // for its advertised reset instead of clearing after a short wait.
            let Some(LiveRetryPlan {
                pool_cooldown,
                sleep_delay,
            }) = live_retry_plan(live_delay, retry_window_started.elapsed())
            else {
                return Err(error);
            };
            match self.throttle_action(
                status,
                error,
                credential.as_deref().map(String::as_str),
                &mut attempt,
                pool_cooldown,
                &mut slept_for_429_cooldown,
            ) {
                ThrottleAction::RotateNow => continue,
                ThrottleAction::Fatal(error) => return Err(error),
                ThrottleAction::RetryAfterSleep => {}
            }
            tracing::warn!(
                provider = "anthropic",
                status = status.as_u16(),
                attempt,
                delay_ms = sleep_delay.as_millis(),
                "retrying provider request"
            );
            sleep_or_cancel(sleep_delay, cancel.as_ref()).await?;
            attempt = attempt.saturating_add(1);
        }
    }
}

/// How the retry loop proceeds after a pooled-credential HTTP 401/403.
#[derive(Debug)]
enum AuthFailureAction {
    /// Exclude the failed credential and retry immediately with a distinct
    /// pooled key after an HTTP 401/403 rejection.
    Rotate,
    /// Stop retrying and surface the authentication error to the caller.
    Fatal(ProviderError),
}

/// How the retry loop proceeds after the HTTP 429 credential policy ran.
#[derive(Debug)]
enum ThrottleAction {
    /// Keep the loop's default path: sleep the planned delay, then retry.
    RetryAfterSleep,
    /// Rotate to a fresh credential immediately without sleeping.
    RotateNow,
    /// Stop retrying and surface the throttling error to the caller.
    Fatal(ProviderError),
}

/// Whether the hard in-call retry budget is exhausted for a call that started
/// at `retry_window_started`: either the attempt ceiling or the wall-clock
/// retry window elapsed, independent of the configured [`RetryConfig`].
fn live_retry_budget_exhausted(attempt: usize, retry_window_started: Instant) -> bool {
    attempt >= MAX_LIVE_RETRY_ATTEMPTS || retry_window_started.elapsed() >= MAX_LIVE_RETRY_WINDOW
}

/// How one failed attempt is retried inside the per-call retry window.
#[derive(Debug, Clone, Copy)]
struct LiveRetryPlan {
    /// Cooldown recorded on the credential pool for the failed key.
    pool_cooldown: Duration,
    /// In-call wait, truncated to the remaining per-call retry window.
    sleep_delay: Duration,
}

/// Builds the retry plan for a live-capped `live_delay` after `elapsed` of the
/// per-call retry window has passed.
///
/// The pool cooldown always keeps the full live-capped delay: truncating it to
/// the remaining window would clear a `429` cooldown after one short wait and
/// let sibling calls immediately reuse the throttled credential. Only the
/// in-call sleep is bounded by the window, and an exhausted window yields
/// `None` so the caller stops retrying instead of sleeping for zero.
fn live_retry_plan(live_delay: Duration, elapsed: Duration) -> Option<LiveRetryPlan> {
    let remaining_window = MAX_LIVE_RETRY_WINDOW.saturating_sub(elapsed);
    if remaining_window.is_zero() {
        return None;
    }
    Some(LiveRetryPlan {
        pool_cooldown: live_delay,
        sleep_delay: live_delay.min(remaining_window),
    })
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "anthropic"
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        reject_raw_video_parts(req)?;
        self.chat_inner(req, stream_tx, None)
            .await
            .map_err(Into::into)
    }

    async fn complete_metadata(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ProviderCompletion> {
        reject_raw_video_parts(req)?;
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
        reject_raw_video_parts(req)?;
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
        reject_raw_video_parts(req)?;
        self.chat_inner_metadata(req, stream_tx, Some(cancel))
            .await
            .map_err(Into::into)
    }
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
        return Err(HermesError::Validation(
            "Anthropic messages API does not support raw video parts; use a video-capable provider"
                .to_owned(),
        ));
    }
    Ok(())
}

fn reject_unsupported_videos(message: &Message) -> Result<(), ProviderError> {
    if message.videos.is_empty() {
        return Ok(());
    }
    Err(ProviderError::Http(
        "Anthropic does not support raw video parts; route video analysis through a video-capable provider"
            .to_owned(),
    ))
}

#[cfg(test)]
pub(crate) fn request_body(request: &ChatRequest) -> Result<Value, ProviderError> {
    request_body_with_ttl(request, CacheTtl::Default)
}

#[cfg(test)]
pub(crate) fn request_body_with_ttl(
    request: &ChatRequest,
    cache_ttl: CacheTtl,
) -> Result<Value, ProviderError> {
    request_body_with_route(request, cache_ttl, CacheRoute::Direct, true)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn request_body_with_route(
    request: &ChatRequest,
    cache_ttl: CacheTtl,
    cache_route: CacheRoute,
    anthropic_host: bool,
) -> Result<Value, ProviderError> {
    let marker = build_cache_marker(cache_ttl);
    let mut system_parts = Vec::new();
    let mut messages = Vec::<WireMessage>::new();
    for message in &request.messages {
        reject_unsupported_videos(message)?;
        if message.role == Role::System {
            reject_unsupported_images(message)?;
            system_parts.push(message.content.as_str());
        } else {
            push_coalesced(&mut messages, message_body(message)?);
        }
    }
    let mut messages = messages
        .into_iter()
        .map(WireMessage::into_json)
        .collect::<Vec<_>>();
    cache_last_message(messages.last_mut(), &marker);

    let thinking_budget = request.thinking_budget.filter(|budget| *budget > 0);
    let adaptive = supports_adaptive_thinking(&request.model);
    let effort = if adaptive {
        adaptive_effort(request.reasoning_effort.as_deref())
    } else {
        None
    };
    let adaptive_requested = adaptive && (effort.is_some() || thinking_budget.is_some());
    let manual_budget = if adaptive { None } else { thinking_budget };
    let model_limit = model_max_output_tokens(&request.model);
    // The manual budget is planned before the body is built: Anthropic's own
    // host clamps a Claude model's thinking inside the model's output ceiling
    // (or drops it when no legal budget fits), while a custom host keeps its
    // own limits and the request's own validation.
    let (max_tokens, planned_budget) = match manual_budget {
        Some(budget) => {
            if budget < ANTHROPIC_MIN_THINKING_BUDGET_U32 {
                return Err(ProviderError::Http(
                    "Anthropic thinking_budget must be at least 1024 tokens".to_owned(),
                ));
            }
            if anthropic_host && is_claude_model(&request.model) {
                let plan = plan_anthropic_thinking_for_host(
                    u64::from(budget),
                    request.max_tokens.map(u64::from),
                    &request.model,
                    true,
                );
                (
                    u32::try_from(plan.max_tokens).unwrap_or(u32::MAX),
                    plan.budget_tokens
                        .and_then(|budget| u32::try_from(budget).ok()),
                )
            } else {
                (
                    thinking_max_tokens(request.max_tokens, budget, &request.model)?,
                    Some(budget),
                )
            }
        }
        None => (
            request.max_tokens.map_or_else(
                || default_output_tokens(&request.model, None),
                // Clamp absurd ceilings (such as `u32::MAX`) to the model's
                // output limit instead of serializing a request the API must
                // reject.
                |max_tokens| max_tokens.min(output_token_ceiling(model_limit)),
            ),
            None,
        ),
    };
    if planned_budget.is_some()
        && matches!(
            request.tool_choice,
            Some(ToolChoice::Required | ToolChoice::Tool { .. })
        )
    {
        return Err(ProviderError::Http(
            "Anthropic extended thinking only supports auto or none tool_choice".to_owned(),
        ));
    }
    let mut body = Map::new();
    body.insert("model".to_owned(), json!(request.model));
    body.insert("messages".to_owned(), Value::Array(messages));
    body.insert("stream".to_owned(), Value::Bool(request.stream));
    body.insert("max_tokens".to_owned(), json!(max_tokens));
    if planned_budget.is_none()
        && !forbids_sampling_params(&request.model)
        && let Some(temperature) = sanitized_temperature(request.temperature)
    {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if adaptive_requested {
        if effort == Some("none") {
            if uses_between_tools_off(&request.model) {
                body.insert("thinking".to_owned(), json!({"type": "between_tools"}));
            } else if accepts_thinking_disable(&request.model) {
                body.insert("thinking".to_owned(), json!({"type": "disabled"}));
            }
        } else {
            let effort = if effort == Some("xhigh") && !supports_xhigh_effort(&request.model) {
                "max"
            } else {
                effort.unwrap_or("medium")
            };
            body.insert(
                "thinking".to_owned(),
                json!({"type": "adaptive", "display": "summarized"}),
            );
            body.insert("output_config".to_owned(), json!({"effort": effort}));
        }
    } else if let Some(budget) = planned_budget {
        body.insert(
            "thinking".to_owned(),
            json!({"type": "enabled", "budget_tokens": budget}),
        );
    }
    let response_format = request
        .extra_body
        .get("response_format")
        .or(request.response_format.as_ref());
    if let Some(response_format) = response_format {
        translate_response_format(&mut body, response_format);
    }
    if !system_parts.is_empty() {
        body.insert(
            "system".to_owned(),
            json!([{
                "type": "text",
                "text": system_parts.join("\n\n"),
                "cache_control": marker.clone(),
            }]),
        );
    }
    if !request.tools.is_empty() {
        let mut tools = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect::<Vec<_>>();
        // Only a direct endpoint honors a top-level marker on a tools entry; an
        // OpenRouter-family proxy relocates it, so a proxied route keeps its
        // breakpoints on the system prompt and the trailing message instead.
        if cache_route.honors_native_tool_cache()
            && let Some(tool) = tools.last_mut()
        {
            mark_cache_control(tool, &marker);
        }
        body.insert("tools".to_owned(), Value::Array(tools));
        if let Some(choice) = request.tool_choice.as_ref() {
            body.insert("tool_choice".to_owned(), tool_choice_body(choice));
        }
    }
    Ok(Value::Object(body))
}

fn translate_response_format(body: &mut Map<String, Value>, response_format: &Value) {
    let Some(format) = response_format.as_object() else {
        return;
    };
    if format.get("type").and_then(Value::as_str) != Some("json_schema") {
        return;
    }
    let Some(schema) = format
        .get("json_schema")
        .and_then(Value::as_object)
        .and_then(|json_schema| json_schema.get("schema"))
    else {
        return;
    };
    let output_config = body
        .entry("output_config".to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    if let Some(output_config) = output_config.as_object_mut() {
        output_config.insert(
            "format".to_owned(),
            json!({"type": "json_schema", "schema": schema}),
        );
    }
}

fn is_schema_refusal(status: StatusCode, body: &str) -> bool {
    matches!(
        status,
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY
    ) && body.to_ascii_lowercase().contains("output_config.format")
}

fn remove_output_format(body: &mut Value) -> bool {
    let Some(output_config) = body.get_mut("output_config").and_then(Value::as_object_mut) else {
        return false;
    };
    if output_config.remove("format").is_none() {
        return false;
    }
    let remove_output_config = output_config.is_empty();
    if remove_output_config && let Some(request_body) = body.as_object_mut() {
        request_body.remove("output_config");
    }
    true
}

/// Normalized model id used for capability classification and limit lookups.
///
/// Surrounding whitespace is trimmed, the id is lowercased, dots map onto
/// dashes (dotted versions such as `claude-opus-4.5` normalize to
/// `claude-opus-4-5`), and any gateway path prefix is dropped so
/// `anthropic/claude-…` classifies like the bare id.
fn normalized_model_id(model: &str) -> String {
    let normalized = model.trim().to_ascii_lowercase().replace('.', "-");
    let last_segment = normalized.rsplit('/').next().unwrap_or(normalized.as_str());
    last_segment.to_owned()
}

/// Whether the model belongs to any of `families`.
///
/// Families must match the start of the model id at `-`-separated segment
/// boundaries, so a crafted name cannot smuggle a family substring into an
/// unintended position (`claude-3` must not match `claude-33` or
/// `acme-claude-3`). A dated snapshot suffix may extend a trailing four-digit
/// year segment by exactly four more digits (`MMDD`), so
/// `claude-opus-4-2025` still matches `claude-opus-4-20250514` but not
/// `claude-opus-4-20250` or `claude-opus-4-202505140`.
fn model_matches(model: &str, families: &[&str]) -> bool {
    let model = normalized_model_id(model);
    families.iter().any(|family| family_matches(&model, family))
}

/// Whether `family` is an anchored prefix of `model` at a segment boundary.
fn family_matches(model: &str, family: &str) -> bool {
    let Some(rest) = model.strip_prefix(family) else {
        return false;
    };
    rest.is_empty() || rest.starts_with('-') || continues_dated_segment(family, rest)
}

/// Whether `rest` extends the family's trailing four-digit (year-like) segment.
///
/// This admits full-date snapshot ids such as `claude-opus-4-2025` + `0514`
/// (exactly four more digits, forming `YYYYMMDD`) while rejecting numeric
/// version collisions like `claude-3` + `3` and truncated or overlong suffixes
/// such as `claude-opus-4-2025` + `0` or `claude-opus-4-2025` + `05140`.
fn continues_dated_segment(family: &str, rest: &str) -> bool {
    let last = family.rsplit('-').next().unwrap_or(family);
    rest.len() == 4
        && rest.bytes().all(|byte| byte.is_ascii_digit())
        && last.len() == 4
        && last.bytes().all(|byte| byte.is_ascii_digit())
}

fn is_claude_model(model: &str) -> bool {
    let model = normalized_model_id(model);
    model == "claude" || model.starts_with("claude-")
}

fn supports_adaptive_thinking(model: &str) -> bool {
    const LEGACY: &[&str] = &[
        "claude-3",
        "claude-opus-4-0",
        "claude-opus-4-1",
        "claude-sonnet-4-0",
        "claude-opus-4-2025",
        "claude-sonnet-4-2025",
        "claude-opus-4-5",
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
    ];
    is_claude_model(model) && !model_matches(model, LEGACY)
}

fn supports_xhigh_effort(model: &str) -> bool {
    const NO_XHIGH: &[&str] = &["claude-opus-4-6", "claude-sonnet-4-6"];
    supports_adaptive_thinking(model) && !model_matches(model, NO_XHIGH)
}

fn uses_between_tools_off(model: &str) -> bool {
    model_matches(model, &["claude-sonnet-5-5"])
}

fn accepts_thinking_disable(model: &str) -> bool {
    const NO_DISABLE: &[&str] = &[
        "claude-fable",
        "claude-mythos",
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
    ];
    supports_adaptive_thinking(model)
        && !uses_between_tools_off(model)
        && !model_matches(model, NO_DISABLE)
}

fn forbids_sampling_params(model: &str) -> bool {
    const ALLOWS_SAMPLING: &[&str] = &[
        "claude-3",
        "claude-opus-4-0",
        "claude-opus-4-1",
        "claude-sonnet-4-0",
        "claude-opus-4-2025",
        "claude-sonnet-4-2025",
        "claude-opus-4-5",
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
        "claude-opus-4-6",
        "claude-sonnet-4-6",
    ];
    is_claude_model(model) && !model_matches(model, ALLOWS_SAMPLING)
}

fn adaptive_effort(value: Option<&str>) -> Option<&'static str> {
    let effort = value?.trim();
    if !effort.is_ascii() {
        return None;
    }
    match effort.to_ascii_lowercase().as_str() {
        "none" => Some("none"),
        "minimal" | "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" => Some("xhigh"),
        "persistent" | "ultra" | "max" => Some("max"),
        _ => None,
    }
}

/// Anthropic accepts sampling temperatures in `[0.0, 1.0]`.
///
/// Non-finite values (`NaN`, `±Infinity`) cannot be represented in JSON and
/// out-of-range values are rejected by the API, so both are omitted instead of
/// serializing an invalid request payload.
fn sanitized_temperature(temperature: Option<f32>) -> Option<f32> {
    let value = temperature?;
    (value.is_finite() && (0.0..=1.0).contains(&value)).then_some(value)
}

/// Effective `max_tokens` ceiling for one model.
///
/// Catalogued models clamp to their catalogued output limit; everything else
/// clamps to the largest output budget any Claude model supports.
fn output_token_ceiling(model_limit: Option<u32>) -> u32 {
    model_limit
        .unwrap_or(MAX_OUTPUT_TOKENS_CEILING)
        .min(MAX_OUTPUT_TOKENS_CEILING)
}

/// Catalogued maximum output tokens for an Anthropic model id.
///
/// The id is normalized exactly like the Messages transport normalizes it:
/// surrounding whitespace and case are ignored, dots become dashes, and any
/// gateway path prefix is dropped before the catalog lookup. The same lookup is
/// shared by request construction and output-reserve planning so both observe
/// the same limit for aliases such as `anthropic/claude-opus-4.5`.
#[must_use]
pub fn model_max_output_tokens(model: &str) -> Option<u32> {
    let model = normalized_model_id(model);
    ModelCatalog::shared()
        .lookup(&model)
        .and_then(|info| u32::try_from(info.max_output_tokens).ok())
}

/// Default output-token budget the Anthropic Messages transport applies when a
/// request leaves `max_tokens` unset.
///
/// A catalogued model uses its normalized maximum output limit. An unknown
/// model falls back to `DEFAULT_OUTPUT_TOKENS`. A positive manual thinking
/// budget raises an implicit cap to at least `budget + 1`, and the result is
/// always bounded by the model's output ceiling and the hard
/// `MAX_OUTPUT_TOKENS_CEILING`. Adaptive-thinking models handle the budget
/// through `output_config` instead of a manual budget, matching the request
/// body exactly.
#[must_use]
pub fn default_output_tokens(model: &str, thinking_budget: Option<u32>) -> u32 {
    let model_limit = model_max_output_tokens(model);
    let ceiling = output_token_ceiling(model_limit);
    let manual_budget = thinking_budget
        .filter(|budget| *budget > 0)
        .filter(|_| !supports_adaptive_thinking(model));
    match manual_budget {
        Some(budget) => budget
            .saturating_add(1)
            .max(DEFAULT_OUTPUT_TOKENS)
            .max(model_limit.unwrap_or(0))
            .min(ceiling),
        None => model_limit.unwrap_or(DEFAULT_OUTPUT_TOKENS).min(ceiling),
    }
}

fn thinking_max_tokens(
    configured: Option<u32>,
    budget: u32,
    model: &str,
) -> Result<u32, ProviderError> {
    if budget < 1_024 {
        return Err(ProviderError::Http(
            "Anthropic thinking_budget must be at least 1024 tokens".to_owned(),
        ));
    }
    let model_limit = model_max_output_tokens(model);
    let ceiling = output_token_ceiling(model_limit);
    if budget >= ceiling {
        return Err(ProviderError::Http(
            "Anthropic thinking_budget must be smaller than the model's maximum output tokens"
                .to_owned(),
        ));
    }
    match configured {
        Some(max_tokens) if max_tokens <= budget => Err(ProviderError::Http(
            "Anthropic max_tokens must be greater than thinking_budget".to_owned(),
        )),
        // Clamp absurd ceilings (such as `u32::MAX`) to the model's output
        // limit; the ceiling always leaves room above the budget, so the
        // clamped value still satisfies `max_tokens > budget_tokens` without
        // overflow.
        Some(max_tokens) => Ok(max_tokens.min(ceiling)),
        None => Ok(default_output_tokens(model, Some(budget))),
    }
}

fn tool_choice_body(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!({"type": "auto"}),
        ToolChoice::None => json!({"type": "none"}),
        ToolChoice::Required => json!({"type": "any"}),
        ToolChoice::Tool { name } => json!({"type": "tool", "name": name}),
    }
}

fn cache_last_message(message: Option<&mut Value>, marker: &Value) {
    if let Some(message) = message {
        apply_trailing_message_marker(message, marker);
    }
}

/// One Anthropic wire message whose content can be a string or block array.
#[derive(Debug)]
struct WireMessage {
    role: &'static str,
    content: WireContent,
}

/// Anthropic accepts either plain text content or an array of content blocks.
#[derive(Debug)]
enum WireContent {
    Text(String),
    Blocks(Vec<Value>),
}

impl WireMessage {
    fn into_json(self) -> Value {
        let content = match self.content {
            WireContent::Text(text) => Value::String(text),
            WireContent::Blocks(blocks) => Value::Array(blocks),
        };
        json!({"role": self.role, "content": content})
    }
}

/// Append a message, merging it into the previous message when the wire roles
/// match so Anthropic's strict user/assistant alternation is preserved.
fn push_coalesced(messages: &mut Vec<WireMessage>, next: WireMessage) {
    if let Some(last) = messages.last_mut()
        && last.role == next.role
    {
        merge_content(&mut last.content, next.content);
        return;
    }
    messages.push(next);
}

fn merge_content(target: &mut WireContent, incoming: WireContent) {
    let existing = std::mem::replace(target, WireContent::Text(String::new()));
    *target = match (existing, incoming) {
        (WireContent::Blocks(mut blocks), WireContent::Blocks(more)) => {
            blocks.extend(more);
            WireContent::Blocks(blocks)
        }
        (WireContent::Blocks(mut blocks), WireContent::Text(text)) => {
            if !text.is_empty() {
                blocks.push(text_block(&text));
            }
            WireContent::Blocks(blocks)
        }
        (WireContent::Text(text), WireContent::Blocks(more)) => {
            let mut blocks = Vec::with_capacity(more.len() + 1);
            if !text.is_empty() {
                blocks.push(text_block(&text));
            }
            blocks.extend(more);
            WireContent::Blocks(blocks)
        }
        (WireContent::Text(text), WireContent::Text(more)) => {
            if text.is_empty() {
                WireContent::Text(more)
            } else if more.is_empty() {
                WireContent::Text(text)
            } else {
                WireContent::Blocks(vec![text_block(&text), text_block(&more)])
            }
        }
    };
}

fn text_block(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn image_blocks(message: &Message) -> Result<Vec<Value>, ProviderError> {
    message
        .images
        .iter()
        .map(|image| {
            // The API checks `media_type` against the payload bytes, so a
            // supported stored label is corrected to what the bytes are. An
            // unsupported label is never relabelled; it keeps the placeholder
            // failure the caller already applies.
            let image = crate::inline_image::validated_inline_image(image)
                .map_err(|error| ProviderError::Http(error.to_string()))?;
            Ok(json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": image.media_type,
                    "data": image.data_base64,
                }
            }))
        })
        .collect()
}

fn multimodal_blocks(message: &Message) -> Result<Vec<Value>, ProviderError> {
    let mut blocks = Vec::with_capacity(message.images.len() + 1);
    if !message.content.is_empty() {
        blocks.push(text_block(&message.content));
    }
    blocks.extend(image_blocks(message)?);
    Ok(blocks)
}

fn reject_unsupported_images(message: &Message) -> Result<(), ProviderError> {
    if message.images.is_empty() {
        return Ok(());
    }
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    Err(ProviderError::Http(format!(
        "Anthropic does not support images on {role} messages"
    )))
}

fn reject_unsupported_audio(message: &Message) -> Result<(), ProviderError> {
    if message.audio.is_empty() {
        return Ok(());
    }
    Err(ProviderError::Http(
        "Anthropic does not support audio input on chat messages".to_owned(),
    ))
}

fn message_body(message: &Message) -> Result<WireMessage, ProviderError> {
    reject_unsupported_audio(message)?;
    match message.role {
        Role::System => {
            reject_unsupported_images(message)?;
            Err(ProviderError::Http(
                "Anthropic system messages must be serialized through the system field".to_owned(),
            ))
        }
        Role::User => Ok(WireMessage {
            role: "user",
            content: if message.images.is_empty() {
                WireContent::Text(message.content.clone())
            } else {
                WireContent::Blocks(multimodal_blocks(message)?)
            },
        }),
        // Anthropic supports image blocks inside `tool_result` content, so tool
        // outputs keep their images rather than failing closed.
        Role::Tool => {
            let mut result = Map::new();
            result.insert("type".to_owned(), json!("tool_result"));
            result.insert(
                "tool_use_id".to_owned(),
                json!(message.tool_call_id.clone().unwrap_or_default()),
            );
            let content = if message.images.is_empty() {
                json!(message.content)
            } else {
                Value::Array(multimodal_blocks(message)?)
            };
            result.insert("content".to_owned(), content);
            Ok(WireMessage {
                role: "user",
                content: WireContent::Blocks(vec![Value::Object(result)]),
            })
        }
        Role::Assistant => {
            reject_unsupported_images(message)?;
            if message.tool_calls.is_empty() {
                Ok(WireMessage {
                    role: "assistant",
                    content: WireContent::Text(message.content.clone()),
                })
            } else {
                let mut content = multimodal_blocks(message)?;
                content.extend(message.tool_calls.iter().map(|call| {
                    json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    })
                }));
                Ok(WireMessage {
                    role: "assistant",
                    content: WireContent::Blocks(content),
                })
            }
        }
    }
}

#[cfg(test)]
fn parse_response(default_model: &str, value: &Value) -> Result<ChatResponse, ProviderError> {
    parse_response_metadata(default_model, value).map(ProviderCompletion::into_response)
}

fn parse_response_metadata(
    default_model: &str,
    value: &Value,
) -> Result<ProviderCompletion, ProviderError> {
    let content = value
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| protocol_error("Anthropic response has no content array", None))?;
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let mut metadata = CompletionMetadata::default();
    for block in content {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(delta) = block.get("text").and_then(Value::as_str) {
                    text.push_str(delta);
                }
            }
            Some("thinking" | "reasoning") => {
                metadata.record_typed_reasoning(true);
                if is_signed_thinking_block(block) {
                    metadata.record_signed_thinking(true);
                } else if let Some(delta) = block
                    .get("thinking")
                    .or_else(|| block.get("text"))
                    .and_then(Value::as_str)
                {
                    reasoning.push_str(delta);
                }
            }
            Some("redacted_thinking") => {
                metadata.record_typed_reasoning(true);
                metadata.record_signed_thinking(true);
            }
            Some("tool_use") => {
                if tool_calls.len() >= MAX_PENDING_TOOL_CALLS {
                    return Err(ProviderError::Protocol(format!(
                        "Anthropic response exceeded maximum of {MAX_PENDING_TOOL_CALLS} tool calls"
                    )));
                }
                tool_calls.push(ToolCall {
                    id: block
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    name: block
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    arguments: block.get("input").cloned().unwrap_or_else(|| json!({})),
                });
            }
            _ => {}
        }
    }
    if metadata.signed_thinking() {
        // A signed block makes every typed block in this payload unsuitable
        // for a plain reasoning field: the signature cannot survive the copy.
        reasoning.clear();
    }
    let reasoning_opt = if reasoning.is_empty() {
        None
    } else {
        Some(reasoning)
    };
    let finish_reason = value
        .get("stop_reason")
        .and_then(Value::as_str)
        .unwrap_or("end_turn")
        .to_owned();
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_owned();
    Ok(ProviderCompletion::with_metadata(
        ChatResponse {
            message: Message::assistant(text, reasoning_opt, tool_calls),
            usage: parse_anthropic_usage(value.get("usage")),
            finish_reason,
            model,
        },
        metadata,
    ))
}

fn parse_anthropic_usage(usage: Option<&Value>) -> TokenUsage {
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
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_write_tokens: usage
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        reasoning_tokens: 0,
    }
}

#[derive(Debug, Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Text,
    Thinking,
    ToolUse,
    Other,
}

#[derive(Debug, Clone, Copy)]
struct BlockState {
    kind: BlockKind,
    closed: bool,
    has_initial_input: bool,
    signed: bool,
}

impl BlockState {
    const fn new(kind: BlockKind) -> Self {
        Self {
            kind,
            closed: false,
            has_initial_input: false,
            signed: false,
        }
    }
}

#[derive(Default)]
struct AnthropicStreamState {
    content: String,
    reasoning: String,
    pending: BTreeMap<u64, PendingToolCall>,
    blocks: BTreeMap<u64, BlockState>,
    metadata: CompletionMetadata,
    usage: TokenUsage,
    /// Last cumulative usage report already handed to the stream consumer.
    last_emitted_usage: TokenUsage,
    finish_reason: Option<String>,
    model: Option<String>,
    stopped: bool,
    saw_terminal_event: bool,
}

struct AnthropicStreamContext<'a> {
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
    let mut state = AnthropicStreamState::default();
    let mut context = AnthropicStreamContext {
        sender: stream_tx.as_ref(),
        credential,
        timing,
        budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
    };
    // The parse loop runs inside one block so an interrupted read can still
    // hand the last cumulative usage report to the stream consumer before the
    // error propagates. A stream that reported metered usage is billable even
    // when it never reaches a clean terminal event.
    let outcome: Result<(), ProviderError> = async {
        while let Some(item) =
            next_sse_chunk_with_limits(&mut bytes, PROVIDER_STREAM_IDLE_TIMEOUT, stream_deadline)
                .await?
        {
            let incoming = item.map_err(|error| {
                transport_error(
                    &format!("Anthropic stream failed: {}", error.without_url()),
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
                    protocol_error(
                        format!("Anthropic stream was not UTF-8: {error}"),
                        credential,
                    )
                })?;
                handle_stream_line(line, &mut state, &mut context).await?;
                if state.stopped {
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
            if state.stopped {
                break;
            }
        }
        if !state.stopped && !buffer[cursor..].is_empty() {
            charge_sse_line(&mut line_count, max_lines)?;
            handle_trailing_line(&buffer[cursor..], &context)?;
        }
        if !state.saw_terminal_event {
            return Err(ProviderError::Protocol(
                "provider SSE stream ended unexpectedly before terminal event".to_owned(),
            ));
        }
        Ok(())
    }
    .await;
    if let Err(error) = outcome {
        emit_interrupted_usage(stream_tx.as_ref(), &state).await;
        return Err(error);
    }
    finish_stream(default_model, state, stream_tx.as_ref(), timing).await
}

/// Hand a stream's last cumulative usage report to its consumer.
///
/// Used when the stream ends without a clean terminal event (read failure,
/// stall, cancellation, or a truncated frame): the report already parsed must
/// not vanish with the error.
async fn emit_interrupted_usage(sender: Option<&ChunkSender>, state: &AnthropicStreamState) {
    if has_stream_usage_counts(&state.usage) && state.usage != state.last_emitted_usage {
        let _ = send_stream_chunk(sender, StreamChunk::Usage(state.usage)).await;
    }
}

/// Forward a newly observed cumulative usage report exactly once.
async fn emit_stream_usage(
    sender: Option<&ChunkSender>,
    usage: TokenUsage,
    last_emitted: &mut TokenUsage,
) -> Result<(), ProviderError> {
    if has_stream_usage_counts(&usage) && usage != *last_emitted {
        send_stream_chunk(sender, StreamChunk::Usage(usage)).await?;
        *last_emitted = usage;
    }
    Ok(())
}

async fn handle_stream_line(
    line: &str,
    state: &mut AnthropicStreamState,
    context: &mut AnthropicStreamContext<'_>,
) -> Result<(), ProviderError> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(());
    }
    if data == "[DONE]" {
        state.stopped = true;
        return Ok(());
    }
    let event: Value = serde_json::from_str(data).map_err(|error| {
        protocol_error(
            format!("invalid Anthropic SSE JSON: {error}"),
            context.credential,
        )
    })?;
    handle_stream_event(&event, state, context).await
}

async fn handle_stream_event(
    event: &Value,
    state: &mut AnthropicStreamState,
    context: &mut AnthropicStreamContext<'_>,
) -> Result<(), ProviderError> {
    match event.get("type").and_then(Value::as_str) {
        Some("message_start") => {
            if let Some(model) = event
                .pointer("/message/model")
                .and_then(Value::as_str)
                .filter(|model| !model.is_empty())
            {
                state.model = Some(model.to_owned());
            }
            if let Some(initial) = event.pointer("/message/usage") {
                state.usage = merge_usage(state.usage, parse_anthropic_usage(Some(initial)));
                // Hold the report on the stream at once: a later read failure
                // must not drop tokens the provider already billed.
                let usage = state.usage;
                emit_stream_usage(context.sender, usage, &mut state.last_emitted_usage).await?;
            }
            if let Some(reason) = event
                .pointer("/message/stop_reason")
                .and_then(Value::as_str)
            {
                if !reason.is_empty() {
                    state.finish_reason = Some(reason.to_owned());
                }
                context.timing.refusal_finish(reason);
            }
        }
        Some("content_block_start") => handle_content_block_start(event, state, context).await?,
        Some("content_block_delta") => handle_content_block_delta(event, state, context).await?,
        Some("content_block_stop") => handle_content_block_stop(event, state)?,
        Some("message_delta") => {
            if let Some(update) = event.get("usage") {
                state.usage = merge_usage(state.usage, parse_anthropic_usage(Some(update)));
                let usage = state.usage;
                emit_stream_usage(context.sender, usage, &mut state.last_emitted_usage).await?;
            }
            if let Some(reason) = event.pointer("/delta/stop_reason").and_then(Value::as_str) {
                state.saw_terminal_event = true;
                if !reason.is_empty() {
                    state.finish_reason = Some(reason.to_owned());
                }
                context.timing.refusal_finish(reason);
            }
        }
        Some("message_stop") => {
            state.saw_terminal_event = true;
            state.stopped = true;
        }
        Some("error") => {
            let detail = event.get("error").unwrap_or(event);
            return Err(protocol_error(detail.to_string(), context.credential));
        }
        _ => {}
    }
    Ok(())
}

fn protocol_violation(message: impl Into<String>) -> ProviderError {
    ProviderError::Protocol(message.into())
}

fn required_stream_index(event: &Value) -> Result<u64, ProviderError> {
    event
        .get("index")
        .and_then(Value::as_u64)
        .ok_or_else(|| protocol_violation("event missing numeric content block index"))
}

fn check_open_delta_block(
    state: &AnthropicStreamState,
    index: u64,
    expected: BlockKind,
) -> Result<(), ProviderError> {
    let Some(block) = state.blocks.get(&index) else {
        return Err(protocol_violation(format!(
            "content block delta for unopened block {index}"
        )));
    };
    if block.closed {
        return Err(protocol_violation(format!(
            "content block delta for closed block {index}"
        )));
    }
    if block.kind != expected {
        return Err(protocol_violation(format!(
            "content block delta for mismatched block {index}"
        )));
    }
    Ok(())
}

#[allow(clippy::assigning_clones)]
async fn handle_content_block_start(
    event: &Value,
    state: &mut AnthropicStreamState,
    context: &mut AnthropicStreamContext<'_>,
) -> Result<(), ProviderError> {
    let index = required_stream_index(event)?;
    if state.blocks.contains_key(&index) {
        return Err(protocol_violation(format!(
            "duplicate content block index {index}"
        )));
    }
    let Some(block) = event.get("content_block") else {
        return Ok(());
    };
    match block.get("type").and_then(Value::as_str) {
        Some("tool_use") => {
            context.timing.first_output(FirstOutputKind::Tool);
            context
                .budget
                .check_tool_call_count(state.pending.len(), !state.pending.contains_key(&index))?;
            let new_id = block
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let new_name = block
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let initial_input = block
                .get("input")
                .filter(|input| !input.is_null() && **input != json!({}));
            let has_initial_input = initial_input.is_some();
            let new_args = initial_input.map(Value::to_string);
            let call = state.pending.entry(index).or_default();
            context.budget.replace(call.id.len(), new_id.len())?;
            call.id = new_id;
            context.budget.replace(call.name.len(), new_name.len())?;
            call.name = new_name;
            if let Some(args) = new_args {
                context.budget.replace(call.arguments.len(), args.len())?;
                call.arguments = args;
            }
            state.blocks.insert(
                index,
                BlockState {
                    has_initial_input,
                    ..BlockState::new(BlockKind::ToolUse)
                },
            );
        }
        Some("text") => {
            state.blocks.insert(index, BlockState::new(BlockKind::Text));
            if let Some(text) = block.get("text").and_then(Value::as_str)
                && !text.is_empty()
            {
                context.budget.charge(text.len())?;
                state.content.push_str(text);
                emit_chunk(context.sender, context.timing, text, None, false, None).await?;
            }
        }
        Some("thinking" | "reasoning") => {
            state.metadata.record_typed_reasoning(true);
            let signed = is_signed_thinking_block(block);
            if signed {
                state.metadata.record_signed_thinking(true);
            }
            state.blocks.insert(
                index,
                BlockState {
                    signed,
                    ..BlockState::new(BlockKind::Thinking)
                },
            );
            if !signed
                && let Some(text) = block
                    .get("thinking")
                    .or_else(|| block.get("text"))
                    .and_then(Value::as_str)
                && !text.is_empty()
            {
                context.budget.charge(text.len())?;
                state.reasoning.push_str(text);
                emit_chunk(context.sender, context.timing, "", Some(text), false, None).await?;
            }
        }
        Some("redacted_thinking") => {
            state.metadata.record_typed_reasoning(true);
            state.metadata.record_signed_thinking(true);
            state.blocks.insert(
                index,
                BlockState {
                    signed: true,
                    ..BlockState::new(BlockKind::Thinking)
                },
            );
        }
        _ => {
            state
                .blocks
                .insert(index, BlockState::new(BlockKind::Other));
        }
    }
    Ok(())
}

async fn handle_content_block_delta(
    event: &Value,
    state: &mut AnthropicStreamState,
    context: &mut AnthropicStreamContext<'_>,
) -> Result<(), ProviderError> {
    let index = required_stream_index(event)?;
    let Some(delta) = event.get("delta") else {
        return Ok(());
    };
    match delta.get("type").and_then(Value::as_str) {
        Some("text_delta") => {
            check_open_delta_block(state, index, BlockKind::Text)?;
            if let Some(text) = delta.get("text").and_then(Value::as_str) {
                context.budget.charge(text.len())?;
                state.content.push_str(text);
                emit_chunk(context.sender, context.timing, text, None, false, None).await?;
            }
        }
        Some("thinking_delta") => {
            check_open_delta_block(state, index, BlockKind::Thinking)?;
            let signed = state.blocks.get(&index).is_some_and(|block| block.signed);
            if !signed && let Some(text) = delta.get("thinking").and_then(Value::as_str) {
                context.budget.charge(text.len())?;
                state.reasoning.push_str(text);
                emit_chunk(context.sender, context.timing, "", Some(text), false, None).await?;
            }
        }
        Some("signature_delta") => {
            check_open_delta_block(state, index, BlockKind::Thinking)?;
            state.metadata.record_signed_thinking(true);
            if let Some(block) = state.blocks.get_mut(&index) {
                block.signed = true;
            }
        }
        Some("input_json_delta") => {
            check_open_delta_block(state, index, BlockKind::ToolUse)?;
            let has_initial_input = state
                .blocks
                .get(&index)
                .is_some_and(|block| block.has_initial_input);
            if has_initial_input {
                return Err(protocol_violation(
                    "input_json_delta requires an open tool_use block without initial input",
                ));
            }
            if let Some(fragment) = delta.get("partial_json").and_then(Value::as_str) {
                if !fragment.is_empty() {
                    context.timing.first_output(FirstOutputKind::Tool);
                }
                context.budget.check_tool_call_count(
                    state.pending.len(),
                    !state.pending.contains_key(&index),
                )?;
                context.budget.charge(fragment.len())?;
                state
                    .pending
                    .entry(index)
                    .or_default()
                    .arguments
                    .push_str(fragment);
            }
        }
        _ => {}
    }
    Ok(())
}

fn handle_content_block_stop(
    event: &Value,
    state: &mut AnthropicStreamState,
) -> Result<(), ProviderError> {
    let index = required_stream_index(event)?;
    let Some(block) = state.blocks.get_mut(&index) else {
        return Err(protocol_violation("content_block_stop for unknown block"));
    };
    if block.closed {
        return Err(protocol_violation("content_block_stop repeated for block"));
    }
    block.closed = true;
    Ok(())
}

fn handle_trailing_line(
    trailing_bytes: &[u8],
    context: &AnthropicStreamContext<'_>,
) -> Result<(), ProviderError> {
    let trailing = std::str::from_utf8(trailing_bytes).map_err(|error| {
        protocol_error(
            format!("Anthropic stream was not UTF-8: {error}"),
            context.credential,
        )
    })?;
    if !trailing.trim().is_empty() && trailing.trim() != "data: [DONE]" {
        return Err(protocol_error(
            "Anthropic stream ended with a truncated event",
            context.credential,
        ));
    }
    Ok(())
}

async fn finish_stream(
    default_model: &str,
    state: AnthropicStreamState,
    sender: Option<&ChunkSender>,
    timing: &ApiAttemptTiming,
) -> Result<ProviderCompletion, ProviderError> {
    let mut state = state;
    if let Some((index, _)) = state.blocks.iter().find(|(_, block)| !block.closed) {
        return Err(protocol_violation(format!(
            "content block {index} was not closed before stream completion"
        )));
    }
    let finish_reason = state
        .finish_reason
        .clone()
        .or_else(|| timing.refusal_reason())
        .unwrap_or_else(|| "end_turn".to_owned());
    let tool_calls = state
        .pending
        .into_iter()
        .map(|(index, call)| {
            let arguments = if call.arguments.trim().is_empty() {
                json!({})
            } else {
                let parsed: Value = serde_json::from_str(&call.arguments).map_err(|error| {
                    protocol_violation(format!("invalid tool_use JSON arguments: {error}"))
                })?;
                if !parsed.is_object() {
                    return Err(protocol_violation(
                        "tool_use arguments must be a JSON object",
                    ));
                }
                parsed
            };
            Ok(ToolCall {
                id: if call.id.is_empty() {
                    format!("call_{index}")
                } else {
                    call.id
                },
                name: call.name,
                arguments,
            })
        })
        .collect::<Result<Vec<_>, ProviderError>>()?;
    emit_chunk(
        sender,
        timing,
        "",
        None,
        true,
        state.finish_reason.as_deref(),
    )
    .await?;
    let mut metadata = state.metadata;
    if metadata.signed_thinking() {
        state.reasoning.clear();
    }
    if timing.refusal_reason().is_some()
        && state.content.trim().is_empty()
        && !tool_calls.iter().any(|call| !call.name.trim().is_empty())
    {
        metadata.record_refusal_replaces_content();
    }
    let reasoning_opt = if state.reasoning.is_empty() {
        None
    } else {
        Some(state.reasoning)
    };
    Ok(ProviderCompletion::with_metadata(
        ChatResponse {
            message: Message::assistant(state.content, reasoning_opt, tool_calls),
            usage: state.usage,
            finish_reason,
            model: state.model.unwrap_or_else(|| default_model.to_owned()),
        },
        metadata,
    ))
}

fn merge_usage(mut current: TokenUsage, update: TokenUsage) -> TokenUsage {
    if update.input_tokens != 0 {
        current.input_tokens = update.input_tokens;
    }
    if update.output_tokens != 0 {
        current.output_tokens = update.output_tokens;
    }
    if update.cache_read_tokens != 0 {
        current.cache_read_tokens = update.cache_read_tokens;
    }
    if update.cache_write_tokens != 0 {
        current.cache_write_tokens = update.cache_write_tokens;
    }
    current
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
        timing.first_output(FirstOutputKind::Text);
        send_stream_chunk(sender, StreamChunk::TextDelta(delta.to_owned())).await?;
    }
    if let Some(text) = reasoning
        && !text.is_empty()
    {
        timing.first_output(FirstOutputKind::Reasoning);
        send_stream_chunk(sender, StreamChunk::ReasoningDelta(text.to_owned())).await?;
    }
    if done {
        let finish_reason = finish_reason
            .map(str::to_owned)
            .or_else(|| timing.refusal_reason())
            .unwrap_or_else(|| "end_turn".to_owned());
        send_stream_chunk(sender, StreamChunk::Done { finish_reason }).await?;
    }
    Ok(())
}

fn status_error(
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

fn provider_status(error: &ProviderError) -> Option<StatusCode> {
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

    use crate::catalog::merge_anthropic_headers;
    use crate::credential_reload::FileCredentialReload;
    use crate::llm_http_response::LlmHttpResponseEvent;

    use super::*;

    const MESSAGE_BODY: &str = concat!(
        "{\"model\":\"test-model\",\"content\":[",
        "{\"type\":\"text\",\"text\":\"ok\"}],",
        "\"stop_reason\":\"end_turn\"}"
    );

    #[derive(Clone)]
    struct MockPool {
        replies: Arc<Mutex<VecDeque<StatusCode>>>,
        requests: Arc<AtomicUsize>,
        keys: Arc<Mutex<Vec<String>>>,
    }

    /// The credential a request presented, from either native header.
    fn credential_from_headers(headers: &HeaderMap) -> String {
        if let Some(key) = headers
            .get("x-api-key")
            .and_then(|value| value.to_str().ok())
        {
            return key.to_owned();
        }
        headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.strip_prefix("Bearer "))
            .unwrap_or_default()
            .to_owned()
    }

    async fn pool_handler(State(mock): State<MockPool>, headers: HeaderMap) -> impl IntoResponse {
        mock.requests.fetch_add(1, Ordering::SeqCst);
        // The credential rides either native header: a Console API key in
        // `x-api-key`, an OAuth grant as `Authorization: Bearer`.
        let key = credential_from_headers(&headers);
        mock.keys.lock().unwrap().push(key.clone());
        let status = mock
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let body = if status == StatusCode::OK {
            MESSAGE_BODY.to_owned()
        } else if status == StatusCode::FORBIDDEN {
            // Echo the credential so tests can prove provider errors redact it.
            format!("rejected {key}")
        } else {
            "rejected".to_owned()
        };
        (status, [("content-type", "application/json")], body)
    }

    async fn mock_pool(replies: Vec<StatusCode>) -> (MockPool, String) {
        let mock = MockPool {
            replies: Arc::new(Mutex::new(replies.into())),
            requests: Arc::new(AtomicUsize::new(0)),
            keys: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/v1/messages", post(pool_handler))
            .with_state(mock.clone());
        (mock, spawn_server(app).await)
    }

    fn pool_provider(base_url: &str, keys: &[&str]) -> AnthropicProvider {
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
        AnthropicProvider::new(base_url, true, pool, retry).unwrap()
    }

    async fn chat(provider: &AnthropicProvider) -> Result<ChatResponse, ProviderError> {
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

    fn provider(base_url: &str) -> AnthropicProvider {
        AnthropicProvider::new(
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
        let timing = ApiAttemptTiming::new("anthropic", "test-model", true);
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
        let timing = ApiAttemptTiming::new("anthropic", "test-model", true);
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
            concat!(
                "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"first\"}}\n\n"
            )
            .as_bytes()
            .to_vec(),
            b"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"second\"}}\n\n".to_vec(),
            b"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"third\"}}\n\n".to_vec(),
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
            let timing = ApiAttemptTiming::new("anthropic", "test-model", true);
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
        let body = concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,",
            "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,",
            "\"delta\":{\"type\":\"text_delta\",\"text\":\"truncated\"}}\n\n"
        );
        let app = Router::new().route(
            "/v1/messages",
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
            "/v1/messages",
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

    fn cache_control_count(value: &Value) -> usize {
        let own = usize::from(value.get("cache_control").is_some());
        own + match value {
            Value::Array(values) => values.iter().map(cache_control_count).sum(),
            Value::Object(values) => values.values().map(cache_control_count).sum(),
            _ => 0,
        }
    }

    #[test]
    fn request_body_uses_only_three_cache_breakpoints() {
        use crate::types::ToolDefinition;

        let mut req = request(false);
        req.messages = vec![
            Message::system("stable instructions"),
            Message::user("hello"),
        ];
        req.tools = vec![
            ToolDefinition {
                name: "first".to_owned(),
                description: "First tool".to_owned(),
                parameters: json!({"type": "object"}),
            },
            ToolDefinition {
                name: "last".to_owned(),
                description: "Last tool".to_owned(),
                parameters: json!({"type": "object"}),
            },
        ];

        let body = request_body(&req).unwrap();
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert!(body["tools"][0].get("cache_control").is_none());
        assert_eq!(
            body["tools"][1]["cache_control"],
            json!({"type": "ephemeral"})
        );
        let text = &body["messages"][0]["content"][0];
        assert_eq!(text["text"], "hello");
        assert_eq!(text["cache_control"], json!({"type": "ephemeral"}));
        assert_eq!(cache_control_count(&body), 3);

        req.messages.push(Message::assistant(
            "checking",
            None,
            vec![ToolCall {
                id: "toolu_1".to_owned(),
                name: "last".to_owned(),
                arguments: json!({}),
            }],
        ));
        let body = request_body(&req).unwrap();
        let messages = body["messages"].as_array().unwrap();
        let blocks = messages[1]["content"].as_array().unwrap();
        assert!(blocks[0].get("cache_control").is_none());
        assert_eq!(blocks[1]["cache_control"], json!({"type": "ephemeral"}));
        assert_eq!(cache_control_count(&body), 3);
    }

    #[test]
    fn request_body_with_one_hour_ttl_marks_system_tool_and_trailing_message() {
        use crate::types::ToolDefinition;

        let mut req = request(false);
        req.messages = vec![
            Message::system("stable instructions"),
            Message::user("hello"),
        ];
        req.tools = vec![ToolDefinition {
            name: "last".to_owned(),
            description: "Last tool".to_owned(),
            parameters: json!({"type": "object"}),
        }];

        let default_body = request_body(&req).unwrap();
        assert_eq!(
            default_body,
            request_body_with_ttl(&req, CacheTtl::Default).unwrap()
        );

        let body = request_body_with_ttl(&req, CacheTtl::OneHour).unwrap();
        let marker = json!({"type": "ephemeral", "ttl": "1h"});
        assert_eq!(body["system"][0]["cache_control"], marker);
        assert_eq!(body["tools"][0]["cache_control"], marker);
        assert_eq!(body["messages"][0]["content"][0]["cache_control"], marker);
    }

    #[test]
    fn proxied_openrouter_and_nous_routes_drop_the_native_tool_marker() {
        use crate::types::ToolDefinition;

        let mut req = request(false);
        req.messages = vec![
            Message::system("stable instructions"),
            Message::user("hello"),
        ];
        req.tools = vec![ToolDefinition {
            name: "last".to_owned(),
            description: "Last tool".to_owned(),
            parameters: json!({"type": "object"}),
        }];

        for (provider, base_url, route) in [
            (
                "openrouter",
                "https://relay.example.invalid/v1",
                CacheRoute::OpenRouter,
            ),
            (
                "nous",
                "https://relay.example.invalid/v1",
                CacheRoute::NousPortal,
            ),
            (
                "custom",
                "https://openrouter.ai/api/v1",
                CacheRoute::OpenRouter,
            ),
            (
                "anthropic",
                "https://api.anthropic.com/v1",
                CacheRoute::Direct,
            ),
        ] {
            assert_eq!(
                crate::prompt_caching::resolve_cache_route(provider, base_url),
                route,
                "{provider} {base_url}"
            );
            let body = request_body_with_route(&req, CacheTtl::Default, route, true).unwrap();
            // The system prompt and trailing message keep their breakpoints on
            // every route; only the top-level tools marker is native-only.
            assert_eq!(
                body["system"][0]["cache_control"],
                json!({"type": "ephemeral"}),
                "{provider}"
            );
            assert_eq!(
                body["messages"][0]["content"][0]["cache_control"],
                json!({"type": "ephemeral"}),
                "{provider}"
            );
            let tool_marker = body["tools"][0].get("cache_control");
            if route.honors_native_tool_cache() {
                assert_eq!(*tool_marker.unwrap(), json!({"type": "ephemeral"}));
                assert_eq!(cache_control_count(&body), 3);
            } else {
                assert!(tool_marker.is_none(), "{provider} {base_url}");
                assert_eq!(cache_control_count(&body), 2);
            }
        }
    }

    #[test]
    fn request_body_skips_cache_control_for_empty_or_whitespace_final_message() {
        for empty in ["", "   \n\t "] {
            let mut req = request(false);
            req.messages = vec![Message::user(empty)];
            let body = request_body(&req).unwrap();
            assert_eq!(body["messages"][0]["content"], json!(empty));
        }

        // Trailing whitespace text block in a coalesced message leaves cache_control on the prior non-empty block.
        let mut req = request(false);
        req.messages = vec![Message::user("hello"), Message::user("   ")];
        let body = request_body(&req).unwrap();
        let blocks = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["cache_control"], json!({"type": "ephemeral"}));
        assert!(blocks[1].get("cache_control").is_none());

        // All-whitespace text blocks receive no cache_control at all.
        let mut req = request(false);
        req.messages = vec![Message::user("   "), Message::user("\t")];
        let body = request_body(&req).unwrap();
        let blocks = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert!(blocks[0].get("cache_control").is_none());
        assert!(blocks[1].get("cache_control").is_none());

        // Non-text block objects (such as tool_result) remain cacheable when followed by whitespace text.
        let mut message = json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": ""},
                {"type": "text", "text": "  "},
            ],
        });
        cache_last_message(Some(&mut message), &build_cache_marker(CacheTtl::Default));
        assert_eq!(
            message["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert!(message["content"][1].get("cache_control").is_none());
    }

    #[test]
    fn request_body_serializes_multimodal_content_and_preserves_plain_text() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("first"),
            Message::assistant("ack", None, Vec::new()),
            Message::user("hello"),
        ];
        let plain = request_body(&req).unwrap();
        assert_eq!(plain["messages"][0]["content"], json!("first"));
        assert_eq!(
            plain["messages"][2]["content"],
            json!([{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}])
        );

        let mut image = hermes_core::ImageInput::from_bytes(
            "image/png",
            b"\x89PNG\r\n\x1a\n",
            Some("high".to_owned()),
        )
        .unwrap();
        image.detail = None;
        req.messages = vec![Message::with_images("describe", vec![image])];
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {"type": "text", "text": "describe"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "iVBORw0KGgo="
                    },
                    "cache_control": {"type": "ephemeral"}
                }
            ])
        );
    }

    #[test]
    fn request_body_rejects_images_on_system_and_assistant_messages() {
        let image =
            hermes_core::ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();

        let mut system = Message::system("system");
        system.images = vec![image.clone()];
        let mut req = request(false);
        req.messages = vec![system];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(
                &error,
                ProviderError::Http(message)
                    if message.contains("system")
                        && message.contains("does not support images")
            ),
            "{error}"
        );

        let mut assistant = Message::assistant("assistant", None, Vec::new());
        assistant.images = vec![image];
        req.messages = vec![assistant];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(
                &error,
                ProviderError::Http(message)
                    if message.contains("assistant")
                        && message.contains("does not support images")
            ),
            "{error}"
        );
    }

    #[test]
    fn request_body_rejects_raw_video_parts_on_every_role() {
        let video = hermes_core::VideoInput::from_bytes(
            "video/mp4",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",
        )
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
        let error = crate::anthropic::reject_raw_video_parts(&req).unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Validation(ref text) if text.contains("raw video parts")),
            "{error}"
        );
    }

    #[test]
    fn parse_response_enforces_max_pending_tool_calls() {
        let make_response = |count: usize| {
            let mut content = vec![json!({"type": "text", "text": "calling tools"})];
            content.extend((0..count).map(|idx| {
                json!({
                    "type": "tool_use",
                    "id": format!("toolu_{idx}"),
                    "name": "lookup",
                    "input": {},
                })
            }));
            json!({
                "model": "test-model",
                "content": content,
                "stop_reason": "tool_use",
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

    fn structured_schema_format() -> Value {
        json!({
            "type": "json_schema",
            "json_schema": {
                "name": "result",
                "schema": {
                    "type": "object",
                    "properties": {"item": {"type": "string"}},
                    "additionalProperties": false
                }
            }
        })
    }

    #[test]
    fn json_object_sends_no_native_output_format() {
        let mut req = request(false);
        req.response_format = Some(json!({"type": "json_object"}));

        let body = request_body(&req).unwrap();

        assert!(body.get("output_config").is_none());
        assert!(body.get("response_format").is_none());
    }

    #[test]
    fn extra_body_json_object_overrides_the_top_level_schema() {
        let mut req = request(false);
        req.response_format = Some(structured_schema_format());
        req.extra_body
            .insert("response_format".to_owned(), json!({"type": "json_object"}));

        let body = request_body(&req).unwrap();

        assert!(body.get("output_config").is_none());
        assert!(body.get("response_format").is_none());
    }

    #[test]
    fn json_schema_uses_the_native_output_config_and_preserves_effort() {
        let mut req = request(false);
        req.model = "claude-opus-5-6".to_owned();
        req.reasoning_effort = Some("high".to_owned());
        req.response_format = Some(structured_schema_format());

        let body = request_body(&req).unwrap();

        assert_eq!(body["output_config"]["effort"], "high");
        assert_eq!(
            body["output_config"]["format"],
            json!({
                "type": "json_schema",
                "schema": structured_schema_format()["json_schema"]["schema"]
            })
        );
        assert!(body.get("response_format").is_none());
    }

    #[tokio::test]
    async fn schema_refusal_retries_once_without_the_format_constraint() {
        #[derive(Clone)]
        struct Mock {
            replies: Arc<Mutex<VecDeque<(StatusCode, String)>>>,
            bodies: Arc<Mutex<Vec<Value>>>,
        }

        async fn handler(
            State(mock): State<Mock>,
            axum::Json(body): axum::Json<Value>,
        ) -> impl IntoResponse {
            mock.bodies.lock().unwrap().push(body);
            let (status, reply) = mock.replies.lock().unwrap().pop_front().unwrap_or((
                StatusCode::INTERNAL_SERVER_ERROR,
                "missing reply".to_owned(),
            ));
            (status, [("content-type", "application/json")], reply)
        }

        let refusal = json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "output_config.format.schema: For 'integer' type, property 'minimum' is not supported"
            }
        })
        .to_string();
        let mock = Mock {
            replies: Arc::new(Mutex::new(VecDeque::from([
                (StatusCode::BAD_REQUEST, refusal),
                (StatusCode::OK, MESSAGE_BODY.to_owned()),
            ]))),
            bodies: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/v1/messages", post(handler))
            .with_state(mock.clone());
        let base_url = spawn_server(app).await;
        let provider = provider(&base_url);
        let mut req = request(false);
        req.response_format = Some(structured_schema_format());

        provider.chat_inner(&req, None, None).await.unwrap();

        let bodies = mock.bodies.lock().unwrap();
        assert_eq!(bodies.len(), 2);
        assert_eq!(bodies[0]["output_config"]["format"]["type"], "json_schema");
        assert!(bodies[1].get("output_config").is_none());
        assert!(
            bodies
                .iter()
                .all(|body| body.get("response_format").is_none())
        );
    }

    #[test]
    fn schema_refusal_detection_is_limited_to_client_schema_errors() {
        assert!(is_schema_refusal(
            StatusCode::BAD_REQUEST,
            "output_config.format.schema: unsupported property"
        ));
        assert!(is_schema_refusal(
            StatusCode::UNPROCESSABLE_ENTITY,
            "OUTPUT_CONFIG.FORMAT is invalid"
        ));
        assert!(!is_schema_refusal(
            StatusCode::INTERNAL_SERVER_ERROR,
            "output_config.format.schema: unsupported property"
        ));
        assert!(!is_schema_refusal(
            StatusCode::BAD_REQUEST,
            "messages are invalid"
        ));
    }

    #[test]
    fn request_body_enables_thinking_and_omits_temperature() {
        let mut req = request(false);
        req.max_tokens = Some(4_096);
        req.temperature = Some(0.25);
        req.thinking_budget = Some(1_024);
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["thinking"],
            json!({"type": "enabled", "budget_tokens": 1_024})
        );
        assert_eq!(body["max_tokens"], 4_096);
        assert!(body.get("temperature").is_none());

        req.max_tokens = None;
        req.thinking_budget = Some(5_000);
        let body = request_body(&req).unwrap();
        assert_eq!(body["max_tokens"], 5_001);

        req.thinking_budget = Some(0);
        let body = request_body(&req).unwrap();
        assert!(body.get("thinking").is_none());
        assert_eq!(body["temperature"], 0.25);
    }

    #[test]
    fn request_body_serializes_claude_5_6_adaptive_thinking_and_limits() {
        let mut req = request(false);
        req.temperature = Some(0.25);
        for model in ["claude-opus-5-6", "claude-sonnet-5-6"] {
            req.model = model.to_owned();
            req.max_tokens = None;
            req.reasoning_effort = Some("minimal".to_owned());
            req.thinking_budget = Some(8_192);
            let body = request_body(&req).unwrap();
            assert_eq!(body["max_tokens"], 128_000);
            assert_eq!(
                body["thinking"],
                json!({"type": "adaptive", "display": "summarized"})
            );
            assert_eq!(body["output_config"], json!({"effort": "low"}));
            assert!(body.get("temperature").is_none());

            req.reasoning_effort = Some("none".to_owned());
            let body = request_body(&req).unwrap();
            assert!(body.get("thinking").is_none());
            assert!(body.get("output_config").is_none());
        }

        req.model = "claude-opus-5-6".to_owned();
        req.max_tokens = Some(48_000);
        req.reasoning_effort = Some("xhigh".to_owned());
        req.thinking_budget = None;
        let body = request_body(&req).unwrap();
        assert_eq!(body["max_tokens"], 48_000);
        assert_eq!(body["output_config"], json!({"effort": "xhigh"}));
        assert!(body["thinking"].get("budget_tokens").is_none());
    }

    #[test]
    fn request_body_rejects_invalid_thinking_limits() {
        let mut req = request(false);
        for (max_tokens, budget) in [
            (Some(16), 1_024),
            (Some(1_024), 1_024),
            (None, 1_023),
            (None, u32::MAX),
        ] {
            req.max_tokens = max_tokens;
            req.thinking_budget = Some(budget);
            let error = request_body(&req).unwrap_err();
            assert!(matches!(error, ProviderError::Http(_)), "{error}");
        }
    }

    #[test]
    fn request_body_clamps_max_tokens_to_the_model_output_ceiling() {
        let mut req = request(false);

        // Catalogued models clamp to their catalogued output limit.
        req.model = "claude-opus-4-5".to_owned();
        for max_tokens in [u32::MAX, 100_000] {
            req.max_tokens = Some(max_tokens);
            let body = request_body(&req).unwrap();
            assert_eq!(body["max_tokens"], 64_000, "{max_tokens}");
        }

        // The largest catalogued Claude limit is still honored untouched.
        req.model = "claude-opus-5-6".to_owned();
        req.max_tokens = Some(u32::MAX);
        let body = request_body(&req).unwrap();
        assert_eq!(body["max_tokens"], 128_000);

        // Uncatalogued models clamp to the absolute output ceiling.
        req.model = "gateway-custom-model".to_owned();
        req.max_tokens = Some(u32::MAX);
        let body = request_body(&req).unwrap();
        assert_eq!(body["max_tokens"], 128_000);
    }

    #[test]
    fn request_body_rejects_thinking_budgets_without_output_room() {
        let mut req = request(false);
        for budget in [128_000, u32::MAX] {
            req.thinking_budget = Some(budget);
            let error = request_body(&req).unwrap_err();
            assert!(
                matches!(&error, ProviderError::Http(message) if message
                    .contains("smaller than the model's maximum output")),
                "{budget}: {error}"
            );
        }

        // Anthropic's own host clamps a Claude model's budget inside its
        // output ceiling instead of refusing the turn.
        req.model = "claude-opus-4-5".to_owned();
        req.thinking_budget = Some(64_000);
        let body = request_body(&req).unwrap();
        assert_eq!(body["max_tokens"], 64_000);
        assert_eq!(
            body["thinking"],
            json!({"type": "enabled", "budget_tokens": 59_904})
        );

        // The same oversized budget on a custom host keeps the host's own
        // limits and the request's own validation.
        let error = request_body_with_route(&req, CacheTtl::Default, CacheRoute::Direct, false)
            .unwrap_err();
        assert!(matches!(error, ProviderError::Http(_)), "{error}");
    }

    #[test]
    fn request_body_drops_thinking_when_no_legal_budget_fits_the_ceiling() {
        let mut req = request(false);
        req.model = "claude-3-opus-20240229".to_owned();
        req.max_tokens = None;
        req.temperature = Some(0.25);
        req.thinking_budget = Some(8_000);
        let body = request_body(&req).unwrap();
        // The 4096-token ceiling leaves no room for the minimum budget plus
        // the reply reserve: a plain request is sent instead of one the API
        // would refuse.
        assert_eq!(body["max_tokens"], 4_096);
        assert!(body.get("thinking").is_none());
        assert_eq!(body["temperature"], 0.25);
    }

    #[test]
    fn request_body_raises_a_configured_cap_below_the_thinking_budget() {
        let mut req = request(false);
        req.model = "claude-opus-4-5".to_owned();
        req.max_tokens = Some(16);
        req.thinking_budget = Some(1_024);
        let body = request_body(&req).unwrap();
        assert_eq!(body["max_tokens"], 5_120);
        assert_eq!(
            body["thinking"],
            json!({"type": "enabled", "budget_tokens": 1_024})
        );
    }

    #[test]
    fn request_body_clamps_absurd_max_tokens_above_a_thinking_budget() {
        let mut req = request(false);
        req.max_tokens = Some(u32::MAX);
        req.thinking_budget = Some(1_024);
        let body = request_body(&req).unwrap();
        assert_eq!(body["max_tokens"], 128_000);
        assert_eq!(
            body["thinking"],
            json!({"type": "enabled", "budget_tokens": 1_024})
        );
        let max_tokens = body["max_tokens"].as_u64().unwrap();
        let budget_tokens = body["thinking"]["budget_tokens"].as_u64().unwrap();
        assert!(max_tokens > budget_tokens);
    }

    #[test]
    fn request_body_omits_non_finite_and_out_of_range_temperature() {
        let mut req = request(false);
        for temperature in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.25, 1.5, 2.0] {
            req.temperature = Some(temperature);
            let body = request_body(&req).unwrap();
            assert!(
                body.get("temperature").is_none(),
                "{temperature} must be omitted"
            );
        }
        for (temperature, expected) in [(0.0_f32, 0.0_f64), (0.25, 0.25), (1.0, 1.0)] {
            req.temperature = Some(temperature);
            let body = request_body(&req).unwrap();
            assert_eq!(body["temperature"], expected);
        }
    }

    #[test]
    fn model_families_match_only_at_anchored_segment_boundaries() {
        // Legacy families keep matching dated and suffixed snapshots.
        for model in [
            "claude-3",
            "claude-3-5-sonnet-20241022",
            "claude-opus-4-20250514",
            "claude-sonnet-4-5-20250929",
            "Claude.Opus.4.5",
            "anthropic/claude-3-5-haiku",
        ] {
            assert!(
                !supports_adaptive_thinking(model),
                "{model} must stay a legacy (non-adaptive) family"
            );
        }
        // Crafted substring collisions no longer inherit family capabilities.
        for model in ["claude-33-opus", "claude-opus-4-10", "claude-3x"] {
            assert!(
                supports_adaptive_thinking(model),
                "{model} must not collide with a legacy family"
            );
        }
        // A dated suffix extends a year segment only by an exact four-digit
        // `MMDD`, so neither a shorter nor a longer suffix collides with the
        // legacy `claude-opus-4-2025` family.
        for model in ["claude-opus-4-20250", "claude-opus-4-202505140"] {
            assert!(
                supports_adaptive_thinking(model),
                "{model} must not collide with a YYYYMMDD snapshot family"
            );
        }
        // The exact YYYYMMDD form still matches its year family.
        assert!(!supports_adaptive_thinking("claude-opus-4-20250514"));
        // Non-claude ids never classify as claude regardless of substrings.
        for model in ["acme-claude-3-5", "superclaude-9"] {
            assert!(!supports_adaptive_thinking(model), "{model}");
        }
        // Adaptive-era models keep their capabilities.
        for model in ["claude-opus-5-6", "claude-fable", "claude-mythos"] {
            assert!(supports_adaptive_thinking(model), "{model}");
        }

        // xhigh exclusion matches exactly the 4-6 families.
        assert!(!supports_xhigh_effort("claude-opus-4-6"));
        assert!(!supports_xhigh_effort("claude-sonnet-4-6-20260101"));
        assert!(supports_xhigh_effort("claude-opus-4-60"));

        // between_tools and thinking-disable behavior anchor the same way.
        assert!(uses_between_tools_off("claude-sonnet-5-5"));
        assert!(!uses_between_tools_off("claude-sonnet-5-50"));
        assert!(!accepts_thinking_disable("claude-opus-5-6"));
        assert!(!accepts_thinking_disable("claude-opus-5-5-20260101"));
        assert!(accepts_thinking_disable("claude-opus-5-55"));
        assert!(accepts_thinking_disable("claude-opus-5-7"));

        // Sampling-parameter gating still covers every legacy and 4.x family.
        for model in [
            "claude-3-5-sonnet-latest",
            "claude-haiku-4-5",
            "claude-opus-4-20250514",
        ] {
            assert!(!forbids_sampling_params(model), "{model}");
        }
        for model in ["claude-opus-5-6", "claude-sonnet-5-5"] {
            assert!(forbids_sampling_params(model), "{model}");
        }
        assert!(!forbids_sampling_params("acme-claude-3"));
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
            (ToolChoice::Auto, json!({"type": "auto"})),
            (ToolChoice::None, json!({"type": "none"})),
            (ToolChoice::Required, json!({"type": "any"})),
            (
                ToolChoice::Tool {
                    name: "lookup".to_owned(),
                },
                json!({"type": "tool", "name": "lookup"}),
            ),
        ];
        for (choice, expected) in cases {
            req.tool_choice = Some(choice);
            let body = request_body(&req).unwrap();
            assert_eq!(body["tool_choice"], expected);
        }

        req.tools.clear();
        req.tool_choice = Some(ToolChoice::Required);
        let body = request_body(&req).unwrap();
        assert!(body.get("tool_choice").is_none());
    }

    #[test]
    fn request_body_rejects_forced_tool_choice_with_extended_thinking() {
        let mut req = request(false);
        req.max_tokens = Some(4_096);
        req.thinking_budget = Some(1_024);
        for forced in [
            ToolChoice::Required,
            ToolChoice::Tool {
                name: "lookup".to_owned(),
            },
        ] {
            req.tool_choice = Some(forced);
            let error = request_body(&req).unwrap_err();
            assert!(
                matches!(error, ProviderError::Http(ref message) if message.contains("tool_choice")),
                "{error}"
            );
        }
        for allowed in [ToolChoice::Auto, ToolChoice::None] {
            req.tool_choice = Some(allowed);
            assert!(request_body(&req).is_ok());
        }
        req.thinking_budget = Some(0);
        req.tool_choice = Some(ToolChoice::Required);
        assert!(request_body(&req).is_ok());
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

        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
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
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);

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
        assert_eq!(keys[0], FIRST_KEY);
        assert_eq!(keys[1], SECOND_KEY);
        assert_eq!(keys[2], SECOND_KEY);
    }

    #[tokio::test]
    async fn forbidden_static_credential_rotates_without_poisoning_the_pool() {
        const FIRST_KEY: &str = "key-1";
        const SECOND_KEY: &str = "key-2";

        let (server, base_url) =
            mock_pool(vec![StatusCode::FORBIDDEN, StatusCode::OK, StatusCode::OK]).await;
        let provider = pool_provider(&base_url, &[FIRST_KEY, SECOND_KEY]);

        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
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
        assert_eq!(keys[0], FIRST_KEY);
        assert_eq!(keys[1], SECOND_KEY);
        assert_eq!(keys[2], FIRST_KEY);
    }

    #[tokio::test]
    async fn forbidden_errors_do_not_leak_pooled_credentials() {
        const FIRST_KEY: &str = "key-1";
        const SECOND_KEY: &str = "key-2";

        let (server, base_url) =
            mock_pool(vec![StatusCode::FORBIDDEN, StatusCode::FORBIDDEN]).await;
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
        let path = directory.path().join("anthropic-key");
        std::fs::write(&path, "key-1").unwrap();
        let (server, base_url) = mock_pool(vec![StatusCode::UNAUTHORIZED]).await;
        let provider = pool_provider(&base_url, &["key-1"]).with_credential_reload(Arc::new(
            FileCredentialReload::new(&path, "ANTHROPIC_API_KEY").unwrap(),
        ));

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(provider.pool.summary().dead, 0);
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn serving_rotation_cooldown_and_death_do_not_pin_a_rejected_key_forever() {
        let rotation = ServingRotation::default();
        rotation.remember("rotated-key");
        let now = Instant::now();
        rotation.mark_rejected("rotated-key", Some(Duration::from_secs(60)));
        assert!(rotation.take_usable_at(now, &[]).is_none());
        assert!(!rotation.has_usable(&[]));
        assert!(
            rotation
                .take_usable_at(now + Duration::from_secs(61), &[])
                .is_some()
        );

        rotation.mark_rejected("other-key", None);
        assert!(
            rotation
                .take_usable_at(now + Duration::from_secs(62), &[])
                .is_some()
        );
        rotation.mark_rejected("rotated-key", None);
        assert!(
            rotation
                .take_usable_at(now + Duration::from_secs(63), &[])
                .is_none()
        );
    }

    #[tokio::test]
    async fn select_credential_skips_an_excluded_rotated_credential() {
        let excluded_key = ["sk", "-ant-test-", "excluded-123"].concat();
        let fallback_key = ["sk", "-ant-test-", "fallback-456"].concat();
        let provider = pool_provider(
            "http://127.0.0.1:9/v1",
            &[excluded_key.as_str(), fallback_key.as_str()],
        );
        let mut rotated_credential = Some(Zeroizing::new(excluded_key.clone()));
        let mut slept_for_429_cooldown = false;

        let selected = provider
            .select_credential(
                &mut rotated_credential,
                &mut slept_for_429_cooldown,
                Duration::ZERO,
                &[excluded_key.as_str()],
                None,
            )
            .await
            .unwrap();

        assert_eq!(
            selected.as_ref().map(|key| key.as_str()),
            Some(fallback_key.as_str())
        );
        assert!(rotated_credential.is_none());
    }

    #[tokio::test]
    async fn select_credential_does_not_wait_for_an_excluded_cooldown() {
        let cooling_key = ["sk", "-ant-test-", "cooling-123"].concat();
        let other_key = ["sk", "-ant-test-", "other-456"].concat();
        let provider = pool_provider(
            "http://127.0.0.1:9/v1",
            &[cooling_key.as_str(), other_key.as_str()],
        );
        provider
            .pool
            .mark_rate_limited(&cooling_key, Duration::from_secs(30));
        let mut rotated_credential = None;
        let mut slept_for_429_cooldown = true;

        let result = tokio::time::timeout(
            Duration::from_millis(250),
            provider.select_credential(
                &mut rotated_credential,
                &mut slept_for_429_cooldown,
                Duration::from_secs(60),
                &[cooling_key.as_str(), other_key.as_str()],
                None,
            ),
        )
        .await
        .expect("an excluded cooldown must not be awaited")
        .unwrap_err();

        assert!(
            matches!(&result, ProviderError::RateLimited { .. }),
            "{result}"
        );
        assert!(!slept_for_429_cooldown);
    }

    #[tokio::test]
    async fn successful_401_reload_rate_limits_rejected_pooled_key() {
        let rejected_key = ["sk", "-ant-test-", "rejected-123"].concat();
        let fresh_key = concat!("sk", "-ant-test-", "fresh-456");
        let (server, base_url) = mock_pool(vec![StatusCode::UNAUTHORIZED, StatusCode::OK]).await;
        let provider = pool_provider(&base_url, &[rejected_key.as_str()])
            .with_credential_reload(Arc::new(StaticCredentialReload { key: fresh_key }));

        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(crate::pool::CredentialState::Exhausted)
        );
        assert_eq!(provider.pool.dead_count(), 0);

        let keys = server.keys.lock().unwrap();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0], rejected_key);
        assert_eq!(keys[1], fresh_key);
    }

    #[tokio::test]
    async fn failed_401_reload_credential_is_not_retried() {
        let first_key = ["sk", "-ant-test-", "first-123"].concat();
        let second_key = ["sk", "-ant-test-", "second-456"].concat();
        let (server, base_url) =
            mock_pool(vec![StatusCode::UNAUTHORIZED, StatusCode::UNAUTHORIZED]).await;
        let provider = pool_provider(&base_url, &[first_key.as_str(), second_key.as_str()])
            .with_credential_reload(Arc::new(ScriptedCredentialReload {
                keys: Mutex::new(vec![second_key.clone(), first_key.clone()].into()),
            }));

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0], first_key);
        assert_eq!(keys[1], second_key);
    }

    #[tokio::test]
    async fn reloadable_pool_rotates_to_sibling_after_401_without_fresh_key() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("anthropic-key");
        let first_key = ["sk", "-ant-test-", "first-rotation-123"].concat();
        let second_key = ["sk", "-ant-test-", "second-rotation-456"].concat();
        std::fs::write(&path, first_key.as_bytes()).unwrap();
        let (server, base_url) = mock_pool(vec![StatusCode::UNAUTHORIZED, StatusCode::OK]).await;
        let provider = pool_provider(&base_url, &[first_key.as_str(), second_key.as_str()])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&path, "ANTHROPIC_API_KEY").unwrap(),
            ));

        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        assert_eq!(provider.pool.summary().dead, 0);

        let keys = server.keys.lock().unwrap();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0], first_key);
        assert_eq!(keys[1], second_key);
    }

    async fn parse_sse_events(
        events: &[Value],
        sender: Option<ChunkSender>,
    ) -> Result<ChatResponse, ProviderError> {
        let mut body = String::new();
        for event in events {
            body.push_str("data: ");
            body.push_str(&event.to_string());
            body.push_str("\n\n");
        }
        let response = test_response(futures_util::stream::iter([Ok::<
            Vec<u8>,
            std::convert::Infallible,
        >(body.into_bytes())]));
        let timing = ApiAttemptTiming::new("anthropic", "test-model", true);
        parse_stream_with_limits(
            "test-model",
            response,
            sender,
            None,
            &timing,
            Duration::from_secs(5),
            200,
        )
        .await
    }

    fn block_start(index: u64, content_block: Value) -> Value {
        let mut event = json!({"type": "content_block_start", "index": index});
        event["content_block"] = content_block;
        event
    }

    fn block_delta(delta: Value, index: Option<u64>) -> Value {
        let mut event = json!({"type": "content_block_delta"});
        event["delta"] = delta;
        if let Some(index) = index {
            event["index"] = json!(index);
        }
        event
    }

    #[tokio::test]
    async fn stream_preserves_tool_use_and_max_tokens_finish_reasons() {
        for stop_reason in ["tool_use", "max_tokens"] {
            let events = [
                json!({"type": "message_start", "message": {"model": "claude-stream-model", "usage": {"input_tokens": 4}}}),
                json!({"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 3}}),
                json!({"type": "message_stop"}),
            ];
            let (tx, mut rx) = tokio::sync::mpsc::channel(4);
            let response = parse_sse_events(&events, Some(tx)).await.unwrap();
            assert_eq!(response.finish_reason, stop_reason);
            assert_eq!(response.model, "claude-stream-model");
            let mut done = None;
            while let Ok(chunk) = rx.try_recv() {
                if let StreamChunk::Done { finish_reason } = chunk {
                    done = Some(finish_reason);
                }
            }
            assert_eq!(done.as_deref(), Some(stop_reason));
        }
    }

    #[tokio::test]
    async fn stream_reports_cumulative_usage_before_any_later_read() {
        let events = [
            json!({"type": "message_start", "message": {"model": "claude-usage", "usage": {"input_tokens": 9}}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}}),
            json!({"type": "message_stop"}),
        ];
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let response = parse_sse_events(&events, Some(tx)).await.unwrap();
        assert_eq!(response.usage.input_tokens, 9);
        assert_eq!(response.usage.output_tokens, 5);
        let mut seen = Vec::new();
        while let Ok(chunk) = rx.try_recv() {
            if let StreamChunk::Usage(usage) = chunk {
                seen.push((usage.input_tokens, usage.output_tokens));
            }
        }
        // The report is handed over as soon as it is parsed, cumulatively.
        assert_eq!(seen, vec![(9, 0), (9, 5)]);
    }

    #[tokio::test]
    async fn interrupted_stream_still_reports_its_metered_usage() {
        // The stream is cut before any terminal event; the metered report that
        // did arrive must still reach the caller instead of vanishing.
        let events = [json!({
            "type": "message_start",
            "message": {"model": "claude-cut", "usage": {"input_tokens": 21, "output_tokens": 2}}
        })];
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let error = parse_sse_events(&events, Some(tx)).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Protocol(_)), "{error}");
        let mut reported = Vec::new();
        while let Ok(chunk) = rx.try_recv() {
            if let StreamChunk::Usage(usage) = chunk {
                reported.push((usage.input_tokens, usage.output_tokens));
            }
        }
        assert_eq!(reported, vec![(21, 2)]);
    }

    #[tokio::test]
    async fn unmetered_stream_failure_reports_no_usage() {
        let events = [json!({
            "type": "message_start",
            "message": {"model": "claude-empty", "usage": {}}
        })];
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let error = parse_sse_events(&events, Some(tx)).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Protocol(_)), "{error}");
        while let Ok(chunk) = rx.try_recv() {
            assert!(
                !matches!(chunk, StreamChunk::Usage(_)),
                "an unmetered stream must not report usage"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_duplicate_content_block_start_index() {
        let start = json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}});
        let duplicate = json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_2", "name": "run", "input": {}}});
        let error = parse_sse_events(&[start, duplicate, json!({"type": "message_stop"})], None)
            .await
            .unwrap_err();
        assert!(matches!(&error, ProviderError::Protocol(_)), "{error}");
    }

    #[tokio::test]
    async fn stream_rejects_orphan_and_misplaced_input_json_deltas() {
        let tool_start = |input: Value| json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": input}});
        let delta = |index: Option<u64>| {
            let mut event = json!({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{}"}});
            if let Some(index) = index {
                event["index"] = json!(index);
            }
            event
        };
        let stop = json!({"type": "message_stop"});
        let cases = [
            ("unopened", vec![delta(Some(0)), stop.clone()]),
            (
                "missing start index",
                vec![
                    json!({"type": "content_block_start", "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}}),
                    stop.clone(),
                ],
            ),
            (
                "missing delta index",
                vec![tool_start(json!({})), delta(None), stop.clone()],
            ),
            (
                "non-tool block",
                vec![
                    json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    delta(Some(0)),
                    stop.clone(),
                ],
            ),
            (
                "initial input",
                vec![tool_start(json!({"q": "rust"})), delta(Some(0)), stop],
            ),
        ];
        for (label, events) in cases {
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(_)),
                "{label}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_truncated_and_non_object_tool_arguments() {
        for (fragment, needle) in [
            ("{\"cmd\":", "invalid tool_use JSON"),
            ("[1, 2]", "JSON object"),
            ("\"text\"", "JSON object"),
        ] {
            let events = [
                json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "run", "input": {}}}),
                json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": fragment}}),
                json!({"type": "content_block_stop", "index": 0}),
                json!({"type": "message_stop"}),
            ];
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains(needle)),
                "{fragment}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_orphan_and_indexless_deltas() {
        let stop = json!({"type": "message_stop"});
        let cases = [
            (
                "orphan text_delta",
                vec![
                    block_delta(json!({"type": "text_delta", "text": "orphan"}), Some(7)),
                    stop.clone(),
                ],
                "content block delta for unopened block 7",
            ),
            (
                "orphan thinking_delta",
                vec![
                    block_delta(
                        json!({"type": "thinking_delta", "thinking": "orphan"}),
                        Some(5),
                    ),
                    stop.clone(),
                ],
                "content block delta for unopened block 5",
            ),
            (
                "orphan signature_delta",
                vec![
                    block_delta(
                        json!({"type": "signature_delta", "signature": "orphan"}),
                        Some(6),
                    ),
                    stop.clone(),
                ],
                "content block delta for unopened block 6",
            ),
            (
                "indexless text_delta",
                vec![
                    block_start(0, json!({"type": "text", "text": ""})),
                    block_delta(json!({"type": "text_delta", "text": "missing"}), None),
                    stop.clone(),
                ],
                "event missing numeric content block index",
            ),
            (
                "indexless thinking_delta",
                vec![
                    block_start(0, json!({"type": "thinking", "thinking": ""})),
                    block_delta(
                        json!({"type": "thinking_delta", "thinking": "missing"}),
                        None,
                    ),
                    stop.clone(),
                ],
                "event missing numeric content block index",
            ),
            (
                "indexless signature_delta",
                vec![
                    block_start(0, json!({"type": "thinking", "thinking": ""})),
                    block_delta(
                        json!({"type": "signature_delta", "signature": "missing"}),
                        None,
                    ),
                    stop,
                ],
                "event missing numeric content block index",
            ),
        ];
        for (label, events, needle) in cases {
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains(needle)),
                "{label}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_mismatched_delta_block_kinds() {
        let stop = json!({"type": "message_stop"});
        let text_start = || block_start(0, json!({"type": "text", "text": ""}));
        let tool_start = || {
            block_start(
                0,
                json!({"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}),
            )
        };
        let cases = [
            (
                "text_delta on tool_use block",
                vec![
                    tool_start(),
                    block_delta(json!({"type": "text_delta", "text": "bad"}), Some(0)),
                    stop.clone(),
                ],
            ),
            (
                "thinking_delta on text block",
                vec![
                    text_start(),
                    block_delta(
                        json!({"type": "thinking_delta", "thinking": "bad"}),
                        Some(0),
                    ),
                    stop.clone(),
                ],
            ),
            (
                "signature_delta on text block",
                vec![
                    text_start(),
                    block_delta(
                        json!({"type": "signature_delta", "signature": "bad"}),
                        Some(0),
                    ),
                    stop.clone(),
                ],
            ),
            (
                "input_json_delta on text block",
                vec![
                    text_start(),
                    block_delta(
                        json!({"type": "input_json_delta", "partial_json": "{}"}),
                        Some(0),
                    ),
                    stop,
                ],
            ),
        ];
        for (label, events) in cases {
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains("mismatched block 0")),
                "{label}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_deltas_after_block_stop() {
        let stop = json!({"type": "message_stop"});
        let close = json!({"type": "content_block_stop", "index": 0});
        let text_start = || block_start(0, json!({"type": "text", "text": ""}));
        let thinking_start = || block_start(0, json!({"type": "thinking", "thinking": ""}));
        let cases = [
            (
                "text_delta after stop",
                vec![
                    text_start(),
                    close.clone(),
                    block_delta(json!({"type": "text_delta", "text": "late"}), Some(0)),
                    stop.clone(),
                ],
            ),
            (
                "thinking_delta after stop",
                vec![
                    thinking_start(),
                    close.clone(),
                    block_delta(
                        json!({"type": "thinking_delta", "thinking": "late"}),
                        Some(0),
                    ),
                    stop.clone(),
                ],
            ),
            (
                "signature_delta after stop",
                vec![
                    thinking_start(),
                    close,
                    block_delta(
                        json!({"type": "signature_delta", "signature": "late"}),
                        Some(0),
                    ),
                    stop,
                ],
            ),
        ];
        for (label, events) in cases {
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains("closed block 0")),
                "{label}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_unclosed_blocks_at_completion() {
        let cases = [
            (
                "unclosed text block",
                vec![
                    block_start(0, json!({"type": "text", "text": ""})),
                    json!({"type": "message_stop"}),
                ],
                "content block 0 was not closed before stream completion",
            ),
            (
                "unclosed tool block after closed text block",
                vec![
                    block_start(0, json!({"type": "text", "text": ""})),
                    json!({"type": "content_block_stop", "index": 0}),
                    block_start(
                        1,
                        json!({"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}),
                    ),
                    json!({"type": "message_stop"}),
                ],
                "content block 1 was not closed before stream completion",
            ),
        ];
        for (label, events, needle) in cases {
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains(needle)),
                "{label}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_accepts_signature_delta_without_promoting_signed_thinking() {
        let events = [
            block_start(0, json!({"type": "thinking", "thinking": ""})),
            block_delta(
                json!({"type": "thinking_delta", "thinking": "plan"}),
                Some(0),
            ),
            block_delta(
                json!({"type": "signature_delta", "signature": "sig"}),
                Some(0),
            ),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "message_stop"}),
        ];
        let response = parse_sse_events(&events, None).await.unwrap();
        assert_eq!(response.message.reasoning, None);
        assert_eq!(response.message.content, "");
    }

    #[derive(Clone)]
    struct Long429State {
        replies: Arc<Mutex<VecDeque<StatusCode>>>,
        keys: Arc<Mutex<Vec<String>>>,
    }

    async fn long_429_handler(
        State(state): State<Long429State>,
        headers: HeaderMap,
    ) -> impl IntoResponse {
        let key = headers
            .get("x-api-key")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        state.keys.lock().unwrap().push(key.to_owned());
        let mut replies = state.replies.lock().unwrap();
        let status = replies
            .pop_front()
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (status, [("retry-after", "600")], MESSAGE_BODY)
    }

    async fn spawn_long_429_server(replies: Vec<StatusCode>) -> (Arc<Mutex<Vec<String>>>, String) {
        let keys: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let state = Long429State {
            replies: Arc::new(Mutex::new(replies.into())),
            keys: Arc::clone(&keys),
        };
        let app = Router::new()
            .route("/v1/messages", post(long_429_handler))
            .with_state(state);
        (keys, spawn_server(app).await)
    }

    #[tokio::test]
    async fn long_first_429_rotates_immediately_or_fails_closed_without_backoff() {
        let retry = RetryConfig {
            max_retries: 1,
            base_delay_ms: 30_000,
            max_delay_ms: 30_000,
        };
        let (keys, base_url) =
            spawn_long_429_server(vec![StatusCode::TOO_MANY_REQUESTS, StatusCode::OK]).await;
        let pool = CredentialPool::new(vec![
            Zeroizing::new("first-key".to_owned()),
            Zeroizing::new("second-key".to_owned()),
        ]);
        let provider = AnthropicProvider::new(&base_url, true, pool, retry).unwrap();
        let response = tokio::time::timeout(Duration::from_secs(1), chat(&provider))
            .await
            .expect("rotation must skip backoff sleep")
            .unwrap();
        assert_eq!(response.message.content, "ok");
        {
            let seen = keys.lock().unwrap();
            assert_eq!(seen.len(), 2);
            assert_eq!(seen[0], "first-key");
            assert_eq!(seen[1], "second-key");
        }

        let (keys, base_url) =
            spawn_long_429_server(vec![StatusCode::TOO_MANY_REQUESTS, StatusCode::OK]).await;
        let pool = CredentialPool::new(vec![Zeroizing::new("only-key".to_owned())]);
        let provider = AnthropicProvider::new(&base_url, true, pool, retry).unwrap();
        let error = tokio::time::timeout(Duration::from_secs(1), chat(&provider))
            .await
            .expect("single-key long 429 must fail without backoff sleep")
            .unwrap_err();
        assert!(
            matches!(&error, ProviderError::RateLimited { .. }),
            "{error}"
        );
        let seen = keys.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0], "only-key");
    }

    #[test]
    fn retry_delay_respects_429_and_529_retry_after_within_the_live_cap() {
        let provider = provider("http://127.0.0.1:9/v1");
        let req = request(false);
        let too_many = StatusCode::TOO_MANY_REQUESTS;
        let overloaded = StatusCode::from_u16(529).unwrap();
        let backoff = Duration::from_millis(1);

        // Advertised resets are honored but clamped to the live retry wait cap.
        assert_eq!(
            provider.retry_delay(&req, too_many, None, "", Some(Duration::from_secs(30)), 0),
            Duration::from_secs(30)
        );
        assert_eq!(
            provider.retry_delay(&req, overloaded, None, "", Some(Duration::from_secs(90)), 3),
            LIVE_RETRY_WAIT_CAP
        );
        // Shorter resets keep at least the configured backoff floor.
        assert_eq!(
            provider.retry_delay(
                &req,
                too_many,
                None,
                "",
                Some(Duration::from_millis(500)),
                0
            ),
            Duration::from_millis(500)
        );
        // Other statuses and missing headers keep the configured backoff.
        for status in [
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::BAD_REQUEST,
            too_many,
        ] {
            assert_eq!(
                provider.retry_delay(&req, status, None, "", None, 0),
                backoff,
                "{status}"
            );
        }
        assert_eq!(
            provider.retry_delay(
                &req,
                StatusCode::INTERNAL_SERVER_ERROR,
                None,
                "",
                Some(Duration::from_secs(30)),
                0
            ),
            backoff
        );
    }

    #[test]
    fn retry_delay_caps_an_oversized_configured_backoff_at_the_live_cap() {
        // A configured 120s backoff must not stretch a single in-call wait past
        // the live retry cap, with or without an advertised reset.
        let provider = AnthropicProvider::new(
            "http://127.0.0.1:9/v1",
            true,
            CredentialPool::new(Vec::new()),
            RetryConfig {
                max_retries: 4,
                base_delay_ms: 120_000,
                max_delay_ms: 120_000,
            },
        )
        .unwrap();
        let req = request(false);
        let too_many = StatusCode::TOO_MANY_REQUESTS;
        let overloaded = StatusCode::from_u16(529).unwrap();

        assert_eq!(
            provider.retry_delay(&req, too_many, None, "", None, 0),
            LIVE_RETRY_WAIT_CAP
        );
        // The 120s backoff floor and a 90s advertised reset are both capped, so
        // the final effective wait is the cap rather than 120s.
        for status in [too_many, overloaded] {
            assert_eq!(
                provider.retry_delay(&req, status, None, "", Some(Duration::from_secs(90)), 0),
                LIVE_RETRY_WAIT_CAP,
                "{status}"
            );
        }
        // A reset below the cap still cannot lift the capped backoff floor.
        assert_eq!(
            provider.retry_delay(&req, too_many, None, "", Some(Duration::from_secs(1)), 0),
            LIVE_RETRY_WAIT_CAP
        );
    }

    #[test]
    fn throttled_cooldown_near_the_retry_window_boundary_keeps_the_full_live_cap() {
        let provider = provider("http://127.0.0.1:9/v1");
        let req = request(false);
        // A 429 advertising a 60s reset lands with one second left in the
        // per-call retry window.
        let live_delay = provider.retry_delay(
            &req,
            StatusCode::TOO_MANY_REQUESTS,
            None,
            "",
            Some(Duration::from_secs(60)),
            0,
        );
        assert_eq!(live_delay, LIVE_RETRY_WAIT_CAP);
        let elapsed = MAX_LIVE_RETRY_WINDOW.saturating_sub(Duration::from_secs(1));
        let LiveRetryPlan {
            pool_cooldown,
            sleep_delay,
        } = live_retry_plan(live_delay, elapsed).expect("a second of the retry window remains");
        // Only the in-call sleep is truncated by the remaining window.
        assert_eq!(sleep_delay, Duration::from_secs(1));
        assert_eq!(
            pool_cooldown, LIVE_RETRY_WAIT_CAP,
            "the pool cooldown must keep the full live-capped delay"
        );

        // The pool therefore records the full cooldown instead of one second.
        let pool = CredentialPool::new(vec![Zeroizing::new("boundary-key".to_owned())]);
        pool.mark_rate_limited("boundary-key", pool_cooldown);
        let recorded = pool
            .next_cooldown_remaining(provider.endpoint.as_str())
            .expect("the throttled credential must stay cooling down");
        assert!(
            recorded >= LIVE_RETRY_WAIT_CAP.saturating_sub(Duration::from_secs(1)),
            "pool cooldown was truncated to {recorded:?}"
        );

        // An exhausted window stops retrying instead of sleeping for zero.
        assert!(live_retry_plan(live_delay, MAX_LIVE_RETRY_WINDOW).is_none());
    }

    #[tokio::test]
    async fn chat_inner_enforces_the_hard_live_retry_budget() {
        let (server, base_url) = mock_pool(Vec::new()).await;
        let provider = AnthropicProvider::new(
            &base_url,
            true,
            CredentialPool::new(vec![Zeroizing::new("budget-key".to_owned())]),
            RetryConfig {
                max_retries: 1_000,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();
        let error = tokio::time::timeout(Duration::from_secs(30), chat(&provider))
            .await
            .expect("hard retry budget must bound the call")
            .unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(message) if message.contains("HTTP 500")),
            "{error}"
        );
        assert_eq!(
            server.requests.load(Ordering::SeqCst),
            MAX_LIVE_RETRY_ATTEMPTS + 1,
            "the configured retry budget must be hard-capped"
        );
    }

    #[tokio::test]
    async fn retries_reuse_the_pinned_endpoint_client() {
        let (server, base_url) =
            mock_pool(vec![StatusCode::INTERNAL_SERVER_ERROR, StatusCode::OK]).await;
        let provider = AnthropicProvider::new(
            &base_url,
            true,
            CredentialPool::new(vec![Zeroizing::new("pin-key".to_owned())]),
            RetryConfig {
                max_retries: 2,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();
        let response = tokio::time::timeout(Duration::from_secs(5), chat(&provider))
            .await
            .expect("retry must reuse the pinned endpoint")
            .unwrap();
        assert_eq!(response.message.content, "ok");
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
    }

    #[derive(Debug)]
    struct StaticCredentialReload {
        key: &'static str,
    }

    #[async_trait::async_trait]
    impl CredentialReload for StaticCredentialReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Ok(Some(Zeroizing::new(self.key.to_owned())))
        }
    }

    #[derive(Debug)]
    struct ScriptedCredentialReload {
        keys: Mutex<VecDeque<String>>,
    }

    #[async_trait::async_trait]
    impl CredentialReload for ScriptedCredentialReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Ok(self.keys.lock().unwrap().pop_front().map(Zeroizing::new))
        }
    }

    #[tokio::test]
    async fn credential_reload_blocks_plaintext_non_loopback_even_with_an_empty_pool() {
        let provider = provider("http://anthropic.invalid/v1")
            .with_credential_reload(Arc::new(StaticCredentialReload { key: "rotated-key" }));
        let error = tokio::time::timeout(Duration::from_secs(5), chat(&provider))
            .await
            .expect("the plaintext gate must refuse before any DNS lookup")
            .unwrap_err();
        assert!(
            matches!(&error, ProviderError::Ssrf(message) if message.contains("plaintext")),
            "{error}"
        );
    }

    #[test]
    fn new_builds_messages_endpoint_with_path_segments_and_rejects_query_or_fragment() {
        for (base, expected) in [
            (
                "https://api.example.com/v1/",
                "https://api.example.com/v1/messages",
            ),
            (
                "https://api.example.com/v1/messages/",
                "https://api.example.com/v1/messages",
            ),
            (
                "https://api.example.com",
                "https://api.example.com/messages",
            ),
        ] {
            assert_eq!(provider(base).endpoint(), expected);
        }
        for bad in [
            "https://api.example.com/v1?token=leak",
            "https://api.example.com/v1#frag",
        ] {
            let error = AnthropicProvider::new(
                bad,
                true,
                CredentialPool::new(Vec::new()),
                RetryConfig::default(),
            )
            .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{bad}: {error}"
            );
            assert!(!error.to_string().contains("leak"), "{bad}: {error}");
        }
    }

    #[test]
    fn unsigned_thinking_is_separated_before_history_normalization() {
        let response = json!({
            "model": "test-model",
            "content": [
                {"type": "thinking", "thinking": "private plan"},
                {"type": "text", "text": "answer"}
            ],
            "stop_reason": "end_turn"
        });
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
    fn redacted_and_signed_thinking_blocks_are_vetoed_not_plain_reasoning() {
        let response = json!({
            "model": "test-model",
            "content": [
                {"type": "thinking", "thinking": "visible plan"},
                {"type": "redacted_thinking", "data": "opaque-data"},
                {"type": "redacted_thinking", "thinking": "fallback-thinking"},
                {"type": "text", "text": "answer"}
            ],
            "stop_reason": "end_turn"
        });
        let parsed = parse_response_metadata("test-model", &response).unwrap();
        assert_eq!(parsed.response.message.reasoning, None);
        assert_eq!(parsed.response.message.content, "answer");
        assert!(parsed.metadata.typed_reasoning());
        assert!(parsed.metadata.signed_thinking());
        assert!(parsed.metadata.reasoning_promotion_veto());
    }

    #[tokio::test]
    async fn llm_http_response_scrubs_opaque_active_credential_echoed_in_safe_headers() {
        const OPAQUE_ACTIVE_CREDENTIAL: &str = concat!("opaque", "-live-", "cred", "-", "9911");
        let app = Router::new().route(
            "/v1/messages",
            post(|| async move {
                let mut response = (
                    StatusCode::OK,
                    [("content-type", "application/json")],
                    MESSAGE_BODY,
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
        let provider = AnthropicProvider::new(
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
            if event.provider == "anthropic" {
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

    // ---- credential presentation and serving-pool rotation ----------------

    /// The authentication headers one request presented.
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    struct PresentedAuth {
        api_key: Option<String>,
        authorization: Option<String>,
        beta: Option<String>,
    }

    #[derive(Clone)]
    struct AuthCapture {
        replies: Arc<Mutex<VecDeque<StatusCode>>>,
        seen: Arc<Mutex<Vec<PresentedAuth>>>,
    }

    async fn auth_handler(
        State(capture): State<AuthCapture>,
        headers: HeaderMap,
    ) -> impl IntoResponse {
        let header = |name: &str| {
            headers
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        };
        capture.seen.lock().unwrap().push(PresentedAuth {
            api_key: header("x-api-key"),
            authorization: header("authorization"),
            beta: header("anthropic-beta"),
        });
        let status = capture
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let body = if status == StatusCode::OK {
            MESSAGE_BODY.to_owned()
        } else {
            "rejected".to_owned()
        };
        (status, [("content-type", "application/json")], body)
    }

    async fn auth_mock(replies: Vec<StatusCode>) -> (AuthCapture, String) {
        let capture = AuthCapture {
            replies: Arc::new(Mutex::new(replies.into())),
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/v1/messages", post(auth_handler))
            .with_state(capture.clone());
        (capture, spawn_server(app).await)
    }

    /// F3: an OAuth grant authenticates as a bearer, an API key as `x-api-key`.
    #[tokio::test]
    async fn oauth_credentials_use_authorization_bearer_and_api_keys_use_x_api_key() {
        let oauth = concat!("sk", "-ant-oat01-", "OAuthBearerTokenValue123");
        let console_key = concat!("sk", "-ant-api03-", "ConsoleApiKeyValue123");
        for (credential, oauth_grant) in [(oauth, true), (console_key, false), ("plain-key", false)]
        {
            let (capture, base_url) = auth_mock(vec![StatusCode::OK]).await;
            let provider = pool_provider(&base_url, &[credential]);
            let response = chat(&provider).await.unwrap();
            assert_eq!(response.message.content, "ok");
            let seen = capture.seen.lock().unwrap();
            let presented = seen.first().expect("one request");
            if oauth_grant {
                assert_eq!(
                    presented.authorization.as_deref(),
                    Some(format!("Bearer {credential}").as_str()),
                    "credential {credential} must ride as a bearer"
                );
                assert!(
                    presented.api_key.is_none(),
                    "credential {credential} must not ride as x-api-key"
                );
                let beta = presented.beta.as_deref().unwrap_or_default();
                assert!(beta.contains("oauth-2025-04-20"), "{beta}");
                assert!(beta.contains("claude-code-20250219"), "{beta}");
            } else {
                assert_eq!(presented.api_key.as_deref(), Some(credential));
                assert!(presented.authorization.is_none());
                assert!(presented.beta.is_none());
            }
        }
    }

    /// F3: an adopted login declared OAuth rides as a bearer even when its
    /// token shape alone would not classify it.
    #[tokio::test]
    async fn declared_oauth_provider_presents_every_credential_as_bearer() {
        let (capture, base_url) = auth_mock(vec![StatusCode::OK]).await;
        let provider =
            pool_provider(&base_url, &["opaque-claude-code-token"]).with_oauth_bearer(true);
        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
        let seen = capture.seen.lock().unwrap();
        let presented = seen.first().expect("one request");
        assert_eq!(
            presented.authorization.as_deref(),
            Some("Bearer opaque-claude-code-token")
        );
        assert!(presented.api_key.is_none());
    }

    /// F12: a credential produced by a live 401 reload serves later turns.
    #[tokio::test]
    async fn rotated_credential_is_reused_by_the_next_turn() {
        let (capture, base_url) = auth_mock(vec![
            StatusCode::UNAUTHORIZED,
            StatusCode::OK,
            StatusCode::OK,
        ])
        .await;
        let provider = pool_provider(&base_url, &["key-1"]).with_credential_reload(Arc::new(
            StaticCredentialReload {
                key: "rotated-key-2",
            },
        ));

        let first = chat(&provider).await.unwrap();
        assert_eq!(first.message.content, "ok");
        // The second turn must not select the rejected credential again.
        let second = chat(&provider).await.unwrap();
        assert_eq!(second.message.content, "ok");

        let seen = capture.seen.lock().unwrap();
        assert_eq!(seen.len(), 3, "{seen:?}");
        assert_eq!(seen[0].api_key.as_deref(), Some("key-1"));
        assert_eq!(seen[1].api_key.as_deref(), Some("rotated-key-2"));
        assert_eq!(seen[2].api_key.as_deref(), Some("rotated-key-2"));
        assert_eq!(
            provider
                .serving_rotation
                .take_usable(&[])
                .as_ref()
                .map(|key| key.as_str()),
            Some("rotated-key-2")
        );
    }

    /// F9: the structured Claude Code refresh refusal produced by
    /// `ClaudeCodeCredentialReload` must survive `reload_rotated_credential`
    /// and the production HTTP 401 retry path instead of collapsing into the
    /// generic 401 the server returned.
    #[tokio::test]
    async fn claude_code_refresh_refusal_reaches_the_caller_through_the_401_path() {
        use crate::claude_code_auth::{
            AnthropicOAuthError, AnthropicTokenEndpointResponse, ClaudeCodeAuth,
            ClaudeCodeCommitError, ClaudeCodeCredentialReload, ClaudeCodeCredentialStore,
            ClaudeCodeOwner, ClaudeCodeRefreshOps, ClaudeCodeRotatedGrant, ClaudeOauthRecord,
            KeychainItem, KeychainUnreadable,
        };

        /// A Keychain item that holds the borrowed grant but is too large for a
        /// `security -i` update, the production refusal this test propagates.
        struct OversizedKeychainStore {
            payload: Value,
        }

        impl ClaudeCodeCredentialStore for OversizedKeychainStore {
            fn find_keychain_item(&self) -> Result<Option<KeychainItem>, KeychainUnreadable> {
                Ok(KeychainItem::new("example", self.payload.clone()))
            }

            fn file_record(&self) -> Option<ClaudeOauthRecord> {
                None
            }

            fn is_rotation_consumed_uncommitted(&self, _secret: &str) -> bool {
                false
            }
        }

        /// The guard must refuse before either the POST or the commit.
        struct NeverPostOps;

        impl ClaudeCodeRefreshOps for NeverPostOps {
            fn post_refresh(
                &self,
                _refresh_token: &str,
            ) -> Result<AnthropicTokenEndpointResponse, AnthropicOAuthError> {
                Err(AnthropicOAuthError::new(
                    0,
                    "unexpected_post",
                    "the Keychain guard must refuse before the POST",
                ))
            }

            fn commit_rotation(
                &self,
                _grant: &ClaudeCodeRotatedGrant,
                _expected_refresh_token: &str,
                _expected_owner: Option<&ClaudeCodeOwner>,
            ) -> Result<(), ClaudeCodeCommitError> {
                Err(ClaudeCodeCommitError::new(
                    "a refused refresh must never commit",
                ))
            }
        }

        const NOW_MS: i64 = 1_700_000_000_000;
        let payload = json!({
            "claudeAiOauth": {
                "accessToken": "A0",
                "refreshToken": "R0",
                "expiresAt": 1,
                "accountUuid": "acct-A"
            },
            "mcpOAuth": {"example": {"padding": "x".repeat(4096)}}
        });
        let (server, base_url) = mock_pool(vec![StatusCode::UNAUTHORIZED]).await;
        let store = Arc::new(OversizedKeychainStore { payload });
        let ops = Arc::new(NeverPostOps);
        let auth = Arc::new(ClaudeCodeAuth::with_clock(
            Arc::clone(&store),
            Arc::clone(&ops),
            || NOW_MS,
        ));
        let provider = pool_provider(&base_url, &["key-1"])
            .with_credential_reload(Arc::new(ClaudeCodeCredentialReload::new(auth)));

        let error = provider
            .complete(&request(false), None)
            .await
            .expect_err("the Keychain refusal must reach the caller");
        let rendered = error.to_string();
        assert!(
            rendered.contains(crate::claude_code_auth::CLAUDE_CODE_REFRESH_BLOCKED_CODE),
            "{rendered}"
        );
        assert!(
            rendered.contains("Renew your login in Claude Code"),
            "{rendered}"
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn configured_anthropic_beta_adds_and_exact_lowercase_replaces() {
        let mut built_in = BTreeMap::new();
        let _ = built_in.insert(
            "anthropic-beta".to_owned(),
            format!("{CLAUDE_CODE_OAUTH_BETA},context-1m"),
        );
        let mut configured = BTreeMap::new();
        let _ = configured.insert(
            "Anthropic-Beta".to_owned(),
            "context-1m,files-api".to_owned(),
        );
        let merged = merge_anthropic_headers(&built_in, &configured);
        let expected = format!("{CLAUDE_CODE_OAUTH_BETA},context-1m,files-api");
        assert_eq!(
            merged.get("Anthropic-Beta").map(String::as_str),
            Some(expected.as_str())
        );

        let mut replacing = BTreeMap::new();
        let _ = replacing.insert("anthropic-beta".to_owned(), "only-beta".to_owned());
        let merged = merge_anthropic_headers(&built_in, &replacing);
        assert_eq!(
            merged.get("anthropic-beta").map(String::as_str),
            Some("only-beta")
        );
    }

    #[test]
    fn configured_x_api_key_replaces_the_anthropic_default() {
        let mut built_in = BTreeMap::new();
        let _ = built_in.insert("X-Api-Key".to_owned(), "sdk-key".to_owned());
        let _ = built_in.insert("User-Agent".to_owned(), "sdk-agent".to_owned());
        let mut configured = BTreeMap::new();
        let _ = configured.insert("x-api-key".to_owned(), "configured-key".to_owned());
        let _ = configured.insert("user-agent".to_owned(), "configured-agent".to_owned());
        let merged = merge_anthropic_headers(&built_in, &configured);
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
}
