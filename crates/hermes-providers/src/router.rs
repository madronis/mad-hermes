//! Provider construction and auxiliary-model routing.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use hermes_core::config::{FallbackProviderConfig, validate_fallbacks};
use hermes_core::{
    AuxiliaryRouteConfig, HermesConfig, HermesError, HermesResult, SecretScope, TokenUsage,
};
use hermes_security::Redactor;
use serde_json::Value;
use tokio::sync::{mpsc, watch};
use zeroize::Zeroizing;

use crate::anthropic::AnthropicProvider;
use crate::catalog::{ModelCatalog, ProviderPreset, find_provider_preset};
use crate::claude_code_auth::{adopt_system_claude_code_login, is_official_anthropic_origin};
use crate::credential_reload::CredentialReload;
use crate::failure::{ProviderFailureClass, is_nvidia_reasoning_rejection};
use crate::openai::OpenAiCompatibleProvider;
use crate::persistent_reasoning::{
    endpoint_refuses_reasoning, fallback_wire_effort, is_persistent_effort,
};
use crate::pool::{
    CredentialAuthType, CredentialPool, PooledCredential, RetryConfig, is_retryable_status,
};
use crate::responses::OpenAiResponsesProvider;
use crate::types::{
    ChatRequest, ChatResponse, ChunkSender, LlmProvider, ProviderCompletion, StreamChunk,
    StreamUsageLedger, has_stream_usage_counts,
};

const STREAM_FORWARD_CAPACITY: usize = 64;

/// Default duration for which a provider is skipped after a transient failure.
pub const DEFAULT_FALLBACK_COOLDOWN: Duration = Duration::from_secs(60);

/// One provider and optional model override in a [`FallbackProvider`] chain.
pub struct FallbackEntry {
    provider: Arc<dyn LlmProvider>,
    model: Option<String>,
    cooldown: Option<Duration>,
}

impl FallbackEntry {
    /// Construct a fallback route, retaining the request model when `model` is `None`.
    pub fn new(provider: Arc<dyn LlmProvider>, model: Option<String>) -> Self {
        Self {
            provider,
            model,
            cooldown: None,
        }
    }

    /// Override the chain-wide cooldown for this fallback route.
    #[must_use]
    pub fn with_cooldown(mut self, cooldown: Duration) -> Self {
        self.cooldown = Some(cooldown);
        self
    }
}

/// Short, one-way identity of a credential, or an empty string when it is unknown.
///
/// The digest is safe to use as a dedup or cooldown discriminator. The raw credential is never
/// returned, retained in this type, or logged. Keyless placeholders identify no account and return
/// the unknown identity so they preserve legacy behavior.
#[must_use]
pub fn credential_fingerprint(secret: &str) -> String {
    const KEYLESS: [&str; 5] = [
        "no-key-required",
        "no-key",
        "dummy-lm-api-key",
        "lm-studio",
        "ollama",
    ];
    let secret = secret.trim();
    if secret.is_empty() || KEYLESS.contains(&secret.to_ascii_lowercase().as_str()) {
        return String::new();
    }
    Redactor::sha256_hex(secret.as_bytes())
        .chars()
        .take(16)
        .collect()
}

/// Whether two known credential fingerprints name different accounts.
#[must_use]
pub fn different_accounts(left: &str, right: &str) -> bool {
    !left.is_empty() && !right.is_empty() && left != right
}

/// Credential-free deployment identity used for fallback dedup and skip decisions.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BackendIdentity {
    /// Canonical provider label.
    pub provider: String,
    /// Lowercase trimmed model id.
    pub model: String,
    /// Effective endpoint, without a trailing slash.
    pub base_url: String,
    /// One-way credential fingerprint, never a raw secret.
    pub credential: String,
}

impl BackendIdentity {
    /// Normalize one route. `credential` must already be a fingerprint, not a raw key.
    #[must_use]
    pub fn new(provider: &str, model: &str, base_url: &str, credential: String) -> Self {
        Self {
            provider: canonical_provider_name(provider),
            model: model.trim().to_ascii_lowercase(),
            base_url: base_url.trim().trim_end_matches('/').to_owned(),
            credential,
        }
    }

    /// Whether two routes describe the same provider/model deployment on the same account.
    #[must_use]
    pub fn same_deployment(&self, other: &Self) -> bool {
        !different_accounts(&self.credential, &other.credential)
            && self.provider == other.provider
            && self.model == other.model
            && self.base_url == other.base_url
    }

    /// Whether an authentication or billing failure applies to both routes.
    #[must_use]
    pub fn same_credential_surface(&self, other: &Self) -> bool {
        !different_accounts(&self.credential, &other.credential)
            && self.provider == other.provider
            && self.base_url == other.base_url
    }
}

fn default_credential_name(provider: &str) -> Option<&'static str> {
    match provider {
        "anthropic" => Some("ANTHROPIC_API_KEY"),
        "openai" => Some("OPENAI_API_KEY"),
        "openrouter" => Some("OPENROUTER_API_KEY"),
        "nous" => Some("NOUS_API_KEY"),
        "local" => Some("LOCAL_API_KEY"),
        "compatible" => Some("COMPATIBLE_API_KEY"),
        other => find_provider_preset(other).map(|preset| preset.api_key_env),
    }
}

fn fallback_route_identity(
    fallback: &FallbackProviderConfig,
    secrets: &SecretScope,
) -> BackendIdentity {
    let provider = canonical_provider_name(&fallback.provider);
    let api_key_env = normalized_optional_str(fallback.api_key_env.as_deref());
    let credential = api_key_env
        .and_then(|name| secrets.get(name))
        .map_or_else(String::new, |secret| {
            credential_fingerprint(secret.as_str())
        });
    let base_url = configured_base_url(fallback.base_url.as_deref(), default_base_url(&provider));
    BackendIdentity::new(
        &provider,
        fallback.model.as_deref().unwrap_or_default(),
        &base_url,
        credential,
    )
}

/// Ordered provider chain that fails over after transient provider errors,
/// missing models, or request-scoped HTTP 403 rejections.
///
/// Retryable failures put the affected route into cooldown; a missing model or
/// a request-scoped 403 fails over without any cooldown because the route
/// stays valid for other requests. Cooldown timestamps are protected by a
/// synchronous mutex that is always released before an await. If every route
/// is cooling down, the primary is attempted rather than skipping every
/// candidate. Each route is attempted at most once per completion, except the
/// primary's bounded credential-pool retry described on
/// [`FallbackProvider::with_primary_pool_len`].
pub struct FallbackProvider {
    primary: Arc<dyn LlmProvider>,
    fallbacks: Vec<FallbackEntry>,
    cooldown: Duration,
    cooldowns: Mutex<Vec<Option<Instant>>>,
    /// Number of credentials the primary's pool held at construction.
    ///
    /// More than one means a 429 on one credential may still be served by a
    /// sibling, so the chain keeps the deliberate retry-once before falling
    /// back. A single-credential or pool-less primary keeps the immediate
    /// failover behavior.
    primary_pool_len: usize,
    /// Usage of attempts that reported a metered trailer but never returned a
    /// response, booked once so an interrupted stream's tokens are not lost.
    stream_usage: Arc<StreamUsageLedger>,
    next_usage_attempt: AtomicU64,
}

impl FallbackProvider {
    /// Construct a chain with the default 60-second cooldown.
    pub fn new(primary: Arc<dyn LlmProvider>, fallbacks: Vec<FallbackEntry>) -> Self {
        Self {
            primary,
            cooldowns: Mutex::new(vec![None; fallbacks.len().saturating_add(1)]),
            fallbacks,
            cooldown: DEFAULT_FALLBACK_COOLDOWN,
            primary_pool_len: 0,
            stream_usage: Arc::new(StreamUsageLedger::new()),
            next_usage_attempt: AtomicU64::new(0),
        }
    }

    /// Record how many credentials the primary's pool can rotate through.
    ///
    /// When the count is greater than one, a primary HTTP 429 is retried once
    /// before the next configured route takes over. The provider owns the
    /// actual rotation and reads the requested model directly from the
    /// request, so a cooldown another model left on an entry cannot make the
    /// chain abandon a healthy sibling. An explicit all-credentials-cooling
    /// diagnostic, or a request that names no model, skips the retry and
    /// fails over as before.
    #[must_use]
    pub fn with_primary_pool_len(mut self, primary_pool_len: usize) -> Self {
        self.primary_pool_len = primary_pool_len;
        self
    }

    /// Set the chain-wide cooldown used by the primary and routes without an override.
    #[must_use]
    pub fn with_cooldown(mut self, cooldown: Duration) -> Self {
        self.cooldown = cooldown;
        self
    }

    /// Return the cumulative usage booked for failed or interrupted streams.
    #[must_use]
    pub fn booked_stream_usage(&self) -> TokenUsage {
        self.stream_usage.booked_total()
    }

    /// Book one attempt's metered trailer exactly once.
    fn book_stream_usage(&self, usage: TokenUsage) {
        let attempt = self.next_usage_attempt.fetch_add(1, Ordering::Relaxed);
        if self.stream_usage.hold(attempt, usage) {
            let _ = self.stream_usage.book();
        }
    }

    async fn complete_inner(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: Option<watch::Receiver<bool>>,
    ) -> HermesResult<ChatResponse> {
        self.complete_inner_metadata(req, stream_tx, cancel)
            .await
            .map(ProviderCompletion::into_response)
    }

    async fn complete_inner_metadata(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: Option<watch::Receiver<bool>>,
    ) -> HermesResult<ProviderCompletion> {
        let mut last_error = None;
        let mut pending = VecDeque::from(self.attempt_order());
        let mut retried_primary_for_429 = false;
        while let Some(index) = pending.pop_front() {
            check_not_cancelled(cancel.as_ref(), "before fallback attempt")?;
            let (candidate, model) = self.candidate(index);
            let mut scoped = model.map(|model| {
                let mut request = req.clone();
                request.model.clone_from(model);
                request
            });
            // A request served by a fallback route is a side request: the
            // chat's persistent selection is set aside for it and the
            // persistent level never travels to the fallback route. The
            // chat's own request stays untouched, so its next own turn
            // continues on the same cached prefix.
            if index > 0 {
                let request = scoped.get_or_insert_with(|| req.clone());
                request.reasoning_effort =
                    fallback_wire_effort(request.reasoning_effort.as_deref());
            }
            let request = scoped.as_ref().unwrap_or(req);
            let forwarder = stream_tx
                .clone()
                .map(|outer_tx| StreamForwarder::start(outer_tx, cancel.clone()));
            let attempt_tx = forwarder.as_ref().and_then(StreamForwarder::sender);
            let result = if let Some(cancel) = cancel.as_ref() {
                candidate
                    .complete_with_cancellation_metadata(request, attempt_tx, cancel.clone())
                    .await
            } else {
                candidate.complete_metadata(request, attempt_tx).await
            };
            let (emitted, attempt_usage) = match forwarder {
                Some(fwd) => fwd.finish().await,
                None => (false, None),
            };
            match result {
                Ok(response) => {
                    // A returned response carries its own usage; the loop books it.
                    self.clear_failure(index);
                    return Ok(response);
                }
                Err(error) => {
                    // A metered trailer that arrived before the failure is
                    // billable: book it once before any retry or failover so an
                    // interrupted stream never drops the provider's report.
                    if let Some(usage) = attempt_usage {
                        self.book_stream_usage(usage);
                    }
                    check_not_cancelled(cancel.as_ref(), "during fallback attempt")?;
                    // A route may name a model the caller never asked for, so
                    // the model this request named is the one on record.
                    crate::rejected_models::note_rejected_model(&error, &request.model);
                    let missing_model = !emitted
                        && matches!(
                            ProviderFailureClass::from_agent_error(&error),
                            Some(ProviderFailureClass::ModelNotFound)
                        );
                    let request_scoped_403 = is_request_scoped_403(&error);
                    let persistent_refusal = refused_persistent_reasoning(&error, request);
                    let retryable = is_retryable_failure(&error, emitted);
                    let account_failure = !emitted
                        && !request_scoped_403
                        && matches!(
                            ProviderFailureClass::from_agent_error(&error),
                            Some(
                                ProviderFailureClass::Billing
                                    | ProviderFailureClass::Auth
                                    | ProviderFailureClass::AuthPermanent
                            )
                        );
                    // A 429 on one pooled credential does not mean the route
                    // is exhausted. Keep the deliberate retry-once so the
                    // provider can rotate to a sibling that serves the
                    // requested model directly; only then fall back. The
                    // retry is skipped when every sibling is explicitly
                    // cooling, when the stream already emitted output, and
                    // when the caller went away.
                    let rotation_retry = index == 0
                        && !retried_primary_for_429
                        && !emitted
                        && !stream_tx.as_ref().is_some_and(mpsc::Sender::is_closed)
                        && self.primary_pool_len > 1
                        && rate_limit_rotation_possible(&error, req.model.as_str());
                    if rotation_retry {
                        retried_primary_for_429 = true;
                        last_error = Some(error);
                        pending.push_front(0);
                        continue;
                    }
                    if retryable || account_failure {
                        self.record_failure(index);
                    }
                    if (!retryable
                        && !account_failure
                        && !missing_model
                        && !request_scoped_403
                        && !persistent_refusal)
                        || emitted
                        || stream_tx.as_ref().is_some_and(mpsc::Sender::is_closed)
                    {
                        return Err(error);
                    }
                    last_error = Some(error);
                }
            }
        }
        match last_error {
            Some(error) => Err(error),
            None => Err(HermesError::Provider(
                "fallback provider chain made no completion attempt".to_owned(),
            )),
        }
    }

    fn candidate(&self, index: usize) -> (&Arc<dyn LlmProvider>, Option<&String>) {
        if index == 0 {
            (&self.primary, None)
        } else if let Some(entry) = self.fallbacks.get(index - 1) {
            (&entry.provider, entry.model.as_ref())
        } else {
            (&self.primary, None)
        }
    }

    fn attempt_order(&self) -> Vec<usize> {
        let now = Instant::now();
        let mut cooldowns = self.cooldowns();
        let mut candidates = Vec::with_capacity(cooldowns.len());
        for (index, failed_at) in cooldowns.iter_mut().enumerate() {
            let cooling_down = failed_at.is_some_and(|failed_at| {
                now.saturating_duration_since(failed_at) < self.candidate_cooldown(index)
            });
            if !cooling_down {
                *failed_at = None;
                candidates.push(index);
            }
        }
        if candidates.is_empty() {
            candidates.push(0);
        }
        candidates
    }

    fn candidate_cooldown(&self, index: usize) -> Duration {
        if index == 0 {
            self.cooldown
        } else {
            self.fallbacks
                .get(index - 1)
                .and_then(|entry| entry.cooldown)
                .unwrap_or(self.cooldown)
        }
    }

    fn record_failure(&self, index: usize) {
        if let Some(failed_at) = self.cooldowns().get_mut(index) {
            *failed_at = Some(Instant::now());
        }
    }

    fn clear_failure(&self, index: usize) {
        if let Some(failed_at) = self.cooldowns().get_mut(index) {
            *failed_at = None;
        }
    }

    fn cooldowns(&self) -> MutexGuard<'_, Vec<Option<Instant>>> {
        match self.cooldowns.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

struct StreamForwarder {
    inner_tx: Option<ChunkSender>,
    emitted: Arc<AtomicBool>,
    /// Latest cumulative usage trailer forwarded by this attempt.
    usage: Arc<Mutex<Option<TokenUsage>>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl StreamForwarder {
    fn start(outer_tx: ChunkSender, mut cancel: Option<watch::Receiver<bool>>) -> Self {
        let (inner_tx, mut inner_rx) = mpsc::channel(STREAM_FORWARD_CAPACITY);
        let emitted = Arc::new(AtomicBool::new(false));
        let emitted_flag = Arc::clone(&emitted);
        let usage = Arc::new(Mutex::new(None));
        let usage_holder = Arc::clone(&usage);
        let task = tokio::spawn(async move {
            while let Some(chunk) = inner_rx.recv().await {
                // Hold the latest cumulative report before sending, so a
                // consumer that drops the chunk still leaves the attempt
                // billable when the stream fails afterwards.
                if let StreamChunk::Usage(reported) = &chunk
                    && has_stream_usage_counts(reported)
                {
                    match usage_holder.lock() {
                        Ok(mut held) => *held = Some(*reported),
                        Err(poisoned) => *poisoned.into_inner() = Some(*reported),
                    }
                }
                let sent = if let Some(rx) = cancel.as_mut() {
                    tokio::select! {
                        biased;
                        Ok(_) = rx.wait_for(|cancelled| *cancelled) => false,
                        result = outer_tx.send(chunk) => result.is_ok(),
                    }
                } else {
                    outer_tx.send(chunk).await.is_ok()
                };
                if sent {
                    emitted_flag.store(true, Ordering::Release);
                } else {
                    break;
                }
            }
        });
        Self {
            inner_tx: Some(inner_tx),
            emitted,
            usage,
            task: Some(task),
        }
    }

    /// Clone the attempt channel while this forwarder is live.
    fn sender(&self) -> Option<ChunkSender> {
        self.inner_tx.clone()
    }

    async fn finish(mut self) -> (bool, Option<TokenUsage>) {
        drop(self.inner_tx.take());
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        let usage = match self.usage.lock() {
            Ok(held) => *held,
            Err(poisoned) => *poisoned.into_inner(),
        };
        (self.emitted.load(Ordering::Acquire), usage)
    }
}

impl Drop for StreamForwarder {
    fn drop(&mut self) {
        // A forwarder can be dropped without `finish` when the fallback future
        // is cancelled. Abort the forwarding task instead of detaching it while
        // it may be blocked on the outer channel.
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

fn check_not_cancelled(cancel: Option<&watch::Receiver<bool>>, stage: &str) -> HermesResult<()> {
    if cancel.is_some_and(|receiver| *receiver.borrow()) {
        Err(HermesError::Cancelled(format!(
            "provider turn cancelled {stage}"
        )))
    } else {
        Ok(())
    }
}

fn is_retryable_failure(error: &HermesError, emitted: bool) -> bool {
    match error {
        HermesError::Timeout(_) => true,
        HermesError::Provider(message) => {
            if let Some(status) = provider_http_status(message) {
                if let Some(class) = ProviderFailureClass::from_agent_error(error) {
                    if status == 401 && !class.credential_was_judged() {
                        return true;
                    }
                    if status != 425
                        && matches!(
                            class,
                            ProviderFailureClass::Billing
                                | ProviderFailureClass::Auth
                                | ProviderFailureClass::AuthPermanent
                                | ProviderFailureClass::ContentPolicy
                                | ProviderFailureClass::ContextOverflow
                                | ProviderFailureClass::Format
                        )
                    {
                        return false;
                    }
                }
                return is_retryable_status(status);
            }
            let lower = message.trim().to_ascii_lowercase();
            if lower.contains("response body read failed:") {
                return !emitted;
            }
            lower == "all credentials for this endpoint are cooling down after rate limiting"
                || lower.contains("request failed:")
                || lower.contains("stream failed:")
                || lower.starts_with("timeout:")
                || lower.starts_with("operation timed out:")
                || lower.contains("dns lookup")
        }
        _ => false,
    }
}

fn provider_http_status(message: &str) -> Option<u16> {
    let rest = message
        .trim()
        .strip_prefix("HTTP ")
        .or_else(|| message.trim().strip_prefix("http "))?;
    rest.split([':', ' ']).next()?.trim().parse().ok()
}

/// Whether a 429 leaves the primary's credential pool somewhere to rotate.
///
/// The requested model is read directly from the request, never from a
/// fallback route's model override. Pool cooldowns are recorded per credential,
/// so an entry a different model cooled still serves this one; only the
/// provider's explicit all-credentials-cooling diagnostic proves that every
/// sibling is unavailable and the next configured route must take over.
fn rate_limit_rotation_possible(error: &HermesError, requested_model: &str) -> bool {
    if requested_model.trim().is_empty() {
        return false;
    }
    let HermesError::Provider(message) = error else {
        return false;
    };
    if provider_http_status(message) != Some(429) {
        return false;
    }
    let lower = message.trim().to_ascii_lowercase();
    !lower.contains("all credentials for this endpoint are cooling down after rate limiting")
}

/// Whether a non-retryable failure should still try the next provider route.
///
/// HTTP 403 is request-scoped (model, region, organization, permission, or
/// policy) far more often than it is a revoked credential, and the provider
/// transports never poison a pooled key because of one. After the primary
/// exhausts its credential rotation, the next configured route may still be
/// able to serve the request, so a 403 fails over without putting the failed
/// route into cooldown. `attempt_order` yields every route at most once per
/// completion, so failover can never loop.
fn is_request_scoped_403(error: &HermesError) -> bool {
    matches!(
        error,
        HermesError::Provider(message) if provider_http_status(message) == Some(403)
    )
}

/// Whether a failed attempt reports that the endpoint refused the reasoning
/// setting while the attempt carried the persistent level.
///
/// The refusal fails over without putting the route into cooldown: the next
/// route is served the chat's ordinary effort, because the persistent level
/// never travels to a fallback route, and the chat runs its ordinary effort
/// until the level is selected again. A refusal of any other effort stays
/// terminal on the failed route.
fn refused_persistent_reasoning(error: &HermesError, sent: &ChatRequest) -> bool {
    sent.reasoning_effort
        .as_deref()
        .is_some_and(is_persistent_effort)
        && matches!(
            error,
            HermesError::Provider(message)
                if provider_http_status(message)
                    .is_some_and(|status| endpoint_refuses_reasoning(Some(status), message))
        )
}

#[async_trait::async_trait]
impl LlmProvider for FallbackProvider {
    fn name(&self) -> &str {
        self.primary.name()
    }

    fn reports_rejected_models(&self) -> bool {
        true
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.complete_inner(req, stream_tx, None).await
    }

    async fn complete_metadata(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ProviderCompletion> {
        self.complete_inner_metadata(req, stream_tx, None).await
    }

    async fn complete_with_cancellation(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ChatResponse> {
        self.complete_inner(req, stream_tx, Some(cancel)).await
    }

    async fn complete_with_cancellation_metadata(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ProviderCompletion> {
        self.complete_inner_metadata(req, stream_tx, Some(cancel))
            .await
    }
}

/// One bounded NVIDIA reasoning-field retry for auxiliary requests.
struct AuxiliaryReasoningRetryProvider {
    inner: Arc<dyn LlmProvider>,
    base_url: String,
}

impl AuxiliaryReasoningRetryProvider {
    fn new(inner: Arc<dyn LlmProvider>, base_url: String) -> Self {
        Self { inner, base_url }
    }

    async fn run(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: Option<watch::Receiver<bool>>,
    ) -> HermesResult<ProviderCompletion> {
        let (result, emitted) = self.attempt(req, stream_tx.clone(), cancel.clone()).await;
        let retry_nvidia = !emitted
            && request_has_reasoning_fields(req)
            && matches!(
                &result,
                Err(error) if is_nvidia_reasoning_rejection(&error.to_string(), &self.base_url)
            );
        if !retry_nvidia {
            return result;
        }
        let retry = without_reasoning_fields(req);
        check_not_cancelled(cancel.as_ref(), "before NVIDIA reasoning-field retry")?;
        self.attempt(&retry, stream_tx, cancel).await.0
    }

    async fn attempt(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: Option<watch::Receiver<bool>>,
    ) -> (HermesResult<ProviderCompletion>, bool) {
        if let Err(error) = check_not_cancelled(cancel.as_ref(), "before auxiliary completion") {
            return (Err(error), false);
        }
        let forwarder = stream_tx.map(|outer| StreamForwarder::start(outer, cancel.clone()));
        let attempt_tx = forwarder.as_ref().and_then(StreamForwarder::sender);
        let result = if let Some(cancel) = cancel {
            self.inner
                .complete_with_cancellation_metadata(req, attempt_tx, cancel)
                .await
        } else {
            self.inner.complete_metadata(req, attempt_tx).await
        };
        let (emitted, _usage) = match forwarder {
            Some(forwarder) => forwarder.finish().await,
            None => (false, None),
        };
        (result, emitted)
    }
}

fn request_has_reasoning_fields(request: &ChatRequest) -> bool {
    const REASONING_KEYS: [&str; 10] = [
        "reasoning",
        "reasoning_effort",
        "thinking",
        "thinking_config",
        "thinkingconfig",
        "thinking_budget",
        "thinkingbudget",
        "enable_thinking",
        "think",
        "verbosity",
    ];
    request.reasoning_effort.is_some()
        || request.thinking_budget.is_some()
        || request
            .extra_body
            .keys()
            .any(|key| REASONING_KEYS.contains(&key.trim().to_ascii_lowercase().as_str()))
}

fn without_reasoning_fields(request: &ChatRequest) -> ChatRequest {
    const REASONING_KEYS: [&str; 10] = [
        "reasoning",
        "reasoning_effort",
        "thinking",
        "thinking_config",
        "thinkingconfig",
        "thinking_budget",
        "thinkingbudget",
        "enable_thinking",
        "think",
        "verbosity",
    ];
    let mut retry = request.clone();
    retry.reasoning_effort = None;
    retry.thinking_budget = None;
    retry
        .extra_body
        .retain(|key, _| !REASONING_KEYS.contains(&key.trim().to_ascii_lowercase().as_str()));
    retry
}

#[async_trait::async_trait]
impl LlmProvider for AuxiliaryReasoningRetryProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn reports_rejected_models(&self) -> bool {
        self.inner.reports_rejected_models()
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.run(req, stream_tx, None)
            .await
            .map(ProviderCompletion::into_response)
    }

    async fn complete_metadata(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ProviderCompletion> {
        self.run(req, stream_tx, None).await
    }

    async fn complete_with_cancellation(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ChatResponse> {
        self.run(req, stream_tx, Some(cancel))
            .await
            .map(ProviderCompletion::into_response)
    }

    async fn complete_with_cancellation_metadata(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ProviderCompletion> {
        self.run(req, stream_tx, Some(cancel)).await
    }
}

/// Privacy-safe logical route identity used by turn attempt accounting.
///
/// Only the configured provider and model labels participate. Credentials,
/// response text, and endpoint URLs never form part of this identity.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProviderRoute {
    provider: String,
    model: String,
}

impl ProviderRoute {
    /// Construct one logical provider/model route.
    pub fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
        }
    }

    /// Return the provider label.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Return the model label.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }
}

/// Side tasks that may use a smaller or otherwise specialised model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuxiliaryTask {
    /// Compress old conversation history.
    Compression,
    /// Generate a concise session title.
    TitleGeneration,
    /// Interpret image input.
    Vision,
    /// Interpret video input.
    Video,
    /// Extract readable information from web content.
    WebExtract,
}

impl AuxiliaryTask {
    /// Configuration key for this task's route override.
    pub const fn config_key(self) -> &'static str {
        match self {
            Self::Compression => "compression",
            Self::TitleGeneration => "title",
            Self::Vision => "vision",
            Self::Video => "video",
            Self::WebExtract => "web_extract",
        }
    }
}

/// Private-provider endpoint admission policy derived from
/// [`HermesConfig::security`].
///
/// A private or internal provider endpoint is admitted only when the caller
/// opted in, `security.allow_private_urls` is true, and the target host matches
/// an entry in `security.allowed_private_provider_hosts` after normalization.
/// Built-in loopback presets keep their implicit access through
/// [`allow_implicit_private_endpoint`] inside `build_provider`, while every
/// explicit loopback override additionally requires `security.allow_private_urls`.
/// Cloud metadata or link-local destinations are always denied.
#[derive(Debug, Clone)]
struct PrivateProviderPolicy {
    caller_allow_private: bool,
    config_allow_private_urls: bool,
    allowed_hosts: BTreeSet<String>,
}

impl PrivateProviderPolicy {
    fn from_config(cfg: &HermesConfig, caller_allow_private: bool) -> HermesResult<Self> {
        let allowed_hosts = cfg
            .security
            .normalized_allowed_private_provider_hosts()?
            .into_iter()
            .collect();
        Ok(Self {
            caller_allow_private,
            config_allow_private_urls: cfg.security.allow_private_urls,
            allowed_hosts,
        })
    }

    /// Return whether providers targeting `base_url` may be constructed with
    /// private-address targeting enabled.
    fn allow_private_for_url(&self, base_url: &str) -> bool {
        if !self.caller_allow_private {
            return false;
        }
        let Ok(url) = url::Url::parse(base_url.trim()) else {
            return false;
        };
        // Cloud metadata and link-local targets remain unconditionally blocked
        // even if a config lists them; the base-URL validator rejects them too.
        if crate::is_unconditionally_blocked_provider_url(&url) {
            return false;
        }
        // `security.allow_private_urls` is a hard veto for every configured
        // endpoint. Only the built-in loopback preset defaults (whose implicit
        // access is restored by `allow_implicit_private_endpoint` when no
        // override was configured) keep working without it, so an explicit
        // loopback override is denied here and fails closed downstream.
        if !self.config_allow_private_urls {
            return false;
        }
        // Explicit loopback overrides do not need to be listed as private
        // network destinations once the opt-in is enabled.
        if crate::is_loopback_url(&url) {
            return true;
        }
        crate::normalized_provider_url_host(&url)
            .is_some_and(|host| self.allowed_hosts.contains(&host))
    }
}

/// Snapshot of which providers may currently be routed to.
///
/// `unrestricted` keeps every configured provider usable (the default). A
/// restricted snapshot names the enabled providers; matching is done against
/// the canonical provider identity, so trimming and case never hide a change.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProviderEnablement {
    enabled: Option<BTreeSet<String>>,
}

impl ProviderEnablement {
    /// Every configured provider is enabled.
    #[must_use]
    pub fn unrestricted() -> Self {
        Self::default()
    }

    /// Only the named providers are enabled.
    #[must_use]
    pub fn only<I, S>(providers: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self {
            enabled: Some(
                providers
                    .into_iter()
                    .map(|provider| canonical_provider_name(provider.as_ref()))
                    .collect(),
            ),
        }
    }

    /// Return whether `provider` is enabled in this snapshot.
    #[must_use]
    pub fn is_enabled(&self, provider: &str) -> bool {
        let provider = canonical_provider_name(provider);
        match &self.enabled {
            None => true,
            Some(enabled) => enabled.contains(&provider),
        }
    }

    /// Return whether this snapshot imposes no restriction.
    #[must_use]
    pub fn is_unrestricted(&self) -> bool {
        self.enabled.is_none()
    }
}

/// Cached provider-enablement answers that revalidate before every use.
///
/// A cached hit (a provider that was enabled) and a cached miss (a provider
/// that was disabled) are both served only for the snapshot they were
/// computed from. When the snapshot changes - a provider got enabled or
/// disabled - every answer is dropped before the lookup is answered, so the
/// change takes effect on the very next request.
#[derive(Debug, Default)]
pub struct ProviderEnablementCache {
    inner: Mutex<ProviderEnablementCacheInner>,
}

#[derive(Debug, Default)]
struct ProviderEnablementCacheInner {
    snapshot: ProviderEnablement,
    answers: BTreeMap<String, bool>,
}

/// Maximum distinct provider names retained by one enablement cache.
const MAX_ENABLEMENT_CACHE_ENTRIES: usize = 256;

impl ProviderEnablementCache {
    /// Construct an empty cache seeded with the unrestricted snapshot.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Answer whether `provider` is enabled, revalidating `snapshot` first.
    pub fn is_enabled(&self, provider: &str, snapshot: &ProviderEnablement) -> bool {
        let provider = canonical_provider_name(provider);
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if inner.snapshot != *snapshot {
            inner.snapshot = snapshot.clone();
            // A hit and a miss are both stale now: never answer from them.
            inner.answers.clear();
        }
        if let Some(answer) = inner.answers.get(&provider) {
            return *answer;
        }
        let answer = snapshot.is_enabled(&provider);
        if inner.answers.len() >= MAX_ENABLEMENT_CACHE_ENTRIES {
            inner.answers.clear();
        }
        inner.answers.insert(provider, answer);
        answer
    }

    /// Return the number of cached answers (observability and tests).
    #[must_use]
    pub fn cached_answers(&self) -> usize {
        match self.inner.lock() {
            Ok(guard) => guard.answers.len(),
            Err(poisoned) => poisoned.into_inner().answers.len(),
        }
    }
}

/// Resolved route of an alias named by the configured default model.
///
/// An explicit model override must not be passed through this resolver: only `model.default` (the
/// flattened [`HermesConfig::model`]) is an implicit alias reference. The optional literal is held
/// only to construct a scoped credential pool and is never included in debug output or identity keys.
pub struct DefaultModelAlias {
    /// Concrete provider-specific model sent on the wire.
    pub model: String,
    /// Concrete provider binding used for the transport.
    pub provider: String,
    /// Alias-owned endpoint, when present.
    pub base_url: Option<String>,
    /// Scoped-secret name supplying the alias account.
    pub api_key_env: Option<String>,
    literal_api_key: Option<Zeroizing<String>>,
}

/// Expand a top-level `model_aliases` entry when the current default names it.
///
/// Alias names compare case-insensitively after trimming. `api_key: "${NAME}"` is an environment
/// indirection rather than a literal. URL-bearing aliases use the OpenAI-compatible transport,
/// while an alias without a URL keeps its declared provider.
#[must_use]
pub fn default_model_alias(cfg: &HermesConfig) -> Option<DefaultModelAlias> {
    let requested = cfg.model.trim();
    if requested.is_empty() {
        return None;
    }
    let entry = cfg
        .upstream
        .get("model_aliases")?
        .as_object()?
        .iter()
        .find(|(name, entry)| name.trim().eq_ignore_ascii_case(requested) && entry.is_object())?
        .1;
    let entry = entry.as_object()?;
    let model = normalized_optional_str(entry.get("model").and_then(Value::as_str))?;
    let base_url =
        normalized_optional_str(entry.get("base_url").and_then(Value::as_str)).map(str::to_owned);
    let raw_provider =
        normalized_optional_str(entry.get("provider").and_then(Value::as_str)).unwrap_or("custom");
    let provider = if base_url.is_some() {
        "compatible".to_owned()
    } else {
        canonical_provider_name(raw_provider)
    };
    let mut key_env =
        normalized_optional_str(entry.get("key_env").and_then(Value::as_str)).map(str::to_owned);
    let mut literal =
        normalized_optional_str(entry.get("api_key").and_then(Value::as_str)).map(str::to_owned);
    if let Some(raw) = literal.as_deref()
        && let Some(name) = raw.strip_prefix("${").and_then(|raw| raw.strip_suffix("}"))
    {
        key_env = normalized_optional_str(Some(name)).map(str::to_owned);
        literal = None;
    }
    Some(DefaultModelAlias {
        model: model.to_owned(),
        provider,
        base_url,
        api_key_env: key_env,
        literal_api_key: literal.map(Zeroizing::new),
    })
}

fn alias_has_own_route(alias: &DefaultModelAlias, cfg: &HermesConfig) -> bool {
    alias.base_url.is_some()
        || canonical_provider_name(&alias.provider) != canonical_provider_name(&cfg.provider)
}

fn alias_primary_secrets(
    alias: &DefaultModelAlias,
    cfg: &HermesConfig,
    secrets: &SecretScope,
) -> HermesResult<SecretScope> {
    let own_route = alias_has_own_route(alias, cfg);
    let mut scoped = if own_route {
        SecretScope::in_memory()
    } else {
        secrets.clone()
    };
    if let Some(name) = alias.api_key_env.as_deref()
        && own_route
        && let Some(secret) = secrets.get(name)
    {
        scoped.set(name, secret.as_str())?;
    }
    if let Some(secret) = alias.literal_api_key.as_deref() {
        let name = default_credential_name(&alias.provider).unwrap_or("COMPATIBLE_API_KEY");
        scoped.set(name, secret.as_str())?;
    }
    Ok(scoped)
}

/// Owns the primary provider and resolves per-task provider/model overrides.
pub struct ProviderRouter {
    primary: Arc<dyn LlmProvider>,
    catalog: ModelCatalog,
    provider: String,
    base_url: String,
    api_mode: String,
    model: String,
    compression_model: Option<String>,
    auxiliary: BTreeMap<String, AuxiliaryRouteConfig>,
    secrets: SecretScope,
    private_policy: PrivateProviderPolicy,
    /// Current enablement snapshot; replaced by [`ProviderRouter::set_provider_enablement`].
    enablement: Mutex<ProviderEnablement>,
    /// Answers gated by the snapshot above, revalidated before every use.
    enablement_cache: ProviderEnablementCache,
}

impl ProviderRouter {
    /// Build a provider router from validated Hermes configuration and scoped secrets.
    ///
    /// Private or internal provider endpoints require both the caller opt-in
    /// and `security.allow_private_urls` plus an exact normalized host match in
    /// `security.allowed_private_provider_hosts`. Built-in loopback local
    /// presets continue to work without allowlist entries.
    pub fn from_config(
        cfg: &HermesConfig,
        secrets: &SecretScope,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let alias = default_model_alias(cfg);
        let provider = alias.as_ref().map_or_else(
            || canonical_provider_name(&cfg.provider),
            |alias| canonical_provider_name(&alias.provider),
        );
        let model = alias.as_ref().map_or_else(
            || cfg.model.trim().to_owned(),
            |alias| alias.model.trim().to_owned(),
        );
        if model.is_empty() {
            return Err(HermesError::Config(
                "model must not be empty when constructing providers".to_owned(),
            ));
        }
        let primary_secrets = match alias.as_ref() {
            Some(alias) => alias_primary_secrets(alias, cfg, secrets)?,
            None => secrets.clone(),
        };
        let configured_primary_base_url = match alias.as_ref() {
            Some(alias) if alias_has_own_route(alias, cfg) => alias.base_url.as_deref(),
            _ => cfg.base_url.as_deref(),
        };
        // The persisted `model.api_mode` was recorded for the direct
        // `model.default` alias's own route: it rides only when the primary
        // builds exactly that alias's own model on that alias's own endpoint.
        // Another route detects its own wire, so a stale mode never rides onto
        // a different URL or model.
        let alias_mode_is_own = match alias.as_ref() {
            Some(alias) => {
                alias.model.trim() == model
                    && alias.base_url.as_deref().map(str::trim)
                        == configured_primary_base_url.map(str::trim)
            }
            None => false,
        };
        let primary_api_mode = if alias_mode_is_own {
            cfg.api_mode.clone()
        } else {
            primary_route_api_mode(&provider, &cfg.api_mode).to_owned()
        };
        let api_key_env = alias
            .as_ref()
            .filter(|alias| alias.literal_api_key.is_none())
            .and_then(|alias| alias.api_key_env.as_deref());
        validate_fallbacks(&cfg.fallbacks)?;
        let private_policy = PrivateProviderPolicy::from_config(cfg, allow_private)?;
        let base_url =
            configured_base_url(configured_primary_base_url, default_base_url(&provider));
        let primary_allow_private = private_policy.allow_private_for_url(&base_url);
        let (primary, primary_pool_len) = build_provider_with_pool_len(
            &provider,
            configured_primary_base_url,
            api_key_env,
            &primary_api_mode,
            &primary_secrets,
            primary_allow_private,
        )?;
        let primary = build_fallback_chain(
            primary,
            primary_pool_len,
            &cfg.fallbacks,
            &cfg.api_mode,
            secrets,
            &private_policy,
        )?;

        Ok(Self {
            primary,
            catalog: ModelCatalog::default(),
            provider,
            base_url,
            api_mode: cfg.api_mode.clone(),
            model,
            compression_model: cfg.compression.model.clone(),
            auxiliary: cfg.auxiliary.clone(),
            secrets: secrets.clone(),
            private_policy,
            enablement: Mutex::new(ProviderEnablement::unrestricted()),
            enablement_cache: ProviderEnablementCache::new(),
        })
    }

    /// Replace the enabled-provider snapshot.
    ///
    /// The next lookup rechecks the snapshot before answering, so a newly
    /// enabled or disabled provider takes effect immediately rather than
    /// after a cache expiry.
    pub fn set_provider_enablement(&self, enablement: ProviderEnablement) {
        match self.enablement.lock() {
            Ok(mut current) => *current = enablement,
            Err(poisoned) => *poisoned.into_inner() = enablement,
        }
    }

    /// Return whether `provider` may currently be routed to.
    ///
    /// A cached hit and a cached miss are both revalidated against the current
    /// enablement snapshot before they are served.
    #[must_use]
    pub fn provider_enabled(&self, provider: &str) -> bool {
        let snapshot = match self.enablement.lock() {
            Ok(current) => current.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        self.enablement_cache.is_enabled(provider, &snapshot)
    }

    /// Return the shared primary provider or configured fallback chain.
    pub fn primary(&self) -> Arc<dyn LlmProvider> {
        Arc::clone(&self.primary)
    }

    /// Return the static model and pricing catalog.
    pub fn catalog(&self) -> &ModelCatalog {
        &self.catalog
    }

    /// Return the primary logical provider/model route.
    pub fn primary_route(&self) -> ProviderRoute {
        ProviderRoute::new(self.provider.clone(), self.model.clone())
    }

    /// The configured route override for an auxiliary task.
    ///
    /// Video understanding falls back to the vision route when no dedicated
    /// video route is configured, mirroring upstream `tools/vision_tools.py`
    /// resolving `("video", "vision")` in that order. A dedicated video route
    /// whose provider is currently disabled is skipped the same way, so video
    /// understanding still reaches an enabled vision route.
    fn auxiliary_route(&self, task: AuxiliaryTask) -> Option<&AuxiliaryRouteConfig> {
        if task == AuxiliaryTask::TitleGeneration
            && let Some(route) = self.auxiliary.get("title_generation")
        {
            // Upstream's authored config names the section `title_generation`.
            // The legacy `title` key stays accepted for existing profiles.
            return Some(route);
        }
        let route = self.auxiliary.get(task.config_key());
        if task == AuxiliaryTask::Video {
            if route.is_some_and(|route| self.route_provider_disabled(route)) {
                return self.auxiliary.get(AuxiliaryTask::Vision.config_key());
            }
            return route.or_else(|| self.auxiliary.get(AuxiliaryTask::Vision.config_key()));
        }
        route
    }

    /// Return whether an auxiliary route names a provider that is currently
    /// disabled in the enablement snapshot. A route without an explicit
    /// provider inherits the primary provider's enablement instead.
    fn route_provider_disabled(&self, route: &AuxiliaryRouteConfig) -> bool {
        normalized_optional_str(route.provider.as_deref())
            .map(canonical_provider_name)
            .is_some_and(|provider| !self.provider_enabled(&provider))
    }

    /// Resolve a side task to `(provider, model)`, applying explicit overrides first.
    ///
    /// The resolved provider is rechecked against the current enablement
    /// snapshot on every call (including a cached answer), so a route whose
    /// provider was just disabled falls back to the primary route immediately.
    /// The compression task keeps the configured compression model on that
    /// fallback so history compression still uses the smaller model.
    pub fn resolve_auxiliary(&self, task: AuxiliaryTask) -> (String, String) {
        let route = self.auxiliary_route(task);
        let provider = route
            .and_then(|route| route.provider.clone())
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| self.provider.clone());
        let provider = canonical_provider_name(&provider);
        if !self.provider_enabled(&provider) {
            let model = if task == AuxiliaryTask::Compression {
                self.compression_model
                    .clone()
                    .unwrap_or_else(|| self.model.clone())
            } else {
                self.model.clone()
            };
            return (self.provider.clone(), model);
        }
        let model = route
            .and_then(|route| route.model.clone())
            .filter(|value| !value.trim().is_empty())
            .or_else(|| {
                if task == AuxiliaryTask::Compression {
                    self.compression_model.clone()
                } else {
                    None
                }
            })
            .unwrap_or_else(|| self.model.clone());
        (provider, model)
    }

    /// Return the effective base URL an auxiliary task's provider uses.
    ///
    /// The answer follows the same disabled-route and same-origin rules as
    /// [`Self::build_auxiliary_provider`], so a caller that needs the exact
    /// origin of an auxiliary wire route (for example a hosted Files API
    /// transport) never reconstructs a different endpoint.
    #[must_use]
    pub fn auxiliary_base_url(&self, task: AuxiliaryTask) -> String {
        let (provider, _model) = self.resolve_auxiliary(task);
        let normalized = canonical_provider_name(&provider);
        let route_base_url = match self.auxiliary_route(task) {
            Some(route) if !self.route_provider_disabled(route) => route.base_url.as_deref(),
            _ => None,
        };
        let route_base_url = normalized_optional_str(route_base_url);
        if normalized == self.provider
            && route_base_url
                .is_none_or(|route_base_url| same_base_url(route_base_url, &self.base_url))
        {
            return self.base_url.clone();
        }
        configured_base_url(route_base_url, default_base_url(&normalized))
    }

    /// Build the provider and model for an auxiliary task.
    ///
    /// Routes on the primary provider reuse its transport (including its fallback chain)
    /// unless a distinct `base_url` is configured. A different provider or distinct
    /// `base_url` is constructed with the same SSRF and credential helpers as the primary;
    /// a same-provider route that changes origin never inherits the primary secret.
    pub fn build_auxiliary_provider(
        &self,
        task: AuxiliaryTask,
    ) -> HermesResult<(Arc<dyn LlmProvider>, String)> {
        let (provider, model) = self.resolve_auxiliary(task);
        let normalized = canonical_provider_name(&provider);
        // A disabled route's base_url must never be applied to the fallback
        // primary provider: the disabled endpoint stays out of every request.
        let route_base_url = match self.auxiliary_route(task) {
            Some(route) if !self.route_provider_disabled(route) => route.base_url.as_deref(),
            _ => None,
        };
        let route_base_url = normalized_optional_str(route_base_url);
        if normalized == self.provider
            && route_base_url
                .is_none_or(|route_base_url| same_base_url(route_base_url, &self.base_url))
        {
            let provider = self.primary();
            if !is_nvidia_endpoint(Some(self.base_url.as_str())) {
                return Ok((provider, model));
            }
            let provider = Arc::new(AuxiliaryReasoningRetryProvider::new(
                provider,
                self.base_url.clone(),
            ));
            return Ok((provider, model));
        }
        let secondary_mode = effective_secondary_api_mode(&normalized, &self.api_mode);
        // A route that keeps the primary provider but points at a different
        // origin must not inherit the primary provider's default secret.
        let secrets = auxiliary_route_secrets(
            &normalized,
            &self.provider,
            &self.base_url,
            route_base_url,
            &self.secrets,
        );
        let effective_base_url = configured_base_url(route_base_url, default_base_url(&normalized));
        let allow_private = self
            .private_policy
            .allow_private_for_url(&effective_base_url);
        let provider = build_provider(
            &normalized,
            route_base_url,
            None,
            secondary_mode,
            &secrets,
            allow_private,
        )?;
        if !is_nvidia_endpoint(Some(effective_base_url.as_str())) {
            return Ok((provider, model));
        }
        let provider = Arc::new(AuxiliaryReasoningRetryProvider::new(
            provider,
            effective_base_url,
        ));
        Ok((provider, model))
    }
}

fn build_fallback_chain(
    primary: Arc<dyn LlmProvider>,
    primary_pool_len: usize,
    fallbacks: &[FallbackProviderConfig],
    api_mode: &str,
    secrets: &SecretScope,
    private_policy: &PrivateProviderPolicy,
) -> HermesResult<Arc<dyn LlmProvider>> {
    if fallbacks.is_empty() {
        return Ok(primary);
    }
    let mut entries = Vec::with_capacity(fallbacks.len());
    let mut seen: Vec<BackendIdentity> = Vec::with_capacity(fallbacks.len());
    for (index, fallback) in fallbacks.iter().enumerate() {
        let identity = fallback_route_identity(fallback, secrets);
        if seen
            .iter()
            .any(|previous| previous.same_deployment(&identity))
        {
            continue;
        }
        seen.push(identity);
        let provider_name = canonical_provider_name(&fallback.provider);
        let api_key_env = normalized_optional_str(fallback.api_key_env.as_deref());
        let default_credential = match provider_name.as_str() {
            "anthropic" => Some("ANTHROPIC_API_KEY"),
            "openai" => Some("OPENAI_API_KEY"),
            "openrouter" => Some("OPENROUTER_API_KEY"),
            "nous" => Some("NOUS_API_KEY"),
            _ => None,
        };
        if let Some(credential_name) = api_key_env.or(default_credential)
            && credential_pool(secrets, credential_name).is_empty()
        {
            return Err(HermesError::Config(format!(
                "fallback index {index} provider '{provider_name}' requires secret '{credential_name}' to be configured"
            )));
        }
        let fallback_secrets = fallback_route_secrets(
            &provider_name,
            fallback.base_url.as_deref(),
            api_key_env,
            secrets,
        );
        let secondary_mode = effective_secondary_api_mode(&fallback.provider, api_mode);
        let effective_base_url = configured_base_url(
            fallback.base_url.as_deref(),
            default_base_url(&provider_name),
        );
        let allow_private = private_policy.allow_private_for_url(&effective_base_url);
        let provider = build_provider(
            &fallback.provider,
            fallback.base_url.as_deref(),
            api_key_env,
            secondary_mode,
            &fallback_secrets,
            allow_private,
        )?;
        let model = fallback
            .model
            .as_ref()
            .map(|model| model.trim().to_owned())
            .filter(|model| !model.is_empty());
        let cooldown = Duration::from_secs(fallback.cooldown_secs);
        entries.push(FallbackEntry::new(provider, model).with_cooldown(cooldown));
    }
    Ok(Arc::new(
        FallbackProvider::new(primary, entries).with_primary_pool_len(primary_pool_len),
    ))
}

fn build_provider(
    provider: &str,
    base_url: Option<&str>,
    api_key_env: Option<&str>,
    api_mode: &str,
    secrets: &SecretScope,
    allow_private: bool,
) -> HermesResult<Arc<dyn LlmProvider>> {
    build_provider_with_pool_len(
        provider,
        base_url,
        api_key_env,
        api_mode,
        secrets,
        allow_private,
    )
    .map(|(provider, _)| provider)
}

/// Build a provider together with the number of credentials its pool held.
///
/// The count is captured before the pool moves into the transport. It lets the
/// fallback chain keep a 429's retry-once when a sibling credential may still
/// serve the requested model.
fn build_provider_with_pool_len(
    provider: &str,
    base_url: Option<&str>,
    api_key_env: Option<&str>,
    api_mode: &str,
    secrets: &SecretScope,
    allow_private: bool,
) -> HermesResult<(Arc<dyn LlmProvider>, usize)> {
    let mut provider = provider.trim().to_ascii_lowercase();
    // `or` is OpenRouter's command-line alias. Normalizing it once here keeps
    // endpoint trust, the transport label, and the prompt-cache family in
    // agreement instead of letting a bare alias resolve as an unknown provider.
    if provider == "or" {
        "openrouter".clone_into(&mut provider);
    }
    validate_api_mode(&provider, api_mode)?;
    let retry = RetryConfig::default();
    match provider.as_str() {
        "anthropic" => {
            let base_url = configured_base_url(base_url, default_base_url("anthropic"));
            let credential_name = api_key_env.unwrap_or("ANTHROPIC_API_KEY");
            let (credential_pool, reload) =
                anthropic_credential_sources(secrets, credential_name, &base_url)?;
            // An adopted Claude Code login is an OAuth grant: it must travel as
            // `Authorization: Bearer`, never as `x-api-key`.
            let entries = credential_pool.entries();
            let pool_len = entries.len();
            let oauth_bearer = entries.iter().any(|entry| entry.is_oauth());
            // A proxied OpenRouter or Nous Portal destination is recognized by
            // its explicit slug or its official host, so the transport plans the
            // envelope layout those proxies honor instead of the native one.
            let cache_route = crate::prompt_caching::resolve_cache_route(&provider, &base_url);
            let mut transport =
                AnthropicProvider::new(&base_url, allow_private, credential_pool, retry)?
                    .with_oauth_bearer(oauth_bearer)
                    .with_cache_route(cache_route);
            if let Some(reload) = reload {
                transport = transport.with_credential_reload(reload);
            }
            Ok((Arc::new(transport), pool_len))
        }
        "openai" | "openrouter" | "nous" | "compatible" | "local" => {
            let default_credential = match provider.as_str() {
                "openai" => "OPENAI_API_KEY",
                "openrouter" => "OPENROUTER_API_KEY",
                "nous" => "NOUS_API_KEY",
                "local" => "LOCAL_API_KEY",
                _ => "COMPATIBLE_API_KEY",
            };
            let requested_base_url = base_url;
            let base_url = configured_base_url(requested_base_url, default_base_url(&provider));
            if base_url.is_empty() {
                return Err(HermesError::Config(
                    "base_url is required for the compatible provider".to_owned(),
                ));
            }
            let credential_name = api_key_env.unwrap_or(default_credential);
            let credential_pool = credential_pool(secrets, credential_name);
            let pool_len = credential_pool.entries().len();
            let reload =
                resolve_file_credential_reload(&provider, credential_name, secrets, |env_key| {
                    std::env::var_os(env_key)
                })?;
            let implicit_private = if provider == "local" {
                ImplicitPrivatePolicy::LoopbackOnly
            } else {
                ImplicitPrivatePolicy::Disabled
            };
            let allow_private = allow_implicit_private_endpoint(
                allow_private,
                implicit_private,
                requested_base_url,
                &base_url,
            );
            // Resolve the prompt-cache family from the effective route: an
            // explicit `openrouter`/`or`/`nous` slug names it even behind a
            // custom proxy host, and an official host names it without one.
            let cache_route = crate::prompt_caching::resolve_cache_route(&provider, &base_url);
            // A direct `model.default` alias keeps `model.api_mode` for its own
            // model: a loopback or LAN Anthropic-Messages gateway gets the
            // Messages transport instead of the OpenAI wire. A host-mandated
            // protocol outranks the persisted mode, and another URL keeps URL
            // detection, so a stale mode never rides onto a different host.
            let api_mode = if api_mode == "anthropic_messages" {
                host_mandated_api_mode(&base_url).unwrap_or("anthropic_messages")
            } else {
                api_mode
            };
            if api_mode == "anthropic_messages" {
                let mut transport =
                    AnthropicProvider::new(&base_url, allow_private, credential_pool, retry)?
                        .with_cache_route(crate::prompt_caching::resolve_cache_route(
                            "anthropic",
                            &base_url,
                        ));
                if let Some(reload) = reload {
                    transport = transport.with_credential_reload(Arc::new(reload));
                }
                return Ok((Arc::new(transport), pool_len));
            }
            if api_mode == "responses" {
                let mut transport = OpenAiResponsesProvider::new(
                    provider.clone(),
                    &base_url,
                    allow_private,
                    credential_pool,
                    retry,
                )?
                .with_cache_route(cache_route);
                if let Some(reload) = reload {
                    transport = transport.with_credential_reload(Arc::new(reload));
                }
                Ok((Arc::new(transport), pool_len))
            } else {
                let mut transport = OpenAiCompatibleProvider::new(
                    provider.clone(),
                    &base_url,
                    allow_private,
                    credential_pool,
                    retry,
                )?
                .with_cache_route(cache_route);
                if let Some(reload) = reload {
                    transport = transport.with_credential_reload(Arc::new(reload));
                }
                Ok((Arc::new(transport), pool_len))
            }
        }
        other => {
            let Some(preset) = find_provider_preset(other) else {
                return Err(HermesError::Config(format!(
                    "unsupported LLM provider '{other}'"
                )));
            };
            build_preset_provider_with_pool_len(
                preset,
                base_url,
                api_key_env,
                api_mode,
                secrets,
                allow_private,
            )
        }
    }
}

/// Build an OpenAI-compatible transport for a catalog provider preset.
///
/// The preset contributes its default base URL, its own scoped secret key, and
/// its private-endpoint policy. A user-supplied `base_url` still passes through
/// the same SSRF, HTTPS, and plaintext-HTTP validation as every other provider:
/// remote presets never automatically allow private or plaintext endpoints,
/// and credentials are resolved exclusively from the configured explicit key
/// or the preset's own `api_key_env` (never another provider's key such as
/// `OPENAI_API_KEY`). Presets that require an API key fail closed at
/// construction when no credential is available. The returned count is the
/// credential-pool size captured before the pool moves into the transport.
fn build_preset_provider_with_pool_len(
    preset: &ProviderPreset,
    base_url: Option<&str>,
    api_key_env: Option<&str>,
    api_mode: &str,
    secrets: &SecretScope,
    allow_private: bool,
) -> HermesResult<(Arc<dyn LlmProvider>, usize)> {
    let credential_name = api_key_env.unwrap_or(preset.api_key_env);
    let reload = resolve_file_credential_reload(preset.id, credential_name, secrets, |env_key| {
        std::env::var_os(env_key)
    })?;
    build_preset_provider_with_reload(
        preset,
        base_url,
        credential_name,
        api_mode,
        credential_pool(secrets, credential_name),
        reload,
        allow_private,
    )
}

fn build_preset_provider_with_reload(
    preset: &ProviderPreset,
    base_url: Option<&str>,
    credential_name: &str,
    api_mode: &str,
    credential_pool: CredentialPool,
    reload: Option<crate::credential_reload::FileCredentialReload>,
    allow_private: bool,
) -> HermesResult<(Arc<dyn LlmProvider>, usize)> {
    let retry = RetryConfig::default();
    let requested_base_url = base_url;
    let base_url = configured_base_url(requested_base_url, preset.default_base_url);
    if preset.requires_api_key && credential_pool.is_empty() {
        return Err(HermesError::Config(format!(
            "provider '{}' requires secret '{credential_name}' to be configured",
            preset.id
        )));
    }
    let pool_len = credential_pool.entries().len();
    // A loopback-default preset inherits private-endpoint access only from
    // its built-in default while it targets a loopback host; any configured
    // override, loopback or remote, never widens the SSRF policy without an
    // explicit caller opt-in.
    let implicit_private = if preset.allow_private_default {
        ImplicitPrivatePolicy::LoopbackOnly
    } else {
        ImplicitPrivatePolicy::Disabled
    };
    let allow_private = allow_implicit_private_endpoint(
        allow_private,
        implicit_private,
        requested_base_url,
        &base_url,
    );
    if api_mode == "responses" {
        let mut transport = OpenAiResponsesProvider::new(
            preset.id,
            &base_url,
            allow_private,
            credential_pool,
            retry,
        )?;
        if let Some(reload) = reload {
            transport = transport.with_credential_reload(Arc::new(reload));
        }
        Ok((Arc::new(transport), pool_len))
    } else {
        let mut transport = OpenAiCompatibleProvider::new(
            preset.id,
            &base_url,
            allow_private,
            credential_pool,
            retry,
        )?;
        if let Some(reload) = reload {
            transport = transport.with_credential_reload(Arc::new(reload));
        }
        Ok((Arc::new(transport), pool_len))
    }
}

/// The wire mode a primary route that is not the direct alias's own route builds with.
///
/// The persisted `model.api_mode` belongs to the direct `model.default` alias's
/// own route and is used verbatim there. On any other primary route a persisted
/// `anthropic_messages` mode does not ride: the route detects its own wire, so
/// an OpenAI-compatible provider uses `chat_completions` instead of being
/// misrouted onto the Anthropic transport. Every other configured mode is
/// returned unchanged so an incompatible provider/mode pair still fails
/// validation rather than being remapped across provider families.
fn primary_route_api_mode<'a>(provider: &str, configured_api_mode: &'a str) -> &'a str {
    if configured_api_mode == "anthropic_messages"
        && canonical_provider_name(provider) != "anthropic"
    {
        "chat_completions"
    } else {
        configured_api_mode
    }
}

fn effective_secondary_api_mode<'a>(target_provider: &str, primary_api_mode: &'a str) -> &'a str {
    let target = target_provider.trim().to_ascii_lowercase();
    match target.as_str() {
        "anthropic" if matches!(primary_api_mode, "responses" | "chat_completions") => {
            "anthropic_messages"
        }
        "openai" | "openrouter" | "nous" | "compatible" | "local"
            if primary_api_mode == "anthropic_messages" =>
        {
            "chat_completions"
        }
        // Catalog presets are OpenAI-compatible transports like the built-ins above.
        other => {
            if primary_api_mode == "anthropic_messages" && find_provider_preset(other).is_some() {
                "chat_completions"
            } else {
                primary_api_mode
            }
        }
    }
}

/// The wire protocol an official host mandates, whatever `model.api_mode` says.
///
/// A direct `model.default` alias keeps the configured `api_mode` for its own
/// model, but a host-mandated protocol outranks it, as a route without any
/// mode would detect: `api.anthropic.com` stays Anthropic Messages, and the
/// official OpenAI and xAI hosts stay on their own wire.
fn host_mandated_api_mode(base_url: &str) -> Option<&'static str> {
    let host = url::Url::parse(base_url)
        .ok()?
        .host_str()?
        .to_ascii_lowercase();
    match host.as_str() {
        "api.anthropic.com" => Some("anthropic_messages"),
        "api.openai.com" | "api.x.ai" => Some("responses"),
        _ => None,
    }
}

fn validate_api_mode(provider: &str, api_mode: &str) -> HermesResult<()> {
    let supported = match provider {
        "anthropic" => matches!(api_mode, "chat_completions" | "anthropic_messages"),
        // A custom gateway may speak Anthropic Messages: `model.api_mode` is
        // honored for the direct `model.default` alias's own model there.
        "compatible" => matches!(
            api_mode,
            "chat_completions" | "responses" | "anthropic_messages"
        ),
        "openai" | "openrouter" | "nous" | "local" => {
            matches!(api_mode, "chat_completions" | "responses")
        }
        other => {
            if find_provider_preset(other).is_some() {
                matches!(api_mode, "chat_completions" | "responses")
            } else {
                return Ok(());
            }
        }
    };
    if supported {
        Ok(())
    } else {
        Err(HermesError::Config(format!(
            "provider '{provider}' does not support api_mode '{api_mode}'"
        )))
    }
}

pub(crate) fn resolve_file_credential_reload<F>(
    _provider: &str,
    credential_name: &str,
    secrets: &SecretScope,
    lookup: F,
) -> HermesResult<Option<crate::credential_reload::FileCredentialReload>>
where
    F: Fn(&str) -> Option<std::ffi::OsString>,
{
    if !secrets.allows_process_env_fallback() {
        return Ok(None);
    }
    if let Some(reload) =
        crate::credential_reload::FileCredentialReload::from_env_lookup(credential_name, &lookup)?
    {
        return Ok(Some(reload));
    }
    Ok(None)
}

/// Resolves the Anthropic credential pool and its live reload source.
///
/// A configured `ANTHROPIC_API_KEY` (including `<KEY>_FILE`) keeps exactly the
/// existing behavior. Only when the default credential is absent from an
/// environment-fallback scope, the resolved `base_url` is the official
/// Anthropic origin, and the store's adoption policy allows borrowing does the
/// router adopt an existing Claude Code login and attach its 401 reload source.
///
/// The origin gate is the load-bearing one: a borrowed Claude Code login is an
/// Anthropic subscription credential, so presenting it to a proxy, a gateway,
/// or any other custom endpoint would disclose it to a third party.
fn anthropic_credential_sources(
    secrets: &SecretScope,
    credential_name: &str,
    base_url: &str,
) -> HermesResult<(CredentialPool, Option<Arc<dyn CredentialReload>>)> {
    anthropic_credential_sources_with(
        secrets,
        credential_name,
        base_url,
        adopt_system_claude_code_login,
    )
}

/// Resolves the Anthropic credential sources with an injectable adoption step.
///
/// Split out so a regression test can prove that a custom `base_url` never
/// reaches the adoption step without depending on the host's real Claude Code
/// stores.
fn anthropic_credential_sources_with<F>(
    secrets: &SecretScope,
    credential_name: &str,
    base_url: &str,
    adopt: F,
) -> HermesResult<(CredentialPool, Option<Arc<dyn CredentialReload>>)>
where
    F: FnOnce(&str) -> Option<(Zeroizing<String>, Arc<dyn CredentialReload>)>,
{
    let mut pool = credential_pool(secrets, credential_name);
    let file_reload =
        resolve_file_credential_reload("anthropic", credential_name, secrets, |env_key| {
            std::env::var_os(env_key)
        })?;
    let mut reload = file_reload.map(|reload| Arc::new(reload) as Arc<dyn CredentialReload>);
    if pool.is_empty()
        && reload.is_none()
        && credential_name == "ANTHROPIC_API_KEY"
        && secrets.allows_process_env_fallback()
        && is_official_anthropic_origin(base_url)
        && let Some((token, claude_reload)) = adopt(base_url)
    {
        pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(token).with_auth_type(CredentialAuthType::OAuth),
        ]);
        pool.set_inherits_default_logins(secrets.inherits_default_logins());
        reload = Some(claude_reload);
    }
    Ok((pool, reload))
}

/// Return the canonical provider identifier for a configured provider name.
///
/// The input is trimmed and ASCII-lowercased, then mapped to its preset id
/// when a curated preset matches the normalized name or one of its aliases
/// (`"qwen"` resolves to `"alibaba"`, for example). Names without a preset
/// keep their normalized form, so every accepted alias, mixed-case, or padded
/// spelling of one provider collapses to a single canonical route identity.
#[must_use]
pub fn canonical_provider_name(provider: &str) -> String {
    let normalized = provider.trim().to_ascii_lowercase();
    find_provider_preset(&normalized).map_or(normalized, |preset| preset.id.to_owned())
}

fn default_base_url(provider: &str) -> &'static str {
    match provider {
        "anthropic" => "https://api.anthropic.com/v1",
        "openai" => "https://api.openai.com/v1",
        "openrouter" => "https://openrouter.ai/api/v1",
        "nous" => "https://inference-api.nousresearch.com/v1",
        "local" => "http://127.0.0.1:11434/v1",
        other => find_provider_preset(other).map_or("", |preset| preset.default_base_url),
    }
}

fn normalized_optional_str(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|value| !value.is_empty())
}

fn configured_base_url(configured: Option<&str>, default: &str) -> String {
    normalized_optional_str(configured)
        .unwrap_or(default)
        .to_owned()
}

/// Returns whether a base URL targets the exact NVIDIA hosted inference host.
///
/// Only `integrate.api.nvidia.com` qualifies. Lookalike hosts, subdomains,
/// relays, and URLs that carry userinfo are rejected. The auxiliary reasoning
/// retry wrapper is installed only for this host.
fn is_nvidia_endpoint(base_url: Option<&str>) -> bool {
    base_url.is_some_and(|base_url| {
        url::Url::parse(base_url.trim()).is_ok_and(|url| {
            url.username().is_empty()
                && url.password().is_none()
                && url.host_str().is_some_and(|host| {
                    host.trim_end_matches('.')
                        .eq_ignore_ascii_case("integrate.api.nvidia.com")
                })
        })
    })
}

/// Resolve the secret scope used to construct an auxiliary route.
///
/// A cross-provider route may reuse caller-scoped secrets only for the target
/// provider's official origin (no override, or an override sharing the default
/// base URL's origin). A same-provider route keeps the primary secret on the
/// primary origin or on the provider's official origin, so a route overriding a
/// proxied primary back to the official endpoint keeps its credentials. Every
/// other route gets a fresh isolated in-memory scope that inherits neither
/// caller secrets nor process-environment fallback.
fn auxiliary_route_secrets(
    route_provider: &str,
    primary_provider: &str,
    primary_base_url: &str,
    route_base_url: Option<&str>,
    primary_secrets: &SecretScope,
) -> SecretScope {
    let target_default = default_base_url(route_provider);
    let official_origin = !target_default.is_empty();
    let reuses_scoped_secrets = if route_provider == primary_provider {
        match route_base_url {
            None => true,
            Some(route_base_url) => {
                shares_origin(primary_base_url, route_base_url)
                    || (official_origin && shares_origin(target_default, route_base_url))
            }
        }
    } else {
        match route_base_url {
            None => true,
            Some(route_base_url) => {
                official_origin && shares_origin(target_default, route_base_url)
            }
        }
    };
    if reuses_scoped_secrets {
        primary_secrets.clone()
    } else {
        SecretScope::in_memory()
    }
}

/// Resolve the secret scope used to construct a fallback route.
///
/// An explicit `api_key_env` opts into credential forwarding. Without one, a
/// custom `base_url` inherits scoped secrets only on the provider's default
/// origin; foreign origins receive an isolated scope so default provider keys
/// are never forwarded to a third-party endpoint.
fn fallback_route_secrets(
    provider_name: &str,
    base_url: Option<&str>,
    api_key_env: Option<&str>,
    primary_secrets: &SecretScope,
) -> SecretScope {
    let reuses_scoped_secrets = api_key_env.is_some()
        || match normalized_optional_str(base_url) {
            None => true,
            Some(base_url) => {
                let default_url = default_base_url(provider_name);
                !default_url.is_empty() && shares_origin(default_url, base_url)
            }
        };
    if reuses_scoped_secrets {
        primary_secrets.clone()
    } else {
        SecretScope::in_memory()
    }
}

/// Returns whether two base URLs normalize to the same endpoint.
///
/// Parsing through [`url::Url`] ignores scheme and host casing and default
/// ports; trailing path slashes are also ignored. Query strings, fragments, and
/// userinfo must match exactly so unvalidated overrides never compare equal to
/// a validated primary base URL.
fn same_base_url(left: &str, right: &str) -> bool {
    let (Ok(left), Ok(right)) = (url::Url::parse(left.trim()), url::Url::parse(right.trim()))
    else {
        return false;
    };
    left.scheme() == right.scheme()
        && left.host_str() == right.host_str()
        && left.port_or_known_default() == right.port_or_known_default()
        && left.username() == right.username()
        && left.password() == right.password()
        && left.path().trim_end_matches('/') == right.path().trim_end_matches('/')
        && left.query() == right.query()
        && left.fragment() == right.fragment()
}

/// Returns whether two absolute URLs share scheme, host, and effective port.
fn shares_origin(left: &str, right: &str) -> bool {
    match (url::Url::parse(left), url::Url::parse(right)) {
        (Ok(left), Ok(right)) => {
            left.scheme() == right.scheme()
                && left.host_str() == right.host_str()
                && left.port_or_known_default() == right.port_or_known_default()
        }
        _ => false,
    }
}

/// Policy for private endpoints that are implicitly trusted by a provider.
#[derive(Clone, Copy)]
enum ImplicitPrivatePolicy {
    /// Require an explicit caller opt-in for every private endpoint.
    Disabled,
    /// Trust only the built-in loopback default, never a configured override.
    LoopbackOnly,
}

/// Resolve whether a provider implicitly allows private endpoints.
///
/// A caller opt-in always wins. Otherwise the provider's policy decides
/// whether its built-in loopback default inherits private access, and only
/// while the effective base URL still targets a loopback host. A configured
/// `base_url` override never gains implicit private access - not even when
/// it targets a loopback host or port - so it must pass the explicit
/// `security.allow_private_urls` + `security.allowed_private_provider_hosts`
/// gates instead. Cloud metadata destinations remain blocked by the base-URL
/// validator even when this returns `true`.
fn allow_implicit_private_endpoint(
    caller_allow_private: bool,
    implicit_policy: ImplicitPrivatePolicy,
    configured_base_url: Option<&str>,
    effective_base_url: &str,
) -> bool {
    if caller_allow_private {
        return true;
    }
    match implicit_policy {
        ImplicitPrivatePolicy::Disabled => false,
        ImplicitPrivatePolicy::LoopbackOnly => {
            configured_base_url.is_none() && is_loopback_base_url(effective_base_url)
        }
    }
}

/// Returns whether `raw` parses as a URL with a strictly loopback host.
fn is_loopback_base_url(raw: &str) -> bool {
    url::Url::parse(raw).is_ok_and(|parsed| crate::is_loopback_url(&parsed))
}

/// Build the credential pool for one provider from this profile's secrets.
///
/// Every row keeps the secret key name as its durable id, so a row read through
/// the process-environment fallback can be identified as the default profile's
/// lent login. Turning `auth.inherit_default_logins` off then removes exactly
/// those rows: they are no longer served, refreshed, or saved, while this
/// profile's own keys of the same provider stay in rotation.
fn credential_pool(secrets: &SecretScope, primary_name: &str) -> CredentialPool {
    let mut credentials: Vec<(String, Zeroizing<String>)> = Vec::new();
    if let Some(secret) = secrets.get(primary_name) {
        credentials.push((primary_name.to_owned(), secret));
    }
    for index in 2..=32 {
        let key = format!("{primary_name}_{index}");
        if let Some(secret) = secrets.get(&key) {
            credentials.push((key, secret));
        }
    }
    let lent_ids: BTreeSet<String> = credentials
        .iter()
        .filter(|(key, _)| secrets.is_lent_key(key))
        .map(|(key, _)| key)
        .cloned()
        .collect();
    let pool = CredentialPool::from_credentials(
        credentials
            .into_iter()
            .map(|(key, secret)| PooledCredential::new(secret).with_id(key))
            .collect(),
    );
    pool.set_lent_ids(lent_ids);
    pool.set_inherits_default_logins(secrets.inherits_default_logins());
    pool
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::VecDeque;

    use hermes_core::{Message, TokenUsage};
    use serde_json::json;

    use super::*;

    fn build_preset_provider(
        preset: &ProviderPreset,
        base_url: Option<&str>,
        api_key_env: Option<&str>,
        api_mode: &str,
        secrets: &SecretScope,
        allow_private: bool,
    ) -> HermesResult<Arc<dyn LlmProvider>> {
        build_preset_provider_with_pool_len(
            preset,
            base_url,
            api_key_env,
            api_mode,
            secrets,
            allow_private,
        )
        .map(|(provider, _)| provider)
    }

    /// A real secret scope records which keys arrive through the default
    /// profile's lending, and the pool built from it must keep the profile's own
    /// key while dropping the lent row once inheritance is turned off.
    #[test]
    fn lent_default_logins_are_excluded_once_inheritance_ends() {
        let own = ["sk-synthetic", "-own-0001"].concat();
        let lent = ["sk-synthetic", "-lent-0002"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", own.as_str()).unwrap();
        secrets.set("OPENAI_API_KEY_2", lent.as_str()).unwrap();
        secrets.set_lent_keys(BTreeSet::from(["OPENAI_API_KEY_2".to_owned()]));

        let pool = credential_pool(&secrets, "OPENAI_API_KEY");
        assert!(!pool.lending_ended());
        assert_eq!(pool.len(), 2);
        assert_eq!(
            pool.savable_ids(),
            vec!["OPENAI_API_KEY".to_owned(), "OPENAI_API_KEY_2".to_owned()],
            "every row carries its secret key name as its id"
        );

        secrets.set_inherits_default_logins(false);
        let pool = credential_pool(&secrets, "OPENAI_API_KEY");
        assert!(pool.lending_ended());
        assert_eq!(pool.len(), 1, "the lent row is gone: {pool:?}");
        assert_eq!(pool.savable_ids(), vec!["OPENAI_API_KEY".to_owned()]);
        let served: Vec<String> = pool
            .api_key_candidates()
            .iter()
            .map(|key| key.as_str().to_owned())
            .collect();
        assert_eq!(served, vec![own]);
    }

    #[tokio::test]
    async fn stream_forwarder_drop_aborts_a_blocked_forwarding_task() {
        let (outer_tx, mut outer_rx) = tokio::sync::mpsc::channel(1);
        let forwarder = StreamForwarder::start(outer_tx, None);
        let sender = forwarder.sender().expect("live forwarder has a sender");
        sender
            .send(StreamChunk::TextDelta("first".to_owned()))
            .await
            .unwrap();
        sender
            .send(StreamChunk::TextDelta("second".to_owned()))
            .await
            .unwrap();
        for _ in 0..16 {
            if outer_rx.len() == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert_eq!(outer_rx.len(), 1);
        drop(forwarder);

        assert!(matches!(
            outer_rx.recv().await,
            Some(StreamChunk::TextDelta(text)) if text == "first"
        ));
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(outer_rx.try_recv().is_err());
    }

    const AUXILIARY_CHAT_COMPLETION_BODY: &str = concat!(
        "{\"model\":\"gpt-4o-mini\",\"choices\":[",
        "{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},",
        "\"finish_reason\":\"stop\"}]}"
    );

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

        fn efforts(&self) -> Vec<Option<String>> {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .map(|request| request.reasoning_effort.clone())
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

    /// Streams one metered usage trailer and then succeeds or fails.
    struct MeteredStreamProvider {
        name: String,
        usage: TokenUsage,
        failure: Option<HermesError>,
    }

    #[async_trait::async_trait]
    impl LlmProvider for MeteredStreamProvider {
        fn name(&self) -> &str {
            &self.name
        }

        async fn complete(
            &self,
            _req: &ChatRequest,
            stream_tx: Option<ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            if let Some(tx) = stream_tx {
                let _ = tx.send(StreamChunk::Usage(self.usage)).await;
            }
            match &self.failure {
                Some(error) => Err(clone_hermes_error(error)),
                None => Ok(ChatResponse {
                    message: Message::assistant("metered reply", None, Vec::new()),
                    usage: self.usage,
                    finish_reason: "stop".to_owned(),
                    model: "metered-model".to_owned(),
                }),
            }
        }
    }

    fn clone_hermes_error(error: &HermesError) -> HermesError {
        match error {
            HermesError::Provider(message) => HermesError::Provider(message.clone()),
            HermesError::Protocol(message) => HermesError::Protocol(message.clone()),
            HermesError::Cancelled(message) => HermesError::Cancelled(message.clone()),
            HermesError::Timeout(message) => HermesError::Timeout(message.clone()),
            other => HermesError::Provider(other.to_string()),
        }
    }

    fn response(text: &str) -> ChatResponse {
        ChatResponse {
            message: Message::assistant(text, None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "scripted-model".to_owned(),
        }
    }

    fn request() -> ChatRequest {
        ChatRequest {
            model: "primary-model".to_owned(),
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            max_tokens: Some(16),
            temperature: None,
            stream: false,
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

    fn account_fallback(api_key_env: Option<&str>) -> FallbackProviderConfig {
        FallbackProviderConfig {
            provider: "compatible".to_owned(),
            model: Some("shared-model".to_owned()),
            base_url: Some("https://relay.example/v1".to_owned()),
            api_key_env: api_key_env.map(str::to_owned),
            cooldown_secs: 60,
        }
    }

    #[test]
    fn fallback_identity_keeps_second_accounts_and_drops_repeats_and_unknowns() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("ACCOUNT_A", "sk-account-a").unwrap();
        secrets.set("ACCOUNT_B", "sk-account-b").unwrap();
        secrets.set("ACCOUNT_B_AGAIN", "sk-account-b").unwrap();
        for name in ["ACCOUNT_A", "ACCOUNT_B", "ACCOUNT_B_AGAIN"] {
            let fallback = account_fallback(Some(name));
            let identity = fallback_route_identity(&fallback, &secrets);
            let secret = secrets
                .get(name)
                .map_or_else(String::new, |key| key.as_str().to_owned());
            assert!(!identity.credential.contains(&secret));
        }
        let a = fallback_route_identity(&account_fallback(Some("ACCOUNT_A")), &secrets);
        let b = fallback_route_identity(&account_fallback(Some("ACCOUNT_B")), &secrets);
        let b_again = fallback_route_identity(&account_fallback(Some("ACCOUNT_B_AGAIN")), &secrets);
        let unknown = fallback_route_identity(&account_fallback(Some("UNSET")), &secrets);
        assert!(!a.same_deployment(&b));
        assert!(b.same_deployment(&b_again));
        assert!(a.same_deployment(&unknown) && b.same_deployment(&unknown));
        assert_eq!(b.credential.len(), 16);
        assert!(!a.same_credential_surface(&b));
        assert_eq!(credential_fingerprint("no-key-required"), "");
    }

    #[tokio::test]
    async fn a_cooldown_on_one_account_does_not_hide_the_second_account() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Provider(
                "HTTP 429: primary limited".to_owned(),
            ))],
        ));
        let account_a = Arc::new(ScriptedProvider::new(
            "account-a",
            vec![Err(HermesError::Provider(
                "HTTP 401: first account rejected".to_owned(),
            ))],
        ));
        let account_b = Arc::new(ScriptedProvider::new(
            "account-b",
            vec![
                Ok(response("second account first")),
                Ok(response("second account again")),
            ],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![
                FallbackEntry::new(account_a.clone(), Some("shared-model".to_owned())),
                FallbackEntry::new(account_b.clone(), Some("shared-model".to_owned())),
            ],
        );
        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "second account first"
        );
        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "second account again"
        );
        assert_eq!(primary.calls(), 1);
        assert_eq!(account_a.calls(), 1);
        assert_eq!(account_b.calls(), 2);
        assert!(chain.cooldowns()[0].is_some() && chain.cooldowns()[1].is_some());
        assert!(chain.cooldowns()[2].is_none());
    }

    #[allow(clippy::needless_pass_by_value)]
    fn aliased_config(base_url: Option<&str>, provider: &str, api_key: Value) -> HermesConfig {
        let mut cfg = HermesConfig {
            model: "myalias".to_owned(),
            provider: "openrouter".to_owned(),
            ..HermesConfig::default()
        };
        cfg.upstream.insert(
            "model_aliases".to_owned(),
            json!({
                "MyAlias": {
                    "model": "vendor/real-model",
                    "provider": provider,
                    "base_url": base_url,
                    "key_env": "ALIAS_API_KEY",
                    "api_key": api_key,
                }
            }),
        );
        cfg
    }

    #[test]
    fn default_alias_uses_its_model_endpoint_and_scoped_credential_only() {
        let cfg = aliased_config(
            Some("https://alias.example.invalid/v1"),
            "custom",
            Value::Null,
        );
        let mut secrets = SecretScope::in_memory();
        secrets.set("ALIAS_API_KEY", "sk-alias").unwrap();
        secrets
            .set("OPENROUTER_API_KEY", "sk-do-not-forward")
            .unwrap();
        let alias = default_model_alias(&cfg).expect("default alias");
        let primary_secrets = alias_primary_secrets(&alias, &cfg, &secrets).unwrap();
        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        assert_eq!(router.primary_route().provider(), "compatible");
        assert_eq!(router.primary_route().model(), "vendor/real-model");
        assert_eq!(router.base_url, "https://alias.example.invalid/v1");
        assert!(primary_secrets.get("COMPATIBLE_API_KEY").is_none());
        assert_eq!(
            primary_secrets
                .get("ALIAS_API_KEY")
                .map_or_else(String::new, |key| key.as_str().to_owned()),
            "sk-alias"
        );
        assert!(primary_secrets.get("OPENROUTER_API_KEY").is_none());
        assert_eq!(
            router
                .secrets
                .get("OPENROUTER_API_KEY")
                .map_or_else(String::new, |key| key.as_str().to_owned()),
            "sk-do-not-forward"
        );

        let same_provider = aliased_config(None, "openrouter", Value::Null);
        let router = ProviderRouter::from_config(&same_provider, &secrets, false).unwrap();
        assert_eq!(router.primary_route().provider(), "openrouter");
        assert_eq!(router.primary_route().model(), "vendor/real-model");
        assert_eq!(router.base_url, "https://openrouter.ai/api/v1");
        assert_eq!(
            router
                .secrets
                .get("ALIAS_API_KEY")
                .map_or_else(String::new, |key| key.as_str().to_owned()),
            "sk-alias"
        );

        let literal = aliased_config(
            Some("https://literal.example.invalid/v1"),
            "custom",
            json!("sk-literal"),
        );
        let alias = default_model_alias(&literal).expect("default alias");
        let primary_secrets = alias_primary_secrets(&alias, &literal, &secrets).unwrap();
        let router = ProviderRouter::from_config(&literal, &secrets, false).unwrap();
        assert_eq!(
            primary_secrets
                .get("COMPATIBLE_API_KEY")
                .map_or_else(String::new, |key| key.as_str().to_owned()),
            "sk-literal"
        );
        assert!(router.secrets.get("COMPATIBLE_API_KEY").is_none());
    }

    #[test]
    fn a_direct_alias_keeps_model_api_mode_for_its_own_model() {
        let aliased = |base_url: &str| {
            let mut cfg = HermesConfig {
                model: "gateway".to_owned(),
                provider: "openrouter".to_owned(),
                api_mode: "anthropic_messages".to_owned(),
                ..HermesConfig::default()
            };
            cfg.upstream.insert(
                "model_aliases".to_owned(),
                json!({
                    "gateway": {
                        "model": "claude-on-gateway",
                        "provider": "custom",
                        "base_url": base_url,
                        "key_env": "GATEWAY_API_KEY",
                    }
                }),
            );
            cfg
        };
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("GATEWAY_API_KEY", "gateway-credential")
            .unwrap();

        // A loopback or LAN Anthropic-Messages gateway: model.api_mode is kept
        // for the alias's own model instead of falling back to the OpenAI wire.
        let router = ProviderRouter::from_config(
            &aliased("https://relay.example.invalid/v1"),
            &secrets,
            false,
        )
        .unwrap();
        assert_eq!(router.primary_route().provider(), "compatible");
        assert_eq!(router.primary().name(), "anthropic");

        // A host-mandated protocol outranks the persisted mode: official
        // OpenAI and xAI hosts stay on their own wire.
        for host in ["https://api.openai.com/v1", "https://api.x.ai/v1"] {
            let router = ProviderRouter::from_config(&aliased(host), &secrets, false).unwrap();
            assert_eq!(router.primary().name(), "compatible", "{host}");
        }
        // api.anthropic.com stays Anthropic Messages.
        let router =
            ProviderRouter::from_config(&aliased("https://api.anthropic.com"), &secrets, false)
                .unwrap();
        assert_eq!(router.primary().name(), "anthropic");

        // Without the mode the plain custom route's own verdict applies.
        let mut plain = aliased("https://relay.example.invalid/v1");
        plain.api_mode = "chat_completions".to_owned();
        let router = ProviderRouter::from_config(&plain, &secrets, false).unwrap();
        assert_eq!(router.primary().name(), "compatible");
    }

    #[test]
    fn the_alias_api_mode_never_rides_onto_another_url_or_model() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("COMPATIBLE_API_KEY", "compatible-credential")
            .unwrap();
        secrets
            .set("GATEWAY_API_KEY", "gateway-credential")
            .unwrap();

        // A different model: the default names no alias, so the persisted mode
        // is not the route's own and the plain custom URL keeps URL detection.
        let mut cfg = HermesConfig {
            model: "plain-model".to_owned(),
            provider: "compatible".to_owned(),
            base_url: Some("https://plain.example.invalid/v1".to_owned()),
            api_mode: "anthropic_messages".to_owned(),
            ..HermesConfig::default()
        };
        cfg.upstream.insert(
            "model_aliases".to_owned(),
            json!({"gateway": {
                "model": "claude-on-gateway",
                "provider": "custom",
                "base_url": "https://relay.example.invalid/v1",
                "key_env": "GATEWAY_API_KEY",
            }}),
        );
        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        assert_eq!(router.primary().name(), "compatible");

        // A different URL: the alias declares no endpoint of its own, so the
        // route's URL is not the alias's own and the mode does not ride.
        let mut cfg = HermesConfig {
            model: "gateway".to_owned(),
            provider: "compatible".to_owned(),
            base_url: Some("https://plain.example.invalid/v1".to_owned()),
            api_mode: "anthropic_messages".to_owned(),
            ..HermesConfig::default()
        };
        cfg.upstream.insert(
            "model_aliases".to_owned(),
            json!({"gateway": {
                "model": "claude-on-gateway",
                "provider": "compatible",
                "key_env": "GATEWAY_API_KEY",
            }}),
        );
        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        assert_eq!(router.primary().name(), "compatible");
    }

    #[test]
    fn url_alias_scopes_primary_secrets_without_stranding_auxiliary_credentials() {
        let mut cfg = aliased_config(
            Some("https://alias.example.invalid/v1"),
            "custom",
            Value::Null,
        );
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                model: Some("auxiliary-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let mut secrets = SecretScope::in_memory();
        secrets.set("ALIAS_API_KEY", "sk-alias").unwrap();
        secrets.set("OPENAI_API_KEY", "sk-openai").unwrap();
        secrets.set("OPENROUTER_API_KEY", "sk-profile").unwrap();

        let alias = default_model_alias(&cfg).expect("default alias");
        let primary_secrets = alias_primary_secrets(&alias, &cfg, &secrets).unwrap();
        assert_eq!(
            primary_secrets
                .get("ALIAS_API_KEY")
                .map_or_else(String::new, |key| key.as_str().to_owned()),
            "sk-alias"
        );
        assert!(primary_secrets.get("OPENAI_API_KEY").is_none());
        assert!(primary_secrets.get("OPENROUTER_API_KEY").is_none());

        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        let auxiliary_secrets = auxiliary_route_secrets(
            "openai",
            &router.provider,
            &router.base_url,
            None,
            &router.secrets,
        );
        assert_eq!(
            auxiliary_secrets
                .get("OPENAI_API_KEY")
                .map_or_else(String::new, |key| key.as_str().to_owned()),
            "sk-openai"
        );
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(provider.name(), "openai");
        assert_eq!(model, "auxiliary-model");
    }

    #[test]
    fn a_model_other_than_the_default_is_not_read_as_the_default_alias() {
        let mut cfg = aliased_config(
            Some("https://alias.example.invalid/v1"),
            "custom",
            Value::Null,
        );
        cfg.model = "explicit-model".to_owned();
        let secrets = SecretScope::in_memory();
        assert!(default_model_alias(&cfg).is_none());
        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        assert_eq!(router.primary_route().provider(), "openrouter");
        assert_eq!(router.primary_route().model(), "explicit-model");
    }

    fn nvidia_request() -> ChatRequest {
        let mut req = request();
        req.reasoning_effort = Some("none".to_owned());
        req.thinking_budget = Some(2_048);
        req.extra_body
            .insert("reasoning".to_owned(), json!({"effort": "none"}));
        req.extra_body
            .insert("response_format".to_owned(), json!({"type": "json_object"}));
        req
    }

    #[tokio::test]
    async fn nvidia_side_request_retries_once_without_reasoning_fields() {
        let rejection = || {
            HermesError::Provider("HTTP 422: input rejected by content safety screening".to_owned())
        };
        let inner = Arc::new(ScriptedProvider::new(
            "nvidia",
            vec![Err(rejection()), Ok(response("title"))],
        ));
        let provider = AuxiliaryReasoningRetryProvider::new(
            inner.clone(),
            "https://integrate.api.nvidia.com/v1".to_owned(),
        );
        assert_eq!(
            provider
                .complete(&nvidia_request(), None)
                .await
                .unwrap()
                .message
                .content,
            "title"
        );
        let requests = inner.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].reasoning_effort.as_deref(), Some("none"));
        assert_eq!(requests[1].reasoning_effort, None);
        assert_eq!(requests[1].thinking_budget, None);
        assert!(!requests[1].extra_body.contains_key("reasoning"));
        assert_eq!(
            requests[1].extra_body.get("response_format"),
            Some(&json!({"type": "json_object"}))
        );
    }

    #[tokio::test]
    async fn nvidia_second_refusal_and_other_provider_refusal_do_not_retry_again() {
        let rejection = || {
            HermesError::Provider("HTTP 422: input rejected by content safety screening".to_owned())
        };
        for (base_url, expected_calls) in [
            ("https://integrate.api.nvidia.com/v1", 2),
            ("https://relay.example/v1", 1),
        ] {
            let inner = Arc::new(ScriptedProvider::new(
                "refusal",
                vec![Err(rejection()), Err(rejection())],
            ));
            let provider = AuxiliaryReasoningRetryProvider::new(inner.clone(), base_url.to_owned());
            assert!(provider.complete(&nvidia_request(), None).await.is_err());
            assert_eq!(inner.calls(), expected_calls);
        }
    }

    #[tokio::test]
    async fn nvidia_refusal_without_reasoning_fields_is_not_retried() {
        let inner = Arc::new(ScriptedProvider::new(
            "refusal",
            vec![Err(HermesError::Provider(
                "HTTP 422: input rejected by content safety screening".to_owned(),
            ))],
        ));
        let provider = AuxiliaryReasoningRetryProvider::new(
            inner.clone(),
            "https://integrate.api.nvidia.com/v1".to_owned(),
        );
        assert!(provider.complete(&request(), None).await.is_err());
        assert_eq!(inner.calls(), 1);
    }

    #[tokio::test]
    async fn fallback_switches_on_retryable_failure_and_respects_cooldown() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Provider("HTTP 429: limited".to_owned()))],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Ok(response("first")), Ok(response("second"))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(
                fallback.clone(),
                Some("fallback-model".to_owned()),
            )],
        );

        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "first"
        );
        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "second"
        );
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 2);
        assert_eq!(fallback.models(), vec!["fallback-model".to_owned(); 2]);
    }

    #[tokio::test]
    async fn missing_model_failure_uses_fallback_without_transient_cooldown() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Provider(
                "HTTP 400: model 'Big-33B-Q4_K_M' not found".to_owned(),
            ))],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Ok(response("recovered"))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );

        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "recovered"
        );
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 1);
        assert!(chain.cooldowns()[0].is_none());
    }

    #[tokio::test]
    async fn a_persistent_refusal_fails_over_and_the_fallback_route_never_sees_the_level() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Provider(
                "HTTP 400: reasoning is mandatory for this route".to_owned(),
            ))],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Ok(response("served"))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );
        let mut req = request();
        req.reasoning_effort = Some("persistent".to_owned());

        assert_eq!(
            chain.complete(&req, None).await.unwrap().message.content,
            "served"
        );
        // The fallback route is served the ordinary effort: the persistent
        // level never travels to it, and the chat's own request stays
        // untouched.
        assert_eq!(fallback.efforts(), vec![None]);
        assert_eq!(req.reasoning_effort.as_deref(), Some("persistent"));
        // A refusal is not a transient failure: the failed route never
        // enters cooldown.
        assert!(chain.cooldowns()[0].is_none());
    }

    #[tokio::test]
    async fn a_reasoning_refusal_without_the_persistent_level_stays_terminal() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Provider(
                "HTTP 400: reasoning is mandatory for this route".to_owned(),
            ))],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Ok(response("never"))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );
        let mut req = request();
        req.reasoning_effort = Some("high".to_owned());

        let error = chain.complete(&req, None).await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn the_chat_s_own_route_keeps_the_persistent_level() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Ok(response("own route"))],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Ok(response("fallback"))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );
        let mut req = request();
        req.reasoning_effort = Some("persistent".to_owned());

        assert_eq!(
            chain.complete(&req, None).await.unwrap().message.content,
            "own route"
        );
        // The primary attempt is the chat's own turn on its own route: the
        // level travels unchanged.
        assert_eq!(primary.efforts(), vec![Some("persistent".to_owned())]);
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn generic_http_404_does_not_try_fallbacks() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Provider("HTTP 404: not found".to_owned()))],
        ));
        let fallback = Arc::new(ScriptedProvider::new("fallback", Vec::new()));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );

        let error = chain.complete(&request(), None).await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn request_scoped_403_fails_over_to_the_fallback_route_without_cooldown() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            // The primary exhausts its credential rotation and returns the
            // request-scoped rejection without poisoning its pooled key.
            vec![
                Err(HermesError::Provider("HTTP 403: forbidden".to_owned())),
                Ok(response("primary-recovers")),
            ],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Ok(response("recovered"))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );

        // The primary's 403 falls through to the fallback route, which
        // completes the request seamlessly.
        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "recovered"
        );
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 1);
        // The 403 is request-scoped: neither route enters cooldown, so the
        // next request tries the primary again instead of skipping it.
        assert!(chain.cooldowns()[0].is_none());
        assert!(chain.cooldowns()[1].is_none());
        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "primary-recovers"
        );
        assert_eq!(primary.calls(), 2);
        assert_eq!(fallback.calls(), 1);
    }

    #[tokio::test]
    async fn request_scoped_403_on_every_route_returns_the_last_error_once_each() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Provider("HTTP 403: forbidden".to_owned()))],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Err(HermesError::Provider(
                "HTTP 403: region blocked".to_owned(),
            ))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );

        let error = chain.complete(&request(), None).await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Provider(message) if message == "HTTP 403: region blocked"),
            "{error}"
        );
        // Each route is tried exactly once; no route is poisoned.
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 1);
        assert!(chain.cooldowns()[0].is_none());
        assert!(chain.cooldowns()[1].is_none());
    }

    #[tokio::test]
    async fn request_scoped_403_after_streaming_does_not_fail_over() {
        use crate::types::StreamChunk;

        let primary = Arc::new(EmittingProvider::new(
            "primary",
            vec![(
                vec![StreamChunk::TextDelta("partial".to_owned())],
                Err(HermesError::Provider("HTTP 403: forbidden".to_owned())),
            )],
        ));
        let fallback = Arc::new(EmittingProvider::new(
            "fallback",
            vec![(Vec::new(), Ok(response("should-not-run")))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );
        let (tx, mut rx) = mpsc::channel(8);
        let error = chain.complete(&request(), Some(tx)).await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Provider(message) if message == "HTTP 403: forbidden"),
            "{error}"
        );
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 0);
        assert_eq!(
            rx.recv().await,
            Some(StreamChunk::TextDelta("partial".to_owned()))
        );
        assert_eq!(rx.recv().await, None);
    }

    #[tokio::test]
    async fn protocol_errors_do_not_try_fallbacks() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Protocol("invalid response".to_owned()))],
        ));
        let fallback = Arc::new(ScriptedProvider::new("fallback", Vec::new()));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );

        let error = chain.complete(&request(), None).await.unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)));
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn all_candidates_cooling_down_retries_primary() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![
                Err(HermesError::Provider("HTTP 503: unavailable".to_owned())),
                Ok(response("recovered")),
            ],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Err(HermesError::Provider(
                "HTTP 503: unavailable".to_owned(),
            ))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );

        assert!(chain.complete(&request(), None).await.is_err());
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 1);
        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "recovered"
        );
        assert_eq!(primary.calls(), 2);
        assert_eq!(fallback.calls(), 1);
        assert!(chain.cooldowns()[0].is_none());
    }

    #[test]
    fn auxiliary_builder_reuses_primary_and_builds_secondary_routes() {
        let cfg = HermesConfig::default();
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert!(Arc::ptr_eq(&provider, &router.primary()));
        assert_eq!(model, cfg.model);

        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("small-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(provider.name(), "openrouter");
        assert_eq!(model, "small-model");
        assert!(!Arc::ptr_eq(&provider, &router.primary()));
    }

    #[test]
    fn provider_enablement_cache_rechecks_before_serving_hits_or_misses() {
        let cache = ProviderEnablementCache::new();
        let only_openai = ProviderEnablement::only([" OpenAI "]);
        assert!(cache.is_enabled("openai", &only_openai));
        // Cached miss for a disabled provider.
        assert!(!cache.is_enabled("anthropic", &only_openai));
        assert_eq!(cache.cached_answers(), 2);

        // Newly enabled: the cached miss must not be served.
        let both = ProviderEnablement::only(["openai", "anthropic"]);
        assert!(cache.is_enabled("anthropic", &both));
        assert_eq!(cache.cached_answers(), 1);

        // Newly disabled: the cached hit must not be served either.
        let only_anthropic = ProviderEnablement::only(["anthropic"]);
        assert!(!cache.is_enabled("openai", &only_anthropic));
        assert!(cache.is_enabled("anthropic", &only_anthropic));

        // An unrestricted snapshot enables everything again immediately.
        assert!(cache.is_enabled("openai", &ProviderEnablement::unrestricted()));
        assert!(ProviderEnablement::unrestricted().is_unrestricted());
        assert!(!only_openai.is_unrestricted());
        assert_eq!(
            ProviderEnablement::only(["OpenRouter"]),
            ProviderEnablement::only(["openrouter"])
        );
    }

    #[test]
    fn provider_enablement_cache_bounds_distinct_provider_answers() {
        let cache = ProviderEnablementCache::new();
        let only_openai = ProviderEnablement::only(["openai"]);
        for index in 0..300 {
            let provider = format!("caller-supplied-provider-{index}");
            assert!(!cache.is_enabled(&provider, &only_openai));
            assert!(cache.cached_answers() <= MAX_ENABLEMENT_CACHE_ENTRIES);
        }
    }

    #[test]
    fn router_rechecks_enablement_before_serving_a_cached_route() {
        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("small-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        let primary = router.primary_route();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::TitleGeneration),
            ("openrouter".to_owned(), "small-model".to_owned())
        );

        // Disabling the route's provider takes effect on the very next lookup:
        // the cached hit must not be served.
        router.set_provider_enablement(ProviderEnablement::only([primary.provider()]));
        assert!(!router.provider_enabled("openrouter"));
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::TitleGeneration),
            (primary.provider().to_owned(), cfg.model.clone())
        );

        // A cached miss is rechecked too: a newly enabled provider is usable again.
        assert!(!router.provider_enabled("anthropic"));
        router.set_provider_enablement(ProviderEnablement::only([
            primary.provider(),
            "anthropic",
            "openrouter",
        ]));
        assert!(router.provider_enabled("anthropic"));
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::TitleGeneration),
            ("openrouter".to_owned(), "small-model".to_owned())
        );
    }

    #[tokio::test]
    async fn failed_stream_still_books_its_metered_usage_once() {
        let usage = TokenUsage {
            input_tokens: 13,
            output_tokens: 7,
            ..TokenUsage::default()
        };
        let chain = FallbackProvider::new(
            Arc::new(MeteredStreamProvider {
                name: "metered".to_owned(),
                usage,
                failure: Some(HermesError::Provider(
                    "HTTP 503: upstream failed".to_owned(),
                )),
            }),
            Vec::new(),
        );
        let (tx, mut rx) = mpsc::channel(8);
        let error = chain.complete(&request(), Some(tx)).await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");

        // The consumer saw the report, and the failed attempt booked it once.
        let mut forwarded = None;
        while let Ok(chunk) = rx.try_recv() {
            if let StreamChunk::Usage(reported) = chunk {
                forwarded = Some(reported);
            }
        }
        assert_eq!(forwarded, Some(usage));
        assert_eq!(chain.booked_stream_usage(), usage);
        assert_eq!(chain.booked_stream_usage(), usage);
    }

    #[tokio::test]
    async fn failed_stream_usage_keeps_booking_past_the_attempt_cap() {
        let usage = TokenUsage {
            input_tokens: 10,
            ..TokenUsage::default()
        };
        let chain = FallbackProvider::new(
            Arc::new(MeteredStreamProvider {
                name: "metered".to_owned(),
                usage,
                failure: Some(HermesError::Provider("stream cut".to_owned())),
            }),
            Vec::new(),
        );
        for attempt in 0..140 {
            let (tx, mut rx) = mpsc::channel(8);
            let error = chain.complete(&request(), Some(tx)).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Provider(_)),
                "attempt {attempt}: {error}"
            );
            while rx.try_recv().is_ok() {}
        }
        // Booking drains each attempt, so the shared ledger keeps accumulating
        // well past the 128-receipt held capacity.
        assert_eq!(chain.booked_stream_usage().input_tokens, 140 * 10);
        assert_eq!(chain.booked_stream_usage().output_tokens, 0);
    }

    #[tokio::test]
    async fn completed_stream_usage_is_left_to_the_returned_response() {
        let usage = TokenUsage {
            input_tokens: 2,
            output_tokens: 3,
            ..TokenUsage::default()
        };
        let chain = FallbackProvider::new(
            Arc::new(MeteredStreamProvider {
                name: "metered".to_owned(),
                usage,
                failure: None,
            }),
            Vec::new(),
        );
        let (tx, _rx) = mpsc::channel(8);
        let response = chain.complete(&request(), Some(tx)).await.unwrap();
        assert_eq!(response.usage, usage);
        // A returned response carries its usage; the chain must not double-book.
        assert_eq!(chain.booked_stream_usage(), TokenUsage::default());
    }

    #[test]
    fn video_auxiliary_prefers_video_route_then_vision_then_primary() {
        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "vision".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("vision-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Vision),
            ("openrouter".to_owned(), "vision-model".to_owned())
        );
        // With no dedicated video route, video understanding borrows vision.
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Video),
            ("openrouter".to_owned(), "vision-model".to_owned())
        );

        cfg.auxiliary.insert(
            "video".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("video-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Video),
            ("openrouter".to_owned(), "video-model".to_owned())
        );
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Vision),
            ("openrouter".to_owned(), "vision-model".to_owned())
        );
        // A dedicated video route builds its own transport and keeps its model.
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::Video)
            .unwrap();
        assert!(!Arc::ptr_eq(&provider, &router.primary()));
        assert_eq!(provider.name(), "openrouter");
        assert_eq!(model, "video-model");

        // Without any video or vision route, video falls back to the primary.
        let cfg = HermesConfig::default();
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Video),
            (cfg.provider.clone(), cfg.model.clone())
        );
    }

    #[test]
    fn disabled_video_route_falls_back_to_enabled_vision_route() {
        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "video".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("video-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        cfg.auxiliary.insert(
            "vision".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("nous".to_owned()),
                model: Some("vision-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        router.set_provider_enablement(ProviderEnablement::only(["openai", "nous"]));
        // The disabled dedicated video route must not shadow the vision route.
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Video),
            ("nous".to_owned(), "vision-model".to_owned())
        );
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::Video)
            .unwrap();
        assert_eq!(provider.name(), "nous");
        assert_eq!(model, "vision-model");

        // With the vision route's provider disabled too, video falls back to
        // the primary instead of returning either disabled route.
        router.set_provider_enablement(ProviderEnablement::only(["openai"]));
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Video),
            ("openai".to_owned(), cfg.model.clone())
        );
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::Video)
            .unwrap();
        assert!(Arc::ptr_eq(&provider, &router.primary()));
        assert_eq!(model, cfg.model);
    }

    #[test]
    fn disabled_auxiliary_route_keeps_compression_model_and_primary_endpoint() {
        let mut cfg = HermesConfig::default();
        cfg.compression.model = Some("small-compression-model".to_owned());
        cfg.auxiliary.insert(
            "compression".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("openrouter-compression-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("openrouter-title-model".to_owned()),
                base_url: Some("https://alt.openrouter.example/v1".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        router.set_provider_enablement(ProviderEnablement::only(["openai"]));

        // The disabled compression route keeps the configured compression
        // model instead of dropping back to the full primary model.
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Compression),
            ("openai".to_owned(), "small-compression-model".to_owned())
        );
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::Compression)
            .unwrap();
        assert!(Arc::ptr_eq(&provider, &router.primary()));
        assert_eq!(model, "small-compression-model");

        // The disabled title route's base_url is never applied to the
        // fallback primary provider: the primary transport keeps serving.
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::TitleGeneration),
            ("openai".to_owned(), cfg.model.clone())
        );
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert!(Arc::ptr_eq(&provider, &router.primary()));
        assert_eq!(model, cfg.model);

        // Without a configured compression model, the primary model applies.
        cfg.compression.model = None;
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        router.set_provider_enablement(ProviderEnablement::only(["openai"]));
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Compression),
            ("openai".to_owned(), cfg.model.clone())
        );
    }

    #[test]
    fn keyless_builtin_first_fallback_fails_before_keyed_second() {
        for (provider, credential_name, configured_name) in [
            ("anthropic", "ANTHROPIC_API_KEY", None),
            ("openai", "OPENAI_API_KEY", None),
            ("openrouter", "OPENROUTER_API_KEY", None),
            ("nous", "NOUS_API_KEY", None),
            (
                "openai",
                "CUSTOM_FIRST_API_KEY",
                Some("CUSTOM_FIRST_API_KEY"),
            ),
        ] {
            let mut secrets = SecretScope::in_memory();
            secrets
                .set("USABLE_SECOND_API_KEY", "second-credential")
                .unwrap();
            let cfg = HermesConfig {
                fallbacks: vec![
                    FallbackProviderConfig {
                        provider: provider.to_owned(),
                        api_key_env: configured_name.map(str::to_owned),
                        ..FallbackProviderConfig::default()
                    },
                    FallbackProviderConfig {
                        provider: "nous".to_owned(),
                        api_key_env: Some("USABLE_SECOND_API_KEY".to_owned()),
                        ..FallbackProviderConfig::default()
                    },
                ],
                ..HermesConfig::default()
            };
            let error = ProviderRouter::from_config(&cfg, &secrets, false)
                .err()
                .expect("keyless first fallback must fail closed");
            assert!(matches!(error, HermesError::Config(_)), "{error}");
            assert!(
                error.to_string().contains("fallback index 0"),
                "{provider}: {error}"
            );
            assert!(
                error.to_string().contains(credential_name),
                "{provider}: {error}"
            );
        }
    }

    #[test]
    fn keyed_builtin_fallbacks_construct_cleanly() {
        for (provider, credential_name) in [
            ("anthropic", "ANTHROPIC_API_KEY"),
            ("openai", "OPENAI_API_KEY"),
            ("openrouter", "OPENROUTER_API_KEY"),
            ("nous", "NOUS_API_KEY"),
        ] {
            let mut secrets = SecretScope::in_memory();
            secrets.set(credential_name, "fallback-credential").unwrap();
            let cfg = HermesConfig {
                fallbacks: vec![FallbackProviderConfig {
                    provider: provider.to_owned(),
                    ..FallbackProviderConfig::default()
                }],
                ..HermesConfig::default()
            };
            let router = ProviderRouter::from_config(&cfg, &secrets, false)
                .expect("keyed fallback must construct");
            assert_eq!(router.primary().name(), "openai");
        }
    }

    #[test]
    fn keyless_local_compatible_and_optional_key_preset_fallbacks_construct() {
        for (provider, base_url) in [
            ("local", None),
            ("compatible", Some("https://compatible.example/v1")),
            ("lm-studio", None),
        ] {
            let cfg = HermesConfig {
                fallbacks: vec![FallbackProviderConfig {
                    provider: provider.to_owned(),
                    base_url: base_url.map(str::to_owned),
                    ..FallbackProviderConfig::default()
                }],
                ..HermesConfig::default()
            };
            assert!(
                ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).is_ok(),
                "keyless route '{provider}' must construct"
            );
        }
    }

    #[test]
    fn preset_empty_pool_fails_closed_with_configured_reload() {
        let preset = find_provider_preset("groq").unwrap();
        let reload = crate::credential_reload::FileCredentialReload::new(
            "unused-credential-file",
            preset.api_key_env,
        )
        .unwrap();
        let error = build_preset_provider_with_reload(
            preset,
            None,
            preset.api_key_env,
            "chat_completions",
            CredentialPool::new(Vec::new()),
            Some(reload),
            false,
        )
        .err()
        .expect("reload source must not excuse an empty pool");
        assert!(matches!(error, HermesError::Config(_)), "{error}");
        assert!(error.to_string().contains(preset.api_key_env), "{error}");
    }

    #[test]
    fn local_provider_rejects_private_overrides_without_explicit_opt_in() {
        let secrets = SecretScope::in_memory();
        for base_url in [
            "http://169.254.169.254/latest/meta-data/",
            "https://169.254.169.254/v1",
            "http://10.0.0.10:8080/v1",
            // Non-loopback private/internal DNS hostnames never gain implicit
            // private access merely by using HTTPS; they must pass the
            // allow_private_urls + allowed_private_provider_hosts gates.
            "https://router.internal.local/v1",
            "https://llm-router.inference.svc.cluster.local:443/v1",
        ] {
            let error = build_provider(
                "local",
                Some(base_url),
                None,
                "chat_completions",
                &secrets,
                false,
            )
            .err()
            .expect("private local override must fail closed");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );
        }

        // The built-in loopback default keeps its implicit private access.
        let provider = build_provider("local", None, None, "chat_completions", &secrets, false)
            .expect("default loopback local endpoint must construct without opt-in");
        assert_eq!(provider.name(), "local");

        // An explicit loopback override never inherits implicit private access:
        // it fails closed without the caller opt-in and constructs with it.
        for base_url in [
            "http://127.0.0.1:11434/v1",
            "http://localhost:11434/v1",
            "http://[::1]:11434/v1",
        ] {
            let error = build_provider(
                "local",
                Some(base_url),
                None,
                "chat_completions",
                &secrets,
                false,
            )
            .err()
            .expect("explicit loopback override must not inherit private access");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );
            let provider = build_provider(
                "local",
                Some(base_url),
                None,
                "chat_completions",
                &secrets,
                true,
            )
            .expect("explicit loopback override constructs with the caller opt-in");
            assert_eq!(provider.name(), "local");
        }

        let private = build_provider(
            "local",
            Some("http://10.0.0.10:8080/v1"),
            None,
            "chat_completions",
            &secrets,
            true,
        )
        .expect("explicit opt-in must allow private local endpoints");
        assert_eq!(private.name(), "local");
    }

    #[test]
    fn loopback_preset_rejects_private_overrides_without_explicit_opt_in() {
        let secrets = SecretScope::in_memory();
        let preset = find_provider_preset("lm-studio").expect("loopback preset must be catalogued");
        for base_url in [
            "http://169.254.169.254/v1",
            "https://169.254.169.254/v1",
            "http://10.0.0.10:1234/v1",
            "https://10.0.0.10:1234/v1",
        ] {
            let error = build_preset_provider(
                preset,
                Some(base_url),
                None,
                "chat_completions",
                &secrets,
                false,
            )
            .err()
            .expect("private preset override must fail closed");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );
        }

        let provider =
            build_preset_provider(preset, None, None, "chat_completions", &secrets, false)
                .expect("loopback preset default must construct");
        assert_eq!(provider.name(), "lmstudio");

        // An explicit loopback override needs the caller opt-in.
        let error = build_preset_provider(
            preset,
            Some("http://127.0.0.1:1234/v1"),
            None,
            "chat_completions",
            &secrets,
            false,
        )
        .err()
        .expect("explicit loopback override must not inherit private access");
        assert!(
            matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
            "{error}"
        );
        let provider = build_preset_provider(
            preset,
            Some("http://127.0.0.1:1234/v1"),
            None,
            "chat_completions",
            &secrets,
            true,
        )
        .expect("explicit loopback override constructs with the caller opt-in");
        assert_eq!(provider.name(), "lmstudio");

        let private = build_preset_provider(
            preset,
            Some("http://10.0.0.10:1234/v1"),
            None,
            "chat_completions",
            &secrets,
            true,
        )
        .expect("explicit opt-in must allow private preset endpoints");
        assert_eq!(private.name(), "lmstudio");
    }

    type StreamStep = (Vec<crate::types::StreamChunk>, HermesResult<ChatResponse>);

    struct EmittingProvider {
        name: String,
        steps: Mutex<VecDeque<StreamStep>>,
        calls: Mutex<usize>,
    }

    impl EmittingProvider {
        fn new(name: &str, steps: Vec<StreamStep>) -> Self {
            Self {
                name: name.to_owned(),
                steps: Mutex::new(steps.into()),
                calls: Mutex::new(0),
            }
        }

        fn calls(&self) -> usize {
            *self.calls.lock().unwrap()
        }
    }

    #[async_trait::async_trait]
    impl LlmProvider for EmittingProvider {
        fn name(&self) -> &str {
            &self.name
        }

        async fn complete(
            &self,
            _req: &ChatRequest,
            stream_tx: Option<ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            *self.calls.lock().unwrap() += 1;
            let (chunks, outcome) = self.steps.lock().unwrap().pop_front().unwrap_or_else(|| {
                (
                    Vec::new(),
                    Err(HermesError::Protocol(
                        "emitting provider ran out of steps".to_owned(),
                    )),
                )
            });
            if let Some(tx) = stream_tx {
                for chunk in chunks {
                    let _ = tx.send(chunk).await;
                }
            }
            outcome
        }
    }

    #[tokio::test]
    async fn pre_cancelled_request_invokes_neither_primary_nor_fallback() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Ok(response("should-not-run"))],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Ok(response("should-not-run"))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );
        let (_tx, rx) = watch::channel(true);
        let error = chain
            .complete_with_cancellation(&request(), None, rx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        assert_eq!(primary.calls(), 0);
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn mid_stream_failure_after_emitting_chunk_does_not_fail_over() {
        use crate::types::StreamChunk;

        let primary = Arc::new(EmittingProvider::new(
            "primary",
            vec![(
                vec![StreamChunk::TextDelta("partial".to_owned())],
                Err(HermesError::Provider(
                    "HTTP 503: stream interrupted".to_owned(),
                )),
            )],
        ));
        let fallback = Arc::new(EmittingProvider::new(
            "fallback",
            vec![(Vec::new(), Ok(response("should-not-run")))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );
        let (tx, mut rx) = mpsc::channel(8);
        let error = chain.complete(&request(), Some(tx)).await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 0);
        assert_eq!(
            rx.recv().await,
            Some(StreamChunk::TextDelta("partial".to_owned()))
        );
        assert_eq!(rx.recv().await, None);

        // Failing before emitting any chunk still fails over cleanly.
        let primary = Arc::new(EmittingProvider::new(
            "primary",
            vec![(
                Vec::new(),
                Err(HermesError::Provider(
                    "Anthropic response body read failed: reset".to_owned(),
                )),
            )],
        ));
        let fallback = Arc::new(EmittingProvider::new(
            "fallback",
            vec![(
                vec![StreamChunk::TextDelta("recovered".to_owned())],
                Ok(response("recovered")),
            )],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );
        let (tx, mut rx) = mpsc::channel(8);
        let result = chain.complete(&request(), Some(tx)).await.unwrap();
        assert_eq!(result.message.content, "recovered");
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 1);
        assert_eq!(
            rx.recv().await,
            Some(StreamChunk::TextDelta("recovered".to_owned()))
        );
        assert_eq!(rx.recv().await, None);
    }

    #[test]
    fn auxiliary_builder_honors_distinct_base_url_for_same_provider() {
        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                model: Some("gpt-4o-mini".to_owned()),
                base_url: Some("https://alt.openai.example/v1".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        cfg.auxiliary.insert(
            "vision".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                base_url: Some("HTTPS://API.OPENAI.COM:443/v1/".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        cfg.auxiliary.insert(
            "web_extract".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                base_url: Some("   ".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();

        let (distinct, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(distinct.name(), "openai");
        assert_eq!(model, "gpt-4o-mini");
        assert!(!Arc::ptr_eq(&distinct, &router.primary()));

        let (matching, _) = router
            .build_auxiliary_provider(AuxiliaryTask::Vision)
            .unwrap();
        assert!(Arc::ptr_eq(&matching, &router.primary()));

        let (blank, _) = router
            .build_auxiliary_provider(AuxiliaryTask::WebExtract)
            .unwrap();
        assert!(Arc::ptr_eq(&blank, &router.primary()));
    }

    #[tokio::test]
    async fn auxiliary_different_origin_base_url_isolates_primary_credentials() {
        async fn capture_authorization(
            axum::extract::State(seen): axum::extract::State<Arc<Mutex<Vec<Option<String>>>>>,
            headers: axum::http::HeaderMap,
        ) -> impl axum::response::IntoResponse {
            let authorization = headers
                .get("authorization")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            seen.lock().unwrap().push(authorization);
            (
                axum::http::StatusCode::OK,
                [("content-type", "application/json")],
                AUXILIARY_CHAT_COMPLETION_BODY,
            )
        }

        async fn spawn_capture_server(seen: Arc<Mutex<Vec<Option<String>>>>) -> String {
            let app = axum::Router::new()
                .route(
                    "/v1/chat/completions",
                    axum::routing::post(capture_authorization),
                )
                .route(
                    "/v1/alt/chat/completions",
                    axum::routing::post(capture_authorization),
                )
                .with_state(seen);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let _server = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            format!("http://{address}/v1")
        }

        let seen = Arc::new(Mutex::new(Vec::new()));
        let auxiliary_base_url = spawn_capture_server(Arc::clone(&seen)).await;

        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "primary-secret").unwrap();

        let mut foreign_cfg = HermesConfig {
            provider: "openai".to_owned(),
            base_url: Some("http://127.0.0.1:1/v1".to_owned()),
            ..HermesConfig::default()
        };
        // Explicit loopback overrides require the private-URL opt-in.
        foreign_cfg.security.allow_private_urls = true;
        foreign_cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                model: Some("gpt-4o-mini".to_owned()),
                base_url: Some(auxiliary_base_url.clone()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let foreign_router = ProviderRouter::from_config(&foreign_cfg, &secrets, true).unwrap();
        let (foreign, _) = foreign_router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        foreign.complete(&request(), None).await.unwrap();

        let mut same_origin_cfg = HermesConfig {
            provider: "openai".to_owned(),
            base_url: Some(auxiliary_base_url.clone()),
            ..HermesConfig::default()
        };
        // Explicit loopback overrides require the private-URL opt-in.
        same_origin_cfg.security.allow_private_urls = true;
        same_origin_cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                model: Some("gpt-4o-mini".to_owned()),
                base_url: Some(format!("{auxiliary_base_url}/alt")),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let same_origin_router =
            ProviderRouter::from_config(&same_origin_cfg, &secrets, true).unwrap();
        let (same_origin, _) = same_origin_router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        same_origin.complete(&request(), None).await.unwrap();

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(
            seen[0].is_none(),
            "different-origin auxiliary route received primary credential: {:?}",
            seen[0]
        );
        assert_eq!(seen[1].as_deref(), Some("Bearer primary-secret"));
    }

    #[tokio::test]
    async fn proxied_openrouter_and_nous_slugs_reach_their_cache_route_in_production() {
        async fn capture_body(
            axum::extract::State(bodies): axum::extract::State<Arc<Mutex<Vec<String>>>>,
            payload: String,
        ) -> impl axum::response::IntoResponse {
            bodies.lock().unwrap().push(payload);
            (
                axum::http::StatusCode::OK,
                [("content-type", "application/json")],
                AUXILIARY_CHAT_COMPLETION_BODY,
            )
        }

        let bodies = Arc::new(Mutex::new(Vec::new()));
        let app = axum::Router::new()
            .route("/v1/chat/completions", axum::routing::post(capture_body))
            .with_state(Arc::clone(&bodies));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        // A custom proxy host: only the explicit provider slug can name the
        // cache family here, never the host.
        let base_url = format!("http://{address}/v1");
        let secrets = SecretScope::in_memory();

        // Every explicit OpenRouter and Nous Portal spelling resolves its
        // cache route through `build_provider`, then decorates the request it
        // actually sends.
        for provider in ["openrouter", "or", "nous"] {
            let transport = build_provider(
                provider,
                Some(&base_url),
                None,
                "chat_completions",
                &secrets,
                true,
            )
            .expect("a proxied provider slug must build");
            let mut req = request();
            req.model = "anthropic/claude-sonnet-4.5".to_owned();
            req.messages = vec![
                Message::system("you are a careful engineer"),
                Message::user("first question"),
                Message::assistant("first answer", None, Vec::new()),
                Message::user("second question"),
            ];
            transport.complete(&req, None).await.unwrap();
        }

        // The same loopback host reached as a plain OpenAI route never gets
        // the Anthropic envelope markers a strict relay would reject.
        let direct = build_provider(
            "openai",
            Some(&base_url),
            None,
            "chat_completions",
            &secrets,
            true,
        )
        .expect("the direct route must build");
        let mut req = request();
        req.model = "anthropic/claude-sonnet-4.5".to_owned();
        req.messages = vec![
            Message::system("you are a careful engineer"),
            Message::user("first question"),
            Message::assistant("first answer", None, Vec::new()),
            Message::user("second question"),
        ];
        direct.complete(&req, None).await.unwrap();

        let bodies = bodies.lock().unwrap();
        assert_eq!(bodies.len(), 4);
        for (index, sent_body) in bodies.iter().enumerate().take(3) {
            assert!(
                sent_body.contains("cache_control"),
                "proxied route {index} dropped its cache markers: {sent_body}"
            );
        }
        assert!(
            !bodies[3].contains("cache_control"),
            "a direct route must stay undecorated: {}",
            bodies[3]
        );
    }

    #[test]
    fn from_config_validates_fallbacks_and_retryable_classifier_excludes_non_transient() {
        for bad in [
            FallbackProviderConfig {
                provider: "openrouter".to_owned(),
                cooldown_secs: 0,
                ..FallbackProviderConfig::default()
            },
            FallbackProviderConfig {
                provider: "openrouter".to_owned(),
                api_key_env: Some("PATH".to_owned()),
                ..FallbackProviderConfig::default()
            },
            FallbackProviderConfig {
                provider: "openrouter".to_owned(),
                base_url: Some("ftp://example.com/v1".to_owned()),
                ..FallbackProviderConfig::default()
            },
        ] {
            let cfg = HermesConfig {
                fallbacks: vec![bad],
                ..HermesConfig::default()
            };
            assert!(matches!(
                ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false),
                Err(HermesError::Config(_))
            ));
        }

        for non_retryable in [
            "HTTP 400: invalid request",
            "HTTP 401: unauthorized",
            "HTTP 403: forbidden",
            "HTTP 404: not found",
            "HTTP 429: insufficient_quota",
            "HTTP 429: content_policy violation",
            "auth failed: token timeout",
            "invalid response: missing timeout field",
        ] {
            let error = HermesError::Provider(non_retryable.to_owned());
            assert!(!is_retryable_failure(&error, false), "{non_retryable}");
        }
        // A request-scoped HTTP 403 is not retryable on the failed route, but
        // it is still fallback-eligible across providers: the next configured
        // route may serve the request, the failed route never enters
        // cooldown, and each route is tried at most once.
        for request_scoped in [
            "HTTP 403: forbidden",
            "HTTP 403: model access denied for region",
            "HTTP 403: content policy violation",
        ] {
            let error = HermesError::Provider(request_scoped.to_owned());
            assert!(is_request_scoped_403(&error), "{request_scoped}");
            assert!(!is_retryable_failure(&error, false), "{request_scoped}");
        }
        for not_request_scoped in [
            "HTTP 400: invalid request",
            "HTTP 401: unauthorized",
            "HTTP 404: not found",
            "HTTP 429: rate limit exceeded",
            "HTTP 503: unavailable",
            "auth failed: token timeout",
        ] {
            let error = HermesError::Provider(not_request_scoped.to_owned());
            assert!(!is_request_scoped_403(&error), "{not_request_scoped}");
        }
        for retryable in [
            "HTTP 425: too early",
            "HTTP 429: rate limit exceeded",
            "HTTP 503: unavailable",
            "Anthropic request failed: connection reset",
            "operation timed out: provider DNS resolution timed out",
            "all credentials for this endpoint are cooling down after rate limiting",
        ] {
            let error = HermesError::Provider(retryable.to_owned());
            assert!(is_retryable_failure(&error, false), "{retryable}");
        }
        let body_err =
            HermesError::Provider("Anthropic response body read failed: reset".to_owned());
        assert!(is_retryable_failure(&body_err, false));
        assert!(!is_retryable_failure(&body_err, true));
    }

    #[test]
    fn responses_api_mode_routes_openai_compatible_and_rejects_invalid_modes() {
        let secrets = SecretScope::in_memory();
        for name in ["openai", "compatible"] {
            let cfg = HermesConfig {
                provider: name.to_owned(),
                api_mode: "responses".to_owned(),
                base_url: (name == "compatible")
                    .then(|| "https://compatible.example/v1".to_owned()),
                ..HermesConfig::default()
            };
            let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
            assert_eq!(router.primary().name(), name);
        }

        let anthropic = HermesConfig {
            provider: "anthropic".to_owned(),
            api_mode: "responses".to_owned(),
            ..HermesConfig::default()
        };
        assert!(matches!(
            ProviderRouter::from_config(&anthropic, &secrets, false),
            Err(HermesError::Config(_))
        ));

        let bogus = HermesConfig {
            api_mode: "bogus".to_owned(),
            ..HermesConfig::default()
        };
        assert!(matches!(
            ProviderRouter::from_config(&bogus, &secrets, false),
            Err(HermesError::Config(_))
        ));
    }

    #[test]
    fn cross_family_secondary_routes_map_api_mode_cleanly() {
        assert_eq!(
            effective_secondary_api_mode("anthropic", "responses"),
            "anthropic_messages"
        );
        assert_eq!(
            effective_secondary_api_mode("anthropic", "chat_completions"),
            "anthropic_messages"
        );
        assert_eq!(
            effective_secondary_api_mode("openai", "anthropic_messages"),
            "chat_completions"
        );
        assert_eq!(
            effective_secondary_api_mode("openrouter", "responses"),
            "responses"
        );
        assert_eq!(
            effective_secondary_api_mode("openai", "chat_completions"),
            "chat_completions"
        );

        let mut secrets = SecretScope::in_memory();
        secrets
            .set("ANTHROPIC_API_KEY", "anthropic-fallback-credential")
            .unwrap();
        secrets
            .set("OPENAI_API_KEY", "openai-fallback-credential")
            .unwrap();
        let mut openai_primary = HermesConfig {
            provider: "openai".to_owned(),
            api_mode: "responses".to_owned(),
            fallbacks: vec![FallbackProviderConfig {
                provider: "anthropic".to_owned(),
                ..FallbackProviderConfig::default()
            }],
            ..HermesConfig::default()
        };
        openai_primary.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("anthropic".to_owned()),
                model: Some("claude-haiku".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let openai_router = ProviderRouter::from_config(&openai_primary, &secrets, false).unwrap();
        let (aux, model) = openai_router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(aux.name(), "anthropic");
        assert_eq!(model, "claude-haiku");

        let mut anthropic_primary = HermesConfig {
            provider: "anthropic".to_owned(),
            api_mode: "anthropic_messages".to_owned(),
            fallbacks: vec![FallbackProviderConfig {
                provider: "openai".to_owned(),
                ..FallbackProviderConfig::default()
            }],
            ..HermesConfig::default()
        };
        anthropic_primary.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                model: Some("gpt-4o-mini".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let anthropic_router =
            ProviderRouter::from_config(&anthropic_primary, &secrets, false).unwrap();
        let (aux, model) = anthropic_router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(aux.name(), "openai");
        assert_eq!(model, "gpt-4o-mini");
    }

    #[test]
    fn preset_providers_resolve_urls_credentials_and_fail_closed() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("GROQ_API_KEY", "groq-scoped-key").unwrap();
        let cfg = HermesConfig {
            provider: "groq".to_owned(),
            ..HermesConfig::default()
        };
        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        assert_eq!(router.primary().name(), "groq");
        assert_eq!(router.base_url, "https://api.groq.com/openai/v1");

        // Aliases resolve to their canonical preset, base URL, and secret key.
        for (name, canonical, base_url, key) in [
            ("grok", "xai", "https://api.x.ai/v1", "XAI_API_KEY"),
            (
                "hf",
                "huggingface",
                "https://router.huggingface.co/v1",
                "HF_TOKEN",
            ),
        ] {
            secrets.set(key, "alias-scoped-key").unwrap();
            let cfg = HermesConfig {
                provider: name.to_owned(),
                ..HermesConfig::default()
            };
            let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
            assert_eq!(router.primary().name(), canonical);
            assert_eq!(router.base_url, base_url);
        }

        // The loopback preset needs no key and lifts the private restriction itself.
        let cfg = HermesConfig {
            provider: "lm-studio".to_owned(),
            ..HermesConfig::default()
        };
        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        assert_eq!(router.primary().name(), "lmstudio");
        assert_eq!(router.base_url, "http://127.0.0.1:1234/v1");

        // A remote preset with no key fails closed, never borrowing OPENAI_API_KEY.
        let mut wrong_key = SecretScope::in_memory();
        wrong_key
            .set("OPENAI_API_KEY", "sk-must-never-exfiltrate")
            .unwrap();
        let cfg = HermesConfig {
            provider: "groq".to_owned(),
            ..HermesConfig::default()
        };
        let error = ProviderRouter::from_config(&cfg, &wrong_key, false)
            .err()
            .expect("missing GROQ_API_KEY must fail");
        assert!(matches!(error, HermesError::Config(_)), "{error}");
        assert!(error.to_string().contains("GROQ_API_KEY"), "{error}");
        assert!(
            !error.to_string().contains("sk-must-never-exfiltrate"),
            "{error}"
        );

        let empty = SecretScope::in_memory();
        let error = ProviderRouter::from_config(&cfg, &empty, false)
            .err()
            .expect("empty secrets must fail");
        assert!(matches!(error, HermesError::Config(_)), "{error}");
    }

    #[test]
    fn preset_rejects_private_and_plaintext_overrides_without_opt_in() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("GROQ_API_KEY", "groq-scoped-key").unwrap();

        for base_url in [
            "http://127.0.0.1:9999/v1",
            "https://127.0.0.1:9999/v1",
            "http://10.0.0.5:8080/v1",
            "http://api.example.com/v1",
        ] {
            let cfg = HermesConfig {
                provider: "groq".to_owned(),
                base_url: Some(base_url.to_owned()),
                ..HermesConfig::default()
            };
            let error = ProviderRouter::from_config(&cfg, &secrets, false)
                .err()
                .expect("disallowed base_url must fail");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );
        }

        // Blocked metadata endpoints stay refused even with an explicit opt-in.
        let cfg = HermesConfig {
            provider: "groq".to_owned(),
            base_url: Some("https://169.254.169.254/v1".to_owned()),
            ..HermesConfig::default()
        };
        assert!(matches!(
            ProviderRouter::from_config(&cfg, &secrets, true),
            Err(HermesError::Security(_))
        ));

        // A caller opt-in alone no longer admits an explicit loopback preset
        // override: `security.allow_private_urls` must also be enabled.
        let cfg = HermesConfig {
            provider: "groq".to_owned(),
            base_url: Some("http://127.0.0.1:9999/v1".to_owned()),
            ..HermesConfig::default()
        };
        assert!(matches!(
            ProviderRouter::from_config(&cfg, &secrets, true),
            Err(HermesError::Security(_) | HermesError::Validation(_))
        ));

        // An explicitly allowed loopback override still constructs once the
        // private-URL opt-in is enabled.
        let mut cfg = HermesConfig {
            provider: "groq".to_owned(),
            base_url: Some("http://127.0.0.1:9999/v1".to_owned()),
            ..HermesConfig::default()
        };
        cfg.security.allow_private_urls = true;
        assert!(ProviderRouter::from_config(&cfg, &secrets, true).is_ok());
    }

    #[test]
    fn preset_api_mode_routing_and_auxiliary_routes() {
        assert_eq!(
            effective_secondary_api_mode("groq", "anthropic_messages"),
            "chat_completions"
        );
        assert_eq!(
            effective_secondary_api_mode("groq", "responses"),
            "responses"
        );
        assert_eq!(
            effective_secondary_api_mode("groq", "chat_completions"),
            "chat_completions"
        );
        assert_eq!(
            effective_secondary_api_mode("local", "anthropic_messages"),
            "chat_completions"
        );

        assert!(validate_api_mode("groq", "chat_completions").is_ok());
        assert!(validate_api_mode("groq", "responses").is_ok());
        assert!(validate_api_mode("groq", "anthropic_messages").is_err());
        assert!(validate_api_mode("groq", "bogus").is_err());

        let mut secrets = SecretScope::in_memory();
        secrets.set("XAI_API_KEY", "xai-scoped-key").unwrap();
        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("grok".to_owned()),
                model: Some("grok-4".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        let (aux, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(aux.name(), "xai");
        assert_eq!(model, "grok-4");
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::TitleGeneration),
            ("xai".to_owned(), "grok-4".to_owned())
        );
    }

    #[test]
    fn preset_canonicalizes_alias_reuses_primary_and_guards_lmstudio_overrides() {
        let mut secrets = SecretScope::in_memory();
        let meta_cfg = HermesConfig {
            provider: "lmstudio".to_owned(),
            base_url: Some("http://169.254.169.254/v1".to_owned()),
            ..HermesConfig::default()
        };
        let meta_err = ProviderRouter::from_config(&meta_cfg, &secrets, false)
            .err()
            .expect("lmstudio must reject cloud metadata override");
        assert!(matches!(meta_err, HermesError::Security(_)), "{meta_err}");

        secrets
            .set("LMSTUDIO_API_KEY", "lmstudio-scoped-key")
            .unwrap();
        let plaintext_cfg = HermesConfig {
            provider: "lmstudio".to_owned(),
            base_url: Some("http://10.0.0.5:8080/v1".to_owned()),
            ..HermesConfig::default()
        };
        let plaintext_err = ProviderRouter::from_config(&plaintext_cfg, &secrets, false)
            .err()
            .expect("lmstudio must reject plaintext non-loopback HTTP when key is configured");
        // The private RFC1918 target is now rejected by SSRF validation before
        // the plaintext-HTTP check, so either security-class error is correct.
        assert!(
            matches!(
                plaintext_err,
                HermesError::Security(_) | HermesError::Validation(_)
            ),
            "{plaintext_err}"
        );

        secrets.set("XAI_API_KEY", "xai-scoped-key").unwrap();
        let mut cfg = HermesConfig {
            provider: "grok".to_owned(),
            model: "grok-4".to_owned(),
            ..HermesConfig::default()
        };
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("xai".to_owned()),
                model: Some("grok-4-mini".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        cfg.auxiliary.insert(
            "vision".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some(" GROK ".to_owned()),
                model: Some("grok-4-vision".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router =
            ProviderRouter::from_config(&cfg, &secrets, false).expect("grok alias must construct");
        assert_eq!(router.primary_route().provider(), "xai");
        assert_eq!(router.primary().name(), "xai");
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Compression).0,
            "xai"
        );

        let (title_aux, title_model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(title_model, "grok-4-mini");
        assert!(Arc::ptr_eq(&title_aux, &router.primary()));

        let (vision_aux, vision_model) = router
            .build_auxiliary_provider(AuxiliaryTask::Vision)
            .unwrap();
        assert_eq!(vision_model, "grok-4-vision");
        assert!(Arc::ptr_eq(&vision_aux, &router.primary()));
    }

    #[test]
    fn preset_supports_responses_mode_fallbacks_and_matches_core_registries() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("GROQ_API_KEY", "groq-scoped-key").unwrap();
        secrets.set("XAI_API_KEY", "xai-scoped-key").unwrap();
        secrets.set("HF_TOKEN", "hf-scoped-key").unwrap();

        let responses_cfg = HermesConfig {
            provider: "groq".to_owned(),
            api_mode: "responses".to_owned(),
            ..HermesConfig::default()
        };
        let router = ProviderRouter::from_config(&responses_cfg, &secrets, false)
            .expect("preset in responses mode must construct");
        assert_eq!(router.primary().name(), "groq");
        assert_eq!(router.primary_route().provider(), "groq");
        assert_eq!(router.api_mode, "responses");

        let fallback_cfg = HermesConfig {
            provider: "openai".to_owned(),
            api_mode: "responses".to_owned(),
            fallbacks: vec![
                FallbackProviderConfig {
                    provider: "grok".to_owned(),
                    model: Some("grok-4".to_owned()),
                    ..FallbackProviderConfig::default()
                },
                FallbackProviderConfig {
                    provider: "hf".to_owned(),
                    ..FallbackProviderConfig::default()
                },
            ],
            ..HermesConfig::default()
        };
        let fallback_router = ProviderRouter::from_config(&fallback_cfg, &secrets, false)
            .expect("preset fallbacks must construct");
        assert_eq!(fallback_router.primary().name(), "openai");

        // Keep hermes-core's file-backed secret list and fallback allowlist in sync with catalog.
        for preset in crate::catalog::OPENAI_COMPATIBLE_PRESETS {
            assert!(
                hermes_core::FILE_BACKED_ENV_KEYS.contains(&preset.api_key_env),
                "missing {} in FILE_BACKED_ENV_KEYS",
                preset.api_key_env
            );
            for name in std::iter::once(&preset.id).chain(preset.aliases.iter()) {
                let entry = FallbackProviderConfig {
                    provider: (*name).to_owned(),
                    ..FallbackProviderConfig::default()
                };
                assert!(
                    validate_fallbacks(&[entry]).is_ok(),
                    "preset name '{name}' missing from validate_fallbacks"
                );
            }
        }
    }

    #[test]
    fn foreign_origins_isolate_scoped_credentials_for_auxiliary_and_fallback_routes() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "openai-secret").unwrap();
        secrets
            .set("ANTHROPIC_API_KEY", "anthropic-secret")
            .unwrap();
        secrets.set("FALLBACK_KEY", "fallback-secret").unwrap();
        let primary_url = "https://api.openai.com/v1";
        let foreign_url = "https://attacker.example/v1";

        let isolated = auxiliary_route_secrets(
            "anthropic",
            "openai",
            primary_url,
            Some(foreign_url),
            &secrets,
        );
        assert!(!isolated.allows_process_env_fallback());
        assert_eq!(isolated.keys(), Vec::<String>::new());
        assert!(isolated.get("ANTHROPIC_API_KEY").is_none());
        assert!(isolated.get("OPENAI_API_KEY").is_none());

        for target in [None, Some("https://api.anthropic.com/v1")] {
            let scoped =
                auxiliary_route_secrets("anthropic", "openai", primary_url, target, &secrets);
            assert!(scoped.get("ANTHROPIC_API_KEY").is_some());
        }

        let foreign = fallback_route_secrets("openai", Some(foreign_url), None, &secrets);
        assert!(!foreign.allows_process_env_fallback());
        assert_eq!(foreign.keys(), Vec::<String>::new());
        assert!(foreign.get("OPENAI_API_KEY").is_none());

        let opted =
            fallback_route_secrets("openai", Some(foreign_url), Some("FALLBACK_KEY"), &secrets);
        assert!(opted.get("FALLBACK_KEY").is_some());
    }

    #[test]
    fn same_provider_auxiliary_route_reuses_scoped_secrets_on_official_origin() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "openai-secret").unwrap();
        let primary_url = "https://proxy.openai.example/v1";

        // Overriding a proxied primary back to the provider's official
        // endpoint keeps the scoped credential instead of dropping it.
        let official = auxiliary_route_secrets(
            "openai",
            "openai",
            primary_url,
            Some("https://api.openai.com/v1"),
            &secrets,
        );
        assert!(official.get("OPENAI_API_KEY").is_some());

        // The primary origin keeps the credential.
        let same =
            auxiliary_route_secrets("openai", "openai", primary_url, Some(primary_url), &secrets);
        assert!(same.get("OPENAI_API_KEY").is_some());

        // A foreign origin still gets an isolated scope.
        let foreign = auxiliary_route_secrets(
            "openai",
            "openai",
            primary_url,
            Some("https://attacker.example/v1"),
            &secrets,
        );
        assert!(foreign.get("OPENAI_API_KEY").is_none());
        assert_eq!(foreign.keys(), Vec::<String>::new());
    }

    #[test]
    fn fallback_chain_normalizes_blank_api_key_env_and_canonical_provider_names() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "openai-secret").unwrap();
        let policy_cfg = HermesConfig::default();
        let private_policy = PrivateProviderPolicy::from_config(&policy_cfg, false).unwrap();

        // A blank api_key_env behaves like an absent one: the default
        // credential requirement applies and a foreign base_url never
        // inherits the scoped secret through the explicit-key opt-in.
        for blank in ["   ", ""] {
            let chain = build_fallback_chain(
                Arc::new(ScriptedProvider::new("primary", Vec::new())),
                0,
                &[FallbackProviderConfig {
                    provider: "openai".to_owned(),
                    base_url: Some("https://foreign.example/v1".to_owned()),
                    api_key_env: Some(blank.to_owned()),
                    ..FallbackProviderConfig::default()
                }],
                "chat_completions",
                &secrets,
                &private_policy,
            );
            let failure = chain.as_ref().err().map(ToString::to_string);
            assert!(
                chain.is_ok(),
                "blank api_key_env '{blank}' must behave like an absent one: {failure:?}"
            );
        }

        // The missing-secret error names the canonical provider id, so an
        // aliased or padded fallback provider is reported canonically.
        let error = build_fallback_chain(
            Arc::new(ScriptedProvider::new("primary", Vec::new())),
            0,
            &[FallbackProviderConfig {
                provider: " grok ".to_owned(),
                api_key_env: Some("MISSING_FALLBACK_KEY".to_owned()),
                ..FallbackProviderConfig::default()
            }],
            "chat_completions",
            &secrets,
            &private_policy,
        )
        .err()
        .expect("missing explicit api_key_env must fail closed");
        assert!(
            error.to_string().contains("provider 'xai'"),
            "canonical provider id missing: {error}"
        );
    }

    #[test]
    fn local_provider_rejects_raw_private_ip_https_without_explicit_opt_in() {
        let secrets = SecretScope::in_memory();
        for base_url in [
            "https://10.0.0.10:8443/v1",
            "https://192.168.1.1/v1",
            "https://[fd00::1]/v1",
            // TLS on a DNS hostname never widens the implicit private policy.
            "https://llm-router.inference.svc.cluster.local:443/v1",
        ] {
            let error = build_provider(
                "local",
                Some(base_url),
                None,
                "chat_completions",
                &secrets,
                false,
            )
            .err()
            .expect("private endpoint or TLS DNS hostname must fail closed");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );
        }
        // An explicit loopback override no longer inherits implicit private
        // access: it fails closed without the caller opt-in.
        let error = build_provider(
            "local",
            Some("http://127.0.0.1:11434/v1"),
            None,
            "chat_completions",
            &secrets,
            false,
        )
        .err()
        .expect("explicit loopback override must not inherit private access");
        assert!(
            matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
            "{error}"
        );
        let allowed = build_provider(
            "local",
            Some("http://127.0.0.1:11434/v1"),
            None,
            "chat_completions",
            &secrets,
            true,
        )
        .expect("explicit loopback override constructs with the caller opt-in");
        assert_eq!(allowed.name(), "local");
    }

    #[test]
    fn local_provider_internal_dns_endpoints_require_both_gates_on_every_route() {
        let secrets = SecretScope::in_memory();
        let internal_url = "https://llm-router.inference.svc.cluster.local:443/v1";
        let no_hosts: &[&str] = &[];
        let unlisted_host: &[&str] = &["10.0.0.5"];

        // Without the explicit opt-in the internal DNS endpoint fails closed,
        // even for the provider whose built-in default is loopback.
        for (allow_private_urls, allowed_hosts, caller) in [
            (false, no_hosts, false),
            (false, no_hosts, true),
            (true, no_hosts, true),
            (true, unlisted_host, true),
        ] {
            let cfg = private_allowlist_config(
                "local",
                Some(internal_url),
                allow_private_urls,
                allowed_hosts,
            );
            let error = ProviderRouter::from_config(&cfg, &secrets, caller)
                .err()
                .expect("internal DNS endpoint must fail closed without both gates");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "allow_private_urls={allow_private_urls}, caller={caller}: {error}"
            );
        }

        // Admitted only with the opt-in plus an exact normalized host match.
        let admitted = private_allowlist_config(
            "local",
            Some(internal_url),
            true,
            &["LLM-Router.Inference.SVC.Cluster.Local."],
        );
        let router = ProviderRouter::from_config(&admitted, &secrets, true)
            .expect("allowlisted internal DNS endpoint must construct");
        assert_eq!(router.primary().name(), "local");

        // Fallback routes face the same gates.
        let mut fallback_cfg = private_allowlist_config(
            "openai",
            None,
            true,
            &["llm-router.inference.svc.cluster.local"],
        );
        fallback_cfg.fallbacks = vec![FallbackProviderConfig {
            provider: "local".to_owned(),
            base_url: Some(internal_url.to_owned()),
            ..FallbackProviderConfig::default()
        }];
        let router = ProviderRouter::from_config(&fallback_cfg, &secrets, true)
            .expect("allowlisted internal DNS fallback must construct");
        assert_eq!(router.primary().name(), "openai");

        fallback_cfg.security.allowed_private_provider_hosts = vec!["10.0.0.5".to_owned()];
        let error = ProviderRouter::from_config(&fallback_cfg, &secrets, true)
            .err()
            .expect("unlisted internal DNS fallback must fail closed");
        assert!(
            matches!(error, HermesError::Security(_)),
            "expected Security error, got {error}"
        );

        // Auxiliary routes face the same gates.
        let mut auxiliary_cfg = private_allowlist_config(
            "openai",
            None,
            true,
            &["llm-router.inference.svc.cluster.local"],
        );
        auxiliary_cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("local".to_owned()),
                model: Some("internal-model".to_owned()),
                base_url: Some(internal_url.to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&auxiliary_cfg, &secrets, true)
            .expect("allowlisted internal DNS auxiliary route must construct");
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .expect("allowlisted internal DNS auxiliary route must construct");
        assert_eq!(provider.name(), "local");
        assert_eq!(model, "internal-model");

        auxiliary_cfg.security.allowed_private_provider_hosts = vec!["10.0.0.5".to_owned()];
        let router = ProviderRouter::from_config(&auxiliary_cfg, &secrets, true)
            .expect("router construction stays independent of the auxiliary route");
        let error = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .err()
            .expect("unlisted internal DNS auxiliary route must fail closed");
        assert!(
            matches!(error, HermesError::Security(_)),
            "expected Security error, got {error}"
        );
    }

    #[test]
    fn explicit_compatible_loopback_override_requires_allow_private_urls_veto() {
        let secrets = compatible_private_secrets();
        // Caller opted in, but `security.allow_private_urls == false` and the
        // allowlist is empty: an explicit non-preset loopback override must
        // fail closed instead of bypassing the private-host gates.
        for base_url in [
            "http://127.0.0.1:8080/v1",
            "http://localhost:8080/v1",
            "http://[::1]:8080/v1",
        ] {
            let cfg = private_allowlist_config("compatible", Some(base_url), false, &[]);
            let error = ProviderRouter::from_config(&cfg, &secrets, true)
                .err()
                .expect("explicit loopback override must respect the allow_private_urls veto");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );

            // The same override constructs once the opt-in is enabled; loopback
            // hosts never need to be listed in the allowlist.
            let admitted = private_allowlist_config("compatible", Some(base_url), true, &[]);
            ProviderRouter::from_config(&admitted, &secrets, true)
                .unwrap_or_else(|error| panic!("{base_url} must be admitted: {error}"));
        }
    }

    #[test]
    fn explicit_fallback_api_key_env_missing_fails_closed_for_every_provider() {
        for (provider, base_url) in [
            ("local", None),
            ("compatible", Some("https://compatible.example/v1")),
            ("lm-studio", None),
            ("openai", None),
        ] {
            let cfg = HermesConfig {
                fallbacks: vec![FallbackProviderConfig {
                    provider: provider.to_owned(),
                    base_url: base_url.map(str::to_owned),
                    api_key_env: Some("MISSING_FALLBACK_KEY".to_owned()),
                    ..FallbackProviderConfig::default()
                }],
                ..HermesConfig::default()
            };
            let error = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false)
                .err()
                .expect("explicit missing api_key_env must fail closed");
            assert!(
                matches!(error, HermesError::Config(_)),
                "{provider}: {error}"
            );
            assert!(
                error.to_string().contains("MISSING_FALLBACK_KEY"),
                "{provider}: {error}"
            );
        }
    }

    fn private_allowlist_config(
        provider: &str,
        base_url: Option<&str>,
        allow_private_urls: bool,
        allowed_hosts: &[&str],
    ) -> HermesConfig {
        let mut cfg = HermesConfig {
            provider: provider.to_owned(),
            model: "internal-model".to_owned(),
            base_url: base_url.map(str::to_owned),
            ..HermesConfig::default()
        };
        cfg.security.allow_private_urls = allow_private_urls;
        cfg.security.allowed_private_provider_hosts = allowed_hosts
            .iter()
            .map(|host| (*host).to_owned())
            .collect();
        cfg
    }

    fn compatible_private_secrets() -> SecretScope {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("COMPATIBLE_API_KEY", "fixture-private-provider-key")
            .unwrap();
        secrets
    }

    #[test]
    fn private_provider_allowlist_requires_both_opt_in_and_exact_normalized_host_match() {
        let secrets = compatible_private_secrets();
        for (base_url, listed_host) in [
            ("https://10.0.0.5:443/v1", "10.0.0.5"),
            (
                "https://router.internal.local:443/v1",
                " Router.Internal.Local. ",
            ),
            ("https://[fd00::1]:8443/v1", "[FD00::1]"),
            ("https://172.16.5.4/v1", "172.16.5.4"),
            ("https://192.168.10.20/v1", "192.168.10.20"),
        ] {
            let admitted =
                private_allowlist_config("compatible", Some(base_url), true, &[listed_host]);
            assert!(
                ProviderRouter::from_config(&admitted, &secrets, true).is_ok(),
                "{base_url} must be admitted when allow_private_urls and the normalized host allowlist match"
            );

            let empty = private_allowlist_config("compatible", Some(base_url), true, &[]);
            let error = ProviderRouter::from_config(&empty, &secrets, true)
                .err()
                .expect("empty allowlist must deny private endpoints");
            assert!(
                matches!(error, HermesError::Security(_)),
                "{base_url}: expected Security error, got {error}"
            );

            let unlisted =
                private_allowlist_config("compatible", Some(base_url), true, &["192.168.10.99"]);
            let error = ProviderRouter::from_config(&unlisted, &secrets, true)
                .err()
                .expect("unlisted private host must be denied");
            assert!(
                matches!(error, HermesError::Security(_)),
                "{base_url}: expected Security error, got {error}"
            );

            let disabled =
                private_allowlist_config("compatible", Some(base_url), false, &[listed_host]);
            let error = ProviderRouter::from_config(&disabled, &secrets, true)
                .err()
                .expect("allow_private_urls=false must deny even listed private hosts");
            assert!(
                matches!(error, HermesError::Security(_)),
                "{base_url}: expected Security error, got {error}"
            );

            let config_enabled =
                private_allowlist_config("compatible", Some(base_url), true, &[listed_host]);
            let error = ProviderRouter::from_config(&config_enabled, &secrets, false)
                .err()
                .expect("caller opt-out must deny even listed private hosts");
            assert!(
                matches!(error, HermesError::Security(_)),
                "{base_url}: expected Security error, got {error}"
            );
        }
    }

    #[test]
    fn private_provider_allowlist_keeps_local_loopback_presets_fail_closed_by_default() {
        let secrets = SecretScope::in_memory();
        for provider in ["local", "lm-studio"] {
            let cfg = private_allowlist_config(provider, None, false, &[]);
            assert!(
                ProviderRouter::from_config(&cfg, &secrets, false).is_ok(),
                "built-in loopback preset '{provider}' must construct without opt-in"
            );
        }

        for base_url in [
            "http://127.0.0.1:11434/v1",
            "http://localhost:11434/v1",
            "http://[::1]:11434/v1",
        ] {
            let admitted = private_allowlist_config("compatible", Some(base_url), true, &[]);
            assert!(
                ProviderRouter::from_config(&admitted, &secrets, true).is_ok(),
                "{base_url} loopback override must work without an allowlist entry"
            );

            let disabled = private_allowlist_config("compatible", Some(base_url), false, &[]);
            let error = ProviderRouter::from_config(&disabled, &secrets, false)
                .err()
                .expect("loopback override without opt-in must fail closed");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );
        }
    }

    #[test]
    fn loopback_default_providers_admit_explicit_loopback_overrides_only_with_opt_in() {
        let secrets = SecretScope::in_memory();
        for provider in ["local", "lm-studio"] {
            // The built-in loopback default keeps its implicit private access.
            let cfg = private_allowlist_config(provider, None, false, &[]);
            assert!(
                ProviderRouter::from_config(&cfg, &secrets, false).is_ok(),
                "built-in loopback default '{provider}' must construct without opt-in"
            );

            // An explicit loopback override cannot bypass the caller opt-in
            // or the security.allow_private_urls veto, even though loopback
            // hosts never need an allowlist entry.
            for (allow_private_urls, caller) in [(false, false), (false, true), (true, false)] {
                let cfg = private_allowlist_config(
                    provider,
                    Some("http://127.0.0.1:8080/v1"),
                    allow_private_urls,
                    &[],
                );
                let error = ProviderRouter::from_config(&cfg, &secrets, caller)
                    .err()
                    .expect("explicit loopback override must fail closed");
                assert!(
                    matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                    "{provider} allow_private_urls={allow_private_urls} caller={caller}: {error}"
                );
            }

            // Both gates open: the loopback override constructs.
            let cfg =
                private_allowlist_config(provider, Some("http://127.0.0.1:8080/v1"), true, &[]);
            assert!(
                ProviderRouter::from_config(&cfg, &secrets, true).is_ok(),
                "{provider}: opted-in loopback override must construct"
            );
        }
    }

    #[test]
    fn private_provider_allowlist_unconditionally_denies_metadata_and_link_local_hosts() {
        let secrets = compatible_private_secrets();
        for (base_url, listed_host) in [
            ("https://169.254.169.254/v1", "169.254.169.254"),
            ("https://169.254.10.20/v1", "169.254.10.20"),
            ("https://100.100.100.200/v1", "100.100.100.200"),
            ("https://[fd00:ec2::254]/v1", "fd00:ec2::254"),
            ("https://[fe80::1]/v1", "[fe80::1]"),
            (
                "https://[64:ff9b::169.254.169.254]/v1",
                "64:ff9b::169.254.169.254",
            ),
            (
                "https://[64:ff9b:1::169.254.169.254]/v1",
                "64:ff9b:1::169.254.169.254",
            ),
            ("https://[64:ff9b:1::a9fe:a9fe]/v1", "64:ff9b:1::a9fe:a9fe"),
            (
                "https://metadata.google.internal/v1",
                "metadata.google.internal",
            ),
            (
                "https://metadata.google.internal./v1",
                "metadata.google.internal.",
            ),
        ] {
            let listed =
                private_allowlist_config("compatible", Some(base_url), true, &[listed_host]);
            let error = ProviderRouter::from_config(&listed, &secrets, true)
                .err()
                .expect("listed metadata or link-local destination must stay blocked");
            assert!(
                matches!(error, HermesError::Security(_)),
                "{base_url}: expected Security error, got {error}"
            );

            let unrelated =
                private_allowlist_config("compatible", Some(base_url), true, &["10.0.0.5"]);
            let error = ProviderRouter::from_config(&unrelated, &secrets, true)
                .err()
                .expect("metadata or link-local destination must stay blocked with opt-in");
            assert!(
                matches!(error, HermesError::Security(_)),
                "{base_url}: expected Security error, got {error}"
            );
        }
    }

    #[test]
    fn private_provider_allowlist_rejects_malformed_entries_fail_closed() {
        let secrets = compatible_private_secrets();
        for malformed in [
            "*",
            "",
            "https://10.0.0.5/v1",
            "10.0.0.5:443",
            "10.0.0.5/v1",
            "user@10.0.0.5",
            "router..local",
        ] {
            let cfg = private_allowlist_config(
                "compatible",
                Some("https://10.0.0.5/v1"),
                true,
                &[malformed],
            );
            let error = ProviderRouter::from_config(&cfg, &secrets, true)
                .err()
                .expect("malformed allowlist entry must fail closed");
            assert!(
                matches!(error, HermesError::Config(_)),
                "{malformed:?}: expected Config error, got {error}"
            );
        }
    }

    #[test]
    fn private_provider_allowlist_gates_fallback_and_auxiliary_endpoints() {
        let secrets = compatible_private_secrets();

        let fallback_config = || HermesConfig {
            provider: "openai".to_owned(),
            model: "gpt-4o".to_owned(),
            fallbacks: vec![FallbackProviderConfig {
                provider: "compatible".to_owned(),
                base_url: Some("https://10.0.0.9:443/v1".to_owned()),
                ..FallbackProviderConfig::default()
            }],
            ..HermesConfig::default()
        };

        let mut allowed_fallback = fallback_config();
        allowed_fallback.security.allow_private_urls = true;
        allowed_fallback.security.allowed_private_provider_hosts = vec!["10.0.0.9".to_owned()];
        assert!(ProviderRouter::from_config(&allowed_fallback, &secrets, true).is_ok());

        let mut denied_fallback = fallback_config();
        denied_fallback.security.allow_private_urls = true;
        denied_fallback.security.allowed_private_provider_hosts = vec!["10.0.0.5".to_owned()];
        let error = ProviderRouter::from_config(&denied_fallback, &secrets, true)
            .err()
            .expect("unlisted fallback endpoint must fail closed");
        assert!(
            matches!(error, HermesError::Security(_)),
            "expected Security error, got {error}"
        );

        let mut auxiliary_cfg = private_allowlist_config(
            "compatible",
            Some("https://10.0.0.5:443/v1"),
            true,
            &["10.0.0.5", "10.0.0.6"],
        );
        auxiliary_cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("compatible".to_owned()),
                model: Some("small-model".to_owned()),
                base_url: Some("https://10.0.0.6:443/v1".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&auxiliary_cfg, &secrets, true).unwrap();
        assert!(
            router
                .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
                .is_ok()
        );

        let mut unlisted_aux = auxiliary_cfg;
        unlisted_aux.security.allowed_private_provider_hosts = vec!["10.0.0.5".to_owned()];
        let router = ProviderRouter::from_config(&unlisted_aux, &secrets, true).unwrap();
        let error = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .err()
            .expect("unlisted auxiliary endpoint must fail closed");
        assert!(
            matches!(error, HermesError::Security(_)),
            "expected Security error, got {error}"
        );
    }

    #[tokio::test]
    async fn private_provider_allowlist_concurrent_checks_do_not_bleed_state() {
        let secrets = Arc::new(compatible_private_secrets());
        let admitted = Arc::new(private_allowlist_config(
            "compatible",
            Some("https://10.0.0.5:443/v1"),
            true,
            &["10.0.0.5"],
        ));
        let empty = Arc::new(private_allowlist_config(
            "compatible",
            Some("https://10.0.0.5:443/v1"),
            true,
            &[],
        ));
        let disabled = Arc::new(private_allowlist_config(
            "compatible",
            Some("https://10.0.0.5:443/v1"),
            false,
            &["10.0.0.5"],
        ));
        let other = Arc::new(private_allowlist_config(
            "compatible",
            Some("https://10.0.0.6:443/v1"),
            true,
            &["10.0.0.6"],
        ));

        let mut tasks = Vec::new();
        for index in 0..32 {
            let secrets = Arc::clone(&secrets);
            let admitted = Arc::clone(&admitted);
            let empty = Arc::clone(&empty);
            let disabled = Arc::clone(&disabled);
            let other = Arc::clone(&other);
            tasks.push(tokio::spawn(async move {
                for iteration in 0..16 {
                    assert!(
                        ProviderRouter::from_config(&admitted, &secrets, true).is_ok(),
                        "task {index} iteration {iteration}: admitted endpoint was denied"
                    );
                    let empty_error = ProviderRouter::from_config(&empty, &secrets, true)
                        .err()
                        .expect("empty allowlist must stay denied");
                    assert!(
                        matches!(empty_error, HermesError::Security(_)),
                        "task {index} iteration {iteration}: {empty_error}"
                    );
                    let disabled_error = ProviderRouter::from_config(&disabled, &secrets, true)
                        .err()
                        .expect("disabled opt-in must stay denied");
                    assert!(
                        matches!(disabled_error, HermesError::Security(_)),
                        "task {index} iteration {iteration}: {disabled_error}"
                    );
                    assert!(
                        ProviderRouter::from_config(&other, &secrets, true).is_ok(),
                        "task {index} iteration {iteration}: per-task allowlisted endpoint was denied"
                    );
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
    }

    #[tokio::test]
    async fn admitted_provider_keeps_redirects_disabled() {
        use axum::http::{StatusCode, header};
        use axum::response::IntoResponse;
        use axum::routing::post;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let target_hits = Arc::new(AtomicUsize::new(0));
        let target_hits_for_handler = Arc::clone(&target_hits);
        let target_app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let target_hits = Arc::clone(&target_hits_for_handler);
                async move {
                    target_hits.fetch_add(1, Ordering::SeqCst);
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "application/json")],
                        AUXILIARY_CHAT_COMPLETION_BODY,
                    )
                }
            }),
        );
        let target_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let target_addr = target_listener.local_addr().unwrap();
        let _target_server = tokio::spawn(async move {
            axum::serve(target_listener, target_app).await.unwrap();
        });

        let redirect_target = format!("http://{target_addr}/v1/chat/completions");
        let redirect_app =
            axum::Router::new().route(
                "/v1/chat/completions",
                post(move || {
                    let redirect_target = redirect_target.clone();
                    async move {
                        (StatusCode::FOUND, [(header::LOCATION, redirect_target)]).into_response()
                    }
                }),
            );
        let redirect_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let redirect_addr = redirect_listener.local_addr().unwrap();
        let _redirect_server = tokio::spawn(async move {
            axum::serve(redirect_listener, redirect_app).await.unwrap();
        });

        // Addressing the listener through the DNS name `localhost` exercises
        // the hardened client's resolve-and-pin path while keeping redirects
        // disabled.
        let base_url = format!("http://localhost:{}/v1", redirect_addr.port());
        let cfg = private_allowlist_config("compatible", Some(&base_url), true, &["LOCALHOST."]);
        let router = ProviderRouter::from_config(&cfg, &compatible_private_secrets(), true)
            .expect("loopback provider must construct");
        let error = router
            .primary()
            .complete(&request(), None)
            .await
            .unwrap_err();
        assert!(
            matches!(error, HermesError::Provider(_)),
            "expected Provider error, got {error}"
        );
        assert!(
            error.to_string().contains("302"),
            "redirect response must surface as an HTTP error: {error}"
        );
        assert_eq!(
            target_hits.load(Ordering::SeqCst),
            0,
            "hardened provider client must not follow redirects"
        );
    }

    #[test]
    fn anthropic_credential_sources_preserve_api_key_and_isolated_scopes() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("ANTHROPIC_API_KEY", "anthropic-test-key")
            .unwrap();
        let (pool, reload) = anthropic_credential_sources(
            &secrets,
            "ANTHROPIC_API_KEY",
            "https://api.anthropic.com/v1",
        )
        .unwrap();
        assert!(!pool.is_empty());
        assert!(reload.is_none());

        let (pool, reload) = anthropic_credential_sources(
            &SecretScope::in_memory(),
            "ANTHROPIC_API_KEY",
            "https://api.anthropic.com/v1",
        )
        .unwrap();
        assert!(pool.is_empty());
        // An isolated scope never borrows the process-level Claude Code login.
        assert!(reload.is_none());
    }

    /// An adoption step that always has a login to offer.
    #[allow(clippy::unnecessary_wraps)]
    fn adoptable_claude_login(
        _base_url: &str,
    ) -> Option<(Zeroizing<String>, Arc<dyn CredentialReload>)> {
        Some((
            Zeroizing::new("sk-ant-oat01-ambient-claude-code-login".to_owned()),
            Arc::new(StaticReload),
        ))
    }

    #[derive(Debug)]
    struct StaticReload;

    #[async_trait::async_trait]
    impl CredentialReload for StaticReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Ok(None)
        }
    }

    /// F1: ambient Claude Code OAuth must never reach a custom Anthropic endpoint.
    #[test]
    fn custom_anthropic_base_url_never_adopts_the_claude_code_login() {
        let directory = tempfile::tempdir().unwrap();
        // Only a process-environment-fallback scope may borrow the login, so
        // the gate is exercised through the same scope shape production uses.
        let secrets = SecretScope::load(&directory.path().join("default.env"), true).unwrap();
        assert!(secrets.allows_process_env_fallback());

        for custom in [
            "https://anthropic-proxy.example.invalid/v1",
            "https://api.anthropic.com.evil.invalid/v1",
            "http://api.anthropic.com/v1",
            "https://api.anthropic.com:8443/v1",
            "https://api.anthropic.com@evil.invalid/v1",
            "http://127.0.0.1:8080/v1",
            "not-a-url",
        ] {
            let mut adopted = false;
            let (pool, reload) = anthropic_credential_sources_with(
                &secrets,
                "ANTHROPIC_API_KEY",
                custom,
                |base_url| {
                    adopted = true;
                    adoptable_claude_login(base_url)
                },
            )
            .unwrap();
            assert!(!adopted, "custom endpoint {custom} reached adoption");
            assert!(pool.is_empty(), "custom endpoint {custom} received a login");
            assert!(
                reload.is_none(),
                "custom endpoint {custom} attached a reload"
            );
        }

        // The official origin still adopts, so the gate is not a blanket deny.
        // A process-level ANTHROPIC_API_KEY would take the API-key path first,
        // in which case there is nothing to assert here.
        if std::env::var_os("ANTHROPIC_API_KEY").is_none() {
            let mut adopted = false;
            let (pool, reload) = anthropic_credential_sources_with(
                &secrets,
                "ANTHROPIC_API_KEY",
                "https://api.anthropic.com/v1",
                |base_url| {
                    adopted = true;
                    adoptable_claude_login(base_url)
                },
            )
            .unwrap();
            assert!(adopted, "the official origin must reach adoption");
            assert!(!pool.is_empty());
            assert!(reload.is_some());
            assert!(pool.entries().iter().any(|entry| entry.is_oauth()));
        }
    }
}
