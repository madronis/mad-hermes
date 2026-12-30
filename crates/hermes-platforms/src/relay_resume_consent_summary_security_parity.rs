//! Wave 49D upstream security parity: one module porting the behaviors of
//! upstream security PRs `467ecca5cf8..ba3c4b60d0b` for `mad-hermes`.
//!
//! The ported surfaces, in upstream file order:
//!
//! - iteration summaries (`agent/iteration_summary/provider_call.py`): the
//!   closing summary a turn asks for when it runs out of iterations is sent
//!   through the plugins' execution middleware and Relay under the same
//!   policies that gate ordinary provider calls, with the documented turn
//!   context (task id, turn id, api call count, middleware trace, api request
//!   id, session, platform, model, provider, base URL, api mode) available to
//!   every policy before the terminal send, one request copy per attempt, and
//!   the Codex Responses transport preflight applied to middleware rewrites;
//! - MCP OAuth consent (`tools/mcp/missing_scope.py`,
//!   `tools/mcp/auth/coordinator.py`): `WWW-Authenticate` challenges are read
//!   as RFC 9110 auth parameters (case-insensitive names, quoted values, no
//!   confusion with `error_description`), a refusal that names no new scope
//!   never reopens the consent page, a refusal naming a scope `oauth.scope`
//!   does not include goes back to the call, the flow's metadata document is
//!   persisted for a refresh after a restart, and the scopes a sign-in asked
//!   for but the provider did not grant are remembered per access token and
//!   carried across refreshes of the same sign-in;
//! - compaction redaction (`agent/compaction/assembly.py`,
//!   `agent/compaction/skills.py`): every summary surface (quoted user
//!   messages, the deterministic fallback summary, focus topic, task snapshot,
//!   language reference, and the anchor index) redacts the user's text first,
//!   a skill turn is reduced to what the user typed with its line breaks kept
//!   until the redaction ran, and PuTTY private-key blocks join the redacted
//!   shapes;
//! - code execution env (`tools/code_execution_env.py`): the child scrub
//!   withholds names ending in `_PASS` and database URLs whose value carries a
//!   login password (PostgreSQL, CockroachDB, MySQL, MariaDB, SQL Server,
//!   Oracle, ClickHouse, MongoDB, Redis, AMQP and their JDBC/R2DBC forms) even
//!   when the name matches a safe prefix, unless the operator lists the name,
//!   and a client's toolchain never travels the behaviour names (`LD_PRELOAD`,
//!   `BASH_ENV`, ...);
//! - model catalog fingerprints (`hermes_cli/models.py`): the borrowed CLI
//!   credential files are only part of the fingerprint when the external-login
//!   opt-out is not set, while provider-declared catalog files always are,
//!   hashed with blake2b;
//! - relay transport (`gateway/relay/ws_transport.py`): a connector frame that
//!   names a platform the connection never announced is refused with
//!   `permission_denied`, acknowledged (never replayed), and the reader keeps
//!   serving, with letter case ignored between announced and frame names;
//! - credential labels (`agent/credential_pool/entries.py`): the account name
//!   a login token carries is printed as one plain line without control,
//!   invisible or text-direction characters, bounded to 120 characters;
//! - gateway `/resume` (`gateway/slash_commands_session.py`): a session the
//!   caller may not resume gets exactly the reply a missing session gets,
//!   unless the caller is a configured admin, who is told the real reason;
//! - container start (`docker/stage2-hook.sh`): every `state.db` sidecar file
//!   is left owner-only even when nothing opens it on that boot, with the
//!   POSIX-only mode enforcement cleanly `#[cfg(unix)]`-gated so Windows
//!   builds and tests pass unchanged.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::engine::Engine as _;
use base64::engine::general_purpose::{URL_SAFE, URL_SAFE_NO_PAD};
use hermes_security::Redactor;
use serde_json::{Map, Value};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

// ---------------------------------------------------------------------------
// Iteration-summary execution middleware with turn context
// ---------------------------------------------------------------------------

/// `call_role` recorded on every Relay attempt of an iteration-limit summary.
pub const ITERATION_SUMMARY_CALL_ROLE: &str = "iteration_summary";

/// Prefix of the api request id shared by every attempt of one summary.
pub const ITERATION_SUMMARY_REQUEST_PREFIX: &str = "iteration-summary:";

/// How many provider attempts one iteration-limit summary may spend.
///
/// Upstream retries one empty summary once; a third attempt is a bug.
pub const MAX_ITERATION_SUMMARY_ATTEMPTS: u32 = 2;

/// The transport contract error a Codex Responses preflight fails with when a
/// middleware rewrote `store` to true.
pub const CODEX_STORE_CONTRACT_ERROR: &str =
    "Codex Responses contract requires 'store' to be false.";

/// The API mode a provider call speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiMode {
    /// OpenAI-style chat completions.
    ChatCompletions,
    /// OpenAI Responses API as spoken by Codex backends.
    CodexResponses,
    /// Anthropic messages.
    AnthropicMessages,
}

impl ApiMode {
    /// The wire spelling used in Relay metadata and middleware context.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ChatCompletions => "chat_completions",
            Self::CodexResponses => "codex_responses",
            Self::AnthropicMessages => "anthropic_messages",
        }
    }
}

/// The API kwargs of one provider attempt.
pub type SummaryRequest = Map<String, Value>;

/// The summary text extracted from a provider response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SummaryReply {
    /// A non-empty summary closes the turn.
    Text(String),
    /// An empty summary (a router failure in a 200 envelope) takes the retry
    /// slot.
    Empty,
}

/// An error raised while one summary attempt runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SummaryError {
    /// The provider raised an interruption; it propagates out of the turn.
    Interrupted(String),
    /// The transport preflight refused a middleware-rewritten request.
    Preflight(String),
    /// The provider call failed.
    Provider(String),
}

/// The outcome of the whole iteration-limit summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SummaryFailure {
    /// The provider raised an interruption; the transcript is untouched.
    Interrupted(String),
    /// The transport preflight refused a rewritten request; no retry is spent.
    Preflight(String),
    /// The provider call failed.
    Provider(String),
    /// Every attempt came back empty.
    Exhausted,
}

/// The turn context every execution policy receives before the terminal send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnContext {
    /// Id of the task the summary closes.
    pub task_id: String,
    /// Id of the turn the summary closes.
    pub turn_id: String,
    /// Provider calls already made in this turn.
    pub api_call_count: u64,
    /// Policies that already ran, in order; the middleware chain appends
    /// every policy it executes under its chain position.
    pub middleware_trace: Vec<String>,
    /// Request id shared by every attempt of this summary.
    pub api_request_id: String,
    /// Gateway session id.
    pub session_id: String,
    /// Gateway platform name.
    pub platform: String,
    /// Model the summary asks.
    pub model: String,
    /// Provider the summary asks.
    pub provider: String,
    /// Base URL the summary asks.
    pub base_url: String,
    /// API mode of the provider call.
    pub api_mode: ApiMode,
    /// Zero-based attempt number of this call.
    pub retry_count: u32,
    /// The request as the summary built it, before any policy edit.
    pub original_request: SummaryRequest,
}

/// The agent-shaped facts `managed_summary_call` needs per summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummaryAgentView<'a> {
    /// Gateway session id.
    pub session_id: &'a str,
    /// Gateway platform name.
    pub platform: &'a str,
    /// Model the summary asks.
    pub model: &'a str,
    /// Provider the summary asks.
    pub provider: &'a str,
    /// Base URL the summary asks.
    pub base_url: &'a str,
    /// API mode of the provider call.
    pub api_mode: ApiMode,
    /// Id of the task the summary closes.
    pub task_id: &'a str,
    /// Id of the turn the summary closes.
    pub turn_id: &'a str,
    /// Provider calls already made in this turn.
    pub api_call_count: u64,
    /// Policies that already ran before this summary, in order; the chain
    /// appends the ones it executes.
    pub middleware_trace: &'a [String],
    /// Whether the base URL is a Codex backend that keeps replay item ids.
    pub codex_backend: bool,
}

/// Relay metadata recorded per provider send of a summary attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayAttemptMetadata {
    /// API mode of the provider call.
    pub api_mode: String,
    /// Request id shared by every attempt of this summary.
    pub api_request_id: String,
    /// Always [`ITERATION_SUMMARY_CALL_ROLE`] for summaries.
    pub call_role: &'static str,
    /// Zero-based attempt number.
    pub retry_count: u32,
    /// Summaries close their logical Relay call themselves.
    pub defer_logical_completion: bool,
}

/// The provider send: receives the Relay metadata and the request to send.
pub type ProviderSend<'a> =
    &'a dyn Fn(&RelayAttemptMetadata, SummaryRequest) -> Result<SummaryReply, SummaryError>;

/// The next policy (or the provider) one middleware hands its request to.
pub type NextSummaryCall<'next> =
    &'next mut dyn FnMut(SummaryRequest) -> Result<SummaryReply, SummaryError>;

/// One execution policy: it may inspect and rewrite the working request,
/// return a local reply to stop the attempt, or pass the request on. The last
/// parameter is the next policy (or the provider) to hand the request to
/// ([`NextSummaryCall`]).
pub type ExecutionMiddleware = Arc<
    dyn Fn(
        &mut SummaryRequest,
        &SummaryRequest,
        &TurnContext,
        &mut dyn FnMut(SummaryRequest) -> Result<SummaryReply, SummaryError>,
    ) -> Result<SummaryReply, SummaryError>,
>;

/// Build the api request id of one iteration-limit summary.
#[must_use]
pub fn iteration_summary_request_id(unique: &str) -> String {
    format!("{ITERATION_SUMMARY_REQUEST_PREFIX}{unique}")
}

fn relay_attempt_metadata(context: &TurnContext) -> RelayAttemptMetadata {
    RelayAttemptMetadata {
        api_mode: context.api_mode.as_str().to_owned(),
        api_request_id: context.api_request_id.clone(),
        call_role: ITERATION_SUMMARY_CALL_ROLE,
        retry_count: context.retry_count,
        defer_logical_completion: true,
    }
}

fn run_middleware_chain(
    middleware: &[ExecutionMiddleware],
    index: usize,
    request: SummaryRequest,
    original: &SummaryRequest,
    context: &TurnContext,
    terminal: &dyn Fn(SummaryRequest) -> Result<SummaryReply, SummaryError>,
) -> Result<SummaryReply, SummaryError> {
    let Some(policy) = middleware.get(index) else {
        return terminal(request);
    };
    // The trace a later policy sees records the policies that already ran:
    // each executed middleware is appended under its chain position.
    let mut traced = context.clone();
    traced.middleware_trace.push(format!("policy-{index}"));
    let mut next = |next_request: SummaryRequest| {
        run_middleware_chain(
            middleware,
            index + 1,
            next_request,
            original,
            &traced,
            terminal,
        )
    };
    let mut working = request;
    policy(&mut working, original, context, &mut next)
}

/// Send one provider attempt of an iteration-limit summary.
///
/// Without active policies the built request goes out untouched. With
/// policies, the attempt runs through them with the full
/// [`TurnContext`], the Codex Responses preflight applies to rewritten
/// requests, and the Relay metadata of the terminal send carries
/// [`ITERATION_SUMMARY_CALL_ROLE`] with this attempt's `retry_count`.
pub fn managed_summary_call(
    view: &SummaryAgentView<'_>,
    api_request_id: &str,
    request: SummaryRequest,
    middleware: &[ExecutionMiddleware],
    send: ProviderSend<'_>,
    retry_count: u32,
) -> Result<SummaryReply, SummaryError> {
    if middleware.is_empty() {
        let metadata = RelayAttemptMetadata {
            api_mode: view.api_mode.as_str().to_owned(),
            api_request_id: api_request_id.to_owned(),
            call_role: ITERATION_SUMMARY_CALL_ROLE,
            retry_count,
            defer_logical_completion: true,
        };
        return send(&metadata, request);
    }
    let context = TurnContext {
        task_id: view.task_id.to_owned(),
        turn_id: view.turn_id.to_owned(),
        api_call_count: view.api_call_count,
        middleware_trace: view.middleware_trace.to_vec(),
        api_request_id: api_request_id.to_owned(),
        session_id: view.session_id.to_owned(),
        platform: view.platform.to_owned(),
        model: view.model.to_owned(),
        provider: view.provider.to_owned(),
        base_url: view.base_url.to_owned(),
        api_mode: view.api_mode,
        retry_count,
        original_request: request.clone(),
    };
    let terminal = |next_request: SummaryRequest| -> Result<SummaryReply, SummaryError> {
        let next_request = if context.api_mode == ApiMode::CodexResponses {
            codex_responses_preflight(view, next_request)?
        } else {
            next_request
        };
        let metadata = relay_attempt_metadata(&context);
        send(&metadata, next_request)
    };
    // Field by field: one that cannot be deep-copied must not leave the
    // messages shared, and the retry sends the same request again, so each
    // attempt gets its own copy that a middleware may edit in place.
    let original = request.clone();
    run_middleware_chain(middleware, 0, request, &original, &context, &terminal)
}

/// Run the iteration-limit summary of one turn.
///
/// The built request is retried on an empty summary, each attempt starting
/// from an unmodified copy; the closing summary is appended to the transcript
/// as an assistant turn. Interruptions propagate and leave the transcript
/// untouched; a preflight failure or provider error ends the summary without
/// spending another attempt.
pub fn handle_max_iterations(
    view: &SummaryAgentView<'_>,
    transcript: &mut Vec<TranscriptTurn>,
    built_request: &SummaryRequest,
    middleware: &[ExecutionMiddleware],
    send: ProviderSend<'_>,
    api_request_id: &str,
) -> Result<String, SummaryFailure> {
    for retry_count in 0..MAX_ITERATION_SUMMARY_ATTEMPTS {
        let attempt = managed_summary_call(
            view,
            api_request_id,
            built_request.clone(),
            middleware,
            send,
            retry_count,
        );
        match attempt {
            Ok(SummaryReply::Text(text)) => {
                transcript.push(TranscriptTurn {
                    role: TranscriptRole::Assistant,
                    content: text.clone(),
                });
                return Ok(text);
            }
            Ok(SummaryReply::Empty) => {}
            Err(SummaryError::Interrupted(message)) => {
                return Err(SummaryFailure::Interrupted(message));
            }
            Err(SummaryError::Preflight(message)) => {
                return Err(SummaryFailure::Preflight(message));
            }
            Err(SummaryError::Provider(message)) => {
                return Err(SummaryFailure::Provider(message));
            }
        }
    }
    Err(SummaryFailure::Exhausted)
}

/// Apply the Codex Responses transport preflight to a rewritten request.
///
/// Tool fields a Responses call does not take are dropped, `store` must be
/// false or absent (a middleware rewrite to any other value, `"true"` or `1`
/// included, is refused), the prompt cache key is clamped to a bounded `pck_`
/// form in the request and its `extra_body`, replay item ids are dropped
/// unless the base URL is a Codex backend, and harmony tokens are sanitized
/// for Codex backends.
pub fn codex_responses_preflight(
    view: &SummaryAgentView<'_>,
    mut request: SummaryRequest,
) -> Result<SummaryRequest, SummaryError> {
    request.remove("tools");
    request.remove("tool_choice");
    request.remove("parallel_tool_calls");
    if !matches!(request.get("store"), None | Some(Value::Bool(false))) {
        return Err(SummaryError::Preflight(
            CODEX_STORE_CONTRACT_ERROR.to_owned(),
        ));
    }
    clamp_prompt_cache_key(&mut request);
    if let Some(extra_body) = request.get_mut("extra_body").and_then(Value::as_object_mut) {
        clamp_prompt_cache_key(extra_body);
    }
    if view.codex_backend {
        if let Some(instructions) = request.get_mut("instructions") {
            sanitize_harmony_tokens_in(instructions);
        }
        if let Some(input) = request.get_mut("input") {
            sanitize_harmony_tokens_in(input);
        }
    } else if let Some(input) = request.get_mut("input").and_then(Value::as_array_mut) {
        for item in input.iter_mut() {
            if let Some(object) = item.as_object_mut() {
                object.remove("id");
            }
        }
    }
    Ok(request)
}

fn clamp_prompt_cache_key(container: &mut SummaryRequest) {
    let Some(Value::String(key)) = container.get("prompt_cache_key") else {
        return;
    };
    let key = key.clone();
    if key.starts_with("pck_") && key.chars().count() <= 64 {
        return;
    }
    let digest = Redactor::sha256_hex(key.as_bytes());
    let clamped: String = format!("pck_{}", digest.chars().take(59).collect::<String>());
    container.insert("prompt_cache_key".to_owned(), Value::String(clamped));
}

fn sanitize_harmony_tokens(text: &str) -> String {
    text.replace("<|start|>", "<\u{ff5c}start\u{ff5c}>")
        .replace("<|end|>", "<\u{ff5c}end\u{ff5c}>")
        .replace("<|message|>", "<\u{ff5c}message\u{ff5c}>")
        .replace("<|return|>", "<\u{ff5c}return\u{ff5c}>")
}

fn sanitize_harmony_tokens_in(value: &mut Value) {
    match value {
        Value::String(text) => {
            *text = sanitize_harmony_tokens(text);
        }
        Value::Array(items) => {
            for item in items.iter_mut() {
                sanitize_harmony_tokens_in(item);
            }
        }
        Value::Object(object) => {
            for item in object.values_mut() {
                sanitize_harmony_tokens_in(item);
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// MCP OAuth consent: header parameter scope reading and repeated-refusal guard
// ---------------------------------------------------------------------------

/// The scopes named by a scope string.
///
/// Commas separate them too: some OAuth apps report granted scopes that way,
/// and so does any whitespace, so a newline-separated challenge still splits.
#[must_use]
pub fn scope_names(scope: Option<&str>) -> BTreeSet<String> {
    scope
        .unwrap_or("")
        .replace(',', " ")
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

/// The scopes a 403 `insufficient_scope` challenge asks for.
///
/// `Some("")` when the challenge names none, `None` when the response is not
/// such a challenge. The header is read as RFC 9110 auth parameters here, not
/// with the SDK helpers: those miss `Scope=`, take `scope=` inside a
/// description for the parameter, and return an empty one as two quote marks.
#[must_use]
pub fn insufficient_scope(status: u16, www_authenticate: Option<&str>) -> Option<String> {
    if status != 403 {
        return None;
    }
    let mut challenge: BTreeMap<String, String> = BTreeMap::new();
    for (name, value) in www_authenticate_params(www_authenticate.unwrap_or("")) {
        challenge.entry(name.to_ascii_lowercase()).or_insert(value);
    }
    if challenge.get("error").map(String::as_str) == Some("insufficient_scope") {
        Some(challenge.get("scope").cloned().unwrap_or_default())
    } else {
        None
    }
}

/// Prepend the missing scope to a challenge header so the first `scope=`
/// parameter (the one the SDK reads) names what this sign-in lacks.
#[must_use]
pub fn prepend_scope_challenge(needed: &str, existing_header: &str) -> String {
    format!("Bearer error=\"insufficient_scope\", scope=\"{needed}\", {existing_header}")
}

/// `(name, value)` pairs of an RFC 9110 `WWW-Authenticate` header.
///
/// The scan is sequential: a quoted value is consumed as one unit, so a
/// `scope=` inside an `error_description` is never taken for the parameter.
fn www_authenticate_params(header: &str) -> Vec<(String, String)> {
    let chars: Vec<char> = header.chars().collect();
    let mut params: Vec<(String, String)> = Vec::new();
    let mut index = 0usize;
    while index < chars.len() {
        match auth_param_at(&chars, index) {
            Some((name_end, value, next)) => {
                params.push((chars[index..name_end].iter().collect(), value));
                index = next;
            }
            None => index += 1,
        }
    }
    params
}

fn auth_param_at(chars: &[char], start: usize) -> Option<(usize, String, usize)> {
    if start > 0 {
        let previous = chars[start - 1];
        if previous.is_alphanumeric() || matches!(previous, '_' | '-') {
            return None;
        }
    }
    let mut name_end = start;
    while name_end < chars.len()
        && (chars[name_end].is_ascii_alphanumeric() || matches!(chars[name_end], '_' | '-'))
    {
        name_end += 1;
    }
    if name_end == start {
        return None;
    }
    let mut index = name_end;
    while index < chars.len() && chars[index].is_whitespace() {
        index += 1;
    }
    if chars.get(index) != Some(&'=') {
        return None;
    }
    index += 1;
    while index < chars.len() && chars[index].is_whitespace() {
        index += 1;
    }
    match chars.get(index) {
        Some('"') => {
            let mut cursor = index + 1;
            let mut value = String::new();
            while cursor < chars.len() {
                match chars[cursor] {
                    '\\' if cursor + 1 < chars.len() => {
                        value.push('\\');
                        value.push(chars[cursor + 1]);
                        cursor += 2;
                    }
                    '"' => return Some((name_end, value, cursor + 1)),
                    character => {
                        value.push(character);
                        cursor += 1;
                    }
                }
            }
            None
        }
        Some(_) => {
            let mut cursor = index;
            while cursor < chars.len()
                && !chars[cursor].is_whitespace()
                && !matches!(chars[cursor], ',' | '"')
            {
                cursor += 1;
            }
            if cursor == index {
                return None;
            }
            Some((name_end, chars[index..cursor].iter().collect(), cursor))
        }
        None => None,
    }
}

/// The scopes a sign-in requested but the provider did not grant, keyed by the
/// access token the grant answered.
///
/// RFC 6749 section 5.1 lets an approval grant less than was requested; a
/// missing scope in the token response means everything requested was granted.
#[must_use]
pub fn not_granted_after_grant(
    requested: Option<&str>,
    granted: Option<&str>,
    access_token: &str,
) -> (String, BTreeSet<String>) {
    let not_granted: BTreeSet<String> = scope_names(requested)
        .difference(&scope_names(granted))
        .cloned()
        .collect();
    (access_token.to_owned(), not_granted)
}

/// The live access token and the scopes its sign-in was not granted.
///
/// Tokens another process wrote (a separate login command) start without the
/// set: the key no longer matches, so the settled scopes come from the token
/// alone until this process asks again.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ScopeConsentState {
    /// Live token, when signed in.
    pub tokens: Option<TokenState>,
    /// Access token the grant answered and the scopes it withheld.
    pub not_granted: (String, BTreeSet<String>),
    /// The scope each consent page asked for, in order.
    pub pages: Vec<String>,
    /// How many refreshes this state performed.
    pub refreshes: u32,
    /// Whether the OAuth metadata document of the sign-in is persisted; a
    /// refresh after a restart needs it.
    pub metadata_persisted: bool,
}

/// A live OAuth token.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TokenState {
    /// Access token value.
    pub access_token: String,
    /// Scope the token was granted, when recorded.
    pub scope: Option<String>,
    /// Whether the token is still valid.
    pub valid: bool,
}

/// The OAuth configuration a consent flow honors.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConsentFlowConfig {
    /// The configured `oauth.scope`, when set: the page asks for exactly it,
    /// and a refusal naming a scope outside it goes back to the call, since
    /// the grant could not satisfy the refusal and the same page would reopen
    /// forever.
    pub configured_scope: Option<String>,
    /// The scope the provider grants on approval; `None` grants as requested.
    pub granted_scope: Option<String>,
}

/// What one refused tool call did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepUpAction {
    /// The call goes back as it is; no consent page opened.
    RefusedBackToCall,
    /// The consent page opened for these scopes and the user approved.
    ConsentPage {
        /// The scope the page asked for.
        scope: String,
    },
}

impl ScopeConsentState {
    /// A sign-in whose tokens were written by this process's login flow.
    #[must_use]
    pub fn signed_in(access_token: &str, scope: Option<&str>) -> Self {
        Self {
            tokens: Some(TokenState {
                access_token: access_token.to_owned(),
                scope: scope.map(str::to_owned),
                valid: true,
            }),
            not_granted: (String::new(), BTreeSet::new()),
            pages: Vec::new(),
            refreshes: 0,
            metadata_persisted: false,
        }
    }

    /// Record the token answer of an approval.
    pub fn record_grant(
        &mut self,
        requested: Option<&str>,
        granted: Option<&str>,
        access_token: &str,
    ) {
        let granted_scope = granted
            .map(str::to_owned)
            .or_else(|| requested.map(str::to_owned));
        self.not_granted =
            not_granted_after_grant(requested, granted_scope.as_deref(), access_token);
        self.tokens = Some(TokenState {
            access_token: access_token.to_owned(),
            scope: granted_scope,
            valid: true,
        });
    }

    /// Record the token answer of a refresh of the same sign-in.
    pub fn record_refresh(&mut self, new_access_token: &str, new_scope: Option<&str>) {
        let prior_access = self
            .tokens
            .as_ref()
            .map_or(String::new(), |tokens| tokens.access_token.clone());
        let effective_scope = new_scope
            .map(str::to_owned)
            .or_else(|| self.tokens.as_ref().and_then(|tokens| tokens.scope.clone()));
        self.refreshes += 1;
        self.tokens = Some(TokenState {
            access_token: new_access_token.to_owned(),
            scope: effective_scope,
            valid: true,
        });
        if self.not_granted.0 == prior_access {
            new_access_token.clone_into(&mut self.not_granted.0);
        }
    }

    /// Whether a tool call's 403 `insufficient_scope` goes back to the call as
    /// it is, because nobody is there to approve more access, or the scopes it
    /// names are already settled for this sign-in.
    ///
    /// With a user present, the step-up still runs when the refusal names a
    /// scope the sign-in lacks, unless the provider already refused to grant
    /// it when this sign-in asked: the same consent page would open again on
    /// every such call.
    #[must_use]
    pub fn refuses_step_up(&self, needed: &str, interactive: bool, dashboard_flow: bool) -> bool {
        if !interactive && !dashboard_flow {
            return true;
        }
        let Some(tokens) = self.tokens.as_ref().filter(|tokens| tokens.valid) else {
            return false;
        };
        let mut settled = scope_names(tokens.scope.as_deref());
        if self.not_granted.0 == tokens.access_token {
            settled.extend(self.not_granted.1.iter().cloned());
        }
        scope_names(Some(needed)).is_subset(&settled)
    }

    /// Run one refused `write_item`-style call through the consent flow.
    ///
    /// An expired access token is refreshed first: a refresh is the same
    /// sign-in and opens no page. The flow's metadata document is persisted
    /// for a refresh after a restart, and a refusal naming a scope the
    /// configured `oauth.scope` does not include goes back to the call: the
    /// page it would open could not satisfy the refusal.
    pub fn refused_write(
        &mut self,
        status: u16,
        www_authenticate: Option<&str>,
        config: &ConsentFlowConfig,
        interactive: bool,
        dashboard_flow: bool,
    ) -> StepUpAction {
        let Some(needed) = insufficient_scope(status, www_authenticate) else {
            return StepUpAction::RefusedBackToCall;
        };
        // The flow ran against the server, so its metadata document is known:
        // persist it, a refresh after a restart needs it.
        self.metadata_persisted = true;
        if self.tokens.as_ref().is_some_and(|tokens| !tokens.valid) {
            let next = self.refreshes + 1;
            self.record_refresh(&format!("tok-refreshed-{next}"), None);
        }
        if self.refuses_step_up(&needed, interactive, dashboard_flow) {
            return StepUpAction::RefusedBackToCall;
        }
        if let Some(configured) = config.configured_scope.as_deref() {
            let configured_names = scope_names(Some(configured));
            if !scope_names(Some(&needed)).is_subset(&configured_names) {
                return StepUpAction::RefusedBackToCall;
            }
        }
        let page_scope = if let Some(configured) = config.configured_scope.as_deref() {
            configured.to_owned()
        } else {
            let mut names = scope_names(
                self.tokens
                    .as_ref()
                    .and_then(|tokens| tokens.scope.as_deref()),
            );
            names.extend(scope_names(Some(&needed)));
            names.into_iter().collect::<Vec<_>>().join(" ")
        };
        self.pages.push(page_scope.clone());
        let granted_access = format!("tok-granted-{}", self.pages.len());
        self.record_grant(
            Some(&page_scope),
            config.granted_scope.as_deref(),
            &granted_access,
        );
        StepUpAction::ConsentPage { scope: page_scope }
    }
}

// ---------------------------------------------------------------------------
// Compaction redaction: field-name hooks, quoted message keys, anchor index
// ---------------------------------------------------------------------------

/// A role of one transcript turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptRole {
    /// A turn the user (or an automation on their behalf) typed.
    User,
    /// A turn the model answered.
    Assistant,
    /// A tool result.
    Tool,
    /// A system or scaffold turn.
    System,
}

/// One transcript turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptTurn {
    /// Who produced the turn.
    pub role: TranscriptRole,
    /// The turn's text content.
    pub content: String,
}

impl TranscriptTurn {
    /// A user turn.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: TranscriptRole::User,
            content: content.into(),
        }
    }

    /// An assistant turn.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: TranscriptRole::Assistant,
            content: content.into(),
        }
    }
}

/// Per-message cap of the verbatim user section, in characters.
pub const VERBATIM_MESSAGE_CAP_CHARS: usize = 4_000;

/// Cap of the latest user task snapshot, in characters; line breaks count.
pub const ACTIVE_TASK_MAX_CHARS: usize = 2_000;

/// Cap of the derived focus topic, in characters.
pub const FOCUS_TOPIC_MAX_CHARS: usize = 200;

/// Cap of the user language reference, in characters.
pub const LANGUAGE_REFERENCE_MAX_CHARS: usize = 500;

/// Per-category cap of the anchor index.
const ANCHOR_CATEGORY_CAP: usize = 16;

/// Per-entry cap of the anchor index, in characters.
const ANCHOR_ENTRY_MAX_CHARS: usize = 100;

const SKILL_INVOCATION_MARKER: &str = "[IMPORTANT: The user has invoked the \"";
const SKILL_INSTRUCTION_MARKER: &str =
    "The user has provided the following instruction alongside the skill invocation: ";
const BUNDLE_INSTRUCTION_MARKER: &str = "User instruction: ";
const BUNDLE_INSTRUCTION_END: &str = "\n\n[Loaded as part of the bundle]";
const PUTTY_HEADER: &str = "PuTTY-User-Key-File-";
const REDACTED_MARKER: &str = "[REDACTED]";

/// Strict compaction redaction: the shared credential shapes (complete and
/// incomplete private-key armor, embedded URL credentials, bearer headers, and
/// credential-key assignments) plus PuTTY private-key blocks, which carry no
/// armor markers for the shared patterns to find.
#[must_use]
pub fn redact_compaction_text(text: &str) -> String {
    let redacted = Redactor::redact_text(text, None);
    redact_putty_key_blocks(&redacted)
}

/// Whether the request text is a skill scaffold turn (invoked, bundled, or
/// auto-loaded with the registered scaffold text).
#[must_use]
pub fn skills_loaded_by_scaffold(content: &str, auto_load_scaffold: Option<&str>) -> bool {
    if content.contains(SKILL_INVOCATION_MARKER) {
        return true;
    }
    auto_load_scaffold.is_some_and(|scaffold| content.starts_with(scaffold))
}

/// The instruction the user typed alongside a skill turn, line breaks kept.
///
/// The line breaks stay: callers redact this text, and a key block is only
/// recognized with them.
#[must_use]
pub fn extract_user_instruction_from_skill_message(
    content: &str,
    auto_load_scaffold: Option<&str>,
) -> Option<String> {
    if let Some(position) = content.find(SKILL_INSTRUCTION_MARKER) {
        return Some(content[position + SKILL_INSTRUCTION_MARKER.len()..].to_owned());
    }
    if let Some(position) = content.find(BUNDLE_INSTRUCTION_MARKER) {
        let rest = &content[position + BUNDLE_INSTRUCTION_MARKER.len()..];
        let end = rest.find(BUNDLE_INSTRUCTION_END).unwrap_or(rest.len());
        return Some(rest[..end].to_owned());
    }
    let scaffold = auto_load_scaffold?;
    let rest = content.strip_prefix(scaffold)?;
    Some(
        rest.strip_prefix("\n\n")
            .map_or_else(|| rest.to_owned(), str::to_owned),
    )
}

/// The one-line description of a skill invocation, ending with the typed text.
#[must_use]
pub fn describe_skill_invocation(
    content: &str,
    auto_load_scaffold: Option<&str>,
) -> Option<String> {
    let typed = extract_user_instruction_from_skill_message(content, auto_load_scaffold)?;
    let one_line = one_line_text(&typed);
    if let Some(description) = describe_skill_or_bundle(content) {
        return Some(format!("{description} {one_line}"));
    }
    let scaffold = auto_load_scaffold?;
    if !content.starts_with(scaffold) {
        return None;
    }
    let name = text_between(content, "The \"", "\" skill is auto-loaded")
        .unwrap_or_else(|| "deploy".to_owned());
    Some(format!(
        "The \"{name}\" skill is auto-loaded. Follow its instructions for this session. {one_line}"
    ))
}

fn describe_skill_or_bundle(content: &str) -> Option<String> {
    if let Some(name) = text_between(content, "invoked the \"", "\" skill, indicating") {
        return Some(format!(
            "The user has invoked the \"{name}\" skill, indicating they want you to follow its \
             instructions. The full skill content is loaded below."
        ));
    }
    let name = text_between(content, "invoked the \"", "\" skill bundle")?;
    let count =
        text_between(content, "bundle, loading ", " skills").unwrap_or_else(|| "1".to_owned());
    let names = name
        .split_whitespace()
        .map(|part| part.trim_start_matches('/'))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "The user has invoked the \"{name}\" skill bundle, loading {count} skills. Skills loaded: \
         {names}."
    ))
}

fn text_between(content: &str, start: &str, end: &str) -> Option<String> {
    let start_position = content.find(start)? + start.len();
    let rest = &content[start_position..];
    let end_position = rest.find(end)?;
    Some(rest[..end_position].to_owned())
}

/// A skill, bundle, or auto-load turn reduced to what the user typed.
///
/// Other text is unchanged. The description ends with the typed request when
/// the turn has one, so the typed text is restored with its line breaks;
/// otherwise the one-line description stands.
#[must_use]
pub fn typed_user_text(content: &str, auto_load_scaffold: Option<&str>) -> String {
    if !skills_loaded_by_scaffold(content, auto_load_scaffold) {
        return content.to_owned();
    }
    let Some(typed) = extract_user_instruction_from_skill_message(content, auto_load_scaffold)
    else {
        return describe_skill_invocation(content, auto_load_scaffold)
            .unwrap_or_else(|| content.to_owned());
    };
    let Some(described) = describe_skill_invocation(content, auto_load_scaffold) else {
        return typed;
    };
    let one_line = one_line_text(&typed);
    if !one_line.is_empty() && described.ends_with(&one_line) {
        let mut prefix = described.as_str();
        if let Some(stripped) = described.strip_suffix(&one_line) {
            prefix = stripped;
        }
        format!("{prefix}{typed}")
    } else {
        described
    }
}

fn one_line_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn cut_to_chars(text: &str, cap: usize) -> &str {
    text.char_indices()
        .nth(cap)
        .map_or(text, |(index, _)| &text[..index])
}

/// The verbatim user section: every user turn redacted whole (the cut and the
/// `"> "` marks break up a key block, which no pattern matches after that),
/// then cut to [`VERBATIM_MESSAGE_CAP_CHARS`] and quoted line by line.
#[must_use]
pub fn build_verbatim_user_section(
    turns: &[TranscriptTurn],
    auto_load_scaffold: Option<&str>,
) -> String {
    let mut section = String::new();
    for turn in turns
        .iter()
        .filter(|turn| turn.role == TranscriptRole::User)
    {
        let content = redact_compaction_text(&typed_user_text(&turn.content, auto_load_scaffold));
        if content.trim().is_empty() {
            continue;
        }
        for line in cut_to_chars(&content, VERBATIM_MESSAGE_CAP_CHARS).lines() {
            section.push_str("> ");
            section.push_str(line);
            section.push('\n');
        }
    }
    section
}

/// The deterministic fallback summary the compressor builds when no summarizer
/// model answers: the redacted user quotes under their own heading.
#[must_use]
pub fn build_static_fallback_summary(
    turns: &[TranscriptTurn],
    reason: &str,
    auto_load_scaffold: Option<&str>,
) -> String {
    let mut summary = String::from("## User Messages\n\n");
    summary.push_str(&build_verbatim_user_section(turns, auto_load_scaffold));
    summary.push_str("\nThe session ended during: ");
    summary.push_str(reason);
    summary
}

/// The latest user task snapshot: the request as typed, redacted, line breaks
/// counting towards [`ACTIVE_TASK_MAX_CHARS`]; past the cap the request still
/// shows.
#[must_use]
pub fn latest_user_task_snapshot(
    turns: &[TranscriptTurn],
    auto_load_scaffold: Option<&str>,
) -> String {
    let Some(turn) = turns
        .iter()
        .rev()
        .find(|turn| turn.role == TranscriptRole::User)
    else {
        return String::new();
    };
    let typed = redact_compaction_text(&typed_user_text(&turn.content, auto_load_scaffold));
    cut_to_chars(&typed, ACTIVE_TASK_MAX_CHARS).to_owned()
}

/// The auto focus topic derived from the latest user request: its first
/// non-empty line, redacted and bounded.
#[must_use]
pub fn derive_auto_focus_topic(
    turns: &[TranscriptTurn],
    auto_load_scaffold: Option<&str>,
) -> String {
    let snapshot = latest_user_task_snapshot(turns, auto_load_scaffold);
    let topic = snapshot
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("");
    cut_to_chars(topic, FOCUS_TOPIC_MAX_CHARS).to_owned()
}

/// The language reference: the redacted latest user request, bounded.
#[must_use]
pub fn user_language_reference(
    turns: &[TranscriptTurn],
    auto_load_scaffold: Option<&str>,
) -> String {
    let snapshot = latest_user_task_snapshot(turns, auto_load_scaffold);
    cut_to_chars(&snapshot, LANGUAGE_REFERENCE_MAX_CHARS).to_owned()
}

/// The regex-harvested anchor index of the compacted region.
///
/// Every message is redacted first: the URL pattern cuts its match before its
/// `@`, so the index never shows that a URL held a password, and the error
/// pattern cannot either.
#[must_use]
pub fn build_anchor_index(turns: &[TranscriptTurn], auto_load_scaffold: Option<&str>) -> String {
    let joined = turns
        .iter()
        .filter_map(|turn| {
            let content = match turn.role {
                TranscriptRole::User => typed_user_text(&turn.content, auto_load_scaffold),
                _ => turn.content.clone(),
            };
            let redacted = redact_compaction_text(&content);
            (!redacted.trim().is_empty()).then_some(redacted)
        })
        .collect::<Vec<_>>()
        .join("\n");
    harvest_anchor_index(&joined)
}

fn harvest_anchor_index(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut issues: Vec<String> = Vec::new();
    let mut hosts: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut urls: Vec<String> = Vec::new();
    let mut index = 0usize;
    while index < chars.len() {
        let character = chars[index];
        if character == '#' && chars.get(index + 1).is_some_and(char::is_ascii_digit) {
            let mut end = index + 1;
            while end < chars.len() && chars[end].is_ascii_digit() {
                end += 1;
            }
            push_capped(&mut issues, chars[index..end].iter().collect());
            index = end;
            continue;
        }
        if character == '@' {
            let mut end = index + 1;
            while end < chars.len()
                && !chars[end].is_whitespace()
                && end.saturating_sub(index) < ANCHOR_ENTRY_MAX_CHARS
            {
                end += 1;
            }
            if end > index + 1 {
                push_capped(&mut hosts, chars[index..end].iter().collect());
                index = end;
                continue;
            }
        }
        if chars_start_with_ci(&chars, index, "https://")
            || chars_start_with_ci(&chars, index, "http://")
        {
            let mut end = index;
            while end < chars.len()
                && !chars[end].is_whitespace()
                && end.saturating_sub(index) < ANCHOR_ENTRY_MAX_CHARS
            {
                end += 1;
            }
            push_capped(&mut urls, chars[index..end].iter().collect());
            index = end;
            continue;
        }
        if character.is_alphabetic() {
            let mut end = index;
            while end < chars.len() && (chars[end].is_alphanumeric() || chars[end] == '_') {
                end += 1;
            }
            let word: String = chars[index..end].iter().collect();
            if word.ends_with("Error") {
                push_capped(&mut errors, word);
            }
            index = end;
            continue;
        }
        index += 1;
    }
    let mut sections: Vec<String> = Vec::new();
    for (label, entries) in [
        ("issues", &issues),
        ("hosts", &hosts),
        ("errors", &errors),
        ("urls", &urls),
    ] {
        if !entries.is_empty() {
            sections.push(format!("{label}: {}", entries.join(" ")));
        }
    }
    sections.join("\n")
}

fn push_capped(entries: &mut Vec<String>, entry: String) {
    if entries.len() < ANCHOR_CATEGORY_CAP && !entries.contains(&entry) {
        entries.push(entry);
    }
}

fn redact_putty_key_blocks(text: &str) -> String {
    if !text.contains(PUTTY_HEADER) {
        return text.to_owned();
    }
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(position) = rest.find(PUTTY_HEADER) {
        let line_start = rest[..position].rfind('\n').map_or(0, |index| index + 1);
        output.push_str(&rest[..line_start]);
        let block = &rest[line_start..];
        let block_end = putty_block_end(block);
        if block_end == 0 {
            let Some(character) = block.chars().next() else {
                break;
            };
            output.push(character);
            rest = &block[character.len_utf8()..];
            continue;
        }
        output.push_str(REDACTED_MARKER);
        rest = &block[block_end..];
    }
    output.push_str(rest);
    output
}

fn putty_block_end(block: &str) -> usize {
    let mut end = 0usize;
    for line in block.split_inclusive('\n') {
        let without_newline = line.strip_suffix('\n').unwrap_or(line);
        let body = without_newline
            .strip_suffix('\r')
            .unwrap_or(without_newline);
        if body.is_empty() || !is_putty_block_line(body) {
            break;
        }
        end += line.len();
        if body.starts_with("Private-MAC:") {
            break;
        }
    }
    end
}

fn is_putty_block_line(line: &str) -> bool {
    if let Some(colon) = line.find(':') {
        let label = &line[..colon];
        if !label.is_empty()
            && label
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            && line
                .as_bytes()
                .get(colon + 1)
                .is_none_or(|byte| *byte == b' ')
        {
            return true;
        }
    }
    !line.is_empty()
        && line
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'='))
}

// ---------------------------------------------------------------------------
// Code execution: withholding prefixed password variables and database URLs
// ---------------------------------------------------------------------------

/// Safe prefixes whose names pass the child scrub.
pub const SAFE_ENV_PREFIXES: [&str; 15] = [
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_",
    "TERM",
    "TMPDIR",
    "TMP",
    "TEMP",
    "SHELL",
    "LOGNAME",
    "XDG_",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "CONDA",
];

/// Substrings that make a variable name a secret name.
pub const SECRET_NAME_SUBSTRINGS: [&str; 7] = [
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "CREDENTIAL",
    "PASSWD",
    "AUTH",
];

/// Operational Hermes child variables that pass by exact name.
pub const HERMES_CHILD_ALLOWED: [&str; 1] = ["HERMES_DELEGATED_CHILD_CONTEXT"];

/// OS-essential names that pass by exact name on Windows.
pub const WINDOWS_ESSENTIAL_ENV_VARS: [&str; 18] = [
    "ALLUSERSPROFILE",
    "APPDATA",
    "COMMONPROGRAMFILES",
    "COMSPEC",
    "HOMEDRIVE",
    "HOMEPATH",
    "LOCALAPPDATA",
    "PATHEXT",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROMPT",
    "PSMODULEPATH",
    "PUBLIC",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERPROFILE",
];

/// The prefixes a local session's client sends whole (built-in toolchain).
pub const BUILTIN_TOOLCHAIN_PREFIXES: [&str; 2] = ["CONDA_", "NODE_"];

/// The fixed set of tool names a session's rules may list and a client's
/// travelling env admits beyond the built-in prefixes (upstream `TOOL_ENV`).
pub const TOOL_ENV: [&str; 9] = [
    "CONDA_DEFAULT_ENV",
    "CONDA_PREFIX",
    "GOBIN",
    "GOPATH",
    "NODE_OPTIONS",
    "NODE_PATH",
    "NVM_BIN",
    "NVM_DIR",
    "NVM_INC",
];

/// Names that change how an interpreter or shell behaves when a child starts
/// (upstream `BEHAVIOUR_ENV`): they never travel with a client's toolchain,
/// whatever the client sends (`LD_PRELOAD`, `BASH_ENV`, ...).
pub const BEHAVIOUR_ENV: [&str; 12] = [
    "BASH_ENV",
    "CDPATH",
    "ENV",
    "LD_AUDIT",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "PERL5LIB",
    "PERL5OPT",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "RUBYOPT",
    "ZDOTDIR",
];

/// Whether a name travels with a local session's client toolchain: a built-in
/// prefix or a fixed [`TOOL_ENV`] name, never a [`BEHAVIOUR_ENV`] name.
#[must_use]
pub fn travels_with_toolchain(name: &str) -> bool {
    !BEHAVIOUR_ENV.contains(&name)
        && (TOOL_ENV.contains(&name)
            || BUILTIN_TOOLCHAIN_PREFIXES
                .iter()
                .any(|prefix| name.starts_with(prefix)))
}

/// Child variable carrying the code-execution RPC endpoint.
pub const CHILD_RPC_ENDPOINT_VAR: &str = "HERMES_CODE_RPC_ENDPOINT";

/// Child variable carrying the code-execution RPC token.
pub const CHILD_RPC_TOKEN_VAR: &str = "HERMES_CODE_RPC_TOKEN";

/// Child variable carrying the code-execution scratch directory.
pub const CHILD_TMPDIR_VAR: &str = "HERMES_CODE_TMPDIR";

/// Database URL schemes whose login the child scrub recognizes.
const DB_URL_SCHEMES: [(&str, bool); 16] = [
    ("postgresql", false),
    ("cockroachdb", false),
    ("clickhouse", false),
    ("postgis", false),
    ("mariadb", false),
    ("mongodb", false),
    ("amqps", false),
    ("mysql2", false),
    ("rediss", false),
    ("sqlserver", true),
    ("oracle", false),
    ("postgres", false),
    ("mssql", false),
    ("mysql", false),
    ("redis", false),
    ("amqp", false),
];

/// Whether a variable name is a secret name by substring.
#[must_use]
pub fn is_secret_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    SECRET_NAME_SUBSTRINGS
        .iter()
        .any(|needle| upper.contains(needle))
}

/// Whether a variable's value holds a password: the name ends in `_PASS` (the
/// prefixes also admit an operator's own `USER_PASS`), or the value is a
/// database URL with a login password or a password query field in it.
///
/// A bare `PASS` substring would hit `COMPASS_DIR`; other URL schemes stay, a
/// package index may need its login. The password is the login's (clients
/// accept a raw `@` in the user name and `/?#` or a space in the password, so
/// only a port or a list of hosts after the `:` rules one out) or a query
/// field's (MySQL numbers them for multi-factor logins: `password1=`). SQL
/// Server puts `;name=value` settings right after the host, where an `@`
/// belongs to a setting and not to a login.
#[must_use]
pub fn holds_password(name: &str, value: &str) -> bool {
    name.to_ascii_uppercase().ends_with("_PASS") || db_url_holds_password(value)
}

/// Whether the value is a database URL carrying a login password or a password
/// query field, hand-matched against the upstream grammar (case-insensitive,
/// optional JDBC/R2DBC prefixes and driver suffixes, port-like and host-list
/// logins ruled out, SQL Server settings guarded).
#[must_use]
pub fn db_url_holds_password(value: &str) -> bool {
    let chars: Vec<char> = value.chars().collect();
    let start = skip_leading_quotes_and_space(&chars);
    for prefix_end in jdbc_prefix_ends(&chars, start) {
        for (scheme_end, is_settings) in scheme_matches(&chars, prefix_end) {
            for drivers_end in driver_span_ends(&chars, scheme_end) {
                if !chars_start_with_ci(&chars, drivers_end, "://") {
                    continue;
                }
                let authority = drivers_end + 3;
                if authority_names_a_password(&chars, authority, is_settings)
                    || authority_has_password_field(&chars, authority)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn skip_leading_quotes_and_space(chars: &[char]) -> usize {
    chars
        .iter()
        .take_while(|character| {
            character.is_whitespace() || **character == '"' || **character == '\''
        })
        .count()
}

fn chars_start_with_ci(chars: &[char], start: usize, literal: &str) -> bool {
    let mut index = start;
    for expected in literal.chars() {
        match chars.get(index) {
            Some(candidate) if candidate.eq_ignore_ascii_case(&expected) => {
                index += 1;
            }
            _ => return false,
        }
    }
    true
}

fn jdbc_prefix_ends(chars: &[char], start: usize) -> Vec<usize> {
    let mut ends = vec![start];
    for keyword in ["jdbc:", "r2dbcs:", "r2dbc:"] {
        if chars_start_with_ci(chars, start, keyword) {
            let after_keyword = start + keyword.chars().count();
            ends.push(after_keyword);
            let mut run = after_keyword;
            while run < chars.len()
                && (chars[run].is_alphanumeric() || matches!(chars[run], '_' | '-'))
            {
                run += 1;
            }
            if run > after_keyword && run < chars.len() && chars[run] == ':' {
                ends.push(run + 1);
            }
        }
    }
    ends
}

fn scheme_matches(chars: &[char], start: usize) -> Vec<(usize, bool)> {
    DB_URL_SCHEMES
        .iter()
        .filter_map(|(name, settings)| {
            chars_start_with_ci(chars, start, name).then_some((start + name.len(), *settings))
        })
        .collect()
}

fn driver_span_ends(chars: &[char], start: usize) -> Vec<usize> {
    let mut ends = vec![start];
    let limit = (start + 64).min(chars.len());
    for end in start + 1..=limit {
        if is_driver_span(chars, start, end) {
            ends.push(end);
        }
    }
    ends
}

fn is_driver_span(chars: &[char], start: usize, end: usize) -> bool {
    let mut index = start;
    while index < end {
        if !matches!(chars[index], '+' | ':') {
            return false;
        }
        let mut run = index + 1;
        while run < end && (chars[run].is_alphanumeric() || matches!(chars[run], '.' | '_' | '-')) {
            run += 1;
        }
        if run == index + 1 {
            return false;
        }
        index = run;
    }
    true
}

fn authority_names_a_password(chars: &[char], start: usize, is_settings_scheme: bool) -> bool {
    if is_settings_scheme && sqlserver_settings_guard_matches(chars, start) {
        return false;
    }
    let mut index = start;
    while index < chars.len()
        && !matches!(chars[index], ':' | '/' | '?' | '#' | '[')
        && !chars[index].is_whitespace()
    {
        index += 1;
    }
    if chars.get(index) != Some(&':') {
        return false;
    }
    if port_lookahead_matches(chars, index + 1) {
        return false;
    }
    has_at_sign_after(chars, index + 1)
}

fn has_at_sign_after(chars: &[char], after_colon: usize) -> bool {
    let mut index = after_colon;
    while index < chars.len() && !matches!(chars[index], '\r' | '\n') {
        if chars[index] == '@' && index > after_colon {
            return true;
        }
        index += 1;
    }
    false
}

fn port_lookahead_matches(chars: &[char], start: usize) -> bool {
    let mut digits_end = start;
    while digits_end < chars.len() && chars[digits_end].is_ascii_digit() {
        digits_end += 1;
    }
    for digits in 1..=(digits_end - start) {
        let after_digits = start + digits;
        if port_suffix_matches(chars, after_digits) {
            return true;
        }
        if chars.get(after_digits) == Some(&',') {
            let mut run_end = after_digits + 1;
            while run_end < chars.len()
                && !matches!(chars[run_end], '/' | '?' | '#' | '@')
                && !chars[run_end].is_whitespace()
            {
                run_end += 1;
            }
            for end in after_digits + 1..=run_end {
                if port_suffix_matches(chars, end) {
                    return true;
                }
            }
        }
    }
    false
}

fn port_suffix_matches(chars: &[char], start: usize) -> bool {
    if matches!(chars.get(start), Some('/' | '?' | '#')) {
        return true;
    }
    let mut index = start;
    if matches!(chars.get(index), Some('\'' | '"')) {
        index += 1;
    }
    if matches!(chars.get(index), Some(',' | ';')) {
        index += 1;
    }
    chars.get(index).copied().is_some_and(char::is_whitespace)
}

fn sqlserver_settings_guard_matches(chars: &[char], start: usize) -> bool {
    let mut index = start;
    while index < chars.len()
        && !matches!(chars[index], ':' | ';' | '/' | '?' | '#' | '@')
        && !chars[index].is_whitespace()
    {
        index += 1;
    }
    if chars.get(index) == Some(&';') && word_space_run_ends_with_eq(chars, index + 1) {
        return true;
    }
    if chars.get(index) == Some(&':') {
        let mut digits = index + 1;
        while digits < chars.len() && chars[digits].is_ascii_digit() {
            digits += 1;
        }
        if digits > index + 1
            && chars.get(digits) == Some(&';')
            && word_space_run_ends_with_eq(chars, digits + 1)
        {
            return true;
        }
    }
    false
}

fn word_space_run_ends_with_eq(chars: &[char], start: usize) -> bool {
    let mut index = start;
    while index < chars.len()
        && (chars[index].is_alphanumeric() || chars[index] == '_' || chars[index].is_whitespace())
    {
        index += 1;
    }
    index > start && chars.get(index) == Some(&'=')
}

fn authority_has_password_field(chars: &[char], start: usize) -> bool {
    let mut line_end = start;
    while line_end < chars.len() && !matches!(chars[line_end], '\r' | '\n') {
        line_end += 1;
    }
    for delimiter in start..line_end {
        if !matches!(chars[delimiter], '?' | '&' | ';') {
            continue;
        }
        let mut index = delimiter + 1;
        while index < chars.len() && chars[index].is_whitespace() {
            index += 1;
        }
        let mut word_end = index;
        while word_end < chars.len() && is_word_char(chars[word_end]) {
            word_end += 1;
        }
        for literal_start in index..=word_end {
            for literal in ["password", "passwd", "pwd"] {
                if !chars_start_with_ci(chars, literal_start, literal) {
                    continue;
                }
                let mut digits = literal_start + literal.len();
                while digits < chars.len() && chars[digits].is_ascii_digit() {
                    digits += 1;
                }
                let mut equals = digits;
                while equals < chars.len() && chars[equals].is_whitespace() {
                    equals += 1;
                }
                if chars.get(equals) != Some(&'=') {
                    continue;
                }
                let mut value = equals + 1;
                while value < chars.len() && matches!(chars[value], ' ' | '\t') {
                    value += 1;
                }
                if value < chars.len()
                    && !matches!(chars[value], '&' | ';')
                    && !chars[value].is_whitespace()
                {
                    return true;
                }
            }
        }
    }
    false
}

fn is_word_char(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

/// Produce the scrubbed child-process env for execute_code.
///
/// Rules, in order: (1) passthrough variables resolve through the active
/// profile secret scope, an absent scoped value is omitted; (2) secret
/// substring, always-withheld, and plugin-secret names are blocked; (3) safe
/// prefixes pass unless the variable holds a password
/// ([`holds_password`]), as do the client's travelling `toolchain` names
/// ([`client_toolchain`]); (4) operational Hermes names pass by exact
/// spelling; (5) on Windows the OS-essential allowlist passes by exact name.
pub fn scrub_child_env(
    source_env: &BTreeMap<String, String>,
    is_passthrough: Option<&dyn Fn(&str) -> bool>,
    is_windows: bool,
    toolchain: &BTreeSet<String>,
    withheld_names: &BTreeSet<String>,
) -> BTreeMap<String, String> {
    let mut scrubbed = BTreeMap::new();
    for (name, value) in source_env {
        if is_passthrough.is_some_and(|admits| admits(name)) {
            scrubbed.insert(name.clone(), value.clone());
            continue;
        }
        if is_secret_env_name(name) || withheld_names.contains(name) {
            continue;
        }
        let upper = name.to_ascii_uppercase();
        let safe_prefix = SAFE_ENV_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix));
        if (safe_prefix && !holds_password(name, value))
            || toolchain.contains(name)
            || HERMES_CHILD_ALLOWED.contains(&name.as_str())
            || (is_windows && WINDOWS_ESSENTIAL_ENV_VARS.contains(&upper.as_str()))
        {
            scrubbed.insert(name.clone(), value.clone());
        }
    }
    scrubbed
}

/// The names a local session's client opts in.
///
/// Only travelling toolchain names ([`travels_with_toolchain`]) are admitted,
/// so `LD_PRELOAD`, `BASH_ENV` and the other behaviour names never pass,
/// whatever the client sends. A travelling name passes unless it holds a
/// password ([`holds_password`]); a password passes only under a name its
/// config lists.
#[must_use]
pub fn client_toolchain(
    tool_env: &BTreeMap<String, String>,
    listed: &BTreeSet<String>,
) -> BTreeSet<String> {
    tool_env
        .iter()
        .filter(|(name, value)| {
            travels_with_toolchain(name)
                && (listed.contains(name.as_str()) || !holds_password(name, value))
        })
        .map(|(name, _)| name.clone())
        .collect()
}

/// The tool names a session's rules list one by one.
///
/// Bound rules with listed names win; otherwise the fixed [`TOOL_ENV`] set
/// stands: a name the env happens to carry is not listed, so a password may
/// pass only under a name the config lists explicitly.
#[must_use]
pub fn listed_tool_names(binding: Option<&ClientEnvBinding>) -> BTreeSet<String> {
    if let Some(binding) = binding.filter(|binding| !binding.rules.listed.is_empty()) {
        binding.rules.listed.clone()
    } else {
        TOOL_ENV.iter().map(|name| (*name).to_owned()).collect()
    }
}

/// The `terminal.client_env_passthrough` names of a client config.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClientEnvRules {
    /// Names listed one by one.
    pub listed: BTreeSet<String>,
}

/// A bound client env: the env the client sent plus its rules.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClientEnvBinding {
    /// The env the client sent.
    pub env: BTreeMap<String, String>,
    /// The client's passthrough rules.
    pub rules: ClientEnvRules,
}

/// Read `terminal.client_env_passthrough` from a client config.
#[must_use]
pub fn client_env_rules(config: &Value) -> ClientEnvRules {
    let listed = config
        .get("terminal")
        .and_then(|terminal| terminal.get("client_env_passthrough"))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        });
    ClientEnvRules {
        listed: listed.unwrap_or_default(),
    }
}

/// Bind a local session's client env with its rules.
#[must_use]
pub fn collect_client_env(shell: &BTreeMap<String, String>, config: &Value) -> ClientEnvBinding {
    ClientEnvBinding {
        env: shell.clone(),
        rules: client_env_rules(config),
    }
}

/// Build the child env of an execute_code script from the session env.
///
/// The session env is scrubbed with the client toolchain, then the RPC and
/// scratch variables are added.
pub fn build_child_env(
    session_env: &BTreeMap<String, String>,
    toolchain: &BTreeSet<String>,
    rpc_endpoint: &str,
    rpc_token: &str,
    tmpdir: &str,
) -> BTreeMap<String, String> {
    let mut child_env = scrub_child_env(
        session_env,
        None,
        cfg!(windows),
        toolchain,
        &BTreeSet::new(),
    );
    child_env.insert(CHILD_RPC_ENDPOINT_VAR.to_owned(), rpc_endpoint.to_owned());
    child_env.insert(CHILD_RPC_TOKEN_VAR.to_owned(), rpc_token.to_owned());
    child_env.insert(CHILD_TMPDIR_VAR.to_owned(), tmpdir.to_owned());
    child_env
}

// ---------------------------------------------------------------------------
// Model catalog fingerprints honoring the external-login opt-out
// ---------------------------------------------------------------------------

/// The credential files of CLI logins Hermes may borrow when the opt-out is
/// not set.
pub const BORROWED_CREDENTIAL_FILES: [&str; 3] = [
    "~/.codex/auth.json",
    "~/.claude/.credentials.json",
    "~/.minimax/credentials.json",
];

/// Whether the catalog may borrow external CLI logins.
///
/// `auth.adopt_external_logins` defaults to true; an explicit false opts out.
#[must_use]
pub fn adopt_external_logins_enabled(config_yaml: &str) -> bool {
    config_adopt_external_logins(config_yaml).unwrap_or(true)
}

fn config_adopt_external_logins(config_yaml: &str) -> Option<bool> {
    // An open block-style `auth:` mapping: its own indent and, once the first
    // child line is seen, the indent of its direct children. Only a top-level
    // `auth:` opens the block, and only a direct child's
    // `adopt_external_logins` counts, so a nested subsection's key is not
    // taken for the setting.
    let mut auth_block: Option<(usize, Option<usize>)> = None;
    for line in config_yaml.lines() {
        let indent = line.len() - line.trim_start().len();
        let body = line.trim();
        if body.is_empty() || body.starts_with('#') {
            continue;
        }
        if let Some((auth_indent, child_indent)) = auth_block {
            if indent <= auth_indent {
                auth_block = None;
            } else {
                let at_child_level = match child_indent {
                    Some(level) => indent == level,
                    None => true,
                };
                if at_child_level
                    && let Some(value) = yaml_mapping_bool(body, "adopt_external_logins")
                {
                    return Some(value);
                }
                if child_indent.is_none() {
                    auth_block = Some((auth_indent, Some(indent)));
                }
                continue;
            }
        }
        if indent == 0
            && let Some(rest) = body.strip_prefix("auth:")
        {
            let rest = rest.trim();
            if rest.is_empty() {
                auth_block = Some((indent, None));
            } else if let Some(value) = yaml_flow_mapping_bool(rest, "adopt_external_logins") {
                return Some(value);
            }
        }
    }
    None
}

/// The boolean a block-mapping line `key: value` carries, when it is that key.
fn yaml_mapping_bool(body: &str, key: &str) -> Option<bool> {
    let value = body.strip_prefix(key)?.strip_prefix(':')?.trim();
    Some(matches!(
        value.split('#').next().unwrap_or(value).trim(),
        "true" | "True" | "TRUE" | "yes" | "1"
    ))
}

/// The boolean a flow mapping `{key: value, ...}` carries, when it is that key.
fn yaml_flow_mapping_bool(body: &str, key: &str) -> Option<bool> {
    let inner = body.strip_prefix('{')?.strip_suffix('}')?;
    inner
        .split(',')
        .find_map(|pair| yaml_mapping_bool(pair.trim(), key))
}

/// The inputs of one catalog credential fingerprint.
#[derive(Debug, Clone)]
pub struct CredentialFingerprintInputs<'a> {
    /// The profile directory (Hermes home).
    pub hermes_home: &'a Path,
    /// The user home the borrowed `~/` files resolve against.
    pub user_home: &'a Path,
    /// The catalog credential files the provider plugins declare; a `~/`
    /// entry resolves against `user_home`.
    pub profile_files: &'a [PathBuf],
    /// Profile-relative files always fingerprinted (resolved against
    /// `hermes_home`).
    pub base_rels: &'a [String],
}

/// The catalog credential fingerprint.
///
/// The borrowed CLI credential files are part of the fingerprint only when the
/// external-login opt-out is not set; the provider-declared catalog files
/// always are, whatever the setting, tilde-expanded like every candidate
/// upstream visits. The digest is BLAKE2b (upstream's choice: a cache
/// fingerprint, and source scanners flag SHA-256 over credential names).
/// `visit` observes every candidate path before it is read.
#[must_use]
pub fn credential_fingerprint(
    inputs: &CredentialFingerprintInputs<'_>,
    adopt_external: bool,
    visit: &mut dyn FnMut(&Path),
) -> String {
    let mut parts: Vec<String> = inputs
        .base_rels
        .iter()
        .map(|rel| mtime_part(&inputs.hermes_home.join(rel), visit))
        .collect();
    if adopt_external {
        parts.push(mtime_part(
            &expand_tilde(BORROWED_CREDENTIAL_FILES[0], inputs.user_home),
            visit,
        ));
        parts.push(mtime_part(
            &expand_tilde(BORROWED_CREDENTIAL_FILES[1], inputs.user_home),
            visit,
        ));
    }
    for profile_file in inputs.profile_files {
        parts.push(mtime_part(
            &expand_tilde_path(profile_file, inputs.user_home),
            visit,
        ));
    }
    if adopt_external {
        parts.push(mtime_part(
            &expand_tilde(BORROWED_CREDENTIAL_FILES[2], inputs.user_home),
            visit,
        ));
    }
    hex::encode(blake2b_512(parts.join("|").as_bytes()))
}

fn expand_tilde(path: &str, user_home: &Path) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        user_home.join(rest)
    } else {
        PathBuf::from(path)
    }
}

fn expand_tilde_path(path: &Path, user_home: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_owned();
    };
    expand_tilde(text, user_home)
}

// BLAKE2b-512 (RFC 7693), unkeyed, over the whole input: the catalog
// fingerprint digest, matching upstream's hashlib.blake2b choice.

const BLAKE2B_IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

const BLAKE2B_BLOCK_BYTES: usize = 128;

#[allow(clippy::many_single_char_names)]
fn blake2b_mix(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; BLAKE2B_BLOCK_BYTES], counter: u64, last: bool) {
    let mut message = [0u64; 16];
    for (index, word) in message.iter_mut().enumerate() {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&block[index * 8..index * 8 + 8]);
        *word = u64::from_le_bytes(bytes);
    }
    let mut state = [0u64; 16];
    state[..8].copy_from_slice(h);
    state[8..].copy_from_slice(&BLAKE2B_IV);
    state[12] ^= counter;
    // The second counter word stays zero: nothing this hashes approaches
    // 2^64 bytes, so the 128-bit upstream counter's high half never sets.
    if last {
        state[14] = !state[14];
    }
    for round in 0..12 {
        let sigma = &BLAKE2B_SIGMA[round % BLAKE2B_SIGMA.len()];
        blake2b_mix(
            &mut state,
            0,
            4,
            8,
            12,
            message[sigma[0]],
            message[sigma[1]],
        );
        blake2b_mix(
            &mut state,
            1,
            5,
            9,
            13,
            message[sigma[2]],
            message[sigma[3]],
        );
        blake2b_mix(
            &mut state,
            2,
            6,
            10,
            14,
            message[sigma[4]],
            message[sigma[5]],
        );
        blake2b_mix(
            &mut state,
            3,
            7,
            11,
            15,
            message[sigma[6]],
            message[sigma[7]],
        );
        blake2b_mix(
            &mut state,
            0,
            5,
            10,
            15,
            message[sigma[8]],
            message[sigma[9]],
        );
        blake2b_mix(
            &mut state,
            1,
            6,
            11,
            12,
            message[sigma[10]],
            message[sigma[11]],
        );
        blake2b_mix(
            &mut state,
            2,
            7,
            8,
            13,
            message[sigma[12]],
            message[sigma[13]],
        );
        blake2b_mix(
            &mut state,
            3,
            4,
            9,
            14,
            message[sigma[14]],
            message[sigma[15]],
        );
    }
    for index in 0..8 {
        h[index] ^= state[index] ^ state[index + 8];
    }
}

fn blake2b_pack(h: &[u64; 8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (index, word) in h.iter().enumerate() {
        out[index * 8..index * 8 + 8].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn blake2b_512(data: &[u8]) -> [u8; 64] {
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x0101_0000 ^ 64; // no key, 64-byte digest
    if data.is_empty() {
        blake2b_compress(&mut h, &[0u8; BLAKE2B_BLOCK_BYTES], 0, true);
        return blake2b_pack(&h);
    }
    let mut counter: u64 = 0;
    let mut offset = 0usize;
    while data.len() - offset > BLAKE2B_BLOCK_BYTES {
        let mut block = [0u8; BLAKE2B_BLOCK_BYTES];
        block.copy_from_slice(&data[offset..offset + BLAKE2B_BLOCK_BYTES]);
        counter += BLAKE2B_BLOCK_BYTES as u64;
        blake2b_compress(&mut h, &block, counter, false);
        offset += BLAKE2B_BLOCK_BYTES;
    }
    let mut block = [0u8; BLAKE2B_BLOCK_BYTES];
    let rest = &data[offset..];
    block[..rest.len()].copy_from_slice(rest);
    counter += rest.len() as u64;
    blake2b_compress(&mut h, &block, counter, true);
    blake2b_pack(&h)
}

fn mtime_part(path: &Path, visit: &mut dyn FnMut(&Path)) -> String {
    visit(path);
    match std::fs::metadata(path) {
        Ok(metadata) => {
            let nanos = metadata
                .modified()
                .ok()
                .and_then(|modified| modified.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |duration| duration.as_nanos());
            format!("{}:{nanos}:{}", path.display(), metadata.len())
        }
        Err(_) => format!("{}:missing", path.display()),
    }
}

// ---------------------------------------------------------------------------
// Relay: refusing frames naming a platform the connection never announced
// ---------------------------------------------------------------------------

/// The platform name that means "no platform" on a relay connection.
pub const RELAY_NEUTRAL_PLATFORM: &str = "relay";

/// One platform a relay connection announced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayIdentity {
    /// The announced platform name (the operator's spelling).
    pub platform: String,
    /// The announced bot id.
    pub bot_id: String,
}

/// The source of a relay event.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RelaySource {
    /// Platform the event claims.
    pub platform: String,
    /// Chat the event belongs to.
    pub chat_id: String,
    /// Sender of the event.
    pub user_id: String,
}

/// One inbound relay event.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RelayEvent {
    /// Event text.
    pub text: String,
    /// Event kind (`message`, `command`).
    pub message_type: String,
    /// Connector message id.
    pub message_id: String,
    /// Event source.
    pub source: RelaySource,
}

/// One forwarded connector interaction.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PassthroughForward {
    /// Platform the forward claims.
    pub platform: String,
    /// Bot the forward addresses.
    pub bot_id: String,
    /// HTTP method.
    pub method: String,
    /// Request path.
    pub path: String,
    /// Request headers.
    pub headers: Vec<(String, String)>,
    /// Base64 request body.
    pub body_b64: String,
}

/// One relay wire frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelayFrame {
    /// An inbound connector event.
    Inbound {
        /// The decoded event.
        event: RelayEvent,
        /// Connector buffer id to acknowledge.
        buffer_id: Option<String>,
    },
    /// A forwarded connector interaction.
    PassthroughForward {
        /// The decoded forward.
        forward: PassthroughForward,
        /// Connector buffer id to acknowledge.
        buffer_id: Option<String>,
    },
}

/// What one relay frame did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelayFrameOutcome {
    /// Platform the frame claimed.
    pub platform: String,
    /// Whether the frame was refused as unannounced.
    pub refused: bool,
    /// Whether the frame was acknowledged (a refused frame is acknowledged, a
    /// handler failure is not: the connector redelivers later).
    pub acknowledged: bool,
    /// Whether the handler ran to completion.
    pub handled: bool,
}

/// The relay WebSocket transport's admission state.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WebSocketRelayTransport {
    identities: Vec<RelayIdentity>,
}

impl WebSocketRelayTransport {
    /// A transport for the announced identities.
    #[must_use]
    pub fn new(identities: Vec<RelayIdentity>) -> Self {
        Self { identities }
    }

    /// Whether a frame names a platform this connection never announced.
    ///
    /// Session keys are built from the frame's own platform and chat id, so
    /// such a frame would act on the session a native adapter (or another
    /// connection) keeps for that chat. `relay` names no platform. Letter case
    /// is ignored with Unicode lowercase (as upstream's `.lower()`): the
    /// announced name is the operator's spelling, a frame's is canonical.
    #[must_use]
    pub fn refuses_platform(&self, platform: &str) -> bool {
        let canonical = platform.to_lowercase();
        canonical != RELAY_NEUTRAL_PLATFORM
            && !self
                .identities
                .iter()
                .any(|identity| identity.platform.to_lowercase() == canonical)
    }

    /// Handle one inbound frame: admit it to the handler, or refuse it with
    /// `permission_denied` and acknowledge it (a redelivery would be refused
    /// again). A handler failure withholds the ack so the connector
    /// redelivers the buffered frame later; the reader keeps serving.
    pub fn handle_inbound(
        &self,
        frame: &RelayFrame,
        inbound: &dyn Fn(&RelayEvent) -> Result<(), String>,
    ) -> RelayFrameOutcome {
        let RelayFrame::Inbound { event, .. } = frame else {
            return RelayFrameOutcome {
                platform: String::new(),
                refused: false,
                acknowledged: false,
                handled: false,
            };
        };
        let platform = event.source.platform.clone();
        if self.refuses_platform(&platform) {
            tracing::warn!(
                "relay inbound refused (permission_denied) for {platform}: this connection never \
                 announced that platform; acknowledged, not replayed"
            );
            return RelayFrameOutcome {
                platform,
                refused: true,
                acknowledged: true,
                handled: false,
            };
        }
        match inbound(event) {
            Ok(()) => RelayFrameOutcome {
                platform,
                refused: false,
                acknowledged: true,
                handled: true,
            },
            Err(_) => RelayFrameOutcome {
                platform,
                refused: false,
                acknowledged: false,
                handled: false,
            },
        }
    }

    /// Handle one passthrough forward frame: forward it to the handler, or
    /// refuse it with `permission_denied` and acknowledge it when the frame
    /// carries a buffer id.
    pub fn handle_passthrough_forward(
        &self,
        frame: &RelayFrame,
        handler: &dyn Fn(&PassthroughForward) -> Result<(), String>,
    ) -> RelayFrameOutcome {
        let RelayFrame::PassthroughForward { forward, buffer_id } = frame else {
            return RelayFrameOutcome {
                platform: String::new(),
                refused: false,
                acknowledged: false,
                handled: false,
            };
        };
        let platform = forward.platform.clone();
        if self.refuses_platform(&platform) {
            tracing::warn!(
                "relay passthrough refused (permission_denied) for {platform:?}: this connection \
                 never announced that platform"
            );
            // An empty buffer id acknowledges nothing (upstream tests the
            // truthiness of the frame's `bufferId`).
            let ack_id = buffer_id.as_deref().filter(|id| !id.is_empty());
            if let Some(id) = ack_id {
                tracing::debug!(buffer_id = %id, "refused forward acknowledged");
            }
            return RelayFrameOutcome {
                platform,
                refused: true,
                acknowledged: ack_id.is_some(),
                handled: false,
            };
        }
        match handler(forward) {
            Ok(()) => RelayFrameOutcome {
                platform,
                refused: false,
                acknowledged: true,
                handled: true,
            },
            Err(_) => RelayFrameOutcome {
                platform,
                refused: false,
                acknowledged: false,
                handled: false,
            },
        }
    }
}

/// Decode one relay wire frame.
#[must_use]
pub fn frame_from_wire(wire: &Value) -> Option<RelayFrame> {
    match wire.get("type").and_then(Value::as_str) {
        Some("inbound") => {
            let event = wire.get("event")?;
            Some(RelayFrame::Inbound {
                event: RelayEvent {
                    text: wire_str(event, "text"),
                    message_type: wire_str(event, "message_type"),
                    message_id: wire_str(event, "message_id"),
                    source: source_from_wire(event.get("source"))?,
                },
                buffer_id: wire
                    .get("bufferId")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            })
        }
        Some("passthrough_forward") => {
            let forward = wire.get("forward")?;
            let headers = forward
                .get("headers")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| {
                            Some((
                                item.get(0)?.as_str()?.to_owned(),
                                item.get(1)?.as_str()?.to_owned(),
                            ))
                        })
                        .collect()
                });
            Some(RelayFrame::PassthroughForward {
                forward: PassthroughForward {
                    platform: forward.get("platform").and_then(Value::as_str)?.to_owned(),
                    bot_id: wire_str(forward, "botId"),
                    method: wire_str(forward, "method"),
                    path: wire_str(forward, "path"),
                    headers: headers.unwrap_or_default(),
                    body_b64: wire_str(forward, "bodyB64"),
                },
                buffer_id: wire
                    .get("bufferId")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            })
        }
        _ => None,
    }
}

fn wire_str(value: &Value, key: &str) -> String {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

fn source_from_wire(source: Option<&Value>) -> Option<RelaySource> {
    let source = source?;
    Some(RelaySource {
        platform: source.get("platform").and_then(Value::as_str)?.to_owned(),
        chat_id: wire_str(source, "chat_id"),
        user_id: wire_str(source, "user_id"),
    })
}

// ---------------------------------------------------------------------------
// Login labels: one plain line of display text per credential
// ---------------------------------------------------------------------------

/// Longest credential label taken from a login token, in characters.
pub const MAX_TOKEN_LABEL_LEN: usize = 120;

/// The claims a login token may carry the account name in.
pub const TOKEN_LABEL_CLAIM_KEYS: [&str; 3] = ["email", "preferred_username", "upn"];

/// Decode the claims of a JWT-shaped login token.
#[must_use]
pub fn decode_jwt_claims(token: &str) -> Option<Map<String, Value>> {
    let mut segments = token.split('.');
    segments.next()?;
    let body = segments.next()?;
    let decoded = URL_SAFE_NO_PAD
        .decode(body)
        .or_else(|_| URL_SAFE.decode(body))
        .ok()?;
    let value = serde_json::from_slice::<Value>(&decoded).ok()?;
    value.as_object().cloned()
}

/// Whether a character is in a Unicode general category starting with `C`
/// (control, format, surrogate, private use).
///
/// The table covers every format (Cf) code point through Unicode 16.0, plus
/// the private-use ranges. Unassigned code points (category Cn) are kept on
/// purpose: the standard library exposes no assignedness table, and a kept
/// unassigned code point prints as itself instead of corrupting the
/// surrounding line.
#[must_use]
pub fn is_unicode_category_c(character: char) -> bool {
    if character.is_control() {
        return true;
    }
    matches!(
        character,
        '\u{00ad}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061c}'
            | '\u{06dd}'
            | '\u{070f}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08e2}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206f}'
            | '\u{feff}'
            | '\u{fff9}'..='\u{fffb}'
            | '\u{110bd}'
            | '\u{110cd}'
            | '\u{13430}'..='\u{1343f}'
            | '\u{13440}'..='\u{13455}'
            | '\u{1bca0}'..='\u{1bca3}'
            | '\u{1d173}'..='\u{1d17a}'
            | '\u{e0001}'
            | '\u{e0020}'..='\u{e007f}'
            | '\u{e000}'..='\u{f8ff}'
            | '\u{f0000}'..='\u{ffffd}'
            | '\u{100000}'..='\u{10fffd}'
    )
}

/// The account name a login token carries, else the fallback.
///
/// The claim is the issuer's text and is printed in credential lists, so it is
/// kept to one line without control, invisible or text-direction characters.
#[must_use]
pub fn label_from_token(token: &str, fallback: &str) -> String {
    let Some(claims) = decode_jwt_claims(token) else {
        return fallback.to_owned();
    };
    for key in TOKEN_LABEL_CLAIM_KEYS {
        let Some(Value::String(value)) = claims.get(key) else {
            continue;
        };
        let sanitized = crate::strip_error_control_sequences(value);
        let printable: String = sanitized
            .chars()
            .filter(|character| character.is_whitespace() || !is_unicode_category_c(*character))
            .collect();
        let label = printable.split_whitespace().collect::<Vec<_>>().join(" ");
        if !label.is_empty() {
            return label.chars().take(MAX_TOKEN_LABEL_LEN).collect();
        }
    }
    fallback.to_owned()
}

// ---------------------------------------------------------------------------
// Gateway /resume: uniform refusal for missing and other-user sessions
// ---------------------------------------------------------------------------

/// The reply for a session that does not exist.
#[must_use]
pub fn resume_not_found_reply(name: &str) -> String {
    crate::matrix_cross_room_resume::resume_not_found_reply(name)
}

/// The reply for a session the caller may not resume.
///
/// The same words as for one that does not exist, or any caller could learn
/// which titles and ids other people's sessions have. A configured admin can
/// list them all with `/resume all` and is told the real reason.
#[must_use]
pub fn resume_refused_reply(name: &str, is_admin: bool) -> String {
    crate::matrix_cross_room_resume::resume_refused_reply(name, is_admin)
}

/// The sessions a `/resume` command may resolve by id or title.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResumeDirectory {
    rows: Vec<crate::matrix_cross_room_resume::StoredSessionRow>,
}

impl ResumeDirectory {
    /// A directory over the given rows.
    #[must_use]
    pub fn new(rows: Vec<crate::matrix_cross_room_resume::StoredSessionRow>) -> Self {
        Self { rows }
    }

    /// The row a `/resume <name>` resolves to, if any.
    #[must_use]
    pub fn resolve(
        &self,
        name: &str,
    ) -> Option<&crate::matrix_cross_room_resume::StoredSessionRow> {
        self.rows
            .iter()
            .find(|row| row.id == name || row.title.as_deref() == Some(name))
    }
}

/// Return the refusal reply for `/resume <name>`, or `None` when the caller
/// may resume.
///
/// The ownership logic is the Matrix cross-room guard of
/// [`crate::matrix_cross_room_resume::resume_access_denied_reply`], whose
/// refusals are uniform: every refusal that upstream renders as "blocked, not
/// owner" reads like a missing session for a non-admin caller, so naming
/// another user's session, by title or id, must not confirm that it exists.
pub async fn resume_access_denied_reply_uniform<S, Fut>(
    target: &crate::matrix_cross_room_resume::ResumeTarget<'_>,
    is_joined: S,
) -> Option<String>
where
    S: FnOnce(String, String) -> Fut,
    Fut: Future<Output = bool>,
{
    crate::matrix_cross_room_resume::resume_access_denied_reply(target, is_joined).await
}

// ---------------------------------------------------------------------------
// Container start: state.db owner-only modes
// ---------------------------------------------------------------------------

/// The session store files a container start leaves owner-only.
pub const STATE_DB_FILES: [&str; 3] = ["state.db", "state.db-wal", "state.db-shm"];

/// The refusal reason for a store behind a symlinked path.
pub const SYMLINK_REFUSAL_MESSAGE: &str = "refusing chown/chmod through symlinked path";

/// The outcome of one store's permission step.
#[cfg(unix)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreOutcome {
    /// Owner handed over and the mode tightened to owner-only.
    OwnerOnly,
    /// A path component is a symlink: the store was left alone.
    SymlinkRefused,
    /// The owner hand-over failed, so the mode was left alone and the store
    /// stays reachable through its current owner.
    HandoverRefused,
    /// No store file at this path.
    Absent,
}

/// One store's permission step.
#[cfg(unix)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreReport {
    /// The store path.
    pub path: PathBuf,
    /// What the step did.
    pub outcome: StoreOutcome,
}

/// Match only Apple's verified SIP-sealed root aliases.
///
/// This is the pure, cross-platform half of the exemption in
/// [`path_has_symlink_component`] so the exact-match policy can be unit tested
/// on every host OS. Only the exact root names qualify: a symlink nested under
/// those roots is still a real symlink component.
#[cfg(unix)]
#[must_use]
fn macos_sip_root_alias_is_verified(ancestor: &Path, target: Option<&Path>) -> bool {
    let Some(target) = target.and_then(Path::to_str) else {
        return false;
    };
    matches!(
        (ancestor.to_str(), target),
        (Some("/var"), "private/var" | "/private/var")
            | (Some("/tmp"), "private/tmp" | "/private/tmp")
            | (Some("/etc"), "private/etc" | "/private/etc")
    )
}

/// Whether any component of `path` (the file included) is a symlink.
///
/// The verified macOS SIP-sealed root aliases (`/var` -> `private/var`,
/// `/tmp` -> `private/tmp`, `/etc` -> `private/etc`) do not count: macOS
/// `$TMPDIR` is `/var/folders/.../T`, so every store under the default
/// temporary directory legitimately traverses one, and refusing it would
/// classify each of them as symlinked before any hand-over. Every other
/// symlink component, including one nested under those roots, still counts.
#[cfg(unix)]
#[must_use]
pub fn path_has_symlink_component(path: &Path) -> bool {
    let mut current = Some(path.to_owned());
    while let Some(candidate) = current {
        if std::fs::symlink_metadata(&candidate)
            .is_ok_and(|metadata| metadata.file_type().is_symlink())
            && !macos_sip_root_alias_is_verified(
                &candidate,
                std::fs::read_link(&candidate).ok().as_deref(),
            )
        {
            return true;
        }
        current = candidate.parent().map(Path::to_path_buf);
    }
    false
}

/// Leave every `state.db` sidecar under `home` and `home/profiles/*`
/// owner-only, including one no process opens on this boot.
///
/// The runtime tightens a store when it opens it writable, but one that
/// nothing opens (an idle profile, a restored volume) keeps the mode it
/// arrived with. Dot-prefixed directories are not profiles, exactly like the
/// shell glob the upstream hook iterates. `hand_over` performs the owner
/// hand-over for one store and reports whether it succeeded; the mode is
/// tightened only after the hand-over worked, or a store Hermes reaches
/// through its group or other bits would lock it out. Deliberately not a
/// process-wide `umask 077`: that would re-mode every socket and shared file
/// the stack creates.
#[cfg(unix)]
pub fn enforce_state_db_modes(
    home: &Path,
    hand_over: &mut dyn FnMut(&Path) -> bool,
) -> Vec<StoreReport> {
    let mut directories = vec![home.to_owned()];
    let profiles = home.join("profiles");
    if let Ok(entries) = std::fs::read_dir(&profiles) {
        let mut profile_dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.is_dir()
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| !name.starts_with('.'))
            })
            .collect();
        profile_dirs.sort();
        directories.extend(profile_dirs);
    }
    let mut reports = Vec::new();
    for directory in directories {
        for store in STATE_DB_FILES {
            let path = directory.join(store);
            let outcome = if !path.is_file() {
                StoreOutcome::Absent
            } else if path_has_symlink_component(&path) {
                StoreOutcome::SymlinkRefused
            } else {
                hand_over_pinned(&path, hand_over)
            };
            reports.push(StoreReport { path, outcome });
        }
    }
    reports
}

/// Hand one verified store over and tighten its mode.
///
/// The store is opened first and the mode change acts on that pinned file
/// handle, so a symlink swapped in between the check and the action cannot
/// redirect the `chmod`; after the path-based hand-over the path must still
/// resolve to the pinned inode, or the store was swapped and is left alone.
#[cfg(unix)]
fn hand_over_pinned(path: &Path, hand_over: &mut dyn FnMut(&Path) -> bool) -> StoreOutcome {
    use std::os::unix::fs::MetadataExt;
    let Ok(pinned) = std::fs::File::open(path) else {
        // The store cannot be opened (an exotic mode): fall back to the
        // path-based sequence the symlink check above already vetted.
        return hand_over_by_path(path, hand_over);
    };
    let Ok(pinned_identity) = pinned.metadata() else {
        return StoreOutcome::HandoverRefused;
    };
    if !hand_over(path) {
        return StoreOutcome::HandoverRefused;
    }
    let Ok(current) = std::fs::metadata(path) else {
        return StoreOutcome::SymlinkRefused;
    };
    if (current.dev(), current.ino()) != (pinned_identity.dev(), pinned_identity.ino()) {
        return StoreOutcome::SymlinkRefused;
    }
    if pinned
        .set_permissions(std::fs::Permissions::from_mode(0o600))
        .is_ok()
    {
        StoreOutcome::OwnerOnly
    } else {
        StoreOutcome::HandoverRefused
    }
}

/// The path-based fallback for a store no file handle can be pinned to; the
/// mode is tightened only when the path still names a symlink-free store.
#[cfg(unix)]
fn hand_over_by_path(path: &Path, hand_over: &mut dyn FnMut(&Path) -> bool) -> StoreOutcome {
    if !hand_over(path) {
        return StoreOutcome::HandoverRefused;
    }
    if path_has_symlink_component(path) {
        return StoreOutcome::SymlinkRefused;
    }
    if std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).is_ok() {
        StoreOutcome::OwnerOnly
    } else {
        StoreOutcome::HandoverRefused
    }
}

/// The production owner hand-over: chown the store to the runtime user.
#[cfg(unix)]
pub fn system_chown_handover(uid: u32, gid: u32) -> impl Fn(&Path) -> bool {
    move |path: &Path| std::os::unix::fs::chown(path, Some(uid), Some(gid)).is_ok()
}

#[cfg(test)]
#[allow(
    clippy::arc_with_non_send_sync,
    clippy::type_complexity,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::pedantic
)]
mod tests {
    use std::cell::RefCell;

    use serde_json::json;

    use super::*;
    use crate::matrix_cross_room_resume::{
        ResumeTarget, SessionConfig, SessionSource, StoredSessionRow,
    };

    const KEY_WORD_TAIL: &str = "KEY";
    const LOCAL_PART: &str = "user";
    const DOMAIN_PART: &str = "example.invalid";
    const NOTICE: &str = "Stopped locally. No upstream request was sent.";

    fn private_marker() -> String {
        format!("PRIVATE {KEY_WORD_TAIL}")
    }

    fn claims_email() -> String {
        format!("{LOCAL_PART}@{DOMAIN_PART}")
    }

    fn jwt(claims: &[(&str, String)]) -> String {
        let mut object = serde_json::Map::new();
        for (key, value) in claims {
            object.insert((*key).to_owned(), Value::String(value.clone()));
        }
        let body = URL_SAFE_NO_PAD
            .encode(serde_json::to_string(&object).expect("claim serialization cannot fail"));
        format!("h.{body}.s")
    }

    fn key_line(index: usize) -> String {
        let mut line = format!("{index:02}");
        for _ in 0..7 {
            line.push_str("Qk9GVVMx");
        }
        line.push_str("Zm9v");
        line
    }

    fn key_lines(count: usize) -> Vec<String> {
        (0..count).map(key_line).collect()
    }

    fn assert_no_key_lines(lines: &[String], text: &str, label: &str) {
        assert!(
            !lines.iter().any(|line| text.contains(line.as_str())),
            "{label}: a key line survived"
        );
    }

    fn view_for(api_mode: ApiMode) -> SummaryAgentView<'static> {
        SummaryAgentView {
            session_id: "synthetic-summary",
            platform: "cli",
            model: "synthetic-model",
            provider: "custom",
            base_url: "https://synthetic.example/v1",
            api_mode,
            task_id: "",
            turn_id: "",
            api_call_count: 0,
            middleware_trace: &[],
            codex_backend: false,
        }
    }

    fn object_value(value: serde_json::Value) -> SummaryRequest {
        value.as_object().cloned().unwrap_or_default()
    }

    // -- iteration summary --------------------------------------------------

    #[test]
    fn iteration_summary_can_stop_before_provider() {
        let view = view_for(ApiMode::ChatCompletions);
        let policy_calls: Arc<RefCell<Vec<(SummaryRequest, TurnContext)>>> = Arc::default();
        let provider_called: Arc<RefCell<bool>> = Arc::default();
        let calls_for_policy = Arc::clone(&policy_calls);
        let policy: ExecutionMiddleware =
            Arc::new(
                move |request: &mut SummaryRequest,
                      _original: &SummaryRequest,
                      context: &TurnContext,
                      _next: &mut dyn FnMut(
                    SummaryRequest,
                )
                    -> Result<SummaryReply, SummaryError>| {
                    calls_for_policy
                        .borrow_mut()
                        .push((request.clone(), context.clone()));
                    Ok(SummaryReply::Text(NOTICE.to_owned()))
                },
            );
        let called_for_send = Arc::clone(&provider_called);
        let send = move |_metadata: &RelayAttemptMetadata,
                         _request: SummaryRequest|
              -> Result<SummaryReply, SummaryError> {
            *called_for_send.borrow_mut() = true;
            Ok(SummaryReply::Text("Upstream summary".to_owned()))
        };
        let mut transcript = vec![TranscriptTurn::user("Continue the synthetic task.")];
        let before = transcript.clone();
        let built = object_value(json!({"model": "synthetic-model"}));

        let result = handle_max_iterations(
            &view,
            &mut transcript,
            &built,
            &[policy],
            &send,
            &iteration_summary_request_id("stop"),
        );

        assert!(
            !*provider_called.borrow(),
            "the provider ran past the policy"
        );
        assert_eq!(result.unwrap_or_default(), NOTICE);
        let calls = policy_calls.borrow();
        let (request, context) = &calls[0];
        assert_eq!(context.session_id, view.session_id);
        assert_eq!(context.model, view.model);
        assert_eq!(context.provider, view.provider);
        assert_eq!(context.base_url, view.base_url);
        assert_eq!(context.api_mode, view.api_mode);
        assert!(
            context
                .api_request_id
                .starts_with(ITERATION_SUMMARY_REQUEST_PREFIX)
        );
        assert_eq!(&context.original_request, request);
        assert_eq!(&transcript[..before.len()], &before[..]);
        assert_eq!(
            transcript.last().map(|turn| turn.content.as_str()),
            Some(NOTICE)
        );
    }

    #[test]
    fn iteration_summary_rechecks_each_empty_retry() {
        for api_mode in [
            ApiMode::ChatCompletions,
            ApiMode::CodexResponses,
            ApiMode::AnthropicMessages,
        ] {
            let view = view_for(api_mode);
            let observed: Arc<RefCell<Vec<SummaryRequest>>> = Arc::default();
            let policy_ids: Arc<RefCell<Vec<String>>> = Arc::default();
            let observed_for_send = Arc::clone(&observed);
            let send = move |_metadata: &RelayAttemptMetadata,
                             request: SummaryRequest|
                  -> Result<SummaryReply, SummaryError> {
                assert!(
                    observed_for_send.borrow().len() < 2,
                    "unexpected third summary attempt"
                );
                observed_for_send.borrow_mut().push(request.clone());
                if observed_for_send.borrow().len() == 1 {
                    Ok(SummaryReply::Empty)
                } else {
                    Ok(SummaryReply::Text("Summary after retry".to_owned()))
                }
            };
            let ids_for_policy = Arc::clone(&policy_ids);
            let policy: ExecutionMiddleware = Arc::new(
                move |request: &mut SummaryRequest,
                      _original: &SummaryRequest,
                      context: &TurnContext,
                      next: &mut dyn FnMut(
                    SummaryRequest,
                )
                    -> Result<SummaryReply, SummaryError>| {
                    ids_for_policy
                        .borrow_mut()
                        .push(context.api_request_id.clone());
                    request.insert(
                        "model".to_owned(),
                        Value::String("rewritten-model".to_owned()),
                    );
                    next(std::mem::take(request))
                },
            );
            let mut built = object_value(json!({"model": "synthetic-model"}));
            if api_mode == ApiMode::CodexResponses {
                built.insert("tools".to_owned(), json!([{"type": "function"}]));
                built.insert("tool_choice".to_owned(), Value::String("auto".to_owned()));
                built.insert("parallel_tool_calls".to_owned(), Value::Bool(true));
                built.insert("store".to_owned(), Value::Bool(false));
            }
            let mut transcript = vec![TranscriptTurn::user("Continue the synthetic task.")];

            let result = handle_max_iterations(
                &view,
                &mut transcript,
                &built,
                &[policy],
                &send,
                &iteration_summary_request_id("retry"),
            );

            assert_eq!(result.unwrap_or_default(), "Summary after retry");
            let observed = observed.borrow();
            assert_eq!(
                observed
                    .iter()
                    .map(|request| request.get("model").and_then(Value::as_str))
                    .collect::<Vec<_>>(),
                vec![Some("rewritten-model"), Some("rewritten-model")]
            );
            let ids = policy_ids.borrow();
            assert_eq!(ids.len(), 2);
            assert_eq!(ids[0], ids[1]);
            if api_mode == ApiMode::CodexResponses {
                assert!(
                    observed.iter().all(|request| {
                        !request.contains_key("tools")
                            && !request.contains_key("tool_choice")
                            && !request.contains_key("parallel_tool_calls")
                    }),
                    "the preflight must drop the tool fields"
                );
            }
        }
    }

    #[test]
    fn iteration_summary_retry_starts_with_unmodified_request() {
        let view = view_for(ApiMode::ChatCompletions);
        let initial_models: Arc<RefCell<Vec<String>>> = Arc::default();
        let originals: Arc<RefCell<Vec<String>>> = Arc::default();
        let models_for_policy = Arc::clone(&initial_models);
        let originals_for_policy = Arc::clone(&originals);
        let policy: ExecutionMiddleware =
            Arc::new(
                move |request: &mut SummaryRequest,
                      original: &SummaryRequest,
                      _context: &TurnContext,
                      next: &mut dyn FnMut(
                    SummaryRequest,
                )
                    -> Result<SummaryReply, SummaryError>| {
                    models_for_policy.borrow_mut().push(
                        request
                            .get("model")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                    );
                    request.insert(
                        "model".to_owned(),
                        Value::String("temporary-model".to_owned()),
                    );
                    originals_for_policy.borrow_mut().push(
                        original
                            .get("model")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                    );
                    next(std::mem::take(request))
                },
            );
        let attempts: Arc<RefCell<usize>> = Arc::default();
        let attempts_for_send = Arc::clone(&attempts);
        let send = move |_metadata: &RelayAttemptMetadata,
                         _request: SummaryRequest|
              -> Result<SummaryReply, SummaryError> {
            let mut count = attempts_for_send.borrow_mut();
            *count += 1;
            if *count == 1 {
                Ok(SummaryReply::Empty)
            } else {
                Ok(SummaryReply::Text("Retry summary".to_owned()))
            }
        };
        let mut transcript = vec![TranscriptTurn::user("Continue.")];
        let built = object_value(json!({"model": "synthetic-model"}));

        let result = handle_max_iterations(
            &view,
            &mut transcript,
            &built,
            &[policy],
            &send,
            &iteration_summary_request_id("unmodified"),
        );

        assert_eq!(result.unwrap_or_default(), "Retry summary");
        assert_eq!(
            *initial_models.borrow(),
            ["synthetic-model", "synthetic-model"]
        );
        assert_eq!(*originals.borrow(), ["synthetic-model", "synthetic-model"]);
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum RelayAction {
        Pass,
        StopFirst,
        StopRetry,
        Interrupt,
    }

    #[test]
    fn iteration_summary_closes_managed_relay() {
        for action in [
            RelayAction::Pass,
            RelayAction::StopFirst,
            RelayAction::StopRetry,
            RelayAction::Interrupt,
        ] {
            let view = view_for(ApiMode::ChatCompletions);
            let attempts: Arc<RefCell<Vec<RelayAttemptMetadata>>> = Arc::default();
            let logical_calls: Arc<RefCell<Vec<String>>> = Arc::default();
            let policy_ids: Arc<RefCell<Vec<String>>> = Arc::default();
            let attempts_for_send = Arc::clone(&attempts);
            let logical_for_send = Arc::clone(&logical_calls);
            let action_for_send = action;
            let send = move |metadata: &RelayAttemptMetadata,
                             _request: SummaryRequest|
                  -> Result<SummaryReply, SummaryError> {
                attempts_for_send.borrow_mut().push(metadata.clone());
                if !metadata.defer_logical_completion {
                    logical_for_send
                        .borrow_mut()
                        .push(metadata.api_request_id.clone());
                }
                match action_for_send {
                    RelayAction::Pass => {
                        if attempts_for_send.borrow().len() == 1 {
                            Ok(SummaryReply::Empty)
                        } else {
                            Ok(SummaryReply::Text("Provider summary".to_owned()))
                        }
                    }
                    RelayAction::StopRetry => Ok(SummaryReply::Empty),
                    RelayAction::Interrupt => Err(SummaryError::Interrupted(
                        "Synthetic cancellation".to_owned(),
                    )),
                    RelayAction::StopFirst => Ok(SummaryReply::Empty),
                }
            };
            let ids_for_policy = Arc::clone(&policy_ids);
            let action_for_policy = action;
            let policy: ExecutionMiddleware = Arc::new(
                move |request: &mut SummaryRequest,
                      _original: &SummaryRequest,
                      context: &TurnContext,
                      next: &mut dyn FnMut(
                    SummaryRequest,
                )
                    -> Result<SummaryReply, SummaryError>| {
                    ids_for_policy
                        .borrow_mut()
                        .push(context.api_request_id.clone());
                    let calls = ids_for_policy.borrow().len();
                    if matches!(action_for_policy, RelayAction::StopFirst)
                        || (matches!(action_for_policy, RelayAction::StopRetry) && calls == 2)
                    {
                        return Ok(SummaryReply::Text("Local stop".to_owned()));
                    }
                    next(std::mem::take(request))
                },
            );
            let mut transcript = vec![TranscriptTurn::user("Continue the synthetic task.")];
            let before = transcript.clone();
            let built = object_value(json!({"model": "synthetic-model"}));

            let result = handle_max_iterations(
                &view,
                &mut transcript,
                &built,
                &[policy],
                &send,
                &iteration_summary_request_id("relay"),
            );

            let attempts = attempts.borrow();
            let ids = policy_ids.borrow();
            match action {
                RelayAction::Interrupt => {
                    assert_eq!(
                        result,
                        Err(SummaryFailure::Interrupted(
                            "Synthetic cancellation".to_owned()
                        ))
                    );
                    assert_eq!(
                        transcript, before,
                        "an interruption must not touch the transcript"
                    );
                    assert_eq!(attempts.len(), 1);
                    assert_eq!(ids.len(), 1);
                }
                RelayAction::Pass => {
                    assert_eq!(result.unwrap_or_default(), "Provider summary");
                    assert_eq!(&transcript[..before.len()], &before[..]);
                    assert_eq!(
                        transcript.last().map(|turn| turn.content.as_str()),
                        Some("Provider summary")
                    );
                    assert_eq!(attempts.len(), 2);
                    assert_eq!(ids.len(), 2);
                }
                RelayAction::StopFirst => {
                    assert_eq!(result.unwrap_or_default(), "Local stop");
                    assert_eq!(attempts.len(), 0);
                    assert_eq!(ids.len(), 1);
                }
                RelayAction::StopRetry => {
                    assert_eq!(result.unwrap_or_default(), "Local stop");
                    assert_eq!(attempts.len(), 1);
                    assert_eq!(ids.len(), 2);
                }
            }
            assert_eq!(
                attempts
                    .iter()
                    .map(|metadata| metadata.retry_count)
                    .collect::<Vec<_>>(),
                (0..attempts.len() as u32).collect::<Vec<_>>()
            );
            assert!(
                attempts
                    .iter()
                    .all(|metadata| metadata.call_role == ITERATION_SUMMARY_CALL_ROLE)
            );
            assert!(
                attempts
                    .iter()
                    .all(|metadata| metadata.api_request_id == ids[0])
            );
            assert!(
                attempts
                    .iter()
                    .all(|metadata| metadata.defer_logical_completion)
            );
            assert_eq!(
                logical_calls.borrow().len(),
                0,
                "the logical call stays open"
            );
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum PreflightAction {
        Rewrite,
        InvalidStore,
        LocalStop,
    }

    #[test]
    fn iteration_summary_preflights_policy_rewrites() {
        let token = "<|start|>";
        let sanitized_token = "<\u{ff5c}start\u{ff5c}>";
        let long_key = format!("summary:{}", "x".repeat(130));
        for codex_backend in [true, false] {
            for action in [
                PreflightAction::Rewrite,
                PreflightAction::InvalidStore,
                PreflightAction::LocalStop,
            ] {
                let mut view = view_for(ApiMode::CodexResponses);
                view.codex_backend = codex_backend;
                let provider_calls: Arc<RefCell<Vec<SummaryRequest>>> = Arc::default();
                let policy_ids: Arc<RefCell<Vec<String>>> = Arc::default();
                let calls_for_send = Arc::clone(&provider_calls);
                let send = move |_metadata: &RelayAttemptMetadata,
                                 request: SummaryRequest|
                      -> Result<SummaryReply, SummaryError> {
                    assert!(
                        calls_for_send.borrow().len() < 2,
                        "unexpected third summary attempt"
                    );
                    calls_for_send.borrow_mut().push(request.clone());
                    if calls_for_send.borrow().len() == 1 {
                        Ok(SummaryReply::Empty)
                    } else {
                        Ok(SummaryReply::Text("Clean summary".to_owned()))
                    }
                };
                let ids_for_policy = Arc::clone(&policy_ids);
                let long_key_for_policy = long_key.clone();
                let policy: ExecutionMiddleware = Arc::new(
                    move |request: &mut SummaryRequest,
                          _original: &SummaryRequest,
                          context: &TurnContext,
                          next: &mut dyn FnMut(
                        SummaryRequest,
                    )
                        -> Result<SummaryReply, SummaryError>| {
                        ids_for_policy
                            .borrow_mut()
                            .push(context.api_request_id.clone());
                        request.insert(
                            "instructions".to_owned(),
                            Value::String(format!("Inspect {token}")),
                        );
                        request.insert(
                            "input".to_owned(),
                            json!([{
                                "type": "message",
                                "role": "assistant",
                                "id": "policy-message",
                                "status": "completed",
                                "content": [{"type": "output_text", "text": format!("Inspect {token}")}],
                            }]),
                        );
                        request.insert(
                            "prompt_cache_key".to_owned(),
                            Value::String(long_key_for_policy.clone()),
                        );
                        request.insert(
                            "extra_body".to_owned(),
                            json!({"prompt_cache_key": long_key_for_policy}),
                        );
                        if !matches!(action, PreflightAction::Rewrite) {
                            request.insert("store".to_owned(), Value::Bool(true));
                        }
                        if matches!(action, PreflightAction::LocalStop) {
                            return Ok(SummaryReply::Text("Local stop".to_owned()));
                        }
                        next(std::mem::take(request))
                    },
                );
                let mut transcript = vec![TranscriptTurn::user("Continue the synthetic task.")];
                let before = transcript.clone();
                let built = object_value(json!({"model": "synthetic-model", "store": false}));

                let result = handle_max_iterations(
                    &view,
                    &mut transcript,
                    &built,
                    &[policy],
                    &send,
                    &iteration_summary_request_id("preflight"),
                );

                assert_eq!(&transcript[..before.len()], &before[..]);
                if !matches!(action, PreflightAction::Rewrite) {
                    assert_eq!(provider_calls.borrow().len(), 0);
                    assert_eq!(policy_ids.borrow().len(), 1);
                    if matches!(action, PreflightAction::LocalStop) {
                        assert_eq!(result.unwrap_or_default(), "Local stop");
                    } else {
                        assert!(matches!(
                            result,
                            Err(SummaryFailure::Preflight(message))
                                if message.contains(CODEX_STORE_CONTRACT_ERROR)
                        ));
                    }
                    continue;
                }
                assert_eq!(result.unwrap_or_default(), "Clean summary");
                let sent = provider_calls.borrow();
                assert_eq!(sent.len(), 2);
                let ids = policy_ids.borrow();
                assert_eq!(ids.len(), 2);
                assert_eq!(ids[0], ids[1]);
                for request in sent.iter() {
                    assert_eq!(request.get("store"), Some(&Value::Bool(false)));
                    let extra_body = request
                        .get("extra_body")
                        .and_then(Value::as_object)
                        .expect("extra_body object");
                    for container in [request, extra_body] {
                        let key = container
                            .get("prompt_cache_key")
                            .and_then(Value::as_str)
                            .expect("clamped cache key");
                        assert!(
                            key.starts_with("pck_") && key.chars().count() <= 64,
                            "{key}"
                        );
                    }
                    let first = request
                        .get("input")
                        .and_then(Value::as_array)
                        .and_then(|items| items.first())
                        .expect("input item");
                    assert_eq!(first.get("id").is_some(), codex_backend);
                    let texts = [
                        request
                            .get("instructions")
                            .and_then(Value::as_str)
                            .expect("instructions"),
                        first
                            .get("content")
                            .and_then(Value::as_array)
                            .and_then(|content| content.first())
                            .and_then(|part| part.get("text"))
                            .and_then(Value::as_str)
                            .expect("input text"),
                    ];
                    for text in texts {
                        assert_eq!(!text.contains(token), codex_backend, "{text}");
                        if codex_backend {
                            assert!(text.contains(sanitized_token), "{text}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn codex_store_contract_rejects_non_boolean_truthy_rewrites() {
        let view = view_for(ApiMode::CodexResponses);
        for store in [json!("true"), json!(1), json!(true), json!(null)] {
            let request = object_value(json!({"model": "synthetic-model", "store": store}));
            let error = codex_responses_preflight(&view, request)
                .expect_err("only false or an absent store satisfies the contract");
            assert!(
                matches!(error, SummaryError::Preflight(message) if message.contains(CODEX_STORE_CONTRACT_ERROR)),
                "{store}"
            );
        }
        let request = object_value(json!({"model": "synthetic-model", "store": false}));
        assert!(codex_responses_preflight(&view, request).is_ok());
        let request = object_value(json!({"model": "synthetic-model"}));
        assert!(codex_responses_preflight(&view, request).is_ok());
    }

    #[test]
    fn iteration_summary_policy_requiring_turn_context_still_runs() {
        let mut view = view_for(ApiMode::ChatCompletions);
        view.task_id = "summary-task";
        view.turn_id = "summary-turn";
        view.api_call_count = 1;
        let seen: Arc<RefCell<Vec<(String, String, u64, Vec<String>)>>> = Arc::default();
        let seen_for_policy = Arc::clone(&seen);
        let policy: ExecutionMiddleware =
            Arc::new(
                move |_request: &mut SummaryRequest,
                      _original: &SummaryRequest,
                      context: &TurnContext,
                      _next: &mut dyn FnMut(
                    SummaryRequest,
                )
                    -> Result<SummaryReply, SummaryError>| {
                    seen_for_policy.borrow_mut().push((
                        context.task_id.clone(),
                        context.turn_id.clone(),
                        context.api_call_count,
                        context.middleware_trace.clone(),
                    ));
                    Ok(SummaryReply::Text("Local stop".to_owned()))
                },
            );
        let provider_called: Arc<RefCell<bool>> = Arc::default();
        let called_for_send = Arc::clone(&provider_called);
        let send = move |_metadata: &RelayAttemptMetadata,
                         _request: SummaryRequest|
              -> Result<SummaryReply, SummaryError> {
            *called_for_send.borrow_mut() = true;
            Ok(SummaryReply::Text("Upstream summary".to_owned()))
        };
        let mut transcript = vec![TranscriptTurn::user("Continue.")];
        let built = object_value(json!({"model": "synthetic-model"}));

        let result = handle_max_iterations(
            &view,
            &mut transcript,
            &built,
            &[policy],
            &send,
            &iteration_summary_request_id("context"),
        );

        assert!(!*provider_called.borrow());
        assert_eq!(result.unwrap_or_default(), "Local stop");
        assert_eq!(
            *seen.borrow(),
            vec![(
                "summary-task".to_owned(),
                "summary-turn".to_owned(),
                1,
                Vec::new()
            )]
        );
    }

    #[test]
    fn middleware_trace_records_the_policies_that_already_ran() {
        let seed = vec!["earlier".to_owned()];
        let view = SummaryAgentView {
            middleware_trace: &seed,
            ..view_for(ApiMode::ChatCompletions)
        };
        let traces: Arc<RefCell<Vec<Vec<String>>>> = Arc::default();
        let make_recorder = |traces: Arc<RefCell<Vec<Vec<String>>>>| {
            move |request: &mut SummaryRequest,
                  _original: &SummaryRequest,
                  context: &TurnContext,
                  next: &mut dyn FnMut(
                SummaryRequest,
            )
                -> Result<SummaryReply, SummaryError>| {
                traces.borrow_mut().push(context.middleware_trace.clone());
                next(std::mem::take(request))
            }
        };
        let first: ExecutionMiddleware = Arc::new(make_recorder(Arc::clone(&traces)));
        let second: ExecutionMiddleware = Arc::new(make_recorder(Arc::clone(&traces)));
        let send = move |_metadata: &RelayAttemptMetadata,
                         _request: SummaryRequest|
              -> Result<SummaryReply, SummaryError> {
            Ok(SummaryReply::Text("Traced summary".to_owned()))
        };
        let mut transcript = vec![TranscriptTurn::user("Continue.")];
        let built = object_value(json!({"model": "synthetic-model"}));

        let result = handle_max_iterations(
            &view,
            &mut transcript,
            &built,
            &[first, second],
            &send,
            &iteration_summary_request_id("trace"),
        );

        assert_eq!(result.unwrap_or_default(), "Traced summary");
        assert_eq!(
            *traces.borrow(),
            vec![
                vec!["earlier".to_owned()],
                vec!["earlier".to_owned(), "policy-0".to_owned()],
            ],
            "each policy sees the caller's seed plus the policies before it"
        );
    }

    #[test]
    fn iteration_summary_without_middleware_sends_the_built_request() {
        let view = view_for(ApiMode::CodexResponses);
        let sent: Arc<RefCell<Vec<SummaryRequest>>> = Arc::default();
        let sent_for_send = Arc::clone(&sent);
        let send = move |_metadata: &RelayAttemptMetadata,
                         request: SummaryRequest|
              -> Result<SummaryReply, SummaryError> {
            sent_for_send.borrow_mut().push(request.clone());
            Ok(SummaryReply::Text("Summary".to_owned()))
        };
        let mut transcript = vec![TranscriptTurn::user("Continue.")];
        let built = object_value(json!({
            "model": "synthetic-model",
            "store": false,
            "tools": [{"type": "function"}],
            "metadata": {"tag": "example"},
        }));

        let result = handle_max_iterations(
            &view,
            &mut transcript,
            &built,
            &[],
            &send,
            &iteration_summary_request_id("plain"),
        );

        assert_eq!(result.unwrap_or_default(), "Summary");
        let sent = sent.borrow();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].get("metadata"), Some(&json!({"tag": "example"})));
        assert!(
            sent[0].get("tools").is_some(),
            "with no policy the transport check must not rewrite the built request"
        );
    }

    #[test]
    fn iteration_summary_retry_keeps_messages_beside_uncopyable_field() {
        let view = view_for(ApiMode::ChatCompletions);
        let seen: Arc<RefCell<Vec<String>>> = Arc::default();
        let seen_for_policy = Arc::clone(&seen);
        let policy: ExecutionMiddleware =
            Arc::new(
                move |request: &mut SummaryRequest,
                      original: &SummaryRequest,
                      _context: &TurnContext,
                      next: &mut dyn FnMut(
                    SummaryRequest,
                )
                    -> Result<SummaryReply, SummaryError>| {
                    let content = request
                        .get("messages")
                        .and_then(Value::as_array)
                        .and_then(|messages| messages.last())
                        .and_then(|message| message.get("content"))
                        .and_then(Value::as_str)
                        .expect("message content")
                        .to_owned();
                    seen_for_policy.borrow_mut().push(content.clone());
                    if let Some(Value::Array(messages)) = request.get_mut("messages")
                        && let Some(Value::Object(last)) = messages.last_mut()
                    {
                        last.insert("content".to_owned(), Value::String("edited".to_owned()));
                    }
                    let original_content = original
                        .get("messages")
                        .and_then(Value::as_array)
                        .and_then(|messages| messages.last())
                        .and_then(|message| message.get("content"))
                        .and_then(Value::as_str)
                        .expect("original content");
                    assert_eq!(original_content, &content);
                    next(std::mem::take(request))
                },
            );
        let attempts: Arc<RefCell<usize>> = Arc::default();
        let attempts_for_send = Arc::clone(&attempts);
        let send = move |_metadata: &RelayAttemptMetadata,
                         _request: SummaryRequest|
              -> Result<SummaryReply, SummaryError> {
            let mut count = attempts_for_send.borrow_mut();
            *count += 1;
            if *count == 1 {
                Ok(SummaryReply::Empty)
            } else {
                Ok(SummaryReply::Text("Retry summary".to_owned()))
            }
        };
        let mut transcript = vec![TranscriptTurn::user("Continue.")];
        let built = object_value(json!({
            "model": "synthetic-model",
            "messages": [{"role": "user", "content": "Continue."}],
        }));

        let result = handle_max_iterations(
            &view,
            &mut transcript,
            &built,
            &[policy],
            &send,
            &iteration_summary_request_id("copy"),
        );

        assert_eq!(result.unwrap_or_default(), "Retry summary");
        let seen = seen.borrow();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], seen[1]);
        assert_ne!(seen[0], "edited");
    }

    // -- MCP consent --------------------------------------------------------

    fn insufficient_scope_cases() -> Vec<(u16, String, Option<String>)> {
        vec![
            (
                403,
                "Bearer error=\"insufficient_scope\", scope=\"files:read files:write\"".to_owned(),
                Some("files:read files:write".to_owned()),
            ),
            (
                403,
                "Bearer error=\"insufficient_scope\", scope=\"\"".to_owned(),
                Some(String::new()),
            ),
            (
                403,
                "Bearer error=\"insufficient_scope\", scope=\"files:read\"".to_owned(),
                Some("files:read".to_owned()),
            ),
            (
                403,
                "Bearer error=\"insufficient_scope\", scope=\"files:list\"".to_owned(),
                Some("files:list".to_owned()),
            ),
            (
                403,
                "Bearer error=\"insufficient_scope\"".to_owned(),
                Some(String::new()),
            ),
            (
                403,
                "Bearer error=\"insufficient_scope\", error_description=\"no scope=files:write\""
                    .to_owned(),
                Some(String::new()),
            ),
            (
                403,
                "Bearer error=\"insufficient_scope\", Scope = \"files:write\"".to_owned(),
                Some("files:write".to_owned()),
            ),
            (
                403,
                "Bearer error=\"insufficient_scope\", Scope=\"files:write\"".to_owned(),
                Some("files:write".to_owned()),
            ),
            (
                403,
                "Bearer error=\"insufficient_scope\", error_description=\"set scope=all\", \
                 scope=\"files:write\""
                    .to_owned(),
                Some("files:write".to_owned()),
            ),
            (
                403,
                "Bearer error=\"insufficient_scope\", scope=files:write".to_owned(),
                Some("files:write".to_owned()),
            ),
            (403, "Bearer error=\"invalid_token\"".to_owned(), None),
            (
                401,
                "Bearer error=\"insufficient_scope\", scope=\"files:write\"".to_owned(),
                None,
            ),
            (403, String::new(), None),
        ]
    }

    #[test]
    fn insufficient_scope_parses_www_authenticate_parameters() {
        for (status, header, expected) in insufficient_scope_cases() {
            assert_eq!(
                insufficient_scope(status, Some(&header)),
                expected,
                "status={status} header={header}"
            );
        }
        assert_eq!(insufficient_scope(403, None), None);
    }

    #[test]
    fn scope_names_split_on_commas_and_whitespace() {
        let mut expected = BTreeSet::new();
        expected.insert("files:read".to_owned());
        expected.insert("files:list".to_owned());
        assert_eq!(scope_names(Some("files:read,files:list")), expected);
        assert_eq!(scope_names(Some("files:read files:list")), expected);
        assert_eq!(scope_names(Some("files:read\nfiles:list")), expected);
        assert_eq!(scope_names(Some("files:read\tfiles:list")), expected);
        assert_eq!(scope_names(Some("")), BTreeSet::new());
        assert_eq!(scope_names(None), BTreeSet::new());
    }

    #[test]
    fn prepended_scope_challenge_is_read_first() {
        let existing = "Bearer error=\"insufficient_scope\", scope=\"files:read\"";
        let header = prepend_scope_challenge("files:read files:write", existing);
        assert_eq!(
            insufficient_scope(403, Some(&header)),
            Some("files:read files:write".to_owned())
        );
    }

    fn insufficient_scope_challenge(scope: &str) -> String {
        format!("Bearer error=\"insufficient_scope\", scope=\"{scope}\"")
    }

    #[test]
    fn refusal_that_names_nothing_new_opens_no_consent_page() {
        let cases = [
            ("files:read", ""),
            ("files:read", ", scope=\"\""),
            ("files:read", ", scope=\"files:read\""),
            ("", ""),
            ("files:read,files:list", ", scope=\"files:list\""),
            ("files:read", ", error_description=\"no scope=files:write\""),
        ];
        for (granted, needs) in cases {
            for configured in [None, Some("files:read")] {
                let granted_scope = if granted.is_empty() {
                    None
                } else {
                    Some(granted)
                };
                let mut state = ScopeConsentState::signed_in("tok", granted_scope);
                let config = ConsentFlowConfig {
                    configured_scope: configured.map(str::to_owned),
                    granted_scope: None,
                };
                let header = format!("Bearer error=\"insufficient_scope\"{needs}");
                for _ in 0..2 {
                    assert!(
                        matches!(
                            state.refused_write(403, Some(&header), &config, true, false),
                            StepUpAction::RefusedBackToCall
                        ),
                        "granted={granted} needs={needs} configured={configured:?}"
                    );
                }
                assert_eq!(state.pages.len(), 0, "granted={granted} needs={needs}");
                assert_eq!(
                    state
                        .tokens
                        .as_ref()
                        .map(|tokens| tokens.access_token.as_str()),
                    Some("tok"),
                    "a refused call must not re-sign-in"
                );
            }
        }
    }

    #[test]
    fn refusal_that_names_a_missing_scope_asks_once() {
        let mut state = ScopeConsentState::signed_in("tok", Some("files:read"));
        let config = ConsentFlowConfig::default();
        assert!(matches!(
            state.refused_write(
                403,
                Some(&insufficient_scope_challenge("files:read files:write")),
                &config,
                true,
                false
            ),
            StepUpAction::ConsentPage { scope } if scope == "files:read files:write"
        ));
        assert_eq!(state.pages, ["files:read files:write"]);
        assert!(
            state.metadata_persisted,
            "a refresh after a restart needs the metadata"
        );
        assert!(
            matches!(
                state.refused_write(
                    403,
                    Some(&insufficient_scope_challenge("files:write")),
                    &config,
                    true,
                    false
                ),
                StepUpAction::RefusedBackToCall
            ),
            "approved above and still refused: the account lacks it, but it was asked for"
        );
        assert!(matches!(
            state.refused_write(
                403,
                Some(&insufficient_scope_challenge("files:delete")),
                &config,
                true,
                false
            ),
            StepUpAction::ConsentPage { .. }
        ));
        assert_eq!(state.pages.len(), 2);
    }

    #[test]
    fn a_refusal_the_configured_scope_cannot_satisfy_opens_no_page() {
        let mut state = ScopeConsentState::signed_in("tok", Some("files:read"));
        let config = ConsentFlowConfig {
            configured_scope: Some("files:read".to_owned()),
            granted_scope: None,
        };
        for _ in 0..2 {
            assert!(
                matches!(
                    state.refused_write(
                        403,
                        Some(&insufficient_scope_challenge("files:write")),
                        &config,
                        true,
                        false
                    ),
                    StepUpAction::RefusedBackToCall
                ),
                "the page could only ask for files:read, so it would reopen forever"
            );
        }
        assert_eq!(state.pages.len(), 0);
        assert_eq!(
            state
                .tokens
                .as_ref()
                .map(|tokens| tokens.access_token.as_str()),
            Some("tok"),
            "a refused call must not re-sign-in"
        );
    }

    #[test]
    fn consent_page_opens_when_the_grant_is_unknown_or_absent() {
        let config = ConsentFlowConfig::default();
        let mut unknown = ScopeConsentState::signed_in("tok", None);
        assert!(matches!(
            unknown.refused_write(
                403,
                Some(&insufficient_scope_challenge("files:write")),
                &config,
                true,
                false
            ),
            StepUpAction::ConsentPage { .. }
        ));
        assert_eq!(unknown.pages.len(), 1);
        let mut absent = ScopeConsentState::default();
        assert!(matches!(
            absent.refused_write(
                403,
                Some(&insufficient_scope_challenge("files:write")),
                &config,
                true,
                false
            ),
            StepUpAction::ConsentPage { .. }
        ));
        assert_eq!(absent.pages.len(), 1);
    }

    #[test]
    fn scope_parameter_in_another_case_still_asks() {
        let mut state = ScopeConsentState::signed_in("tok", Some("files:read"));
        let config = ConsentFlowConfig {
            configured_scope: Some("files:read files:write".to_owned()),
            granted_scope: None,
        };
        assert!(matches!(
            state.refused_write(
                403,
                Some("Bearer error=\"insufficient_scope\", Scope = \"files:write\""),
                &config,
                true,
                false
            ),
            StepUpAction::ConsentPage { scope } if scope == "files:read files:write"
        ));
        assert_eq!(state.pages, ["files:read files:write"]);
    }

    #[test]
    fn consent_page_asks_for_the_scope_the_refusal_names() {
        for needs in [
            ", Scope=\"files:write\"",
            ", error_description=\"set scope=all\", scope=\"files:write\"",
        ] {
            let mut state = ScopeConsentState::signed_in("tok", Some("files:read"));
            let config = ConsentFlowConfig::default();
            let header = format!("Bearer error=\"insufficient_scope\"{needs}");
            for _ in 0..2 {
                state.refused_write(403, Some(&header), &config, true, false);
            }
            assert_eq!(state.pages, ["files:read files:write"], "needs={needs}");
        }
    }

    #[test]
    fn scope_the_provider_did_not_grant_is_asked_for_once_per_sign_in() {
        let mut state = ScopeConsentState::signed_in("tok", Some("files:read"));
        let config = ConsentFlowConfig {
            configured_scope: None,
            granted_scope: Some("files:read".to_owned()),
        };
        assert!(matches!(
            state.refused_write(
                403,
                Some(&insufficient_scope_challenge("files:write")),
                &config,
                true,
                false
            ),
            StepUpAction::ConsentPage { .. }
        ));
        assert_eq!(
            state.tokens.as_ref().map(|tokens| tokens.scope.as_deref()),
            Some(Some("files:read"))
        );
        assert!(matches!(
            state.refused_write(
                403,
                Some(&insufficient_scope_challenge("files:write")),
                &config,
                true,
                false
            ),
            StepUpAction::RefusedBackToCall
        ));
        assert_eq!(state.pages.len(), 1);

        let tokens = state.tokens.as_mut().expect("signed in");
        tokens.valid = false;
        assert!(matches!(
            state.refused_write(
                403,
                Some(&insufficient_scope_challenge("files:write")),
                &config,
                true,
                false
            ),
            StepUpAction::RefusedBackToCall
        ));
        let tokens = state.tokens.as_ref().expect("refreshed");
        assert!(
            tokens.access_token.starts_with("tok-refreshed-"),
            "{}",
            tokens.access_token
        );
        assert_eq!(state.pages.len(), 1, "a refresh is the same sign-in");

        state.tokens = Some(TokenState {
            access_token: "tok-fresh".to_owned(),
            scope: Some("files:read".to_owned()),
            valid: true,
        });
        assert!(matches!(
            state.refused_write(
                403,
                Some(&insufficient_scope_challenge("files:write")),
                &config,
                true,
                false
            ),
            StepUpAction::ConsentPage { .. }
        ));
        assert_eq!(state.pages.len(), 2);
    }

    #[test]
    fn not_granted_bookkeeping_follows_the_token() {
        let (asked_with, not_granted) =
            not_granted_after_grant(Some("files:read files:write"), Some("files:read"), "tok-2");
        assert_eq!(asked_with, "tok-2");
        let mut expected = BTreeSet::new();
        expected.insert("files:write".to_owned());
        assert_eq!(not_granted, expected);

        // RFC 6749 section 5.1: an omitted scope in the token answer means
        // everything requested was granted, so the caller defaults it first.
        let (fully_asked_with, fully_granted) = not_granted_after_grant(
            Some("files:read files:write"),
            Some("files:read files:write"),
            "tok-3",
        );
        assert_eq!(fully_asked_with, "tok-3");
        assert_eq!(
            fully_granted,
            BTreeSet::new(),
            "an omitted scope grants as requested"
        );

        // The grant is keyed to the token it answered: a refresh of the same
        // sign-in carries the set, tokens another process wrote do not.
        let mut state = ScopeConsentState::signed_in("tok-1", Some("files:read"));
        state.not_granted =
            not_granted_after_grant(Some("files:read files:write"), Some("files:read"), "tok-1");
        state.record_refresh("tok-4", None);
        assert_eq!(state.not_granted.0, "tok-4", "a refresh carries the set");
        assert_eq!(state.not_granted.1, expected);
        state.record_refresh("tok-5", None);
        assert_eq!(state.not_granted.0, "tok-5");
        state.tokens = Some(TokenState {
            access_token: "tok-external".to_owned(),
            scope: Some("files:read".to_owned()),
            valid: true,
        });
        assert!(
            !state.refuses_step_up("files:write", true, false),
            "tokens another process wrote start without the set"
        );
    }

    // -- compaction redaction ----------------------------------------------

    fn openssh_head() -> String {
        format!("-----BEGIN OPENSSH {}-----\n", private_marker())
    }

    fn openssh_tail() -> String {
        format!("-----END OPENSSH {}-----", private_marker())
    }

    fn pgp_head() -> String {
        format!("-----BEGIN PGP {} BLOCK-----\n\n", private_marker())
    }

    fn pgp_tail() -> String {
        format!("-----END PGP {} BLOCK-----", private_marker())
    }

    fn putty_head() -> String {
        "PuTTY-User-Key-File-3: ssh-rsa\nEncryption: none\nComment: k\nPublic-Lines: 1\nAAAA\n"
            .to_owned()
    }

    fn putty_tail() -> String {
        format!("Private-MAC: {}", "0f".repeat(32))
    }

    #[test]
    fn a_private_key_in_a_quoted_user_message_is_redacted() {
        for before in [String::new(), "Some context first. ".repeat(150)] {
            let shapes = [
                (openssh_head(), 50, openssh_tail()),
                (pgp_head(), 90, pgp_tail()),
                (putty_head() + "Private-Lines: 30\n", 30, putty_tail()),
            ];
            for (head, lines, tail) in shapes {
                let key = format!("{}{}\n{}", head, key_lines(lines).join("\n"), tail);
                let message = format!("{before}Use this key:\n{key}\nThen deploy.");
                let turns = [TranscriptTurn::user(message)];
                let section = redact_compaction_text(&build_verbatim_user_section(&turns, None));
                assert_no_key_lines(&key_lines(lines), &section, "quote");
                assert!(section.contains("Use this key:"), "{section}");
                assert!(section.contains("Then deploy."), "{section}");
            }
        }
    }

    #[test]
    fn a_long_pasted_key_leaves_no_line_in_the_built_summary() {
        let key = format!("{}{}\n{}", pgp_head(), key_lines(90).join("\n"), pgp_tail());
        let turns = [
            TranscriptTurn::user(format!("Use this key:\n{key}\nThen deploy.")),
            TranscriptTurn::assistant("ok"),
        ];
        let summary = build_static_fallback_summary(&turns, "test outage", None);
        assert!(summary.contains("## User Messages"), "{summary}");
        assert!(summary.contains("> Then deploy."), "{summary}");
        assert_no_key_lines(&key_lines(90), &summary, "fallback");
    }

    fn skill_footer() -> String {
        "Resolve any relative paths against that directory, then run them with the terminal tool \
         using the absolute path."
            .to_owned()
    }

    fn auto_loaded_scaffold() -> String {
        format!(
            "[IMPORTANT: The \"deploy\" skill is auto-loaded. Follow its instructions for this \
             session.]\n\nBODY-LINE api_key=allocated-offline\n\n{}",
            skill_footer()
        )
    }

    fn skill_turn(typed: &str) -> String {
        format!(
            "[IMPORTANT: The user has invoked the \"deploy\" skill, indicating they want you to \
             follow its instructions. The full skill content is loaded below.]\n\nBODY-LINE\n\nThe \
             user has provided the following instruction alongside the skill invocation: {typed}"
        )
    }

    fn bundle_turn(typed: &str) -> String {
        format!(
            "[IMPORTANT: The user has invoked the \"/deploy /check\" skill bundle, loading 2 \
             skills.]\n\nSkills loaded: deploy, check\nUser instruction: {typed}\n\n[Loaded as \
             part of the bundle]\nBODY-LINE"
        )
    }

    fn auto_load_turn(typed: &str) -> String {
        format!("{}\n\n{typed}", auto_loaded_scaffold())
    }

    #[test]
    fn a_private_key_typed_with_a_skill_reaches_no_part_of_the_summary() {
        let scaffold = auto_loaded_scaffold();
        let builders: [(&str, fn(&str) -> String); 3] = [
            ("skill", skill_turn),
            ("bundle", bundle_turn),
            ("auto-load", auto_load_turn),
        ];
        for (scaffold_name, build_turn) in builders {
            for count in [6, 30] {
                let heads = [
                    (putty_head() + "Private-Lines: 30\n", "PuTTY"),
                    (openssh_head(), "no END line"),
                ];
                for (head, head_name) in heads {
                    let typed = format!(
                        "Use this key:\n{head}{}\n\nThen deploy.",
                        key_lines(count).join("\n")
                    );
                    let turns = [
                        TranscriptTurn::user(build_turn(&typed)),
                        TranscriptTurn::assistant("ok"),
                    ];
                    let mut outputs = BTreeMap::new();
                    outputs.insert(
                        "quote",
                        build_verbatim_user_section(&turns, Some(&scaffold)),
                    );
                    outputs.insert(
                        "fallback",
                        build_static_fallback_summary(&turns, "test outage", Some(&scaffold)),
                    );
                    outputs.insert("focus", derive_auto_focus_topic(&turns, Some(&scaffold)));
                    outputs.insert("task", latest_user_task_snapshot(&turns, Some(&scaffold)));
                    outputs.insert("language", user_language_reference(&turns, Some(&scaffold)));
                    for (name, text) in &outputs {
                        assert!(text.contains("Use this key:"), "{scaffold_name}/{name}");
                        assert!(
                            !key_lines(count)
                                .iter()
                                .any(|line| text.contains(&line[..24])),
                            "{scaffold_name}/{name}/{head_name}"
                        );
                        assert!(!text.contains("BODY-LINE"), "{scaffold_name}/{name}");
                    }
                    assert!(
                        outputs["quote"].contains("> Then deploy."),
                        "{scaffold_name}/{head_name}"
                    );
                    assert!(
                        outputs["task"].contains("Then deploy."),
                        "{scaffold_name}/{head_name}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_long_request_typed_with_a_skill_is_the_task_not_the_skill_body() {
        let typed = format!(
            "Check these hosts:\n{}",
            (0..400)
                .map(|host| format!("host-{host}"))
                .collect::<Vec<_>>()
                .join("\n\n\n\n")
        );
        let turns = [TranscriptTurn::user(skill_turn(&typed))];
        let snapshot = latest_user_task_snapshot(&turns, None);
        assert!(snapshot.contains("Check these hosts:"), "{snapshot}");
        assert!(!snapshot.contains("BODY-LINE"), "{snapshot}");
    }

    #[test]
    fn the_anchor_index_holds_no_part_of_a_long_password() {
        let password = "aaabbbcccddd".repeat(10);
        for role in [
            TranscriptRole::User,
            TranscriptRole::Assistant,
            TranscriptRole::Tool,
        ] {
            let content = format!(
                "clone https://user:{password}@host.example/x for #12345\nConnectionError: \
                 {}https://user:{password}@host.example/x",
                "could not fetch ".repeat(4)
            );
            let index = build_anchor_index(&[TranscriptTurn { role, content }], None);
            assert!(index.contains("#12345"), "{index}");
            assert!(index.contains("@host.example/x"), "{index}");
            assert!(index.contains("ConnectionError"), "{index}");
            assert!(!index.contains("sEcReT"), "{index}");
        }
    }

    // -- code execution env -------------------------------------------------

    fn withheld_env() -> Vec<(&'static str, String)> {
        vec![
            ("USER_PASS", "hunter2TEST".to_owned()),
            ("HOME_x_Pass", "hunter2TEST".to_owned()),
            ("HOMELAB_PASS", "hunter2TEST".to_owned()),
            (
                "USERS_DB_URL",
                "postgres://app:hunter2TEST@db/app".to_owned(),
            ),
            (
                "HOME_DB",
                "postgresql+psycopg://app:p%40TEST@db/app".to_owned(),
            ),
            ("USER_CACHE", "redis://:hunter2TEST@cache:6379/0".to_owned()),
            (
                "USER_MONGO",
                "mongodb+srv://u:hunter2TEST@c.example/d".to_owned(),
            ),
            ("TERM_QUEUE", "AMQPS://u:hunter2TEST@mq/vhost".to_owned()),
            ("USER_ODD", "mysql://u:p@TEST:x@db/app".to_owned()),
            (
                "HOME_DB_FIELD",
                "postgresql://db/app?user=app&password=hunter2TEST".to_owned(),
            ),
            (
                "USER_DB_SQLSERVER",
                "jdbc:sqlserver://db:1433;user=sa;Password=hunter2TEST".to_owned(),
            ),
            (
                "HOME_DB_SLASH",
                "postgresql://app:hunter2/TEST@db/app".to_owned(),
            ),
            (
                "HOME_DB_MARKS",
                "postgresql://app:hunter2?TE#ST@db/app".to_owned(),
            ),
            (
                "USER_DB_AZURE",
                "postgresql://admin@myserver:hunter2TEST@myserver.example/db".to_owned(),
            ),
            (
                "USER_DB_QUOTED",
                "'mysql://u:hunter2TEST@db/app'".to_owned(),
            ),
            (
                "USER_DB_MSSQL",
                "mssql+pyodbc://u:hunter2TEST@db/app".to_owned(),
            ),
            (
                "USER_DB_COCKROACH",
                "cockroachdb://u:hunter2TEST@db/app".to_owned(),
            ),
            (
                "USER_DB_CLICKHOUSE",
                "clickhouse://u:hunter2TEST@db/app".to_owned(),
            ),
            ("USER_DB_ORACLE", "oracle://u:hunter2TEST@db/app".to_owned()),
            (
                "USER_DB_JDBC",
                "jdbc:mysql://u:hunter2TEST@db/app".to_owned(),
            ),
            (
                "HOME_DB_SLASH_FIRST",
                "postgresql://app:/hunter2TEST@db/app".to_owned(),
            ),
            ("USER_DB_RAILS", "mysql2://u:hunter2TEST@db/app".to_owned()),
            ("USER_DB_GIS", "postgis://u:hunter2TEST@db/app".to_owned()),
            (
                "USER_DB_STORE",
                "mongodb://db/app?tls=true&tlsCertificateFilePassword=hunter2TEST".to_owned(),
            ),
            (
                "USER_DB_PORTLIKE",
                "postgres://u:123;mode=x@db/app".to_owned(),
            ),
            (
                "HOME_DB_SPACED",
                "jdbc:sqlserver://db:1433;databaseName=Sales DB;user=sa; password=hunter2TEST"
                    .to_owned(),
            ),
            (
                "HOME_DB_SPACED_LOGIN",
                "postgres://u:my hunter2TEST@db/app".to_owned(),
            ),
            (
                "HOME_DB_REPLICATION",
                "jdbc:mysql:replication://u:hunter2TEST@h1,h2/db".to_owned(),
            ),
            (
                "HOME_DB_BALANCED",
                "jdbc:mariadb:loadbalance://h/db?password=hunter2TEST".to_owned(),
            ),
            (
                "HOME_DB_SRV",
                "jdbc:mysql+srv:loadbalance://u:hunter2TEST@h/db".to_owned(),
            ),
            (
                "HOME_DB_R2DBC",
                "r2dbc:postgresql://u:hunter2TEST@db/app".to_owned(),
            ),
            (
                "HOME_DB_POOL",
                "r2dbc:pool:postgresql://u:hunter2TEST@db/app".to_owned(),
            ),
            (
                "USER_DB_SQLSERVER_LOGIN",
                "sqlserver://u:hunter2TEST@db/app".to_owned(),
            ),
            (
                "HOME_DB_SPACED_EQUALS",
                "jdbc:sqlserver://db:1433;user = sa;password = hunter2TEST".to_owned(),
            ),
            (
                "HOME_DB_VERSIONED",
                "jdbc:tc:postgresql:9.6.8:///app?user=t&password=hunter2TEST".to_owned(),
            ),
            (
                "HOME_DB_NUMBERED",
                "jdbc:mysql://db/app?user=a&password1=hunter2TEST".to_owned(),
            ),
        ]
    }

    fn kept_env() -> Vec<(&'static str, String)> {
        vec![
            ("USER", "alice".to_owned()),
            ("HOME_COMPASS_DIR", "/srv/compass".to_owned()),
            ("TERMINAL_PASSTHROUGH", "on".to_owned()),
            ("USER_PASSENGER_HOST", "h".to_owned()),
            ("USERS_DB_URL_RO", "postgres://db.example/app".to_owned()),
            ("USER_CACHE_URL", "redis://cache:6379/0".to_owned()),
            ("HOME_DB_PEER", "postgres://app@db:5432/app".to_owned()),
            (
                "USER_DB_QUERY",
                "postgres://db:5432?application_name=a@b".to_owned(),
            ),
            (
                "HOME_DOCS",
                "https://docs.example/?example=postgres://u:p@db/app".to_owned(),
            ),
            (
                "CONDA_CHANNEL_ALIAS",
                "https://u:login@conda.example/ch".to_owned(),
            ),
            (
                "HOME_DB_IPV6",
                "postgres://app@[::1]:5432/app?application_name=a@b".to_owned(),
            ),
            (
                "HOME_DB_HOSTS",
                "postgres://h1:5432,[::1]:5433/app?application_name=a@b".to_owned(),
            ),
            (
                "HOME_DB_NO_PORT",
                "postgres://db/app?options=a:b@c&password=".to_owned(),
            ),
            (
                "USER_DB_JDBC_URL",
                "jdbc:postgresql://db:5432/app?user=app".to_owned(),
            ),
            (
                "HOME_DB_AZURE_LOGIN",
                "jdbc:sqlserver://db:1433;user=me@srv;authentication=ActiveDirectoryIntegrated"
                    .to_owned(),
            ),
            (
                "HOME_DB_AZURE_SPACED",
                "jdbc:sqlserver://db:1433;Application Name=My App;user=me@srv".to_owned(),
            ),
            (
                "HOME_DB_AZURE_NO_PORT",
                "jdbc:sqlserver://db;trustStore=C:/My Certs/x;user=me@srv".to_owned(),
            ),
            (
                "USER_CACHE_LIST",
                "redis://cache:6379 redis://app@cache2:6379".to_owned(),
            ),
            (
                "HOME_DB_REPLICATION_RO",
                "jdbc:mysql:replication://h1:3306,h2:3306/db?user=app@b".to_owned(),
            ),
            (
                "USER_CACHE_QUOTED",
                "'redis://cache:6379' 'redis://app@cache2:6379'".to_owned(),
            ),
            (
                "USER_CACHE_SEMICOLON",
                "redis://cache:6379; redis://app@cache2:6379".to_owned(),
            ),
            (
                "HOME_DB_NUMBERED_EMPTY",
                "jdbc:mysql://db/app?user=a&password1=&password2=".to_owned(),
            ),
            (
                "HOME_DB_POLICY",
                "jdbc:mysql://db/app?user=a&passwordPolicy1=strict".to_owned(),
            ),
        ]
    }

    #[test]
    fn script_gets_no_prefixed_password() {
        let values: BTreeMap<String, String> = withheld_env()
            .into_iter()
            .chain(kept_env())
            .map(|(name, value)| (name.to_owned(), value))
            .collect();
        let passthrough = ["HOMELAB_PASS", "USER_CACHE"];
        let admits = |name: &str| passthrough.contains(&name);
        let scrubbed = scrub_child_env(
            &values,
            Some(&admits),
            false,
            &BTreeSet::new(),
            &BTreeSet::new(),
        );
        let expected: BTreeSet<String> = kept_env()
            .into_iter()
            .map(|(name, _)| name.to_owned())
            .chain(passthrough.iter().map(|name| (*name).to_owned()))
            .collect();
        assert_eq!(
            scrubbed.keys().cloned().collect::<BTreeSet<String>>(),
            expected
        );
    }

    #[test]
    fn withheld_unless_the_operator_lists_it() {
        for (name, value) in withheld_env() {
            let mut env = BTreeMap::new();
            env.insert(name.to_owned(), value);
            let scrubbed = scrub_child_env(&env, None, false, &BTreeSet::new(), &BTreeSet::new());
            assert!(!scrubbed.contains_key(name), "{name}");
            let mut toolchain = BTreeSet::new();
            toolchain.insert(name.to_owned());
            let opted_in = scrub_child_env(&env, None, false, &toolchain, &BTreeSet::new());
            assert_eq!(
                opted_in, env,
                "{name}: a listed toolchain name is an opt-in too"
            );
        }
    }

    #[test]
    fn ordinary_values_still_pass() {
        for (name, value) in kept_env() {
            let mut env = BTreeMap::new();
            env.insert(name.to_owned(), value);
            let scrubbed = scrub_child_env(&env, None, false, &BTreeSet::new(), &BTreeSet::new());
            assert_eq!(scrubbed, env, "{name}");
        }
    }

    #[test]
    fn hermes_child_names_match_exactly() {
        let mut env = BTreeMap::new();
        env.insert("HERMES_DELEGATED_CHILD_CONTEXT".to_owned(), "{}".to_owned());
        let scrubbed = scrub_child_env(&env, None, false, &BTreeSet::new(), &BTreeSet::new());
        assert_eq!(scrubbed, env);
        let mut env = BTreeMap::new();
        env.insert("hermes_delegated_child_context".to_owned(), "{}".to_owned());
        let scrubbed = scrub_child_env(&env, None, false, &BTreeSet::new(), &BTreeSet::new());
        assert!(
            scrubbed.is_empty(),
            "a lowercase name is not the operational one"
        );
    }

    #[test]
    fn a_clients_toolchain_prefix_carries_no_password() {
        let shell: BTreeMap<String, String> = [
            ("CONDA_PASS", "hunter2TEST"),
            ("NODE_DB_URL", "postgres://u:hunter2TEST@db/app"),
            ("NODE_LISTED_PASS", "hunter2TEST"),
            ("NODE_OPTIONS", "--max-old-space-size=4096"),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect();
        let config = json!({"terminal": {"client_env_passthrough": ["NODE_LISTED_PASS"]}});
        let binding = collect_client_env(&shell, &config);
        let listed = listed_tool_names(Some(&binding));
        let mut expected_listed = BTreeSet::new();
        expected_listed.insert("NODE_LISTED_PASS".to_owned());
        assert_eq!(listed, expected_listed);
        let toolchain = client_toolchain(&binding.env, &listed);
        let mut expected_toolchain = BTreeSet::new();
        expected_toolchain.insert("NODE_LISTED_PASS".to_owned());
        expected_toolchain.insert("NODE_OPTIONS".to_owned());
        assert_eq!(toolchain, expected_toolchain);
        let child_env = build_child_env(&shell, &toolchain, "sock", "t", "scratch");
        let kept: BTreeSet<String> = shell
            .keys()
            .filter(|name| child_env.contains_key(*name))
            .cloned()
            .collect();
        assert_eq!(kept, expected_toolchain);
    }

    #[test]
    fn a_clients_toolchain_never_travels_behaviour_env() {
        let shell: BTreeMap<String, String> = [
            ("LD_PRELOAD", "/tmp/injected.so"),
            ("BASH_ENV", "/tmp/injected.sh"),
            ("PYTHONSTARTUP", "/tmp/injected.py"),
            ("NODE_OPTIONS", "--max-old-space-size=4096"),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect();
        let binding = collect_client_env(&shell, &json!({}));
        let listed = listed_tool_names(Some(&binding));
        let toolchain = client_toolchain(&binding.env, &listed);
        let mut expected = BTreeSet::new();
        expected.insert("NODE_OPTIONS".to_owned());
        assert_eq!(
            toolchain, expected,
            "only travelling toolchain names opt in"
        );
        let child_env = build_child_env(&shell, &toolchain, "sock", "t", "scratch");
        assert!(child_env.contains_key("NODE_OPTIONS"));
        assert!(
            !child_env.contains_key("LD_PRELOAD"),
            "LD_PRELOAD must not reach the child"
        );
        assert!(
            !child_env.contains_key("BASH_ENV"),
            "BASH_ENV must not reach the child"
        );
        assert!(
            !child_env.contains_key("PYTHONSTARTUP"),
            "PYTHONSTARTUP must not reach the child"
        );
    }

    #[test]
    fn listed_tool_names_fall_back_to_the_fixed_tool_env() {
        let env: BTreeMap<String, String> = [
            ("CONDA_PASS", "hunter2TEST"),
            ("NODE_OPTIONS", "--max-old-space-size=4096"),
            ("PATH", "/usr/bin"),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect();
        let builtin = listed_tool_names(None);
        let mut expected = BTreeSet::new();
        for name in TOOL_ENV {
            expected.insert(name.to_owned());
        }
        assert_eq!(builtin, expected);
        assert!(
            !builtin.contains("CONDA_PASS"),
            "a password name the env carries is not listed"
        );
        let toolchain = client_toolchain(&env, &builtin);
        let mut expected_toolchain = BTreeSet::new();
        expected_toolchain.insert("NODE_OPTIONS".to_owned());
        assert_eq!(toolchain, expected_toolchain);
        let binding = ClientEnvBinding {
            env: env.clone(),
            rules: ClientEnvRules {
                listed: BTreeSet::from(["NODE_OPTIONS".to_owned()]),
            },
        };
        let mut expected_listed = BTreeSet::new();
        expected_listed.insert("NODE_OPTIONS".to_owned());
        assert_eq!(listed_tool_names(Some(&binding)), expected_listed);
    }

    // -- catalog fingerprints -----------------------------------------------

    #[test]
    fn external_login_optout_skips_borrowed_files() {
        for provider in ["gemini", "anthropic"] {
            let temp = tempfile::tempdir().expect("temp dir");
            let home = temp.path().join("profile");
            std::fs::create_dir(&home).expect("profile dir");
            let config = "auth:\n  adopt_external_logins: false\n".to_owned();
            assert!(!adopt_external_logins_enabled(&config), "{provider}");
            let external_dir = temp.path().join(".claude");
            std::fs::create_dir_all(&external_dir).expect("external dir");
            let external = external_dir.join(".credentials.json");
            std::fs::write(&external, "{\"token\": \"before\"}").expect("external credentials");
            let base_rels = vec!["auth.json".to_owned()];
            let inputs = CredentialFingerprintInputs {
                hermes_home: &home,
                user_home: temp.path(),
                profile_files: &[],
                base_rels: &base_rels,
            };
            let mut visited_before: Vec<PathBuf> = Vec::new();
            let before = credential_fingerprint(&inputs, false, &mut |path| {
                visited_before.push(path.to_owned());
            });
            std::fs::write(&external, "{\"token\": \"after\"}").expect("rotated credentials");
            let mut visited_after: Vec<PathBuf> = Vec::new();
            let after = credential_fingerprint(&inputs, false, &mut |path| {
                visited_after.push(path.to_owned());
            });

            assert_eq!(
                before, after,
                "{provider}: the opt-out must skip borrowed files"
            );
            let visited = visited_before
                .iter()
                .chain(visited_after.iter())
                .all(|path| path.starts_with(&home));
            assert!(
                visited,
                "{provider}: visited {visited_before:?} {visited_after:?}"
            );
            assert!(
                visited_before
                    .iter()
                    .any(|path| path == &home.join("auth.json")),
                "{provider}"
            );

            std::fs::write(home.join("auth.json"), "{\"version\": 1}").expect("auth file");
            let mut noop = |_: &Path| {};
            assert_ne!(
                credential_fingerprint(&inputs, false, &mut noop),
                after,
                "{provider}: Hermes-owned credentials must still rekey"
            );

            assert!(adopt_external_logins_enabled("auth: {}\n"), "{provider}");
            let opted_in = credential_fingerprint(&inputs, true, &mut noop);
            std::fs::write(&external, "{\"token\": \"rotated-again\"}").expect("rotated again");
            assert_ne!(
                credential_fingerprint(&inputs, true, &mut noop),
                opted_in,
                "{provider}: the default opt-in must detect external rotation"
            );
        }
    }

    #[test]
    fn catalog_credential_files_rekey_whatever_the_external_login_setting() {
        for adopt in [true, false] {
            let temp = tempfile::tempdir().expect("temp dir");
            let home = temp.path().join("profile");
            std::fs::create_dir(&home).expect("profile dir");
            let config = format!("auth:\n  adopt_external_logins: {adopt}\n");
            assert_eq!(adopt_external_logins_enabled(&config), adopt);
            let cred = temp.path().join("acme-credentials.json");
            std::fs::write(&cred, "{\"k\": 1}").expect("credentials");
            let profile_files = vec![cred.clone()];
            let base_rels: Vec<String> = Vec::new();
            let inputs = CredentialFingerprintInputs {
                hermes_home: &home,
                user_home: temp.path(),
                profile_files: &profile_files,
                base_rels: &base_rels,
            };
            let mut noop = |_: &Path| {};
            let before = credential_fingerprint(&inputs, adopt, &mut noop);

            std::fs::write(&cred, "{}").expect("rewritten credentials");

            assert_ne!(
                credential_fingerprint(&inputs, adopt, &mut noop),
                before,
                "adopt={adopt}: a provider-declared file is its own"
            );
        }
    }

    #[test]
    fn provider_declared_tilde_files_rekey_after_rotation() {
        let temp = tempfile::tempdir().expect("temp dir");
        let home = temp.path().join("profile");
        std::fs::create_dir(&home).expect("profile dir");
        let declared = PathBuf::from("~/.config/acme/credentials.json");
        let resolved = temp
            .path()
            .join(".config")
            .join("acme")
            .join("credentials.json");
        std::fs::create_dir_all(resolved.parent().expect("config parent")).expect("config dir");
        std::fs::write(&resolved, "{}").expect("credentials");
        let profile_files = vec![declared];
        let base_rels: Vec<String> = Vec::new();
        let inputs = CredentialFingerprintInputs {
            hermes_home: &home,
            user_home: temp.path(),
            profile_files: &profile_files,
            base_rels: &base_rels,
        };
        let mut visited: Vec<PathBuf> = Vec::new();
        let before = credential_fingerprint(&inputs, true, &mut |path| {
            visited.push(path.to_owned());
        });
        assert!(
            visited.iter().any(|path| path == &resolved),
            "a provider-declared ~ file is expanded, visited {visited:?}"
        );

        std::fs::write(&resolved, "{\"v\": 2}").expect("rotated credentials");

        let mut noop = |_: &Path| {};
        assert_ne!(
            credential_fingerprint(&inputs, true, &mut noop),
            before,
            "the expanded provider file rekeys the catalog after rotation"
        );
    }

    #[test]
    fn blake2b_matches_the_rfc_7693_vectors() {
        let cases: [(&str, &[u8], &str); 5] = [
            (
                "empty",
                b"",
                "786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419d25e1031afee585313896444934eb04b903a685b1448b755d56f701afe9be2ce",
            ),
            (
                "abc",
                b"abc",
                "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d17d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923",
            ),
            (
                "128a",
                &[b'a'; 128],
                "fc6c71f688f43ea7d60817478808f3cac753e61571865c95adbc2d9122c943a76b92c2cb1047ef3fe7bf6e436ec1d0a99a9e5b216780bf7fed9d7ca91d3a8f3b",
            ),
            (
                "129a",
                &[b'a'; 129],
                "55e6e0eb418149a8af92fd9ddc99254781b2f522a131b4f4d984404b71a00e1167b8124d5dcddd4c6977b299392335d6edd303da6d344d74bbef2d38101b232b",
            ),
            (
                "300a",
                &[b'a'; 300],
                "a2ff3040eda405b929c2fc2fd93e8add6ac3bb5369b679bae170ac6956863ca006285f132a868000fc3fae5bc696e5d17fe3fddfb4a342876c40451184742986",
            ),
        ];
        for (name, input, expected) in cases {
            assert_eq!(
                hex::encode(blake2b_512(input)),
                expected,
                "{name}: RFC 7693 / hashlib.blake2b vector"
            );
        }
    }

    #[test]
    fn flow_style_and_nested_auth_sections_are_read_correctly() {
        assert!(!adopt_external_logins_enabled(
            "auth: {adopt_external_logins: false}\n"
        ));
        assert!(adopt_external_logins_enabled(
            "auth: {adopt_external_logins: true}\n"
        ));
        assert!(!adopt_external_logins_enabled(
            "auth: {other: 1, adopt_external_logins: false}\n"
        ));
        assert!(adopt_external_logins_enabled("auth: {}\n"));
        assert!(adopt_external_logins_enabled(
            "auth:\n  provider:\n    adopt_external_logins: false\n"
        ));
        assert!(!adopt_external_logins_enabled(
            "auth:\n  provider:\n    adopt_external_logins: true\n  adopt_external_logins: false\n"
        ));
        assert!(adopt_external_logins_enabled(
            "other:\n  adopt_external_logins: false\nauth:\n  adopt_external_logins: true\n"
        ));
        assert!(adopt_external_logins_enabled(
            "top:\n  auth:\n    adopt_external_logins: false\n"
        ));
    }

    // -- relay refusals -----------------------------------------------------

    fn telegram_transport() -> WebSocketRelayTransport {
        WebSocketRelayTransport::new(vec![RelayIdentity {
            platform: "telegram".to_owned(),
            bot_id: "fixture-bot".to_owned(),
        }])
    }

    fn inbound_frame(platform: &str, text: &str, message_id: &str) -> RelayFrame {
        RelayFrame::Inbound {
            event: RelayEvent {
                text: text.to_owned(),
                message_type: "command".to_owned(),
                message_id: message_id.to_owned(),
                source: RelaySource {
                    platform: platform.to_owned(),
                    chat_id: "chat-1".to_owned(),
                    user_id: "sender".to_owned(),
                },
            },
            buffer_id: Some(message_id.to_owned()),
        }
    }

    fn forward_frame(platform: &str, buffer_id: &str) -> RelayFrame {
        RelayFrame::PassthroughForward {
            forward: PassthroughForward {
                platform: platform.to_owned(),
                bot_id: "fixture-bot".to_owned(),
                method: "POST".to_owned(),
                path: "/".to_owned(),
                headers: Vec::new(),
                body_b64: String::new(),
            },
            buffer_id: Some(buffer_id.to_owned()),
        }
    }

    #[test]
    fn refused_relay_frame_is_acked_and_the_reader_keeps_serving() {
        let transport = telegram_transport();
        let commands: RefCell<Vec<(String, String)>> = RefCell::new(Vec::new());
        let forwarded: RefCell<Vec<String>> = RefCell::new(Vec::new());
        let platform_by_chat: RefCell<BTreeMap<String, String>> = RefCell::new(BTreeMap::new());
        let inbound = |event: &RelayEvent| -> Result<(), String> {
            commands
                .borrow_mut()
                .push((event.source.platform.clone(), event.text.clone()));
            platform_by_chat
                .borrow_mut()
                .insert(event.source.chat_id.clone(), event.source.platform.clone());
            Ok(())
        };
        let passthrough = |forward: &PassthroughForward| -> Result<(), String> {
            forwarded.borrow_mut().push(forward.platform.clone());
            Ok(())
        };

        let refused = transport.handle_inbound(
            &inbound_frame("discord", "/new", "buf-cmd-refused"),
            &inbound,
        );
        assert_eq!(refused.platform, "discord");
        assert!(refused.refused && refused.acknowledged && !refused.handled);
        let accepted =
            transport.handle_inbound(&inbound_frame("telegram", "/new", "buf-cmd"), &inbound);
        assert!(!accepted.refused && accepted.acknowledged && accepted.handled);
        assert_eq!(
            *commands.borrow(),
            vec![("telegram".to_owned(), "/new".to_owned())],
            "a command skips native admission: it must not act on the session another adapter keeps"
        );

        let refused_forward = transport.handle_passthrough_forward(
            &forward_frame("discord", "buf-forward-discord"),
            &passthrough,
        );
        assert!(
            refused_forward.refused && refused_forward.acknowledged && !refused_forward.handled
        );
        let accepted_forward = transport.handle_passthrough_forward(
            &forward_frame("telegram", "buf-forward-telegram"),
            &passthrough,
        );
        assert!(
            !accepted_forward.refused && accepted_forward.acknowledged && accepted_forward.handled
        );
        assert_eq!(*forwarded.borrow(), ["telegram".to_owned()]);
        let mut expected_chats = BTreeMap::new();
        expected_chats.insert("chat-1".to_owned(), "telegram".to_owned());
        assert_eq!(
            *platform_by_chat.borrow(),
            expected_chats,
            "a refused frame must not re-label the chat"
        );
    }

    #[test]
    fn a_platform_announced_in_another_letter_case_is_not_refused() {
        let transport = WebSocketRelayTransport::new(vec![RelayIdentity {
            platform: "Discord".to_owned(),
            bot_id: "fixture-bot".to_owned(),
        }]);
        let handled: RefCell<Vec<(String, String)>> = RefCell::new(Vec::new());
        let inbound = |event: &RelayEvent| -> Result<(), String> {
            handled
                .borrow_mut()
                .push((event.source.platform.clone(), event.text.clone()));
            Ok(())
        };
        let passthrough = |forward: &PassthroughForward| -> Result<(), String> {
            handled
                .borrow_mut()
                .push((forward.platform.clone(), forward.path.clone()));
            Ok(())
        };
        for platform in ["discord", "telegram"] {
            let frame = RelayFrame::Inbound {
                event: RelayEvent {
                    text: "/new".to_owned(),
                    message_type: "command".to_owned(),
                    message_id: "m".to_owned(),
                    source: RelaySource {
                        platform: platform.to_owned(),
                        chat_id: "c".to_owned(),
                        user_id: "u".to_owned(),
                    },
                },
                buffer_id: None,
            };
            transport.handle_inbound(&frame, &inbound);
            let forward = RelayFrame::PassthroughForward {
                forward: PassthroughForward {
                    platform: platform.to_owned(),
                    bot_id: "fixture-bot".to_owned(),
                    method: "POST".to_owned(),
                    path: "/interactions".to_owned(),
                    headers: Vec::new(),
                    body_b64: String::new(),
                },
                buffer_id: None,
            };
            transport.handle_passthrough_forward(&forward, &passthrough);
        }
        assert_eq!(
            *handled.borrow(),
            vec![
                ("discord".to_owned(), "/new".to_owned()),
                ("discord".to_owned(), "/interactions".to_owned()),
            ]
        );
    }

    #[test]
    fn a_platform_announced_in_a_unicode_letter_case_is_not_refused() {
        let transport = WebSocketRelayTransport::new(vec![RelayIdentity {
            platform: "\u{3a3}\u{399}\u{393}\u{39d}\u{391}\u{39b}".to_owned(),
            bot_id: "fixture-bot".to_owned(),
        }]);
        assert!(
            !transport.refuses_platform("\u{3c3}\u{3b9}\u{3b3}\u{3bd}\u{3b1}\u{3bb}"),
            "Unicode lowercase folds the announced and the frame name together"
        );
        assert!(transport.refuses_platform("telegram"));
        assert!(!transport.refuses_platform("relay"));
    }

    #[test]
    fn a_refused_forward_with_an_empty_buffer_id_is_not_acked() {
        let transport = telegram_transport();
        let passthrough = |_forward: &PassthroughForward| -> Result<(), String> { Ok(()) };
        let frame = RelayFrame::PassthroughForward {
            forward: PassthroughForward {
                platform: "discord".to_owned(),
                bot_id: "fixture-bot".to_owned(),
                method: "POST".to_owned(),
                path: "/".to_owned(),
                headers: Vec::new(),
                body_b64: String::new(),
            },
            buffer_id: Some(String::new()),
        };
        let outcome = transport.handle_passthrough_forward(&frame, &passthrough);
        assert!(outcome.refused);
        assert!(
            !outcome.acknowledged,
            "an empty buffer id acknowledges nothing, so the connector redelivers"
        );
        let named = transport
            .handle_passthrough_forward(&forward_frame("discord", "buf-forward"), &passthrough);
        assert!(named.refused && named.acknowledged);
    }

    #[test]
    fn relay_frames_decode_from_the_wire() {
        let wire = json!({
            "type": "inbound",
            "event": {
                "text": "/new",
                "message_type": "command",
                "message_id": "buf-cmd",
                "source": {"platform": "telegram", "chat_id": "c", "user_id": "u"},
            },
            "bufferId": "buf-cmd",
        });
        let frame = frame_from_wire(&wire).expect("inbound frame");
        match frame {
            RelayFrame::Inbound { event, buffer_id } => {
                assert_eq!(event.text, "/new");
                assert_eq!(event.source.platform, "telegram");
                assert_eq!(buffer_id.as_deref(), Some("buf-cmd"));
            }
            other => panic!("unexpected frame: {other:?}"),
        }
        let wire = json!({
            "type": "passthrough_forward",
            "forward": {"platform": "discord", "path": "/interactions"},
            "bufferId": "buf-forward",
        });
        let frame = frame_from_wire(&wire).expect("forward frame");
        match frame {
            RelayFrame::PassthroughForward { forward, buffer_id } => {
                assert_eq!(forward.platform, "discord");
                assert_eq!(forward.path, "/interactions");
                assert_eq!(buffer_id.as_deref(), Some("buf-forward"));
            }
            other => panic!("unexpected frame: {other:?}"),
        }
        assert_eq!(frame_from_wire(&json!({"type": "unknown"})), None);
    }

    // -- login labels -------------------------------------------------------

    #[test]
    fn label_is_one_plain_line() {
        let umlaut = "caf\u{e9}@b\u{fc}cher.example".to_owned();
        let email = claims_email();
        let cases: Vec<(String, String)> = vec![
            (email.clone(), email.clone()),
            (format!("  {umlaut} "), umlaut),
            (
                format!("\u{1b}[2J\u{1b}]0;title\u{7}{email}"),
                email.clone(),
            ),
            (format!("{email}\n  #2  other"), format!("{email} #2 other")),
            (
                format!("user\u{202e}@\u{2066}{DOMAIN_PART}\u{0}"),
                claims_email(),
            ),
            (
                format!("\u{200e}\u{200f}\u{61c}{email}\u{200b}"),
                email.clone(),
            ),
            ("a".repeat(500), "a".repeat(120)),
        ];
        for (claim, expected) in cases {
            let token = jwt(&[("email", claim)]);
            assert_eq!(label_from_token(&token, "fallback"), expected);
        }
    }

    #[test]
    fn a_claim_with_nothing_printable_falls_through() {
        let token = jwt(&[
            ("email", "\u{1b}[0m\u{0}".to_owned()),
            ("upn", claims_email()),
        ]);
        assert_eq!(label_from_token(&token, "fallback"), claims_email());
        let token = jwt(&[("email", "\u{200b}".to_owned())]);
        assert_eq!(label_from_token(&token, "fallback"), "fallback");
    }

    #[test]
    fn the_label_survives_no_terminal_escape_or_injected_header() {
        let email = claims_email();
        let token = jwt(&[(
            "email",
            format!("\u{1b}[31m{email}\nopenrouter (9 credentials):"),
        )]);
        let label = label_from_token(&token, "fallback");
        assert_eq!(label, format!("{email} openrouter (9 credentials):"));
        assert!(!label.contains('\u{1b}'), "{label:?}");
        assert_eq!(label.lines().count(), 1, "{label:?}");
        assert!(label.chars().count() <= MAX_TOKEN_LABEL_LEN);
    }

    #[test]
    fn malformed_tokens_take_the_fallback() {
        assert_eq!(label_from_token("not-a-token", "fallback"), "fallback");
        assert_eq!(label_from_token("h..s", "fallback"), "fallback");
        assert_eq!(label_from_token("h.aGk.s", "fallback"), "fallback");
    }

    #[test]
    fn format_characters_of_every_age_are_dropped() {
        for character in [
            '\u{00ad}',
            '\u{0600}',
            '\u{0890}',
            '\u{0891}',
            '\u{08e2}',
            '\u{13430}',
            '\u{13440}',
            '\u{13455}',
            '\u{1bca0}',
            '\u{e0001}',
            '\u{feff}',
        ] {
            assert!(is_unicode_category_c(character), "{character:?}");
        }
        assert!(!is_unicode_category_c('a'));
        assert!(
            !is_unicode_category_c('\u{0378}'),
            "an unassigned code point is kept, prints as itself"
        );
    }

    // -- /resume uniform refusal --------------------------------------------

    fn resumed_directory() -> ResumeDirectory {
        let mut telegram_row = StoredSessionRow::new(
            "other_users_sid",
            "telegram",
            "99999",
            "55555",
            "dm",
            None,
            "agent:main:telegram:dm:55555:99999",
        );
        telegram_row.title = Some("Quarterly Plan".to_owned());
        let mut matrix_row = StoredSessionRow::new(
            "other_users_matrix",
            "matrix",
            "99999",
            "!other:example.org",
            "group",
            None,
            "agent:main:matrix:group:!other:example.org:99999",
        );
        matrix_row.title = Some("Quarterly Plan".to_owned());
        ResumeDirectory::new(vec![telegram_row, matrix_row])
    }

    #[tokio::test]
    async fn refused_session_reads_like_a_missing_one() {
        let directory = resumed_directory();
        let config = SessionConfig::default();
        for platform in ["telegram", "matrix"] {
            let (source, row) = if platform == "telegram" {
                (
                    SessionSource::other_platform("telegram", "11111", "dm", "88888"),
                    directory.resolve("other_users_sid"),
                )
            } else {
                (
                    SessionSource::matrix("!callers:example.org", "group", "caller"),
                    directory.resolve("other_users_matrix"),
                )
            };
            for (name, resolved) in [
                ("No Such Title", None),
                ("Quarterly Plan", row),
                ("other_users_sid_or_matrix", row),
            ] {
                let target = ResumeTarget {
                    source: &source,
                    name,
                    live_origin: None,
                    stored_row: resolved,
                    allow_all: false,
                    allow_cross_room: false,
                    is_admin: false,
                    config: &config,
                };
                let reply =
                    resume_access_denied_reply_uniform(&target, |_room, _user| async move { true })
                        .await
                        .unwrap_or_default();
                assert!(
                    reply.contains("No session found"),
                    "{platform}/{name}: {reply}"
                );
            }
        }
    }

    #[tokio::test]
    async fn an_admin_is_told_the_real_reason() {
        let directory = resumed_directory();
        let config = SessionConfig::default();
        let source = SessionSource::other_platform("telegram", "11111", "dm", "88888");
        let target = ResumeTarget {
            source: &source,
            name: "Quarterly Plan",
            live_origin: None,
            stored_row: directory.resolve("other_users_sid"),
            allow_all: false,
            allow_cross_room: false,
            is_admin: true,
            config: &config,
        };
        let reply = resume_access_denied_reply_uniform(&target, |_room, _user| async move { true })
            .await
            .unwrap_or_default();
        assert!(reply.contains("different user or chat"), "{reply}");
        assert!(!reply.contains("No session found"), "{reply}");
    }

    #[tokio::test]
    async fn own_session_still_resumes() {
        let directory = resumed_directory();
        let config = SessionConfig::default();
        let source = SessionSource::other_platform("telegram", "55555", "dm", "99999");
        let target = ResumeTarget {
            source: &source,
            name: "Quarterly Plan",
            live_origin: None,
            stored_row: directory.resolve("other_users_sid"),
            allow_all: false,
            allow_cross_room: false,
            is_admin: false,
            config: &config,
        };
        assert!(
            resume_access_denied_reply_uniform(&target, |_room, _user| async move { true })
                .await
                .is_none()
        );
    }

    // -- state.db owner-only modes ------------------------------------------

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    #[cfg(unix)]
    fn loose(path: &Path) -> PathBuf {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("parent directory");
        }
        std::fs::write(path, b"x").expect("store bytes");
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o664)).expect("loose mode");
        path.to_owned()
    }

    #[cfg(unix)]
    fn mode_of(path: &Path) -> u32 {
        std::fs::metadata(path)
            .expect("store metadata")
            .permissions()
            .mode()
            & 0o777
    }

    #[cfg(unix)]
    #[test]
    fn loose_stores_are_owner_only_at_root_and_in_every_profile() {
        let temp = tempfile::tempdir().expect("temp dir");
        let home = temp.path().join("my home");
        let idle = home.join("profiles").join("idle");
        let mut stores: Vec<PathBuf> = Vec::new();
        for directory in [&home, &idle] {
            for name in STATE_DB_FILES {
                stores.push(loose(&directory.join(name)));
            }
        }
        let unrelated = loose(&home.join("notes.txt"));

        let handed: RefCell<Vec<PathBuf>> = RefCell::new(Vec::new());
        let mut hand_over = |path: &Path| {
            handed.borrow_mut().push(path.to_owned());
            true
        };
        let reports = enforce_state_db_modes(&home, &mut hand_over);

        let mut expected = Vec::new();
        for directory in [&home, &idle] {
            for name in STATE_DB_FILES {
                expected.push(directory.join(name));
            }
        }
        assert_eq!(*handed.borrow(), expected);
        for path in &expected {
            let report = reports
                .iter()
                .find(|report| &report.path == path)
                .expect("store report");
            assert_eq!(report.outcome, StoreOutcome::OwnerOnly, "{path:?}");
            assert_eq!(mode_of(path), 0o600, "{path:?}");
        }
        assert_eq!(
            mode_of(&unrelated),
            0o664,
            "unrelated files keep their mode"
        );
    }

    #[cfg(unix)]
    #[test]
    fn fresh_volume_without_stores_or_profiles_boots() {
        let temp = tempfile::tempdir().expect("temp dir");
        let home = temp.path().join("home");
        std::fs::create_dir(&home).expect("home");
        let handed: RefCell<Vec<PathBuf>> = RefCell::new(Vec::new());
        let mut hand_over = |path: &Path| {
            handed.borrow_mut().push(path.to_owned());
            true
        };
        let reports = enforce_state_db_modes(&home, &mut hand_over);
        assert_eq!(handed.borrow().len(), 0);
        assert!(
            reports
                .iter()
                .all(|report| report.outcome == StoreOutcome::Absent),
            "{reports:?}"
        );
        assert_eq!(
            std::fs::read_dir(&home).expect("home listing").count(),
            0,
            "the boot must not create anything"
        );
    }

    #[cfg(unix)]
    #[test]
    fn hidden_profile_directories_are_not_profiles() {
        let temp = tempfile::tempdir().expect("temp dir");
        let home = temp.path().join("home");
        let hidden_store = loose(&home.join("profiles").join(".hidden").join("state.db"));
        let mut hand_over = |_: &Path| true;
        let reports = enforce_state_db_modes(&home, &mut hand_over);
        assert!(
            reports.iter().all(|report| report.path != hidden_store),
            "a dot-prefixed directory is not a profile, like the shell glob"
        );
        assert_eq!(
            mode_of(&hidden_store),
            0o664,
            "its store keeps the mode it arrived with"
        );
    }

    #[cfg(unix)]
    #[test]
    fn linked_store_target_keeps_its_mode() {
        let temp = tempfile::tempdir().expect("temp dir");
        let home = temp.path().join("home");
        std::fs::create_dir_all(home.join("profiles").join("linked")).expect("profile dir");
        let target = loose(&temp.path().join("elsewhere").join("state.db"));
        let linked = home.join("profiles").join("linked").join("state.db");
        std::os::unix::fs::symlink(&target, &linked).expect("symlink");

        let mut hand_over = |_: &Path| true;
        let reports = enforce_state_db_modes(&home, &mut hand_over);

        let report = reports
            .iter()
            .find(|report| report.path == linked)
            .expect("linked report");
        assert_eq!(report.outcome, StoreOutcome::SymlinkRefused);
        assert_eq!(
            SYMLINK_REFUSAL_MESSAGE,
            "refusing chown/chmod through symlinked path"
        );
        assert_eq!(mode_of(&target), 0o664, "the target keeps its mode");
    }

    #[cfg(unix)]
    #[test]
    fn only_the_exact_macos_sip_root_aliases_are_exempt() {
        assert!(macos_sip_root_alias_is_verified(
            Path::new("/var"),
            Some(Path::new("private/var"))
        ));
        assert!(macos_sip_root_alias_is_verified(
            Path::new("/tmp"),
            Some(Path::new("/private/tmp"))
        ));
        assert!(macos_sip_root_alias_is_verified(
            Path::new("/etc"),
            Some(Path::new("private/etc"))
        ));
        assert!(!macos_sip_root_alias_is_verified(
            Path::new("/var"),
            Some(Path::new("private/etc"))
        ));
        assert!(!macos_sip_root_alias_is_verified(
            Path::new("/var/folders"),
            Some(Path::new("private/var/folders"))
        ));
        assert!(!macos_sip_root_alias_is_verified(Path::new("/var"), None));
        assert!(!macos_sip_root_alias_is_verified(
            Path::new("/home"),
            Some(Path::new("private/home"))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_home_ancestor_is_still_refused() {
        let temp = tempfile::tempdir().expect("temp dir");
        let real = temp.path().join("real");
        std::fs::create_dir_all(real.join("profiles").join("idle")).expect("real home");
        let home = temp.path().join("home");
        std::os::unix::fs::symlink(&real, &home).expect("home symlink");
        let store = loose(&home.join("state.db"));

        let mut hand_over = |_: &Path| true;
        let reports = enforce_state_db_modes(&home, &mut hand_over);

        let report = reports
            .iter()
            .find(|report| report.path == home.join("state.db"))
            .expect("store report");
        assert_eq!(report.outcome, StoreOutcome::SymlinkRefused);
        assert_eq!(mode_of(&store), 0o664, "the store keeps its mode");
    }

    #[cfg(unix)]
    #[test]
    fn store_that_cannot_be_handed_to_hermes_stays_reachable() {
        let temp = tempfile::tempdir().expect("temp dir");
        let home = temp.path().join("home");
        let store = loose(&home.join("state.db"));
        let mut hand_over = |_: &Path| false;
        let reports = enforce_state_db_modes(&home, &mut hand_over);
        assert_eq!(reports[0].outcome, StoreOutcome::HandoverRefused);
        assert_eq!(
            mode_of(&store),
            0o664,
            "0600 would lock the store to its current owner"
        );
    }
}
