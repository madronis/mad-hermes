//! Automatic session titles and follow-up provenance hardening.
//!
//! Two stages run off the critical path: an instant deterministic derived
//! title written before the model runs, then an optional model upgrade from one
//! small-model call. Storage enforces provenance `derived < llm < user`, so the
//! upgrade only replaces a placeholder and never replaces a name the user
//! typed.
//!
//! An opener that only points at something ("investigate this <link>") has no
//! topic to name yet. The title model reports `needs_context` for it, the
//! model title stays a replaceable placeholder, and [`TitleFollowup`] renames
//! the chat from up to three progress updates and then from the turn's answer.
//! Each chat has one title worker at a time, which keeps the latest text, so a
//! quick second message cannot take the name from the first answer. Text sent
//! to the title model passes through the recalled-memory fence and egress
//! redaction first.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, Weak, mpsc};
use std::time::Duration;

use hermes_core::{HermesConfig, HermesResult, Message, Role, SecretScope, SessionId, TokenUsage};
use hermes_providers::router::canonical_provider_name;
use hermes_providers::types::{ChatRequest, LlmProvider};
use hermes_security::Redactor;
use hermes_storage::{StateStore, TitleSource};
use regex::Regex;
use serde_json::Value;
use tokio::sync::watch;

use crate::compaction::row_kinds::strip_think_blocks;
use crate::engine::AIAgent;
use crate::stream_fence::visible_commentary;

/// Text budget handed to the title model.
pub const MAX_TITLE_INPUT_CHARS: usize = 1000;
/// Maximum typed opener characters carried into a follow-up title request.
const FOLLOWUP_OPENER_CHARS: usize = 400;
/// Label separating the typed opener from what the assistant found.
const FOLLOWUP_LABEL: &str = "\n\nWhat the assistant found so far:\n";
/// Maximum progress updates that may ask the title model for a rename.
const MAX_PROGRESS_TITLES: u8 = 3;
/// Label separating an instruction from a paste preview.
const PASTE_PREVIEW_LABEL: &str = "\n\nPasted content:\n";
/// Cap on the instant derived title; a raw fragment reads worse the longer it runs.
const MAX_DERIVED_TITLE_CHARS: usize = 48;
/// Upper bound on accepted title word count.
const MAX_TITLE_WORDS: usize = 12;
/// CJK characters tolerated alongside sentence punctuation.
const MAX_TITLE_CJK_CHARS: usize = 20;
/// CJK characters tolerated without sentence punctuation.
const MAX_UNPUNCTUATED_TITLE_CJK_CHARS: usize = 40;
/// Output budget for the title call.
const TITLE_MAX_TOKENS: u32 = 512;
/// Cap on model-generated titles after cleanup.
const MAX_CLEAN_TITLE_CHARS: usize = 80;

/// Model titles shown in the prompt and used by the example-echo guard.
const PROMPT_GOOD_EXAMPLES: [&str; 3] = [
    "Fix login button on mobile",
    "Postgres connection pool exhaustion",
    "Friendly greeting",
];
/// Too-vague example title shown in the prompt.
const PROMPT_VAGUE_EXAMPLE: &str = "Code changes";
/// Placeholder title for a bare greeting; persisted at `derived` authority.
const PROVISIONAL_GREETING_TITLE: &str = "friendly greeting";

/// Attachment notes that mark a user turn as carrying image, audio, video, or
/// shared-file content.
const ATTACHMENT_NOTE_MARKERS: [&str; 10] = [
    "[Image attached at: ",
    "[Audio attached at: ",
    "[Video attached at: ",
    "[Video frames from ",
    "[The user attached ",
    "[The user sent ",
    "[User sent ",
    "[Shared attachment] file: ",
    "image_url: ",
    "saved at: ",
];

/// Reply notices that carry no titleable assistant content.
const NO_REPLY_NOTICES: [&str; 7] = [
    "[silent]",
    "no reply",
    "model returned no reply",
    "operation interrupted.",
    "the hermes turn failed safely; please retry.",
    "this turn did not complete. some actions may already have run; verify their effects before resending.",
    "reached the maximum number of iterations; no final response was produced.",
];

/// Platforms whose sessions are never auto-titled.
///
/// A cron run names its own session (its opener is a delivery hint, not a
/// topic), and a one-shot session is hidden from every picker, so a
/// generated title is never shown for either.
const UNTITLED_PLATFORMS: [&str; 2] = ["cron", "oneshot"];

/// Whether `platform` is one of [`UNTITLED_PLATFORMS`], compared without
/// regard to letter case as upstream lowercases the platform first.
fn is_untitled_platform(platform: &str) -> bool {
    UNTITLED_PLATFORMS
        .iter()
        .any(|untitled| platform.eq_ignore_ascii_case(untitled))
}

/// Machine-authored openers that must never be titled.
const MACHINE_PREFIXES: [&str; 8] = [
    "[CONTEXT COMPACTION",
    "[CONTEXT SUMMARY]:",
    "[Runtime note:",
    "[System note:",
    "[SYSTEM]",
    "[System: The active model for this chat has changed to ",
    "[SILENT]",
    "Cronjob Response: ",
];

/// Control-tag wrappers around machine-authored content inside a nominal user
/// message (Codex CLI control wrappers and comparable surfaces).
const CONTROL_WRAPPERS: [(&str, &str); 10] = [
    ("<command-message>", "</command-message>"),
    ("<command-name>", "</command-name>"),
    ("<command-args>", "</command-args>"),
    ("<local-command-caveat>", "</local-command-caveat>"),
    ("<local-command-stderr>", "</local-command-stderr>"),
    ("<local-command-stdout>", "</local-command-stdout>"),
    ("<task-notification>", "</task-notification>"),
    ("<system-reminder>", "</system-reminder>"),
    ("<ide_opened_file>", "</ide_opened_file>"),
    ("<ide_selection>", "</ide_selection>"),
];

/// Footers the @-reference expander appends below the typed text.
static CONTEXT_FOOTER_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?s)\n+--- (?:Context Warnings|Attached Context) ---\n.*").ok());

/// Quoted value shape for an `@file:` or `@folder:` context reference.
const QUOTED_REFERENCE: &str = r#"(?:`[^`\n]+`|"[^"\n]+"|'[^'\n]+')"#;

/// Matches an `@file:` or `@folder:` reference while preserving the preceding
/// boundary character in capture group 1 and the reference in capture group 2.
static CONTEXT_REFERENCE_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    let pattern =
        format!(r"(?m)(^|[^\w/])(@(?:file|folder):(?:{QUOTED_REFERENCE}(?::\d+(?:-\d+)?)?|\S+))");
    Regex::new(&pattern).ok()
});

/// Generated attachment notes carry folder prefixes that must never reach the
/// title model. Only the note label and file name are kept.
static ATTACHMENT_PREFIX_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?m)^\[(?:[^\]\n]*\b(?:image_url|saved at): |(?:Image|Audio|Video) attached at: |Video frames from |(?:The user|User) (?:sent|attached) [^\]\n:]*: |Shared attachment\] file: )",
    )
    .ok()
});

/// Fenced JSON wrapper applying around a model's structured reply.
static FENCED_JSON_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?s)^```(?:json)?\s*(.*?)\s*```$").ok());

/// Loose `"title": "..."` fallback for providers that ignored the JSON schema.
static LOOSE_TITLE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r#""title"\s*:\s*"((?:[^"\\]|\\.)*)""#).ok());

/// Credential-named URL query parameters masked for egress-bound text.
///
/// Matches the upstream `_SENSITIVE_QUERY_PARAMS` set (case-insensitive), plus
/// `passwd` for compatibility with older links.
static URL_QUERY_SECRET_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?i)([?&](?:access_token|refresh_token|id_token|token|api_key|apikey|client_secret|key|secret|password|passwd|jwt|session|x-amz-signature|x-goog-signature|signature|sig|auth|code|usertoken)=)([^&#\s]+)",
    )
    .ok()
});

/// Strict JSON schema constraining the title model reply to the title and its
/// `needs_context` flag.
fn title_response_format() -> Value {
    serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "name": "session_title",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "needs_context": { "type": "boolean" }
                },
                "required": ["title", "needs_context"],
                "additionalProperties": false
            }
        }
    })
}

/// Callback invoked with every persisted automatic title and its provenance.
pub type TitleCallback = Arc<dyn Fn(&str, TitleSource) + Send + Sync>;
/// Callback invoked when a title model request fails.
pub type TitleFailureCallback = Arc<dyn Fn(&str, &str) + Send + Sync>;
/// Snapshot validator evaluated right before a title request; false skips it.
pub type RuntimeValidator = Arc<dyn Fn() -> bool + Send + Sync>;

/// One title request's outcome.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TitleReply {
    /// Cleaned title text, or `None` when the reply was rejected or absent.
    pub title: Option<String>,
    /// Whether the opener only pointed at something the model could not see.
    pub needs_context: bool,
    /// Provider-reported token usage for the title call.
    pub usage: TokenUsage,
}

/// Snapshot of the active model route used to reject stale title requests.
#[derive(Clone, PartialEq, Eq)]
pub struct TitleRuntime {
    /// Active model identifier.
    pub model: String,
    /// Active provider identifier.
    pub provider: String,
    /// Configured provider base URL.
    pub base_url: String,
    /// Provider credential material, when supplied. Never logged or formatted.
    pub api_key: String,
    /// Provider wire dialect.
    pub api_mode: String,
    /// Session that owns the title request.
    pub session_id: Option<SessionId>,
    /// Root session of the owning chat's lineage chain, when known.
    pub lineage_root: Option<SessionId>,
}

impl fmt::Debug for TitleRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TitleRuntime")
            .field("model", &self.model)
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field(
                "api_key",
                &if self.api_key.is_empty() {
                    "<empty>"
                } else {
                    "[REDACTED]"
                },
            )
            .field("api_mode", &self.api_mode)
            .field("session_id", &self.session_id)
            .field("lineage_root", &self.lineage_root)
            .finish()
    }
}

/// Settings read from `auxiliary.title_generation`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TitleSettings {
    /// Whether automatic title generation is enabled.
    pub enabled: bool,
    /// Whether the model upgrade runs after the instant derived title.
    pub model_upgrade_enabled: bool,
    /// Pinned title language; empty matches the user's language.
    pub language: String,
}

impl Default for TitleSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            model_upgrade_enabled: true,
            language: String::new(),
        }
    }
}

/// Provider route bound to title requests for one turn or follow-up.
#[derive(Clone)]
pub struct TitleModel {
    provider: Arc<dyn LlmProvider>,
    model: String,
    language: String,
    timeout: Option<Duration>,
}

impl TitleModel {
    /// Build a title route from a provider handle and model identifier.
    #[must_use]
    pub fn new(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into().trim().to_owned(),
            language: String::new(),
            timeout: None,
        }
    }

    /// Pin the output language; empty matches the user's language.
    #[must_use]
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        language.into().trim().clone_into(&mut self.language);
        self
    }

    /// Bound the title completion request by `timeout`.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Configured model identifier.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Provider name reported by the bound provider handle.
    #[must_use]
    pub fn provider_name(&self) -> &str {
        self.provider.name()
    }
}

/// Options controlling one [`request_title`] call.
#[derive(Clone)]
pub struct TitleRequestOptions {
    /// Whether `auxiliary.title_generation.enabled` permits the request.
    pub enabled: bool,
    /// Optional Desktop-generated paste preview for the opener.
    pub title_preview: Option<String>,
    /// Assistant text collected since the opener, for a follow-up title.
    pub found: Option<String>,
    /// Snapshot validator evaluated right before the request.
    pub runtime_validator: Option<RuntimeValidator>,
    /// Optional failure callback for auxiliary diagnostics.
    pub failure_callback: Option<TitleFailureCallback>,
    /// Session that owns this title request, when known.
    pub session_id: Option<SessionId>,
    /// Lineage-root conversation id used for auxiliary attribution tags.
    pub lineage_root: Option<SessionId>,
}

impl Default for TitleRequestOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            title_preview: None,
            found: None,
            runtime_validator: None,
            failure_callback: None,
            session_id: None,
            lineage_root: None,
        }
    }
}

/// Configuration for one [`TitleFollowup`].
#[derive(Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct TitleFollowupConfig {
    /// Persistent store shared with the turn engine.
    pub store: Arc<StateStore>,
    /// Session that owns the chat.
    pub session_id: SessionId,
    /// Profile home identity used to order workers across agent instances.
    pub profile_home: String,
    /// Opening text the follow-up titles alongside the agent's updates.
    pub user_message: String,
    /// Whether the opener already carried an image, recording, or attachment.
    pub content_attached: bool,
    /// Optional Desktop paste preview for the opener.
    pub title_preview: Option<String>,
    /// Title model route; `None` disables model calls.
    pub title_model: Option<TitleModel>,
    /// Active runtime snapshot used for failover validation.
    pub runtime: TitleRuntime,
    /// Optional validator that skips stale model runs.
    pub runtime_validator: Option<RuntimeValidator>,
    /// Callback invoked with every persisted automatic title.
    pub title_callback: Option<TitleCallback>,
    /// Optional secret scope for egress redaction.
    pub secrets: Option<Arc<SecretScope>>,
    /// Whether `auxiliary.title_generation.enabled` is on.
    pub auto_title_enabled: bool,
    /// Whether `auxiliary.title_generation.model_upgrade_enabled` is on.
    pub model_upgrade_enabled: bool,
    /// Whether a title call must wait until the turn settles.
    pub upgrade_must_wait_for_turn: bool,
}

/// Options for one turn-start [`maybe_auto_title`] call.
#[derive(Clone)]
pub struct AutoTitleOptions {
    /// Optional Desktop paste preview for the opener.
    pub title_preview: Option<String>,
    /// Follow-up worker bound to this turn.
    pub followup: Option<TitleFollowup>,
    /// Title model route; `None` keeps only the instant derived title.
    pub title_model: Option<TitleModel>,
    /// Runtime snapshot passed to the opener title request.
    pub runtime: Option<TitleRuntime>,
    /// Optional snapshot validator.
    pub runtime_validator: Option<RuntimeValidator>,
    /// Callback invoked with every persisted automatic title.
    pub title_callback: Option<TitleCallback>,
    /// Optional failure callback for auxiliary diagnostics.
    pub failure_callback: Option<TitleFailureCallback>,
    /// Number of real user messages so far, including this opener.
    pub user_message_count: usize,
    /// Whether automatic title generation is enabled.
    pub auto_title_enabled: bool,
    /// Whether the model upgrade is enabled.
    pub model_upgrade_enabled: bool,
    /// Whether the model call must wait for the turn to settle.
    pub upgrade_must_wait_for_turn: bool,
}

impl Default for AutoTitleOptions {
    fn default() -> Self {
        Self {
            title_preview: None,
            followup: None,
            title_model: None,
            runtime: None,
            runtime_validator: None,
            title_callback: None,
            failure_callback: None,
            user_message_count: 1,
            auto_title_enabled: true,
            model_upgrade_enabled: true,
            upgrade_must_wait_for_turn: false,
        }
    }
}

/// Outcome of one turn-start title attempt.
#[derive(Default)]
pub struct AutoTitleOutcome {
    /// Instant derived title stored inline, when one landed.
    pub instant_title: Option<String>,
    /// Whether a background upgrade was started immediately.
    pub upgrade_started: bool,
    /// Unstarted upgrade when the call must wait for the turn to settle.
    pub deferred_upgrade: Option<TitleUpgrade>,
}

/// Handle to a background title worker that can be started later.
#[derive(Clone)]
pub struct TitleUpgrade {
    inner: Arc<TitleUpgradeInner>,
}

struct TitleUpgradeInner {
    slot: Arc<WorkerSlot>,
    started: AtomicBool,
    future: Mutex<Option<Pin<Box<dyn Future<Output = ()> + Send>>>>,
}

impl TitleUpgrade {
    fn from_future(future: Pin<Box<dyn Future<Output = ()> + Send>>) -> Self {
        Self {
            inner: Arc::new(TitleUpgradeInner {
                slot: WorkerSlot::new(),
                started: AtomicBool::new(false),
                future: Mutex::new(Some(future)),
            }),
        }
    }

    fn slot(&self) -> Arc<WorkerSlot> {
        Arc::clone(&self.inner.slot)
    }

    /// Start the upgrade worker once; repeated calls are no-ops.
    pub fn start(&self) {
        if self.inner.started.swap(true, Ordering::AcqRel) {
            return;
        }
        let future = lock(&self.inner.future).take();
        if let Some(future) = future {
            spawn_title_worker(Arc::clone(&self.inner.slot), future);
        } else {
            self.inner.slot.finish();
        }
    }

    /// Whether [`Self::start`] has been called.
    #[must_use]
    pub fn is_started(&self) -> bool {
        self.inner.started.load(Ordering::Acquire)
    }
}

impl Drop for TitleUpgradeInner {
    fn drop(&mut self) {
        // A started worker owns its slot through the spawned task and finishes
        // it on completion. Only an unstarted, discarded upgrade releases
        // waiters here.
        if !self.started.load(Ordering::Acquire) {
            self.slot.finish();
        }
    }
}

/// A type-erased value whose final release is moved off the dropping thread.
type DeferredDrop = Box<dyn Any + Send + 'static>;

/// Name of the shared reaper thread that releases deferred values.
const REAPER_THREAD_NAME: &str = "title-store-reaper";

/// Name of the one-shot thread that releases a value the shared reaper refused.
const FALLBACK_REAPER_THREAD_NAME: &str = "title-store-reaper-fallback";

/// Sender for final releases that must never run inside a caller-held lock.
///
/// The reaper thread is started once and only ever drops queued values, so a
/// title future collected on a thread that holds a store or connection lock
/// cannot wait for that same lock while releasing the handle. The channel is
/// unbounded and its sender lives for the rest of the process, so a send never
/// waits and the channel closes only if the reaper thread itself dies.
fn deferred_drop_sender() -> Option<&'static mpsc::Sender<DeferredDrop>> {
    static SENDER: OnceLock<Option<mpsc::Sender<DeferredDrop>>> = OnceLock::new();
    SENDER
        .get_or_init(|| {
            let (sender, receiver) = mpsc::channel::<DeferredDrop>();
            let spawned = std::thread::Builder::new()
                .name(REAPER_THREAD_NAME.to_owned())
                .spawn(move || {
                    while let Ok(value) = receiver.recv() {
                        drop(value);
                    }
                });
            match spawned {
                Ok(_) => Some(sender),
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "could not start the title-store reaper thread; deferred releases will use \
                         one-shot threads"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Queue `value` for release off the calling thread, whatever it takes.
///
/// The shared reaper owns the release whenever its channel accepts the value.
/// When the reaper could not start, or its channel has closed because the
/// thread died, a dedicated one-shot thread is spawned for this release
/// alone. Should even thread creation fail, the value is leaked: the process
/// is out of resources either way, and a leaked handle costs memory where an
/// inline release could block the caller on a lock it already holds. The one
/// outcome this function never produces is releasing `value` on the calling
/// thread.
fn defer_drop<T: Any + Send + 'static>(value: T) {
    let boxed: DeferredDrop = Box::new(value);
    let refused = match deferred_drop_sender() {
        Some(sender) => sender.send(boxed).err().map(|error| error.0),
        None => Some(boxed),
    };
    if let Some(value) = refused {
        release_on_fallback_thread(value);
    }
}

/// Release `value` on a fresh one-shot thread, or leak it when none can start.
///
/// The value travels through a private channel rather than the thread closure,
/// so a failed spawn drops only the unused receiver and the value stays with
/// this thread until a thread is known to exist for it. A successful spawn
/// hands the receiver to that thread, after which a send can fail only if the
/// thread died before receiving; the value is then leaked as well.
fn release_on_fallback_thread(value: DeferredDrop) {
    let (sender, receiver) = mpsc::channel::<DeferredDrop>();
    let spawned = std::thread::Builder::new()
        .name(FALLBACK_REAPER_THREAD_NAME.to_owned())
        .spawn(move || {
            for value in receiver {
                drop(value);
            }
        });
    let undeliverable = match spawned {
        Ok(_handle) => sender.send(value).err().map(|error| error.0),
        Err(error) => {
            tracing::error!(
                %error,
                "could not start a fallback title-store reaper thread; leaking one deferred value"
            );
            Some(value)
        }
    };
    if let Some(value) = undeliverable {
        std::mem::forget(value);
    }
}

/// One title worker's reference to the shared state store.
///
/// A worker may be cancelled before its first poll, or collected while the
/// collector holds a store or connection lock. Every handle therefore queues a
/// reference for the reaper thread before its own field is released, keeping
/// the final connection teardown off that lock-holding thread.
#[derive(Clone)]
struct StoreHandle(Arc<StateStore>);

impl StoreHandle {
    /// Wrap `store` after making sure the reaper that will release it exists.
    ///
    /// Starting the reaper here, before the first handle is constructed, keeps
    /// every later release on the shared thread; a reaper that still had to be
    /// started from a release path would run on whatever thread dropped the
    /// handle first.
    fn new(store: Arc<StateStore>) -> Self {
        deferred_drop_sender();
        Self(store)
    }
}

impl std::ops::Deref for StoreHandle {
    type Target = StateStore;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref()
    }
}

impl Drop for StoreHandle {
    fn drop(&mut self) {
        defer_drop(Arc::clone(&self.0));
    }
}

/// Renames a chat whose opener named no topic from what the agent says during
/// that turn.
///
/// Progress updates write replaceable `derived` titles, since an early guess
/// can be wrong; the turn's answer writes the final `llm` title. One worker
/// runs at a time and keeps only the latest text. The opener's own title
/// worker is the first worker: until its reply reports `needs_context`, no
/// update is titled.
#[derive(Clone)]
pub struct TitleFollowup {
    inner: Arc<TitleFollowupInner>,
}

struct TitleFollowupInner {
    store: StoreHandle,
    session_id: Mutex<SessionId>,
    profile_home: String,
    user_message: String,
    title_preview: Option<String>,
    title_model: Option<TitleModel>,
    runtime: Mutex<TitleRuntime>,
    runtime_validator: Mutex<Option<RuntimeValidator>>,
    title_callback: Option<TitleCallback>,
    secrets: Option<Arc<SecretScope>>,
    auto_title_enabled: bool,
    model_upgrade_enabled: bool,
    upgrade_must_wait_for_turn: Mutex<bool>,
    state: Mutex<FollowupState>,
}

#[allow(clippy::struct_excessive_bools)]
struct FollowupState {
    needed: bool,
    content_attached: bool,
    progress_left: u8,
    pending: Option<(String, bool)>,
    closed: bool,
    working: bool,
    numbered: HashMap<String, String>,
    previous_worker: Option<Arc<WorkerSlot>>,
}

impl TitleFollowup {
    /// Create a follow-up worker for one chat turn.
    #[must_use]
    pub fn new(config: TitleFollowupConfig) -> Self {
        Self {
            inner: Arc::new(TitleFollowupInner {
                store: StoreHandle::new(config.store),
                session_id: Mutex::new(config.session_id),
                profile_home: config.profile_home,
                user_message: config.user_message,
                title_preview: config.title_preview,
                title_model: config.title_model,
                runtime: Mutex::new(config.runtime),
                runtime_validator: Mutex::new(config.runtime_validator),
                title_callback: config.title_callback,
                secrets: config.secrets,
                auto_title_enabled: config.auto_title_enabled,
                model_upgrade_enabled: config.model_upgrade_enabled,
                upgrade_must_wait_for_turn: Mutex::new(config.upgrade_must_wait_for_turn),
                state: Mutex::new(FollowupState {
                    needed: false,
                    content_attached: config.content_attached,
                    progress_left: MAX_PROGRESS_TITLES,
                    pending: None,
                    closed: false,
                    working: false,
                    numbered: HashMap::new(),
                    previous_worker: None,
                }),
            }),
        }
    }

    /// Current session identifier; callers refresh it after compression moves
    /// the chat to a new row.
    #[must_use]
    pub fn session_id(&self) -> SessionId {
        lock(&self.inner.session_id).clone()
    }

    /// Whether the opener already carried an image, recording, or attachment.
    #[must_use]
    pub fn content_attached(&self) -> bool {
        lock(&self.inner.state).content_attached
    }

    /// Whether the opener was flagged as needing follow-up context.
    #[must_use]
    pub fn needed(&self) -> bool {
        lock(&self.inner.state).needed
    }

    fn set_needed(&self, needed: bool) {
        lock(&self.inner.state).needed = needed;
    }

    /// Watch the opener's title worker and queue it as this chat's latest worker.
    pub fn watch(&self, upgrade: &TitleUpgrade) {
        lock(&self.inner.state).working = true;
        let session_id = self.session_id();
        let previous = queue_chat_worker(&self.inner.profile_home, &session_id, &upgrade.slot());
        if let Some(previous) = previous {
            lock(&self.inner.state).previous_worker = Some(previous);
        }
    }

    /// The opener is only an attachment, with no text to title: name an
    /// unnamed chat from the reply.
    pub fn expect_answer(&self) {
        lock(&self.inner.state).content_attached = true;
        let needed = self.inner.auto_title_enabled
            && self.inner.model_upgrade_enabled
            && self.inner.title_model.is_some()
            && session_is_untitled(&self.inner.store, &self.session_id());
        lock(&self.inner.state).needed = needed;
    }

    /// Wait for the previous turn's title worker of this chat, so its answer
    /// names the chat before this turn may.
    pub async fn wait_for_previous_turn(&self) {
        let worker = lock(&self.inner.state).previous_worker.take();
        if let Some(worker) = worker {
            worker.wait().await;
        }
    }

    /// Re-bind the session and runtime after compression moves the chat to a
    /// new row or model failover changes the active route.
    pub fn follow(
        &self,
        session_id: &SessionId,
        runtime: TitleRuntime,
        validator: Option<RuntimeValidator>,
    ) {
        *lock(&self.inner.session_id) = session_id.clone();
        *lock(&self.inner.runtime) = runtime;
        *lock(&self.inner.runtime_validator) = validator;
    }

    /// Re-bind the session and runtime from the live agent state.
    pub(crate) fn follow_agent(&self, agent: &AIAgent, session_id: &SessionId) {
        let (runtime, validator) = agent.title_runtime_snapshot(session_id);
        self.follow(session_id, runtime, Some(validator));
        *lock(&self.inner.upgrade_must_wait_for_turn) =
            title_upgrade_must_wait_for_turn(agent.config());
    }

    /// Return the runtime snapshot and validator a request made now should use.
    #[must_use]
    pub fn runtime(&self) -> (TitleRuntime, Option<RuntimeValidator>) {
        (
            lock(&self.inner.runtime).clone(),
            lock(&self.inner.runtime_validator).clone(),
        )
    }

    /// Offer one mid-turn progress update while the follow-up needs context.
    pub fn progress(&self, text: &str) {
        let should_offer = {
            let state = lock(&self.inner.state);
            (state.needed || state.working) && state.progress_left > 0
        };
        if should_offer && !*lock(&self.inner.upgrade_must_wait_for_turn) {
            self.offer(text, false);
        }
    }

    /// Offer the turn's final answer as the final title source.
    pub fn answer(&self, text: &str) {
        self.offer(text, true);
    }

    fn offer(&self, text: &str, final_flag: bool) {
        {
            let mut state = lock(&self.inner.state);
            if state.closed || text.trim().is_empty() || !(state.needed || state.working) {
                return;
            }
            state.closed = final_flag;
            state.pending = Some((text.to_owned(), final_flag));
            if state.working {
                return;
            }
            if self.inner.title_model.is_none() {
                state.pending = None;
                return;
            }
            state.working = true;
        }
        let slot = WorkerSlot::new();
        let session_id = self.session_id();
        let previous = queue_chat_worker(&self.inner.profile_home, &session_id, &slot);
        if let Some(previous) = previous {
            lock(&self.inner.state).previous_worker = Some(previous);
        }
        let followup = self.clone();
        spawn_title_worker(slot, Box::pin(async move { followup.drain().await }));
    }

    /// Title from the latest text until none is left.
    pub async fn drain(&self) {
        self.wait_for_previous_turn().await;
        loop {
            let pending = {
                let mut state = lock(&self.inner.state);
                let pending = state.pending.take();
                if pending.is_none() || !state.needed {
                    state.working = false;
                    return;
                }
                pending
            };
            let Some((text, final_flag)) = pending else {
                continue;
            };
            self.retitle(&text, final_flag).await;
        }
    }

    async fn retitle(&self, text: &str, final_flag: bool) {
        let Some(visible) = visible_commentary_for_title(text) else {
            return;
        };
        let found = redact_for_egress(&visible, self.inner.secrets.as_deref(), true);
        if found.trim().is_empty() || is_no_reply_notice(&found) {
            return;
        }
        let session_id = self.session_id();
        let has_budget = {
            let state = lock(&self.inner.state);
            state.needed && (final_flag || state.progress_left > 0)
        };
        if !has_budget || has_upgraded_title(&self.inner.store, &session_id) {
            return;
        }
        {
            let mut state = lock(&self.inner.state);
            state.progress_left = state.progress_left.saturating_sub(1);
        }
        let Some(title_model) = self.inner.title_model.as_ref() else {
            return;
        };
        let (runtime, validator) = self.runtime();
        let reply = request_title(
            title_model,
            &self.inner.user_message,
            TitleRequestOptions {
                enabled: true,
                title_preview: self.inner.title_preview.clone(),
                found: Some(found),
                runtime_validator: validator,
                failure_callback: None,
                session_id: Some(session_id.clone()),
                lineage_root: runtime.lineage_root.clone(),
            },
        )
        .await;
        record_title_usage(&self.inner.store, &session_id, reply.usage);
        let Some(reply_title) = reply.title else {
            return;
        };
        if reply.needs_context || reply_title.trim().is_empty() {
            return;
        }
        let source = if final_flag {
            TitleSource::Llm
        } else {
            TitleSource::Derived
        };
        let title = lock(&self.inner.state)
            .numbered
            .get(&reply_title)
            .cloned()
            .unwrap_or_else(|| reply_title.clone());
        match persist_session_title(&self.inner.store, &session_id, &title, source, true) {
            Ok(Some(persisted)) => {
                {
                    let mut state = lock(&self.inner.state);
                    state.numbered.insert(reply_title, persisted.clone());
                    state.progress_left = 0;
                }
                notify_title(self.inner.title_callback.as_ref(), &persisted, source);
            }
            Ok(None) => {}
            Err(_) => {
                tracing::warn!("follow-up title failed; the chat keeps its current name");
            }
        }
    }
}

/// Return the effective title settings from configuration.
#[must_use]
pub fn title_settings(config: &HermesConfig) -> TitleSettings {
    let route = title_route(config);
    TitleSettings {
        enabled: route.and_then(|route| route.enabled).unwrap_or(true),
        model_upgrade_enabled: route
            .and_then(|route| route.model_upgrade_enabled)
            .unwrap_or(true),
        language: route
            .and_then(|route| route.language.clone())
            .unwrap_or_default(),
    }
}

fn title_route(config: &HermesConfig) -> Option<&hermes_core::AuxiliaryRouteConfig> {
    config
        .auxiliary
        .get("title_generation")
        .or_else(|| config.auxiliary.get("title"))
}

/// Return whether a title call would share the turn's self-hosted endpoint.
#[must_use]
pub fn title_upgrade_must_wait_for_turn(config: &HermesConfig) -> bool {
    let provider = canonical_provider_name(&config.provider);
    if !is_self_hosted_provider(&provider) {
        return false;
    }
    let main_base_url = config
        .base_url
        .as_deref()
        .unwrap_or_default()
        .trim()
        .trim_end_matches('/');
    let route = title_route(config);
    let pinned_provider = route
        .and_then(|route| route.provider.as_deref())
        .unwrap_or_default()
        .trim();
    if !pinned_provider.is_empty() && !pinned_provider.eq_ignore_ascii_case("auto") {
        let pinned = canonical_provider_name(pinned_provider);
        if !title_pin_may_share_endpoint(&pinned, &provider) {
            return false;
        }
    }
    let pinned_base_url = route
        .and_then(|route| route.base_url.as_deref())
        .unwrap_or_default()
        .trim()
        .trim_end_matches('/');
    pinned_base_url.is_empty() || pinned_base_url == main_base_url
}

fn is_self_hosted_provider(provider: &str) -> bool {
    let normalized = canonical_provider_name(provider);
    matches!(
        normalized.as_str(),
        "custom" | "lmstudio" | "local" | "ollama" | "vllm"
    ) || normalized.starts_with("custom:")
}

fn title_pin_may_share_endpoint(pinned: &str, main: &str) -> bool {
    if is_self_hosted_provider(pinned) {
        return true;
    }
    if pinned.eq_ignore_ascii_case(main) {
        return true;
    }
    let normalize = |value: &str| value.trim().to_ascii_lowercase().replace(['-', '_'], " ");
    let normalized_main = normalize(main);
    let normalized_pinned = normalize(pinned);
    normalized_main
        .strip_prefix("custom:")
        .is_some_and(|name| normalize(name) == normalized_pinned)
}

/// Build the runtime snapshot and failover validator for one turn's title calls.
#[must_use]
pub fn title_runtime(agent: &AIAgent, session_id: &SessionId) -> (TitleRuntime, RuntimeValidator) {
    agent.title_runtime_snapshot(session_id)
}

/// Resolve the root session of `session_id`'s parent lineage chain.
///
/// Missing rows and malformed cycles stop at the last distinct id, so an
/// auxiliary attribution tag can always be attached without failing titling.
#[must_use]
pub(crate) fn lineage_root_for(store: &StateStore, session_id: &SessionId) -> SessionId {
    let mut current = session_id.clone();
    let mut visited = vec![current.clone()];
    loop {
        let parent = store
            .get_session(&current)
            .ok()
            .flatten()
            .and_then(|session| session.parent_session_id);
        let Some(parent) = parent else {
            return current;
        };
        if visited.len() > 1_024 || visited.contains(&parent) {
            return current;
        }
        visited.push(parent.clone());
        current = parent;
    }
}

/// Ask the title model for a title from the opening message alone, or from
/// `found` (what the agent has said since) when the opener named no topic.
#[allow(clippy::needless_pass_by_value)]
pub async fn request_title(
    model: &TitleModel,
    user_message: &str,
    options: TitleRequestOptions,
) -> TitleReply {
    if !options.enabled {
        tracing::debug!("auto-title skipped: auxiliary.title_generation.enabled=false");
        return TitleReply::default();
    }
    if let Some(validator) = &options.runtime_validator {
        let valid =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| validator())).unwrap_or(true);
        if !valid {
            tracing::debug!("title generation skipped: runtime validator returned false");
            return TitleReply::default();
        }
    }
    let found = options
        .found
        .as_deref()
        .map(str::trim)
        .filter(|found| !found.is_empty());
    if found.is_none()
        && attachment_only_opener(user_message)
        && !is_titleable_user_message(user_message, options.title_preview.as_deref())
    {
        return TitleReply::default();
    }
    if found.is_some_and(is_no_reply_notice) {
        return TitleReply::default();
    }
    let user_snippet = match found {
        Some(found) => followup_title_input(user_message, found),
        None => build_title_input(user_message, options.title_preview.as_deref()),
    };
    let user_snippet = redact_for_egress(&user_snippet, None, true);
    if user_snippet.trim().is_empty()
        || (options.title_preview.is_none() && attachment_only_opener(&user_snippet))
    {
        return TitleReply::default();
    }
    let prompt = title_prompt(&model.language);
    let auxiliary_metadata = title_auxiliary_metadata(&options);
    let request = ChatRequest {
        model: model.model.clone(),
        messages: vec![Message::system(prompt), Message::user(user_snippet.clone())],
        tools: Vec::new(),
        max_tokens: Some(TITLE_MAX_TOKENS),
        temperature: None,
        stream: false,
        reasoning_effort: Some("none".to_owned()),
        thinking_budget: None,
        tool_choice: None,
        service_tier: None,
        response_format: Some(title_response_format()),
        extra_body: std::collections::BTreeMap::new(),
        auxiliary_metadata,
        watched_turn_fast_retry: None,
    };
    let completion = model.provider.complete(&request, None);
    let response = match model.timeout {
        Some(timeout) => match tokio::time::timeout(timeout, completion).await {
            Ok(Ok(response)) => response,
            Ok(Err(error)) => {
                report_title_failure(&error.to_string(), options.failure_callback.as_ref());
                return TitleReply::default();
            }
            Err(_) => {
                report_title_failure(
                    "title generation timed out",
                    options.failure_callback.as_ref(),
                );
                return TitleReply::default();
            }
        },
        None => match completion.await {
            Ok(response) => response,
            Err(error) => {
                report_title_failure(&error.to_string(), options.failure_callback.as_ref());
                return TitleReply::default();
            }
        },
    };

    let (mut raw_title, mut needs_context) = extract_title_text(&response.message.content);
    if raw_title.is_empty() && !needs_context {
        let (reasoning_title, reasoning_context) =
            title_from_reasoning(response.message.reasoning.as_deref());
        raw_title = reasoning_title;
        needs_context = reasoning_context;
    }
    let mut title = clean_title(&raw_title);
    if title.is_none() && response.finish_reason == "length" {
        tracing::warn!(
            "title generation ended with finish_reason=length before returning a usable title"
        );
    }
    if let Some(current) = title.as_deref() {
        if is_answer_shaped(&collapse_whitespace(&raw_title)) {
            tracing::debug!("rejecting answer-shaped title output");
            title = None;
        } else if is_prompt_example_echo(current) {
            tracing::debug!("rejecting prompt-example echo title");
            title = None;
        } else if is_no_reply_notice_title(current) {
            tracing::debug!("rejecting no-reply notice title");
            title = None;
        }
    }
    TitleReply {
        title,
        needs_context,
        usage: response.usage,
    }
}

fn title_auxiliary_metadata(options: &TitleRequestOptions) -> Option<Value> {
    if options.session_id.is_none() && options.lineage_root.is_none() {
        return None;
    }
    let mut metadata = serde_json::Map::new();
    if let Some(session_id) = &options.session_id {
        metadata.insert("session_id".to_owned(), Value::String(session_id.0.clone()));
    }
    if let Some(lineage_root) = &options.lineage_root {
        metadata.insert(
            "conversation_id".to_owned(),
            Value::String(lineage_root.0.clone()),
        );
        metadata.insert(
            "lineage_root".to_owned(),
            Value::String(lineage_root.0.clone()),
        );
    }
    Some(Value::Object(metadata))
}

fn record_title_usage(store: &StateStore, session_id: &SessionId, usage: TokenUsage) {
    if usage == TokenUsage::default() {
        return;
    }
    if let Err(error) = store.add_existing_session_usage(session_id, usage) {
        tracing::debug!(
            error = %Redactor::redact_text(&error.to_string(), None),
            "failed to record title-call token usage"
        );
    }
}

/// Thin wrapper returning only the title from [`request_title`].
pub async fn generate_title(
    model: &TitleModel,
    user_message: &str,
    options: TitleRequestOptions,
) -> Option<String> {
    request_title(model, user_message, options).await.title
}

/// Combine the opening text with a bounded Desktop-generated paste preview.
#[must_use]
pub fn build_title_input(user_message: &str, title_preview: Option<&str>) -> String {
    let message = summarize_user_message(user_message);
    let preview = title_preview.unwrap_or_default().trim();
    if preview.is_empty() {
        return truncate_chars(&message, MAX_TITLE_INPUT_CHARS).to_owned();
    }
    let message = match CONTEXT_FOOTER_RE.as_ref() {
        Some(pattern) => pattern.replace_all(&message, "").trim().to_owned(),
        None => message,
    };
    if attachment_only_opener(&message) {
        return truncate_chars(preview, MAX_TITLE_INPUT_CHARS).to_owned();
    }
    let message_chars = message.chars().count();
    let message_budget = message_chars.min(MAX_TITLE_INPUT_CHARS / 2);
    let label_chars = PASTE_PREVIEW_LABEL.chars().count();
    let preview_budget = MAX_TITLE_INPUT_CHARS.saturating_sub(message_budget + label_chars);
    if preview_budget == 0 {
        return truncate_chars(&message, MAX_TITLE_INPUT_CHARS).to_owned();
    }
    let mut combined = String::new();
    combined.push_str(truncate_chars(&message, message_budget));
    combined.push_str(PASTE_PREVIEW_LABEL);
    combined.push_str(truncate_chars(preview, preview_budget));
    combined
}

/// Whether `user_message` can title a session.
///
/// Machine-authored openers and attachment-only file drops without a paste
/// preview return `false`.
#[must_use]
pub fn is_titleable_user_message(user_message: &str, title_preview: Option<&str>) -> bool {
    if user_message.trim().is_empty() {
        return false;
    }
    let trimmed = user_message.trim_start();
    if MACHINE_PREFIXES
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
    {
        return false;
    }
    if summarize_user_message(user_message).trim().is_empty() {
        return false;
    }
    if attachment_only_opener(user_message) {
        return title_preview.is_some_and(|preview| is_titleable_user_message(preview, None));
    }
    true
}

/// Instant deterministic title from the first meaningful line of the opener.
#[must_use]
pub fn derive_title(user_message: &str, title_preview: Option<&str>) -> Option<String> {
    if attachment_only_opener(user_message)
        && !is_titleable_user_message(user_message, title_preview)
    {
        return None;
    }
    let input = build_title_input(user_message, title_preview);
    let line = collapse_whitespace(first_line(&input));
    if line.is_empty() {
        return None;
    }
    if line.chars().count() <= MAX_DERIVED_TITLE_CHARS {
        return Some(line);
    }
    let mut cut = truncate_chars(&line, MAX_DERIVED_TITLE_CHARS);
    if let Some(space) = cut.rfind(' ')
        && cut
            .get(..space)
            .is_some_and(|prefix| prefix.chars().count() > MAX_DERIVED_TITLE_CHARS / 2)
    {
        cut = cut.get(..space).unwrap_or(cut);
    }
    let trimmed = cut.trim_end_matches([' ', ',', '.', ';', ':', '-', '\u{2014}']);
    (!trimmed.is_empty()).then(|| format!("{trimmed}…"))
}

/// Write the instant derived title inline, keeping any existing placeholder.
pub fn apply_instant_title(
    store: &StateStore,
    session_id: &SessionId,
    user_message: &str,
    title_preview: Option<&str>,
    title_callback: Option<&TitleCallback>,
) -> Option<String> {
    if !is_titleable_user_message(user_message, title_preview) {
        return None;
    }
    let title = derive_title(user_message, title_preview)?;
    match persist_session_title(store, session_id, &title, TitleSource::Derived, false) {
        Ok(Some(persisted)) => {
            notify_title(title_callback, &persisted, TitleSource::Derived);
            Some(persisted)
        }
        Ok(None) | Err(_) => None,
    }
}

/// Title a delegate run `Subagent: <goal's first line>` at `derived` authority.
///
/// No model call runs: fan-outs are named from their first goal, and a later
/// goal never replaces that first placeholder.
#[must_use]
pub fn apply_subagent_title(
    store: &StateStore,
    session_id: &SessionId,
    goal: &str,
) -> Option<String> {
    if !is_titleable_user_message(goal, None) {
        return None;
    }
    let derived = derive_title(goal, None)?;
    let title = format!("Subagent: {derived}");
    persist_session_title(store, session_id, &title, TitleSource::Derived, false)
        .ok()
        .flatten()
}

/// Instant inline title followed by a background model upgrade.
#[allow(clippy::needless_pass_by_value)]
pub fn maybe_auto_title(
    store: Arc<StateStore>,
    session_id: &SessionId,
    user_message: &str,
    options: AutoTitleOptions,
) -> AutoTitleOutcome {
    if user_message.is_empty() {
        return AutoTitleOutcome::default();
    }
    if options.user_message_count > 1 {
        let upgraded = has_upgraded_title(&store, session_id);
        let untitled = session_is_untitled(&store, session_id);
        if upgraded || (options.user_message_count > 3 && !untitled) {
            return AutoTitleOutcome::default();
        }
    }
    let preview = options.title_preview.as_deref();
    if !is_titleable_user_message(user_message, preview) {
        if let Some(followup) = &options.followup
            && attachment_only_opener(user_message)
        {
            followup.expect_answer();
        }
        return AutoTitleOutcome::default();
    }
    if !options.auto_title_enabled {
        tracing::debug!("auto-title skipped: auxiliary.title_generation.enabled=false");
        return AutoTitleOutcome::default();
    }
    let instant_title = apply_instant_title(
        &store,
        session_id,
        user_message,
        preview,
        options.title_callback.as_ref(),
    );
    if !options.model_upgrade_enabled {
        tracing::debug!("instant title persisted; model upgrade disabled");
        return AutoTitleOutcome {
            instant_title,
            ..AutoTitleOutcome::default()
        };
    }
    let Some(title_model) = options.title_model.clone() else {
        return AutoTitleOutcome {
            instant_title,
            ..AutoTitleOutcome::default()
        };
    };
    let worker = AutoTitleSession {
        store: StoreHandle::new(Arc::clone(&store)),
        session_id: session_id.clone(),
        user_message: user_message.to_owned(),
        title_preview: options.title_preview.clone(),
        title_model,
        runtime_validator: options.runtime_validator.clone(),
        title_callback: options.title_callback.clone(),
        failure_callback: options.failure_callback.clone(),
        runtime: options.runtime.clone(),
        followup: options.followup.clone(),
        auto_title_enabled: options.auto_title_enabled,
    };
    let upgrade = TitleUpgrade::from_future(Box::pin(async move {
        auto_title_session(worker).await;
    }));
    if let Some(followup) = &options.followup {
        followup.watch(&upgrade);
    }
    if options.upgrade_must_wait_for_turn {
        tracing::debug!(
            "auto-title upgrade deferred past the turn: shares the self-hosted endpoint with the main request"
        );
        return AutoTitleOutcome {
            instant_title,
            upgrade_started: false,
            deferred_upgrade: Some(upgrade),
        };
    }
    upgrade.start();
    AutoTitleOutcome {
        instant_title,
        upgrade_started: true,
        deferred_upgrade: None,
    }
}

/// Offer one of the agent's mid-turn updates to the title follow-up.
///
/// Text before the first tool result says what the agent will look at, not
/// what it found, unless the opener carried content itself. A reply a plugin
/// is holding back stays out of the title.
pub fn offer_title_progress(agent: &AIAgent, session_id: &SessionId, text: &str, after_tool: bool) {
    if agent.is_title_stream_held(session_id) {
        return;
    }
    let Some(followup) = agent.title_followup(session_id) else {
        return;
    };
    if !(after_tool || followup.content_attached()) {
        return;
    }
    followup.follow_agent(agent, session_id);
    followup.progress(text);
}

/// [`offer_title_progress`] for the assistant row a tool round just appended.
pub fn note_title_progress(
    agent: &AIAgent,
    session_id: &SessionId,
    messages: &[Message],
    assistant: &Message,
) {
    if agent.title_followup(session_id).is_none() {
        return;
    }
    let text = visible_commentary_for_title(&assistant.content).unwrap_or_default();
    let previous_is_tool = messages.len() >= 2 && messages[messages.len() - 2].role == Role::Tool;
    offer_title_progress(agent, session_id, &text, previous_is_tool);
}

/// Give the title follow-up the turn's final answer.
///
/// A stopped, failed, vetoed, empty, or no-reply turn settles nothing.
pub fn settle_title_from_answer(
    agent: &AIAgent,
    session_id: &SessionId,
    final_response: Option<&str>,
    stopped: bool,
) {
    if stopped {
        return;
    }
    let Some(followup) = agent.title_followup(session_id) else {
        return;
    };
    let Some(final_response) = final_response else {
        return;
    };
    if final_response.trim().is_empty() || is_no_reply_notice(final_response) {
        return;
    }
    followup.follow_agent(agent, session_id);
    followup.answer(final_response);
}

/// Start a title upgrade that was held back to avoid sharing a self-hosted
/// endpoint with the turn's main request.
pub fn start_deferred_title_upgrade(agent: &AIAgent, session_id: &SessionId) {
    let Some(upgrade) = agent.take_deferred_title_upgrade(session_id) else {
        return;
    };
    if let Some(followup) = agent.title_followup(session_id) {
        followup.follow_agent(agent, session_id);
    }
    upgrade.start();
}

/// Redact text before it leaves the process toward a title model.
///
/// [`Redactor::redact_text`] removes configured secrets, credential shapes,
/// and URL userinfo. With `urls = true`, credential-named URL query parameters
/// are masked as well.
#[must_use]
pub fn redact_for_egress(text: &str, secrets: Option<&SecretScope>, urls: bool) -> String {
    let redacted = Redactor::redact_text(text, secrets);
    if !urls {
        return redacted;
    }
    let Some(pattern) = URL_QUERY_SECRET_RE.as_ref() else {
        return redacted;
    };
    pattern
        .replace_all(&redacted, |captures: &regex::Captures<'_>| {
            let prefix = captures.get(1).map_or("", |matched| matched.as_str());
            format!("{prefix}[REDACTED]")
        })
        .into_owned()
}

/// Wait (bounded) for every background title worker to finish.
pub async fn wait_for_title_upgrades(timeout: Duration) {
    let tracker = title_workers_tracker();
    let deadline = tokio::time::Instant::now() + timeout;
    let mut rx = tracker.changed.subscribe();
    loop {
        if *rx.borrow_and_update() == 0 {
            return;
        }
        if tokio::time::timeout_at(deadline, rx.changed())
            .await
            .is_err()
        {
            return;
        }
    }
}

/// Reset per-turn title state and start automatic titling for one opener.
///
/// This is the turn engine's entry point after the user row has been
/// persisted. It never fails the turn.
///
/// A one-shot agent and a session on one of [`UNTITLED_PLATFORMS`] keep
/// their existing title untouched: no request is built, no worker starts,
/// and the title route is never contacted.
pub(crate) fn maybe_title_session_at_turn_start(
    agent: &AIAgent,
    session_id: &SessionId,
    platform: &str,
    user_text: &str,
    title_preview: Option<&str>,
    messages: &[Message],
    delegation_depth: usize,
) {
    agent.install_title_followup(session_id, None);
    agent.install_deferred_title_upgrade(session_id, None);
    // Nothing shows a one-shot's or a cron run's title, and the call is a
    // second paid request on the provider route.
    if agent.is_oneshot() || is_untitled_platform(platform) {
        return;
    }
    let Some(title_model) = agent.title_model() else {
        // Agents built without a title route (including scripted transports)
        // keep their existing titles untouched.
        return;
    };
    if delegation_depth > 0 || matches!(platform, "subagent" | "delegate") {
        let _ = apply_subagent_title(agent.store_handle().as_ref(), session_id, user_text);
        return;
    }
    let settings = title_settings(agent.config());
    let (runtime, validator) = agent.title_runtime_snapshot(session_id);
    let content_attached = opener_attaches_content(user_text);
    let followup = TitleFollowup::new(TitleFollowupConfig {
        store: Arc::clone(agent.store_handle()),
        session_id: session_id.clone(),
        profile_home: agent.agent_config().home.root().display().to_string(),
        user_message: user_text.to_owned(),
        content_attached,
        title_preview: title_preview.map(str::to_owned),
        title_model: Some(title_model.clone()),
        runtime: runtime.clone(),
        runtime_validator: Some(validator.clone()),
        title_callback: None,
        secrets: Some(agent.secrets()),
        auto_title_enabled: settings.enabled,
        model_upgrade_enabled: settings.model_upgrade_enabled,
        upgrade_must_wait_for_turn: title_upgrade_must_wait_for_turn(agent.config()),
    });
    agent.install_title_followup(session_id, Some(followup.clone()));
    if is_media_only_opener(user_text) {
        followup.expect_answer();
        return;
    }
    if user_text.trim().is_empty() {
        return;
    }
    let user_message_count = messages
        .iter()
        .filter(|message| {
            message.role == Role::User && is_titleable_user_message(&message.content, title_preview)
        })
        .take(4)
        .count()
        .max(1);
    let outcome = maybe_auto_title(
        Arc::clone(agent.store_handle()),
        session_id,
        user_text,
        AutoTitleOptions {
            title_preview: title_preview.map(str::to_owned),
            followup: Some(followup),
            title_model: Some(title_model),
            runtime: Some(runtime),
            runtime_validator: Some(validator),
            title_callback: None,
            failure_callback: None,
            user_message_count,
            auto_title_enabled: settings.enabled,
            model_upgrade_enabled: settings.model_upgrade_enabled,
            upgrade_must_wait_for_turn: title_upgrade_must_wait_for_turn(agent.config()),
        },
    );
    if let Some(upgrade) = outcome.deferred_upgrade {
        agent.install_deferred_title_upgrade(session_id, Some(upgrade));
    }
}

/// Internal opener-to-model upgrade worker payload.
struct AutoTitleSession {
    store: StoreHandle,
    session_id: SessionId,
    user_message: String,
    title_preview: Option<String>,
    title_model: TitleModel,
    runtime: Option<TitleRuntime>,
    runtime_validator: Option<RuntimeValidator>,
    title_callback: Option<TitleCallback>,
    failure_callback: Option<TitleFailureCallback>,
    followup: Option<TitleFollowup>,
    auto_title_enabled: bool,
}

#[allow(clippy::needless_pass_by_value)]
async fn auto_title_session(session: AutoTitleSession) {
    async {
        if let Some(followup) = &session.followup {
            followup.wait_for_previous_turn().await;
        }
        if has_upgraded_title(&session.store, &session.session_id) {
            return;
        }
        let validator = session.followup.as_ref().map_or_else(
            || session.runtime_validator.clone(),
            |followup| followup.runtime().1,
        );
        let lineage_root = session
            .followup
            .as_ref()
            .and_then(|followup| followup.runtime().0.lineage_root)
            .or_else(|| {
                session
                    .runtime
                    .as_ref()
                    .and_then(|runtime| runtime.lineage_root.clone())
            });
        let reply = request_title(
            &session.title_model,
            &session.user_message,
            TitleRequestOptions {
                enabled: session.auto_title_enabled,
                title_preview: session.title_preview.clone(),
                found: None,
                runtime_validator: validator,
                failure_callback: session.failure_callback.clone(),
                session_id: Some(session.session_id.clone()),
                lineage_root,
            },
        )
        .await;
        record_title_usage(&session.store, &session.session_id, reply.usage);
        let mut title = reply.title;
        let mut source = TitleSource::Llm;
        let mut replace = false;
        if let Some(followup) = &session.followup
            && reply.needs_context
        {
            followup.set_needed(true);
            source = TitleSource::Derived;
            replace = stored_title(&session.store, &session.session_id)
                == derive_title(&session.user_message, session.title_preview.as_deref());
        } else if title.as_deref().is_some_and(is_provisional_greeting_title) {
            source = TitleSource::Derived;
        }
        if title.is_none() {
            title = derive_title(&session.user_message, session.title_preview.as_deref());
            source = TitleSource::Derived;
        }
        let Some(title) = title else {
            return;
        };
        match persist_session_title(&session.store, &session.session_id, &title, source, replace) {
            Ok(Some(persisted)) => {
                notify_title(session.title_callback.as_ref(), &persisted, source);
            }
            Ok(None) => {}
            Err(error) => {
                tracing::debug!(
                    error = %Redactor::redact_text(&error.to_string(), None),
                    "failed to set auto-generated title"
                );
            }
        }
    }
    .await;
    if let Some(followup) = &session.followup {
        followup.drain().await;
    }
}

fn persist_session_title(
    store: &StateStore,
    session_id: &SessionId,
    title: &str,
    source: TitleSource,
    replace: bool,
) -> HermesResult<Option<String>> {
    if source == TitleSource::Derived && !replace && has_derived_title(store, session_id) {
        return Ok(None);
    }
    store.set_auto_title(session_id, title, source)
}

fn has_upgraded_title(store: &StateStore, session_id: &SessionId) -> bool {
    match store.get_title(session_id) {
        Err(_) | Ok(None) => true,
        Ok(Some(title)) if title.trim().is_empty() => false,
        Ok(Some(_)) => match store.get_title_source(session_id) {
            Ok(Some(TitleSource::Derived) | None) => false,
            Ok(Some(TitleSource::Llm | TitleSource::User)) | Err(_) => true,
        },
    }
}

fn has_derived_title(store: &StateStore, session_id: &SessionId) -> bool {
    matches!(
        store.get_title_source(session_id),
        Ok(Some(TitleSource::Derived))
    )
}

fn stored_title(store: &StateStore, session_id: &SessionId) -> Option<String> {
    match store.get_title(session_id) {
        Ok(Some(title)) => Some(title.trim().to_owned()),
        Ok(None) | Err(_) => None,
    }
}

fn session_is_untitled(store: &StateStore, session_id: &SessionId) -> bool {
    matches!(store.get_title(session_id), Ok(Some(title)) if title.trim().is_empty())
}

fn notify_title(callback: Option<&TitleCallback>, title: &str, source: TitleSource) {
    let Some(callback) = callback else {
        return;
    };
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback(title, source)));
}

fn report_title_failure(message: &str, callback: Option<&TitleFailureCallback>) {
    let redacted = Redactor::redact_text(message, None);
    tracing::warn!(error = %redacted, "title generation failed");
    let Some(callback) = callback else {
        return;
    };
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        callback("title generation", &redacted);
    }));
}

fn title_prompt(language: &str) -> String {
    let language = language.trim();
    let language_rule = if language.is_empty() {
        "- Write the title in the same language as the user's message.".to_owned()
    } else {
        format!("- Write the title in {language}.")
    };
    let mut prompt = String::new();
    prompt.push_str(
        "You name chat sessions. Given the user's opening message, write a title that lets them find this conversation again in a list.\n\nRules:\n- 3 to 7 words, sentence case (capitalize only the first word and proper nouns).\n- Name what the user wants DONE, not that they asked a question.\n- Start with the subject. Skip lead-ins such as Investigate, Review, or Check status of.\n- Keep technical terms, filenames, numbers, and error codes exact, but never use a long ID from a link.\n- Drop filler words: the, this, my, a, an.\n- No trailing punctuation, no quotes, no tool names, no 'Title:' prefix.\n- Never answer the message. Name it.\n- Always produce something, even for a bare greeting.\n- Set needs_context to true when the message only points at something you cannot see (a link, an ID, an attachment, 'this') and does not say what it is about. A login or error page is not the topic. Otherwise, and for a greeting, set it to false.\n",
    );
    prompt.push_str(&language_rule);
    prompt.push('\n');
    for example in PROMPT_GOOD_EXAMPLES {
        let _ = writeln!(
            prompt,
            "Good: {{\"title\": \"{example}\", \"needs_context\": false}}"
        );
    }
    let _ = writeln!(
        prompt,
        "Too vague: {{\"title\": \"{PROMPT_VAGUE_EXAMPLE}\"}}"
    );
    prompt.push_str(
        "Too long: {\"title\": \"Investigate and fix the issue where the login button does not respond on mobile devices\"}\n\nReturn one JSON object with exactly the two keys \"title\" (string) and \"needs_context\" (boolean), and no other keys. JSON only: {\"title\": \"...\", \"needs_context\": false}",
    );
    prompt
}

fn followup_title_input(user_message: &str, found: &str) -> String {
    let typed = if attachment_only_opener(user_message) {
        String::new()
    } else {
        let summarized = summarize_user_message(user_message);
        let without_footer = match CONTEXT_FOOTER_RE.as_ref() {
            Some(pattern) => pattern.replace_all(&summarized, "").trim().to_owned(),
            None => summarized,
        };
        truncate_chars(&without_footer, FOLLOWUP_OPENER_CHARS).to_owned()
    };
    let combined = format!("{typed}{FOLLOWUP_LABEL}{}", found.trim());
    truncate_chars(&combined, MAX_TITLE_INPUT_CHARS).to_owned()
}

fn summarize_user_message(user_message: &str) -> String {
    if user_message.is_empty() {
        return String::new();
    }
    let stripped = strip_control_wrappers(user_message);
    strip_attachment_folders(&stripped)
}

fn strip_control_wrappers(text: &str) -> String {
    let mut current = text.trim().to_owned();
    for _ in 0..(CONTROL_WRAPPERS.len() * 2) {
        let stripped = strip_one_wrapper(&current);
        if stripped == current {
            break;
        }
        current = stripped;
    }
    current
}

fn strip_one_wrapper(text: &str) -> String {
    let lowered = text.to_ascii_lowercase();
    for (open_tag, close_tag) in CONTROL_WRAPPERS {
        if !lowered.starts_with(open_tag) {
            continue;
        }
        let end = lowered.find(close_tag);
        return match end {
            Some(end) => {
                let trailing = text.get(end + close_tag.len()..).map_or_default(str::trim);
                if trailing.is_empty() {
                    text.get(open_tag.len()..end)
                        .map_or_default(str::trim)
                        .to_owned()
                } else {
                    trailing.to_owned()
                }
            }
            None => text
                .get(open_tag.len()..)
                .map_or_default(str::trim)
                .to_owned(),
        };
    }
    text.to_owned()
}

fn strip_attachment_folders(text: &str) -> String {
    let Some(pattern) = ATTACHMENT_PREFIX_RE.as_ref() else {
        return text.to_owned();
    };
    let mut output = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let (body, newline) = split_line_ending(line);
        let Some(prefix_match) = pattern.find(body) else {
            output.push_str(line);
            continue;
        };
        if prefix_match.start() != 0 {
            output.push_str(line);
            continue;
        }
        let prefix_end = prefix_match.end();
        let remainder = body.get(prefix_end..).unwrap_or_default();
        let limit = [
            remainder.find(". "),
            remainder.find(" |"),
            remainder.find(']'),
            remainder.find('\r'),
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(remainder.len());
        let segment = remainder.get(..limit).unwrap_or_default();
        match segment.rfind(['/', '\\']) {
            Some(separator) => {
                output.push_str(body.get(..prefix_end).unwrap_or_default());
                output.push_str(remainder.get(separator + 1..).unwrap_or_default());
                output.push_str(newline);
            }
            None => output.push_str(line),
        }
    }
    output
}

fn split_line_ending(line: &str) -> (&str, &str) {
    if let Some(body) = line.strip_suffix("\r\n") {
        (body, "\r\n")
    } else if let Some(body) = line.strip_suffix('\n') {
        (body, "\n")
    } else {
        (line, "")
    }
}

fn strip_context_footers(text: &str) -> String {
    match CONTEXT_FOOTER_RE.as_ref() {
        Some(pattern) => pattern.replace_all(text, "").into_owned(),
        None => text.to_owned(),
    }
}

fn strip_context_references(text: &str) -> String {
    let Some(pattern) = CONTEXT_REFERENCE_RE.as_ref() else {
        return text.to_owned();
    };
    let mut output = String::with_capacity(text.len());
    let mut last = 0_usize;
    for captures in pattern.captures_iter(text) {
        let Some(full) = captures.get(0) else {
            continue;
        };
        let Some(_token) = captures.get(2) else {
            continue;
        };
        if full.start() < last {
            continue;
        }
        output.push_str(text.get(last..full.start()).unwrap_or_default());
        if let Some(boundary) = captures.get(1)
            && !boundary.as_str().is_empty()
        {
            output.push_str(boundary.as_str());
        }
        last = full.end();
    }
    output.push_str(text.get(last..).unwrap_or_default());
    output
}

fn attachment_only_opener(message: &str) -> bool {
    let without_footer = strip_context_footers(message);
    strip_context_references(&without_footer).trim().is_empty()
}

fn opener_attaches_content(user_text: &str) -> bool {
    if user_text.trim().is_empty() {
        return false;
    }
    if attachment_only_opener(user_text) {
        return true;
    }
    ATTACHMENT_NOTE_MARKERS
        .iter()
        .any(|marker| user_text.contains(marker))
}

fn is_media_only_opener(user_text: &str) -> bool {
    if !opener_attaches_content(user_text) {
        return false;
    }
    let without_notes = strip_media_note_lines(user_text);
    let without_footer = strip_context_footers(&without_notes);
    strip_context_references(&without_footer).trim().is_empty()
}

fn strip_media_note_lines(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let is_note = [
            "[Image attached at: ",
            "[Audio attached at: ",
            "[Video attached at: ",
            "[Video frames from ",
            "[The user attached ",
            "[The user sent ",
            "[User sent ",
            "[User attached ",
            "[Shared attachment] file: ",
            "[Examine it with the vision_analyze tool",
            "[If you need a closer look",
        ]
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
            || line.contains("image_url:");
        if !is_note {
            output.push_str(line);
        }
    }
    output
}

fn visible_commentary_for_title(text: &str) -> Option<String> {
    let stripped = strip_think_blocks(text);
    let fenced = fence_recalled_context(&stripped);
    visible_commentary(&fenced).map(str::to_owned)
}

fn fence_recalled_context(text: &str) -> String {
    const OPEN_TAG: &str = "<memory-context>";
    const CLOSE_TAG: &str = "</memory-context>";
    if text.is_empty() {
        return String::new();
    }
    let lowered = text.to_ascii_lowercase();
    let mut output = String::with_capacity(text.len());
    let mut position = 0_usize;
    loop {
        let Some(relative) = lowered.get(position..).and_then(|tail| tail.find(OPEN_TAG)) else {
            output.push_str(text.get(position..).unwrap_or_default());
            break;
        };
        let start = position + relative;
        output.push_str(text.get(position..start).unwrap_or_default());
        let after_open = start + OPEN_TAG.len();
        let Some(close_relative) = lowered
            .get(after_open..)
            .and_then(|tail| tail.find(CLOSE_TAG))
        else {
            break;
        };
        position = after_open + close_relative + CLOSE_TAG.len();
    }
    output.trim().to_owned()
}

fn is_provisional_greeting_title(title: &str) -> bool {
    let normalized = normalize_title_for_compare(title);
    normalized == PROVISIONAL_GREETING_TITLE
        || normalized == format!("{PROVISIONAL_GREETING_TITLE} in chat")
}

fn is_prompt_example_echo(title: &str) -> bool {
    let normalized = normalize_title_for_compare(title);
    let mut rejected = PROMPT_GOOD_EXAMPLES
        .iter()
        .copied()
        .filter(|example| !example.eq_ignore_ascii_case("Friendly greeting"))
        .map(normalize_title_for_compare)
        .collect::<Vec<_>>();
    rejected.push(normalize_title_for_compare(PROMPT_VAGUE_EXAMPLE));
    rejected.iter().any(|example| example == &normalized)
}

fn normalize_title_for_compare(title: &str) -> String {
    let trimmed = title.trim_matches(|character: char| !character.is_alphanumeric());
    trimmed.to_lowercase()
}

fn is_answer_shaped(title: &str) -> bool {
    if title.split_whitespace().count() > MAX_TITLE_WORDS {
        return true;
    }
    let cjk = cjk_char_count(title);
    cjk > MAX_UNPUNCTUATED_TITLE_CJK_CHARS
        || (cjk > MAX_TITLE_CJK_CHARS && has_sentence_punctuation(title))
}

fn cjk_char_count(text: &str) -> usize {
    text.chars()
        .filter(|character| {
            matches!(
                *character,
                '\u{3000}'..='\u{303F}'
                    | '\u{3040}'..='\u{30FF}'
                    | '\u{3400}'..='\u{4DBF}'
                    | '\u{4E00}'..='\u{9FFF}'
                    | '\u{AC00}'..='\u{D7AF}'
                    | '\u{FA0E}'..='\u{FA29}'
                    | '\u{FF01}'..='\u{FF9F}'
                    | '\u{20000}'..='\u{33479}'
            )
        })
        .count()
}

fn has_sentence_punctuation(text: &str) -> bool {
    let characters = text.chars().collect::<Vec<_>>();
    for (index, character) in characters.iter().enumerate() {
        if matches!(
            *character,
            '。' | '！' | '？' | '，' | '．' | '!' | '?' | ','
        ) {
            return true;
        }
        if *character == '.'
            && characters
                .get(index + 1)
                .is_none_or(|next| next.is_whitespace())
        {
            return true;
        }
    }
    false
}

fn is_no_reply_notice(text: &str) -> bool {
    let normalized = collapse_whitespace(text).to_lowercase();
    if normalized.is_empty() {
        return true;
    }
    NO_REPLY_NOTICES.iter().any(|notice| normalized == *notice)
        || normalized.starts_with("hermes restarted before it finished your last message")
}

fn is_no_reply_notice_title(title: &str) -> bool {
    let normalized = collapse_whitespace(title).to_lowercase();
    if is_no_reply_notice(&normalized) {
        return true;
    }
    normalized.ends_with("returned no reply") && normalized.split_whitespace().count() <= 6
}

fn extract_title_text(content: &str) -> (String, bool) {
    if content.is_empty() {
        return (String::new(), false);
    }
    let mut raw = content.trim();
    if let Some(pattern) = FENCED_JSON_RE.as_ref()
        && let Some(captures) = pattern.captures(raw)
        && let Some(inner) = captures.get(1)
    {
        raw = inner.as_str().trim();
    }
    if let Some((title, needs_context)) = extract_json_title(raw) {
        return (title, needs_context);
    }
    if is_truncated_structured_output(raw) {
        return (String::new(), false);
    }
    let stripped = strip_think_blocks(raw);
    let line = first_line(&stripped);
    let title = strip_title_prefix(line).trim_matches(['"', '\'']).trim();
    (title.to_owned(), false)
}

fn extract_json_title(raw: &str) -> Option<(String, bool)> {
    let mut found = None;
    let mut search_from = 0_usize;
    while let Some(relative) = raw.get(search_from..).and_then(|tail| tail.find('{')) {
        let start = search_from + relative;
        let Some(end) = balanced_json_object_end(raw, start) else {
            search_from = start.saturating_add(1);
            continue;
        };
        let candidate = raw.get(start..end).unwrap_or_default();
        match serde_json::from_str::<Value>(candidate) {
            Ok(Value::Object(object)) => {
                if let Some(title) = object.get("title").and_then(Value::as_str) {
                    found = Some((
                        title.trim().to_owned(),
                        object.get("needs_context").and_then(Value::as_bool) == Some(true),
                    ));
                }
                search_from = end;
            }
            _ => {
                search_from = start.saturating_add(1);
            }
        }
    }
    if found.is_some() {
        return found;
    }
    let pattern = LOOSE_TITLE_RE.as_ref()?;
    let captures = pattern.captures(raw)?;
    let escaped = captures.get(1)?.as_str();
    let unescaped = serde_json::from_str::<String>(&format!("\"{escaped}\""))
        .unwrap_or_else(|_| escaped.to_owned());
    Some((unescaped.trim().to_owned(), false))
}

fn balanced_json_object_end(raw: &str, start: usize) -> Option<usize> {
    let bytes = raw.as_bytes();
    if bytes.get(start) != Some(&b'{') {
        return None;
    }
    let mut depth = 0_i32;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, byte) in bytes.iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if *byte == b'\\' {
                escaped = true;
            } else if *byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match *byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(offset + 1);
                }
            }
            _ => {}
        }
    }
    None
}

fn is_truncated_structured_output(raw: &str) -> bool {
    raw.starts_with("{\"")
        || raw.starts_with("[\"")
        || raw.starts_with("[{")
        || (raw.starts_with("```") && raw.matches("```").count() % 2 == 1)
}

fn title_from_reasoning(reasoning: Option<&str>) -> (String, bool) {
    let Some(text) = reasoning.map(str::trim).filter(|text| !text.is_empty()) else {
        return (String::new(), false);
    };
    match extract_json_title(text) {
        Some((title, needs_context)) if !title.is_empty() || needs_context => {
            (title, needs_context)
        }
        _ => (String::new(), false),
    }
}

fn clean_title(text: &str) -> Option<String> {
    let collapsed = collapse_whitespace(text);
    let trimmed = collapsed.trim().trim_matches(['"', '\'']).trim();
    let without_prefix = strip_title_prefix(trimmed).trim();
    let without_quotes = without_prefix.trim_matches(['"', '\'']).trim();
    let without_punctuation = without_quotes.trim_end_matches(['.', '!', ',', ';', ':']);
    if without_punctuation.is_empty() {
        return None;
    }
    let title = if without_punctuation.chars().count() > MAX_CLEAN_TITLE_CHARS {
        let cut = without_punctuation
            .chars()
            .take(MAX_CLEAN_TITLE_CHARS - 3)
            .collect::<String>();
        format!("{}...", cut.trim_end())
    } else {
        without_punctuation.to_owned()
    };
    (!title.is_empty()).then_some(title)
}

fn strip_title_prefix(text: &str) -> &str {
    if text.len() >= 6
        && text
            .get(..6)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("title:"))
    {
        text.get(6..).unwrap_or_default().trim()
    } else {
        text
    }
}

fn first_line(text: &str) -> &str {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_default()
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(text: &str, max_chars: usize) -> &str {
    text.char_indices()
        .nth(max_chars)
        .map_or(text, |(index, _)| &text[..index])
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

struct WorkerSlot {
    done: watch::Sender<bool>,
}

impl WorkerSlot {
    fn new() -> Arc<Self> {
        let (done, _receiver) = watch::channel(false);
        Arc::new(Self { done })
    }

    async fn wait(&self) {
        let mut receiver = self.done.subscribe();
        if *receiver.borrow() {
            return;
        }
        let _ = receiver.wait_for(|finished| *finished).await;
    }

    fn finish(&self) {
        let _ = self.done.send_replace(true);
    }
}

type ChatWorkerKey = (String, String);

/// Maximum live entries retained in the cross-agent chat-worker registry.
const MAX_CHAT_WORKERS: usize = 256;

fn chat_workers_registry() -> &'static Mutex<HashMap<ChatWorkerKey, Weak<WorkerSlot>>> {
    static CHAT_WORKERS: OnceLock<Mutex<HashMap<ChatWorkerKey, Weak<WorkerSlot>>>> =
        OnceLock::new();
    CHAT_WORKERS.get_or_init(|| Mutex::new(HashMap::new()))
}

struct TitleWorkerTracker {
    changed: watch::Sender<usize>,
}

struct TitleWorkerGuard(&'static TitleWorkerTracker);

impl Drop for TitleWorkerGuard {
    fn drop(&mut self) {
        self.0
            .changed
            .send_modify(|count| *count = count.saturating_sub(1));
    }
}

fn title_workers_tracker() -> &'static TitleWorkerTracker {
    static TITLE_WORKERS: OnceLock<TitleWorkerTracker> = OnceLock::new();
    TITLE_WORKERS.get_or_init(|| {
        let (changed, _rx) = watch::channel(0usize);
        TitleWorkerTracker { changed }
    })
}

fn queue_chat_worker(
    profile_home: &str,
    session_id: &SessionId,
    slot: &Arc<WorkerSlot>,
) -> Option<Arc<WorkerSlot>> {
    let key = (profile_home.to_owned(), session_id.0.clone());
    let mut workers = lock(chat_workers_registry());
    workers.retain(|_, weak| weak.strong_count() > 0);
    if workers.len() >= MAX_CHAT_WORKERS
        && !workers.contains_key(&key)
        && let Some(evicted) = workers.keys().next().cloned()
    {
        workers.remove(&evicted);
    }
    workers
        .insert(key, Arc::downgrade(slot))
        .and_then(|weak| weak.upgrade())
}

fn spawn_title_worker(slot: Arc<WorkerSlot>, future: Pin<Box<dyn Future<Output = ()> + Send>>) {
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        slot.finish();
        return;
    };
    let tracker = title_workers_tracker();
    tracker.changed.send_modify(|count| *count += 1);
    let guard = TitleWorkerGuard(tracker);
    drop(handle.spawn(async move {
        let _guard = guard;
        future.await;
        slot.finish();
    }));
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{
        StoreHandle, TitleUpgrade, defer_drop, deferred_drop_sender, release_on_fallback_thread,
    };
    use hermes_core::SessionId;
    use hermes_storage::StateStore;
    use std::sync::{Arc, Mutex, TryLockError, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    /// How long a test waits for the reaper before failing.
    const REAPER_PATIENCE: Duration = Duration::from_secs(5);

    struct DropProbe {
        sender: mpsc::Sender<thread::ThreadId>,
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            let _ = self.sender.send(thread::current().id());
        }
    }

    #[test]
    fn deferred_release_runs_off_the_dropping_thread() {
        let (sender, receiver) = mpsc::channel();
        defer_drop(DropProbe { sender });
        let released_on = receiver.recv_timeout(REAPER_PATIENCE).unwrap();
        assert_ne!(
            released_on,
            thread::current().id(),
            "a collected handle was released on the thread that dropped it"
        );
    }

    /// Parks the reaper inside a drop until the test releases it.
    struct ReaperGate {
        started: mpsc::Sender<thread::ThreadId>,
        released: mpsc::Sender<thread::ThreadId>,
        release: mpsc::Receiver<()>,
    }

    impl Drop for ReaperGate {
        fn drop(&mut self) {
            let _ = self.started.send(thread::current().id());
            // Bounded: a gate released inline on the test thread must fail the
            // test instead of hanging it.
            let _ = self.release.recv_timeout(REAPER_PATIENCE);
            let _ = self.released.send(thread::current().id());
        }
    }

    /// Queue a gate for the reaper and wait until the reaper is inside it.
    ///
    /// The returned receiver reports the thread that left the gate; the sender
    /// lets the reaper out.
    fn park_reaper() -> (mpsc::Receiver<thread::ThreadId>, mpsc::Sender<()>) {
        let (started, started_rx) = mpsc::channel();
        let (released, released_rx) = mpsc::channel();
        let (release, release_rx) = mpsc::channel();
        defer_drop(ReaperGate {
            started,
            released,
            release: release_rx,
        });
        let parked_on = started_rx
            .recv_timeout(REAPER_PATIENCE)
            .expect("the reaper must enter the gate");
        assert_ne!(
            parked_on,
            thread::current().id(),
            "the gate was entered on the thread that queued it"
        );
        (released_rx, release)
    }

    #[test]
    fn a_dropped_unstarted_title_worker_never_releases_the_store_inline() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let weak = Arc::downgrade(&store);
        let session = SessionId("dropped-title-worker".to_owned());
        // The collected worker owns the only strong reference, so collecting
        // it is what releases the store.
        let held = StoreHandle::new(store);
        let upgrade = TitleUpgrade::from_future(Box::pin(async move {
            let _held = held;
            std::future::pending::<()>().await;
        }));

        // Nothing queued after the gate can be released while the collector
        // works, so a release observed at collection time ran inline.
        let (released_rx, release) = park_reaper();

        // The collector holds a lock across the collection, as the engine does
        // when it evicts a title upgrade under a registry mutex.
        let collector_mutex = Arc::new(Mutex::new(()));
        let collector_lock = collector_mutex.lock().unwrap();
        drop(upgrade);
        assert_eq!(
            weak.strong_count(),
            1,
            "the store reference was released on the collecting thread"
        );

        // The store is alive and usable until the reaper lets go of it.
        let upgraded = weak
            .upgrade()
            .expect("the store must outlive the collecting thread");
        assert!(
            upgraded.get_title(&session).is_ok(),
            "dropping an unstarted title worker must not leave the store unusable"
        );
        drop(upgraded);
        drop(collector_lock);

        release
            .send(())
            .expect("the parked reaper must still be waiting");
        let reaper = released_rx
            .recv_timeout(REAPER_PATIENCE)
            .expect("the reaper must leave the gate");
        assert_ne!(reaper, thread::current().id());
        let deadline = Instant::now() + REAPER_PATIENCE;
        while weak.strong_count() > 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            weak.strong_count(),
            0,
            "the queued store reference was never released"
        );
        assert!(weak.upgrade().is_none());
    }

    /// A final release that has to take the lock its dropping thread holds.
    struct ContendedRelease {
        lock: Arc<Mutex<()>>,
        outcome: mpsc::Sender<Option<thread::ThreadId>>,
    }

    impl Drop for ContendedRelease {
        fn drop(&mut self) {
            // Run on the lock-holding thread this can never succeed, so the
            // wait is bounded and a refusal surfaces instead of a hang.
            let deadline = Instant::now() + REAPER_PATIENCE;
            let acquired = loop {
                match self.lock.try_lock() {
                    Ok(_guard) => break true,
                    Err(TryLockError::Poisoned(poisoned)) => {
                        let _guard = poisoned.into_inner();
                        break true;
                    }
                    Err(TryLockError::WouldBlock) => {
                        if Instant::now() >= deadline {
                            break false;
                        }
                        thread::sleep(Duration::from_millis(1));
                    }
                }
            };
            let _ = self.outcome.send(acquired.then(|| thread::current().id()));
        }
    }

    #[test]
    fn a_release_needing_the_dropping_thread_lock_does_not_deadlock() {
        let lock = Arc::new(Mutex::new(()));
        let (outcome, outcome_rx) = mpsc::channel();
        let held = lock.lock().unwrap();
        defer_drop(ContendedRelease {
            lock: Arc::clone(&lock),
            outcome,
        });
        // The release needs the lock this thread still holds: run inline it
        // would wait on itself here, so nothing may be reported yet.
        assert!(
            outcome_rx.recv_timeout(Duration::from_millis(200)).is_err(),
            "the release ran while its dropping thread held the lock it needs"
        );
        drop(held);
        let released_on = outcome_rx
            .recv_timeout(REAPER_PATIENCE)
            .unwrap()
            .expect("the release must run once the lock is free");
        assert_ne!(released_on, thread::current().id());
    }

    #[test]
    fn a_refused_release_still_runs_on_its_own_thread() {
        let (sender, receiver) = mpsc::channel();
        release_on_fallback_thread(Box::new(DropProbe { sender }));
        let released_on = receiver.recv_timeout(REAPER_PATIENCE).unwrap();
        assert_ne!(
            released_on,
            thread::current().id(),
            "a refused value was released on the thread that queued it"
        );
    }

    #[test]
    fn constructing_a_store_handle_starts_the_reaper() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let handle = StoreHandle::new(store);
        assert!(
            deferred_drop_sender().is_some(),
            "the reaper must exist before any store handle can be released"
        );
        drop(handle);
    }
}
