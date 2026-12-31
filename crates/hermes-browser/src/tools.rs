//! Hermes browser and desktop tool adapters.

#![allow(clippy::unnecessary_literal_bound)]

use std::collections::{BTreeMap, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use async_trait::async_trait;
use base64::Engine as _;
use hermes_core::{HermesError, HermesResult, ImageInput, SecretScope};
use hermes_security::ToolImageStore;
use hermes_tools::computer_use::{annotate_recapture_required, requires_recapture};
use hermes_tools::vision::native_vision_for_this_call;
use hermes_tools::{ApprovalGrantHandle, PreparedApproval, Tool, ToolContext, ToolResult};
// Re-exported so the crate-level path for the shared delivery metadata
// fields stays stable now that the contract lives in `hermes-tools`.
pub use hermes_tools::{SCREENSHOT_DELIVERY_PENDING_FIELD, SCREENSHOT_DELIVERY_TICKET_FIELD};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use url::Url;

use crate::cdp::{
    BrowserContextRegistry, CDP_CLOSE_TIMEOUT, DEFAULT_CDP_TIMEOUT, dom_snapshot_untruncated,
};
use crate::computer_use_controls::{
    CaptureRoute, CaptureSize, CaptureView, CapturedControls, Control, DEFAULT_MAX_CONTROLS, Frame,
    MAX_REMEMBERED_CONTROLS, RecoveryStore, control_rows, match_frame_title, verified_window_state,
};
use crate::computer_use_followup::{InputDelivery, MissingObservation, missing_observation};
use crate::computer_use_input::{
    GestureButton, InputRefusal, UiElement, apply_gesture_args, approval_summary,
    is_known_modifier, matching_rows, normalize_modifiers, parse_key_combo, place_element_drag,
};
use crate::cua_driver::{
    CuaDaemonProbeBudget, CuaDriverContractStatus, CuaDriverPlatform, CuaDriverProcessRunner,
    CuaOrphanReaperReport, EmbeddedCuaDaemon, EmbeddedCuaDaemonConfig, EmbeddedCuaDaemonController,
    SystemCuaDriverRunner, reject_raw_dot_segments, sanitize_cua_driver_env, validate_daemon_token,
    verify_cua_driver_path_security, verify_manifest_command,
};
#[cfg(unix)]
use crate::cua_driver::{capture_executable_fingerprint, verify_executable_fingerprint};
use crate::page_identity_guard::{
    CaptureGuard, CapturedDriftGuard, CapturedPage, DriftObservation, MAX_WINDOW_TITLE_CHARS,
    PageIdentity, WindowAnchor,
};
use crate::real_profile::ensure_real_profile_route;
use crate::run_steps::{
    BatchInputGuard, BatchStep, LeaseFence, LostReply, MAX_BATCH_STEPS, MAX_STEP_WAIT_MS,
    STALE_CAPTURE_ERROR, STALE_CAPTURE_HINT, SessionLeaseFence, StepAction, StepBatch,
    StepDispatcher, StepErrorKind, StepOutcome, StepVerdict, UNCERTAIN_OUTCOME_NOTE,
    run_steps_guarded,
};
use crate::screenshot_dedup::{DeliveryTicket, FrameKey, ScreenshotDelivery, ScreenshotLedger};
use crate::{
    BrowserSessionManager, BrowserUrlPolicy, CdpConfig, CdpTransport, DEFAULT_MAX_PAYLOAD_BYTES,
    DialogState, MAX_DOM_SNAPSHOT_CHARS, VaultPreviewRedactor, Viewport,
};

const DEFAULT_TAB: &str = "main";
const DEFAULT_SNAPSHOT_CHARS: usize = 64 * 1024;
const MAX_SELECTOR_CHARS: usize = 4 * 1024;
const MAX_EXPRESSION_BYTES: usize = MAX_DOM_SNAPSHOT_CHARS;
const MAX_PROMPT_BYTES: usize = 64 * 1024;
const MAX_ANNOTATION_CHARS: usize = 4 * 1024;
const MAX_SCROLL_DELTA: f64 = 10_000.0;
/// Redaction-growth headroom above the four-bytes-per-character raw DOM bound.
const RAW_DOM_HEADROOM_BYTES: usize = 64 * 1024;
/// Absolute raw DOM read ceiling matching the largest accepted `max_chars`.
const MAX_RAW_DOM_SNAPSHOT_BYTES: usize = MAX_DOM_SNAPSHOT_CHARS * 4 + 65_536;
/// Largest base64 screenshot payload accepted into model-visible output.
const MAX_SCREENSHOT_BASE64_BYTES: usize = DEFAULT_MAX_PAYLOAD_BYTES;
/// Default decoded-byte target for one embedded native screenshot.
const DEFAULT_NATIVE_SCREENSHOT_BUDGET_BYTES: usize = 262_144;
/// Note returned when an unchanged frame's image is omitted.
///
/// It never promises that the earlier screenshot is still in the request:
/// compaction, a resumed session or a text-only model can drop it, and the
/// caller has to act on what this result carries.
const SCREEN_UNCHANGED_NOTE: &str = "Screen unchanged since the previous capture: the pixels are \
     identical for the same target in this session, so the image was omitted to save context. The \
     earlier screenshot may no longer be in the request, so take another capture when you need the \
     pixels, and treat this result's metadata as the current state.";

/// Longest redacted failure detail carried by an uncertain input outcome.
const MAX_UNCERTAIN_DETAIL_CHARS: usize = 512;

/// Strict character cap on a CDP-returned control role.
const MAX_CAPTURED_CONTROL_ROLE_CHARS: usize = 32;

/// Strict character cap on a CDP-returned control label.
///
/// This safety cap sits far above the preview and listing caps so recovery
/// files keep labels untruncated beyond what a clipped preview shows, while a
/// page-tampered projection still cannot return an unbounded string.
const MAX_CAPTURED_CONTROL_LABEL_CHARS: usize = 4 * 1024;

/// Argument asking an input action for a capture of the screen once its input
/// is on its way.
const CAPTURE_AFTER_FIELD: &str = "capture_after";

/// Maximum number of session capture records retained by one tool.
const MAX_CAPTURE_GUARD_SESSIONS: usize = 256;

/// In-page expression one live drift read evaluates: the frame's title, the
/// loaded document's location, and the start time of that load, so a reload
/// is another page identity even under one URL.
const DRIFT_IDENTITY_EXPRESSION: &str =
    "({title: document.title, url: location.href, load: performance.timeOrigin})";

/// Application name the CDP drift anchor lists its bound window under.
const DRIFT_WINDOW_APP: &str = "cdp";

/// Bus name the CDP page identity is read over.
const DRIFT_PAGE_BUS: &str = "cdp";

/// Hard pre-redaction read cap, in bytes, for the raw DOM HTML behind one
/// snapshot of at most `max_chars` characters.
///
/// Sized at four bytes per requested character (UTF-8 worst case) plus
/// [`RAW_DOM_HEADROOM_BYTES`] of redaction-growth headroom, and never above
/// [`MAX_RAW_DOM_SNAPSHOT_BYTES`]. DOMs larger than this are rejected before
/// any redaction scan or truncation clone, so a secret straddling `max_chars`
/// still redacts in full whenever a snapshot is accepted at all.
const fn raw_dom_snapshot_bytes(max_chars: usize) -> usize {
    let scaled = max_chars
        .saturating_mul(4)
        .saturating_add(RAW_DOM_HEADROOM_BYTES);
    if scaled < MAX_RAW_DOM_SNAPSHOT_BYTES {
        scaled
    } else {
        MAX_RAW_DOM_SNAPSHOT_BYTES
    }
}

/// Extra DOM characters read beyond `max_chars` before redaction so a secret
/// straddling the truncation boundary is captured in full.
///
/// The lookahead is bounded by [`RAW_DOM_HEADROOM_BYTES`] worth of characters,
/// including the shared CDP slice headroom, so the existing pre-redaction byte
/// cap still accepts every accepted slice.
const SECRET_LOOKAHEAD_CHARS: usize = 15 * 1024;
/// How far back from a truncation boundary to look for a straddling credential
/// marker or token prefix.
const CREDENTIAL_LOOKBACK_BYTES: usize = 4 * 1024;
/// Truncation marker used by the shared character truncator.
const TRUNCATION_MARKER: &str = "\n…[truncated]";

/// Credential and token markers which must not be left cut mid-prefix at a
/// truncation boundary.
const INCOMPLETE_CREDENTIAL_MARKERS: &[&str] = &[
    "-----BEGIN ",
    "-----BEGIN",
    "-----END ",
    "-----END",
    "sk-",
    "pk-",
    "rk-",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "AKIA",
    "ASIA",
    "AIza",
    "xoxb-",
    "xoxp-",
    "xapp-",
    "eyJ",
];

/// Truncate an already-redacted DOM snapshot without bisecting a secret or an
/// incomplete credential prefix at the cut.
///
/// The cut is first moved left by [`clamp_split_for_secret_values`] using the
/// complete combined secret surface of the configured and invocation scopes, so
/// a complete secret, its percent-encoded or base64-encoded variant, or a
/// trailing prefix of a secret still arriving from the read window is never
/// split - even when the secret comes only from the configured scope. It is
/// then moved left again when a recognized credential/PEM header or token prefix
/// straddles the cut, so the model never sees an incomplete structured
/// credential to complete later.
fn truncate_redacted_snapshot(
    input: &str,
    secret_values: &[String],
    maximum: usize,
) -> (String, bool) {
    let count = input.chars().count();
    if count <= maximum {
        return (input.to_owned(), false);
    }
    let marker_len = TRUNCATION_MARKER.chars().count();
    if maximum <= marker_len {
        return (TRUNCATION_MARKER.chars().take(maximum).collect(), true);
    }
    let content_chars = maximum.saturating_sub(marker_len);
    let cut = char_boundary_after(input, content_chars);
    let cut = clamp_split_for_secret_values(input, cut, secret_values);
    let cut = strip_trailing_incomplete_credential(input, cut);
    let mut output = input.get(..cut).unwrap_or_default().to_owned();
    output.push_str(TRUNCATION_MARKER);
    (output, true)
}

fn char_boundary_after(input: &str, char_count: usize) -> usize {
    input
        .char_indices()
        .nth(char_count)
        .map_or(input.len(), |(index, _)| index)
}

/// Move `split` left so the visible prefix cannot end inside any secret value
/// or any trailing prefix of a secret value that has not fully arrived yet.
///
/// Every complete occurrence that starts before `split` contributes an
/// interval, and overlapping or adjacent occurrences are merged into maximal
/// covered intervals before the cut is adjusted. A trailing prefix of a value
/// at the end of `input` (the bounded read window) is merged in as well, so a
/// secret longer than the remaining lookahead moves the cut to its start rather
/// than exposing an incomplete prefix. The returned index is always a UTF-8
/// character boundary and never exceeds the requested split.
fn clamp_split_for_secret_values(input: &str, split: usize, secret_values: &[String]) -> usize {
    let mut split = input.floor_char_boundary(split.min(input.len()));
    if split == 0 {
        return 0;
    }
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for secret in secret_values {
        if secret.is_empty() {
            continue;
        }
        let mut search = 0_usize;
        while let Some(found) = input
            .get(search..)
            .and_then(|rest| rest.find(secret.as_str()))
        {
            let start = search.saturating_add(found);
            if start >= split {
                break;
            }
            let Some(end) = start.checked_add(secret.len()) else {
                break;
            };
            spans.push((start, end));
            let advance = input
                .get(start..)
                .and_then(|rest| rest.chars().next())
                .map_or(1, char::len_utf8);
            search = start.saturating_add(advance);
        }
        if let Some(start) = trailing_secret_prefix_start(input, secret)
            && start < split
        {
            spans.push((start, input.len()));
        }
    }
    spans.sort_unstable();
    let mut merged: Option<(usize, usize)> = None;
    for (start, end) in spans {
        match merged {
            Some((merged_start, merged_end)) if start <= merged_end => {
                merged = Some((merged_start, merged_end.max(end)));
            }
            _ => {
                if let Some((merged_start, merged_end)) = merged.take()
                    && merged_start < split
                    && split < merged_end
                {
                    split = merged_start;
                }
                merged = Some((start, end));
            }
        }
    }
    if let Some((merged_start, merged_end)) = merged
        && merged_start < split
        && split < merged_end
    {
        split = merged_start;
    }
    split
}

/// Return the byte start of the longest non-empty prefix of `secret` that is a
/// suffix of `input`, or `None` when no such prefix exists.
///
/// The longest prefix is found with the same linear-time prefix-table scan used
/// by the scope boundary clamp, which keeps a very long secret that is still
/// arriving from triggering a quadratic suffix comparison.
fn trailing_secret_prefix_start(input: &str, secret: &str) -> Option<usize> {
    let needle = secret.as_bytes();
    if needle.is_empty() || input.is_empty() {
        return None;
    }
    let mut prefix = vec![0_usize; needle.len()];
    let mut border = 0_usize;
    for index in 1..needle.len() {
        let Some(&current) = needle.get(index) else {
            break;
        };
        while border > 0 {
            match needle.get(border) {
                Some(&previous) if current != previous => {
                    border = prefix.get(border.saturating_sub(1)).copied().unwrap_or(0);
                }
                _ => break,
            }
        }
        if needle
            .get(border)
            .is_some_and(|&previous| current == previous)
        {
            border += 1;
        }
        if let Some(slot) = prefix.get_mut(index) {
            *slot = border;
        }
    }
    let mut matched = 0_usize;
    for (index, byte) in input.bytes().enumerate() {
        while matched > 0 {
            match needle.get(matched) {
                Some(&expected) if byte != expected => {
                    matched = prefix.get(matched.saturating_sub(1)).copied().unwrap_or(0);
                }
                _ => break,
            }
        }
        if needle
            .get(matched)
            .is_some_and(|&expected| byte == expected)
        {
            matched += 1;
        }
        if matched == needle.len() && index + 1 < input.len() {
            matched = prefix.get(matched.saturating_sub(1)).copied().unwrap_or(0);
        }
    }
    if matched == 0 {
        return None;
    }
    let start = input.len().checked_sub(matched)?;
    let suffix = input.get(start..)?;
    secret.starts_with(suffix).then_some(start)
}

/// Move `cut` left to the start of a credential token whose prefix is the last
/// visible text, so truncation cannot leave `-----BEGIN`, `sk-`, `ghp_`, or a
/// similar marker dangling for a later step to complete.
fn strip_trailing_incomplete_credential(input: &str, cut: usize) -> usize {
    if cut == 0 || cut >= input.len() {
        return cut;
    }
    let window_start = input.floor_char_boundary(cut.saturating_sub(CREDENTIAL_LOOKBACK_BYTES));
    let Some(window) = input.get(window_start..cut) else {
        return cut;
    };
    let mut best = cut;
    for &marker in INCOMPLETE_CREDENTIAL_MARKERS {
        let mut search = 0_usize;
        while let Some(found) = window.get(search..).and_then(|rest| rest.find(marker)) {
            let start = window_start.saturating_add(search).saturating_add(found);
            if start >= cut {
                break;
            }
            let token_end = credential_token_end(input, start, marker);
            if token_end > cut {
                best = best.min(start);
            }
            search = search.saturating_add(found).saturating_add(1);
            if search >= window.len() {
                break;
            }
        }
        for length in (3..marker.len()).rev() {
            let Some(prefix) = marker.get(..length) else {
                continue;
            };
            if window.ends_with(prefix) {
                best = best.min(cut.saturating_sub(length));
                break;
            }
        }
    }
    best
}

fn credential_token_end(input: &str, start: usize, marker: &str) -> usize {
    let Some(rest) = input.get(start..) else {
        return start;
    };
    if marker.starts_with("-----") {
        return rest
            .find('\n')
            .map_or(input.len(), |offset| start.saturating_add(offset));
    }
    rest.char_indices()
        .find(|(_, character)| character.is_whitespace())
        .map_or(input.len(), |(offset, _)| start.saturating_add(offset))
}

/// RAII guard for a tab created by [`BrowserContextRegistry::open_tab`] but not
/// yet registered with the session manager.
///
/// Arming the guard immediately after the target is created closes the transport
/// best-effort if the registration future is cancelled before
/// [`BrowserSessionManager::open_session`] inserts it. On the normal or ordinary
/// error path the caller disarms the guard and keeps the existing explicit
/// close/fallback behavior.
struct PendingTabRegistration {
    transport: Arc<dyn CdpTransport>,
    armed: bool,
}

impl PendingTabRegistration {
    fn arm(transport: Arc<dyn CdpTransport>) -> Self {
        Self {
            transport,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingTabRegistration {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let transport = Arc::clone(&self.transport);
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                let _close = handle.spawn(async move {
                    let _ = tokio::time::timeout(CDP_CLOSE_TIMEOUT, transport.close()).await;
                });
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    "cancelled tab registration dropped outside a runtime; skipping transport close"
                );
            }
        }
    }
}

/// Model-facing browser automation over named, session-scoped CDP transports.
#[derive(Debug, Clone)]
pub struct BrowserTool {
    sessions: Arc<BrowserSessionManager>,
    policy: BrowserUrlPolicy,
    redactor: VaultPreviewRedactor,
    cdp_config: Option<CdpConfig>,
    contexts: Arc<BrowserContextRegistry>,
    native_tool_images: bool,
    /// The running agent already saw this route refuse tool-result images.
    tool_images_refused: bool,
    native_image_budget_bytes: usize,
}

impl BrowserTool {
    /// Construct a browser tool with explicit session and navigation policies.
    ///
    /// Tabs must be registered through [`BrowserSessionManager::open_session`];
    /// actions targeting an unregistered tab fail with [`HermesError::NotFound`].
    #[must_use]
    pub fn new(sessions: Arc<BrowserSessionManager>, policy: BrowserUrlPolicy) -> Self {
        Self {
            sessions,
            policy,
            redactor: VaultPreviewRedactor::new(),
            cdp_config: None,
            contexts: Arc::new(BrowserContextRegistry::default()),
            native_tool_images: false,
            tool_images_refused: false,
            native_image_budget_bytes: DEFAULT_NATIVE_SCREENSHOT_BUDGET_BYTES,
        }
    }

    /// Construct a browser tool which can lazily open CDP tabs itself.
    ///
    /// When an action targets a tab that is not open yet, the tool opens an
    /// isolated incognito browser context per `session_id` and a dedicated
    /// attached target per `(session_id, tab)` with `Fetch` interception
    /// bound to `policy`.
    #[must_use]
    pub fn with_cdp_config(
        sessions: Arc<BrowserSessionManager>,
        policy: BrowserUrlPolicy,
        cdp_config: CdpConfig,
    ) -> Self {
        Self {
            sessions,
            policy,
            redactor: VaultPreviewRedactor::new(),
            cdp_config: Some(cdp_config),
            contexts: Arc::new(BrowserContextRegistry::default()),
            native_tool_images: false,
            tool_images_refused: false,
            native_image_budget_bytes: DEFAULT_NATIVE_SCREENSHOT_BUDGET_BYTES,
        }
    }

    /// Enable native screenshot embedding and replay under the active profile.
    ///
    /// Enable this only when the active main route accepts image parts inside a
    /// tool result. The returned text keeps a compact JSON summary plus the
    /// `[Image attached at: <path>]` hint and `[screenshot]` marker, so a turn
    /// rebuilt from the session DB re-attaches the identical PNG.
    #[must_use]
    pub fn with_native_tool_images(mut self, enabled: bool) -> Self {
        self.native_tool_images = enabled;
        self
    }

    /// Record that the running agent saw its model refuse tool-result images.
    ///
    /// The screenshot takes the ordinary bounded payload path instead of
    /// retaining a PNG the model will never receive. Checking per call keeps a
    /// fallback route's decision current within one turn.
    #[must_use]
    pub const fn with_tool_images_refused(mut self, refused: bool) -> Self {
        self.tool_images_refused = refused;
        self
    }

    /// Set the decoded-byte target for one embedded native screenshot.
    ///
    /// A frame above this budget is not retained natively; the ordinary
    /// bounded screenshot result is returned instead.
    #[must_use]
    pub fn with_native_image_budget(mut self, budget_bytes: usize) -> Self {
        self.native_image_budget_bytes = budget_bytes;
        self
    }

    /// Add values which must always be removed from model-visible results.
    #[must_use]
    pub fn with_redactor(mut self, redactor: VaultPreviewRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Return the shared tab registry for transport injection and lifecycle management.
    #[must_use]
    pub const fn sessions(&self) -> &Arc<BrowserSessionManager> {
        &self.sessions
    }

    /// Return the navigation policy applied before every `Page.navigate` call.
    #[must_use]
    pub const fn policy(&self) -> &BrowserUrlPolicy {
        &self.policy
    }

    /// Return the transport for `tab`, lazily connecting when it is not open.
    ///
    /// With no configured [`CdpConfig`] this behaves exactly like
    /// [`BrowserSessionManager::transport`] and fails with
    /// [`HermesError::NotFound`] for unregistered tabs. With a configured
    /// endpoint, a missing or expired tab triggers one
    /// [`CdpClient::connect`] and the fresh transport is registered under
    /// the requested name before being returned.
    async fn ensure_transport(
        &self,
        session_id: &str,
        tab: &str,
    ) -> HermesResult<Arc<dyn CdpTransport>> {
        if let Ok(transport) = self.sessions.transport(session_id, tab).await {
            return Ok(transport);
        }
        let Some(config) = self.cdp_config.clone() else {
            return Err(HermesError::NotFound(format!(
                "browser tab '{tab}' does not exist in session '{session_id}' and no CDP endpoint is configured"
            )));
        };
        let transport = self
            .contexts
            .open_tab(
                session_id,
                &config,
                &self.policy,
                Some(self.sessions.dialog_registry()),
            )
            .await?;
        let mut pending = PendingTabRegistration::arm(Arc::clone(&transport));
        match self
            .sessions
            .open_session(session_id, tab, Arc::clone(&transport))
            .await
        {
            Ok(_) => {
                pending.disarm();
                Ok(transport)
            }
            Err(error) => {
                // A concurrent action may have registered this tab first; prefer its transport.
                let existing = self.sessions.transport(session_id, tab).await;
                pending.disarm();
                let _ = tokio::time::timeout(CDP_CLOSE_TIMEOUT, transport.close()).await;
                match existing {
                    Ok(existing) => Ok(existing),
                    Err(_) => Err(error),
                }
            }
        }
    }

    async fn execute_action(
        &self,
        action: &str,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        if let Err(error) = self.sessions.cleanup_expired().await {
            tracing::warn!(%error, "expired browser session cleanup failed");
        }
        match action {
            "open" => self.open(args, ctx).await,
            "navigate" => self.navigate(args, ctx).await,
            "snapshot" => self.snapshot(args, ctx).await,
            "page_list" => self.page_list(args, ctx).await,
            "screenshot" => self.screenshot(args, ctx).await,
            "click" => self.click(args, ctx).await,
            "click_ref" => self.click_ref(args, ctx).await,
            "type" => self.type_text(args, ctx).await,
            "fill_ref" => self.fill_ref(args, ctx).await,
            "evaluate" => self.evaluate(args, ctx).await,
            "dialog" => self.dialog(args, ctx).await,
            "tabs" => self.tabs(args, ctx).await,
            "close" => self.close(args, ctx).await,
            other => Err(HermesError::Validation(format!(
                "unknown browser action '{other}'; expected open, navigate, snapshot, page_list, screenshot, click, click_ref, type, fill_ref, evaluate, dialog, tabs, or close"
            ))),
        }
    }

    /// Open one CDP-backed tab using the operator-configured endpoint.
    ///
    /// Untrusted caller-supplied endpoints are deliberately rejected so a
    /// prompt-injected model cannot redirect CDP discovery to arbitrary local
    /// or external hosts. Re-opening an already-live tab is idempotent and
    /// never opens a second connection.
    async fn open(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab"])?;
        let tab = tab_name(args)?;
        let session_id = ctx.session_id.as_str();
        if self.sessions.transport(session_id, &tab).await.is_ok() {
            return self.redacted_output(
                json!({
                    "action": "open",
                    "session_id": session_id,
                    "tab": tab,
                    "opened": false,
                }),
                ctx,
            );
        }
        let config = self.cdp_config.clone().ok_or_else(|| {
            HermesError::Validation(
                "browser tool has no operator-configured CDP endpoint".to_owned(),
            )
        })?;
        let transport = self
            .contexts
            .open_tab(
                session_id,
                &config,
                &self.policy,
                Some(self.sessions.dialog_registry()),
            )
            .await?;
        let mut pending = PendingTabRegistration::arm(Arc::clone(&transport));
        let opened = match self
            .sessions
            .open_session(session_id, &tab, Arc::clone(&transport))
            .await
        {
            Ok(_) => {
                pending.disarm();
                true
            }
            Err(error) => {
                // A concurrent action may have registered this tab first; prefer its transport.
                let existing = self.sessions.transport(session_id, &tab).await;
                pending.disarm();
                let _ = tokio::time::timeout(CDP_CLOSE_TIMEOUT, transport.close()).await;
                if existing.is_err() {
                    return Err(error);
                }
                false
            }
        };
        self.redacted_output(
            json!({
                "action": "open",
                "session_id": session_id,
                "tab": tab,
                "opened": opened,
                "endpoint": redacted_endpoint(&config.endpoint),
            }),
            ctx,
        )
    }

    async fn navigate(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "url"])?;
        let tab = tab_name(args)?;
        let url = required_string(args, "url")?;
        let session_id = ctx.session_id.as_str();
        // Validate the destination before binding a transport: a rejected
        // scheme or SSRF target must never open or register a blank tab.
        let checked = self.policy.resolve_and_validate_url(url).await?;
        let transport = self.ensure_transport(session_id, &tab).await?;
        let response = transport.navigate(checked.as_str()).await?;
        let title = response
            .get("title")
            .and_then(Value::as_str)
            .map(str::to_owned);
        self.sessions
            .record_navigation(session_id, &tab, checked.as_str(), title.clone())
            .await?;
        self.redacted_output(
            json!({
                "action": "navigate",
                "session_id": session_id,
                "tab": tab,
                "url": checked.as_str(),
                "title": title,
                "response": response,
            }),
            ctx,
        )
    }

    async fn snapshot(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "max_chars"])?;
        let tab = tab_name(args)?;
        let max_chars = optional_usize(args, "max_chars")?.unwrap_or(DEFAULT_SNAPSHOT_CHARS);
        if max_chars == 0 || max_chars > MAX_DOM_SNAPSHOT_CHARS {
            return Err(HermesError::Validation(format!(
                "'max_chars' must be between 1 and {MAX_DOM_SNAPSHOT_CHARS}"
            )));
        }
        let transport = self.ensure_transport(ctx.session_id.as_str(), &tab).await?;
        // Redact before truncating so neither caller-controlled `max_chars` nor
        // `MAX_DOM_SNAPSHOT_CHARS` can slice a secret mid-value and bypass matching.
        // Read a bounded secret-length lookahead past `max_chars` so a long secret
        // straddling the cut is redacted in full, while the raw read stays inside
        // the same pre-redaction byte cap that rejects a multi-megabyte DOM bomb
        // before the redaction scan or any truncation clone can allocate.
        let read_chars = max_chars
            .saturating_add(SECRET_LOOKAHEAD_CHARS)
            .min(MAX_DOM_SNAPSHOT_CHARS);
        let raw_html = dom_snapshot_untruncated(
            transport.as_ref(),
            read_chars,
            raw_dom_snapshot_bytes(max_chars),
        )
        .await?;
        let redacted_html = self.redactor.redact_with_scope(&raw_html, &ctx.secrets);
        let (html, truncated) = truncate_redacted_snapshot(
            &redacted_html,
            &self.redactor.combined_secret_values(&ctx.secrets),
            max_chars,
        );
        let session_id = self
            .redactor
            .redact_with_scope(ctx.session_id.as_str(), &ctx.secrets);
        let tab = self.redactor.redact_with_scope(&tab, &ctx.secrets);
        finish_tool_output(json!({
            "action": "snapshot",
            "session_id": session_id,
            "tab": tab,
            "html": html,
            "max_chars": max_chars,
            "truncated": truncated,
        }))
    }

    async fn page_list(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "find", "max_items"])?;
        let tab = tab_name(args)?;
        let find = match args.get("find") {
            None | Some(Value::Null) => "",
            Some(Value::String(find)) => find.as_str(),
            Some(_) => {
                return Err(HermesError::Validation(
                    "'find' must be a string".to_owned(),
                ));
            }
        };
        let max_items =
            optional_usize(args, "max_items")?.unwrap_or(crate::page_refs::DEFAULT_PAGE_LIST_ITEMS);
        let listing = if let Some(dialog) = self.absorbed_dialog_notice(ctx.session_id.as_str()) {
            dialog
        } else {
            crate::page_refs::page_list_with_limit(
                self.ensure_transport(ctx.session_id.as_str(), &tab)
                    .await?
                    .as_ref(),
                find,
                max_items,
            )
            .await?
        };
        self.redacted_output(
            json!({
                "action": "page_list",
                "session_id": ctx.session_id.as_str(),
                "tab": tab,
                "listing": listing,
            }),
            ctx,
        )
    }

    async fn click_ref(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "ref"])?;
        let tab = tab_name(args)?;
        let reference = required_string(args, "ref")?;
        let report = if let Some(dialog) = self.absorbed_dialog_notice(ctx.session_id.as_str()) {
            format!("{reference} was not clicked\n{dialog}")
        } else {
            crate::page_refs::click_ref(
                self.ensure_transport(ctx.session_id.as_str(), &tab)
                    .await?
                    .as_ref(),
                reference,
            )
            .await?
        };
        self.redacted_output(
            json!({
                "action": "click_ref",
                "session_id": ctx.session_id.as_str(),
                "tab": tab,
                "report": report,
            }),
            ctx,
        )
    }

    async fn fill_ref(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "ref", "text"])?;
        let tab = tab_name(args)?;
        let reference = required_string(args, "ref")?;
        let text = args
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| HermesError::Validation("'text' must be a string".to_owned()))?;
        if text.len() > MAX_DOM_SNAPSHOT_CHARS {
            return Err(HermesError::Validation(format!(
                "'text' exceeds {MAX_DOM_SNAPSHOT_CHARS} bytes"
            )));
        }
        let report = if let Some(dialog) = self.absorbed_dialog_notice(ctx.session_id.as_str()) {
            format!("{reference} was not filled\n{dialog}")
        } else {
            crate::page_refs::fill_ref(
                self.ensure_transport(ctx.session_id.as_str(), &tab)
                    .await?
                    .as_ref(),
                reference,
                text,
            )
            .await?
        };
        self.redacted_output(
            json!({
                "action": "fill_ref",
                "session_id": ctx.session_id.as_str(),
                "tab": tab,
                "characters": text.chars().count(),
                "report": report,
            }),
            ctx,
        )
    }

    async fn screenshot(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "full_page"])?;
        let tab = tab_name(args)?;
        let full_page = optional_bool(args, "full_page")?.unwrap_or(false);
        let image_base64 = self
            .ensure_transport(ctx.session_id.as_str(), &tab)
            .await?
            .screenshot_png_base64(full_page)
            .await?;
        screenshot_output(
            "screenshot",
            Some((ctx.session_id.as_str(), tab.as_str())),
            image_base64,
            full_page,
            None,
            native_vision_for_this_call(self.native_tool_images, self.tool_images_refused)
                .then_some(self.native_image_budget_bytes),
            Map::new(),
            &self.redactor,
            ctx,
        )
        .await
    }

    async fn click(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "selector", "x", "y"])?;
        let tab = tab_name(args)?;
        let selector = args.get("selector").filter(|value| !value.is_null());
        if selector.is_some() && (args.get("x").is_some() || args.get("y").is_some()) {
            return Err(HermesError::Validation(
                "browser click accepts either 'selector' or 'x' and 'y', not both".to_owned(),
            ));
        }
        let session_id = ctx.session_id.as_str();
        let transport = self.ensure_transport(session_id, &tab).await?;
        let info = self.sessions.info(session_id, &tab).await?;
        let target = if let Some(selector) = selector {
            let selector = selector
                .as_str()
                .map(str::trim)
                .filter(|selector| !selector.is_empty())
                .ok_or_else(|| {
                    HermesError::Validation("'selector' must be a non-empty string".to_owned())
                })?;
            if selector.chars().count() > MAX_SELECTOR_CHARS {
                return Err(HermesError::Validation(format!(
                    "CSS selector exceeds {MAX_SELECTOR_CHARS} characters"
                )));
            }
            transport.click_selector(selector).await?;
            json!({"selector": selector})
        } else {
            let x = required_f64(args, "x")?;
            let y = required_f64(args, "y")?;
            ensure_in_viewport(info.viewport, x, y)?;
            transport.click(x, y).await?;
            json!({"x": x, "y": y})
        };
        self.redacted_output(
            json!({
                "action": "click",
                "session_id": session_id,
                "tab": tab,
                "target": target,
            }),
            ctx,
        )
    }

    async fn type_text(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "text"])?;
        let tab = tab_name(args)?;
        let text = required_text(args, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        self.ensure_transport(ctx.session_id.as_str(), &tab)
            .await?
            .type_text(text)
            .await?;
        self.redacted_output(
            json!({
                "action": "type",
                "session_id": ctx.session_id.as_str(),
                "tab": tab,
                "characters": text.chars().count(),
            }),
            ctx,
        )
    }

    async fn evaluate(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "expression"])?;
        let tab = tab_name(args)?;
        let expression = required_text(args, "expression", MAX_EXPRESSION_BYTES)?;
        if expression.trim().is_empty() {
            return Err(HermesError::Validation(
                "'expression' must not be empty".to_owned(),
            ));
        }
        let response = self
            .ensure_transport(ctx.session_id.as_str(), &tab)
            .await?
            .evaluate_js(expression)
            .await?;
        self.redacted_output(
            json!({
                "action": "evaluate",
                "session_id": ctx.session_id.as_str(),
                "tab": tab,
                "response": response,
            }),
            ctx,
        )
    }

    async fn dialog(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab", "accept", "prompt_text"])?;
        let tab = tab_name(args)?;
        let accept = optional_bool(args, "accept")?.unwrap_or(true);
        let prompt_text = match args.get("prompt_text") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) if text.len() <= MAX_PROMPT_BYTES => Some(text.as_str()),
            Some(Value::String(_)) => {
                return Err(HermesError::Validation(format!(
                    "'prompt_text' exceeds {MAX_PROMPT_BYTES} bytes"
                )));
            }
            Some(_) => {
                return Err(HermesError::Validation(
                    "'prompt_text' must be a string".to_owned(),
                ));
            }
        };
        if !accept && prompt_text.is_some() {
            return Err(HermesError::Validation(
                "'prompt_text' is only valid when accepting a dialog".to_owned(),
            ));
        }
        let session_id = ctx.session_id.as_str();
        self.ensure_transport(session_id, &tab)
            .await?
            .handle_dialog(accept, prompt_text)
            .await?;
        self.sessions
            .set_dialog(session_id, &tab, DialogState::default())
            .await?;
        self.redacted_output(
            json!({
                "action": "dialog",
                "session_id": session_id,
                "tab": tab,
                "accepted": accept,
                "open": false,
            }),
            ctx,
        )
    }

    async fn tabs(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action"])?;
        let session_id = ctx.session_id.as_str();
        let tabs = self.sessions.list_sessions(session_id).await;
        self.redacted_output(
            json!({
                "action": "tabs",
                "session_id": session_id,
                "count": tabs.len(),
                "tabs": tabs,
            }),
            ctx,
        )
    }

    async fn close(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "tab"])?;
        let tab = tab_name(args)?;
        let session_id = ctx.session_id.as_str();
        let closed = self.sessions.close_session(session_id, &tab).await?;
        self.redacted_output(
            json!({
                "action": "close",
                "session_id": session_id,
                "tab": tab,
                "closed": closed,
            }),
            ctx,
        )
    }

    fn absorbed_dialog_notice(&self, session_id: &str) -> Option<String> {
        self.sessions
            .dialog_registry()
            .pending_dialogs(session_id)
            .into_iter()
            .next()
            .map(|dialog| crate::page_refs::dialog_line(&dialog))
    }

    fn redacted_output(&self, value: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        redacted_output(value, &self.redactor, &ctx.secrets)
    }
}

#[async_trait]
impl Tool for BrowserTool {
    fn name(&self) -> &str {
        "browser"
    }

    fn description(&self) -> &str {
        "Navigate and inspect policy-approved web pages through session-scoped Chrome DevTools Protocol tabs."
    }

    fn toolset(&self) -> &str {
        "browser"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["open", "navigate", "snapshot", "page_list", "screenshot", "click", "click_ref", "type", "fill_ref", "evaluate", "dialog", "tabs", "close"]
                },
                "tab": {"type": "string", "default": DEFAULT_TAB},
                "url": {"type": "string", "description": "Absolute HTTP(S) URL or about:blank for navigate."},
                "max_chars": {"type": "integer", "minimum": 1, "maximum": MAX_DOM_SNAPSHOT_CHARS},
                "find": {"type": "string", "description": "Case-insensitive page-list text filter."},
                "max_items": {"type": "integer", "minimum": 1, "maximum": crate::page_refs::MAX_PAGE_LIST_ITEMS, "default": crate::page_refs::DEFAULT_PAGE_LIST_ITEMS},
                "ref": {"type": "string", "description": "Opaque control ref returned by page_list."},
                "full_page": {"type": "boolean", "default": false},
                "selector": {"type": "string", "description": "CSS selector, mutually exclusive with coordinates."},
                "x": {"type": "number", "minimum": 0},
                "y": {"type": "number", "minimum": 0},
                "text": {"type": "string", "maxLength": MAX_DOM_SNAPSHOT_CHARS},
                "expression": {"type": "string", "description": "JavaScript evaluated with promises awaited."},
                "accept": {"type": "boolean", "default": true},
                "prompt_text": {"type": "string", "maxLength": MAX_PROMPT_BYTES}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    fn redact_preview_arguments(&self, arguments: &mut Value) {
        let action = arguments
            .get("action")
            .and_then(Value::as_str)
            .map(|action| action.trim().to_ascii_lowercase());
        let Some(fields) = arguments.as_object_mut() else {
            return;
        };
        if action.as_deref().is_some_and(|action| {
            matches!(
                action,
                "fill_ref" | "type" | "type_text" | "fill_input" | "insert_text" | "input_text"
            )
        }) && fields.get("text").is_some_and(Value::is_string)
        {
            fields.insert(
                "text".to_owned(),
                Value::String("[REDACTED_INPUT]".to_owned()),
            );
        }
        if let Some(expression) = fields.get("expression").and_then(Value::as_str) {
            let redacted = crate::page_refs::redact_browser_input(expression);
            fields.insert("expression".to_owned(), Value::String(redacted));
        }
        if fields.get("prompt_text").is_some_and(Value::is_string) {
            fields.insert(
                "prompt_text".to_owned(),
                Value::String("[REDACTED_INPUT]".to_owned()),
            );
        }
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        match self.execute_validated(&args, ctx).await {
            Ok(result) => Ok(result),
            Err(error) => Err(redact_browser_error(&self.redactor, &ctx.secrets, error)),
        }
    }
}

impl BrowserTool {
    /// Validate and dispatch one action; [`BrowserTool::execute`] redacts every
    /// propagated error.
    async fn execute_validated(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_real_profile_route(&ctx.hermes_home)?;
        ensure_object(args)?;
        let action = required_string(args, "action")?;
        self.execute_action(action, args, ctx).await
    }
}

/// Mouse button used by [`DesktopBackend::click`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    /// Primary or left mouse button.
    Left,
    /// Secondary or right mouse button.
    Right,
    /// Auxiliary middle mouse button.
    Middle,
}

impl MouseButton {
    /// Return the CDP wire name for this button.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
            Self::Middle => "middle",
        }
    }
}

/// Characters one text insertion asked for and how many landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextDelivery {
    /// Characters the backend reported as inserted.
    pub delivered_chars: usize,
    /// Characters the request asked to insert.
    pub requested_chars: usize,
}

impl TextDelivery {
    /// Report `delivered_chars` of `requested_chars` as landed.
    #[must_use]
    pub const fn new(delivered_chars: usize, requested_chars: usize) -> Self {
        Self {
            delivered_chars,
            requested_chars,
        }
    }
}

/// Object-safe desktop primitives implemented without privileged host commands.
#[async_trait]
pub trait DesktopBackend: Send + Sync {
    /// Move the pointer to a viewport coordinate.
    async fn mouse_move(&self, x: f64, y: f64) -> HermesResult<()>;

    /// Click a mouse button, using click count two for a double click.
    async fn click(&self, x: f64, y: f64, button: MouseButton, click_count: u8)
    -> HermesResult<()>;

    /// Insert Unicode text into the focused element.
    async fn type_text(&self, text: &str) -> HermesResult<()>;

    /// Insert Unicode text and report how many characters landed.
    ///
    /// Backends that can observe partial or failed insertion override this.
    /// The default reports every requested character as delivered once
    /// [`DesktopBackend::type_text`] succeeds.
    async fn type_text_delivery(&self, text: &str) -> HermesResult<TextDelivery> {
        self.type_text(text).await?;
        let requested = text.chars().count();
        Ok(TextDelivery::new(requested, requested))
    }

    /// Replace the focused element's value and report how many characters landed.
    ///
    /// The default falls back to typing the value.
    async fn set_value(&self, text: &str) -> HermesResult<TextDelivery> {
        self.type_text_delivery(text).await
    }

    /// Click a mouse button while holding `modifiers`.
    ///
    /// Backends that can hold keys during a click override this. The default
    /// preserves plain clicks, and refuses a held-key gesture instead of
    /// silently sending it as an unmodified click.
    async fn click_with_modifiers(
        &self,
        x: f64,
        y: f64,
        button: MouseButton,
        click_count: u8,
        modifiers: &[String],
    ) -> HermesResult<()> {
        if modifiers.is_empty() {
            self.click(x, y, button, click_count).await
        } else {
            Err(HermesError::Config(
                "this desktop backend cannot hold keys during a click; no input was sent"
                    .to_owned(),
            ))
        }
    }

    /// Press, move, and release a mouse button between two viewport points.
    ///
    /// Backends that implement drags override this. The default refuses every
    /// drag, so a modified or non-left gesture is never downgraded to a click
    /// or a plain left drag.
    async fn drag(
        &self,
        _from_x: f64,
        _from_y: f64,
        _to_x: f64,
        _to_y: f64,
        _button: MouseButton,
        _modifiers: &[String],
    ) -> HermesResult<()> {
        Err(HermesError::Config(
            "this desktop backend cannot drag; no input was sent".to_owned(),
        ))
    }

    /// Press and release one named key or Unicode character.
    async fn key(&self, key: &str) -> HermesResult<()>;

    /// Press a key chord while holding `modifiers`.
    ///
    /// Backends that can hold keys during a key press override this. The
    /// default preserves plain single-key input and refuses a modified chord
    /// instead of stripping its modifiers.
    async fn key_combo(&self, key: &str, modifiers: &[String]) -> HermesResult<()> {
        if modifiers.is_empty() {
            self.key(key).await
        } else {
            Err(HermesError::Config(
                "this desktop backend cannot hold keys during a key press; no input was sent"
                    .to_owned(),
            ))
        }
    }

    /// Whether the live driver schema for `tool` accepts `property`.
    ///
    /// A Windows driver lists `modifier` for `double_click` alone and drops
    /// it, so a double-click with held keys is refused unless the schema also
    /// carries `button`. Backends that can genuinely deliver held-key
    /// gestures override this.
    fn supports_gesture_property(&self, tool: &str, property: &str) -> bool {
        !(tool == "double_click" && property == "modifier")
    }

    /// Read the live window state used to verify an element drag.
    ///
    /// Backends bound to a driver window override this. The default reports
    /// no window state, so an element drag is refused rather than guessed.
    async fn observe_window_state(&self) -> Option<Value> {
        None
    }

    /// Scroll at a viewport coordinate using CSS-pixel wheel deltas.
    async fn scroll(&self, x: f64, y: f64, delta_x: f64, delta_y: f64) -> HermesResult<()>;

    /// Capture a PNG screenshot as base64 without a data-URL prefix.
    async fn screenshot(&self, full_page: bool) -> HermesResult<String>;

    /// Controls and pixel size reported for a capture.
    ///
    /// Backends that expose a control list override this. The default returns
    /// an empty capture, so existing backends keep their screenshot results
    /// without control rows or preview text.
    async fn capture_controls(&self, _full_page: bool) -> HermesResult<CapturedControls> {
        Ok(CapturedControls::default())
    }

    /// Capture a PNG preview with a temporary textual annotation.
    async fn annotate_preview(&self, annotation: &str, full_page: bool) -> HermesResult<String>;

    /// Return and clear the verdict for the most recent input action.
    ///
    /// Defaults to [`StepVerdict::Ok`] so existing backends retain their
    /// behavior. Backends with independent effect checks may override this.
    /// A backend whose input reply never arrived reports
    /// [`StepVerdict::Uncertain`] rather than a failure: the input may have
    /// taken effect, so the caller must read fresh state before acting again.
    fn take_last_verdict(&self) -> StepVerdict {
        StepVerdict::Ok
    }

    /// What the drift guard reads from this backend now.
    ///
    /// The default reports no window rows, no frame title, and an unknown
    /// page, so a backend without a window inventory leaves the drift guard
    /// idle and the lease fence decides input alone. A backend bound to a
    /// real window overrides this with its live reads.
    async fn observe_drift(&self) -> DriftObservation {
        DriftObservation::default()
    }
}

/// Headless desktop backend implemented directly with CDP input and page methods.
#[derive(Clone)]
pub struct BrowserDesktopBackend {
    transport: Arc<dyn CdpTransport>,
    viewport: Option<Viewport>,
    /// Whether the most recent input's reply was lost. Shared by clones so a
    /// tool and its backend always drain the same outcome.
    lost_input_reply: Arc<std::sync::atomic::AtomicU8>,
}

impl BrowserDesktopBackend {
    /// Wrap an existing real or mock CDP transport.
    ///
    /// Coordinates are validated for finiteness and non-negativity but are not
    /// bounded by an upper viewport; use [`Self::with_viewport`] to also refuse
    /// coordinates outside a known viewport.
    #[must_use]
    pub fn new(transport: Arc<dyn CdpTransport>) -> Self {
        Self {
            transport,
            viewport: None,
            lost_input_reply: Arc::new(std::sync::atomic::AtomicU8::new(0)),
        }
    }

    /// Wrap an existing real or mock CDP transport and refuse coordinates
    /// outside `viewport`.
    ///
    /// Pointer and scroll coordinates are additionally bounded by the
    /// viewport's upper bounds so direct backend callers cannot dispatch input
    /// events far outside the rendered surface.
    #[must_use]
    pub fn with_viewport(transport: Arc<dyn CdpTransport>, viewport: Viewport) -> Self {
        Self {
            transport,
            viewport: Some(viewport),
            lost_input_reply: Arc::new(std::sync::atomic::AtomicU8::new(0)),
        }
    }

    /// Return the underlying transport.
    #[must_use]
    pub const fn transport(&self) -> &Arc<dyn CdpTransport> {
        &self.transport
    }

    /// Refuse coordinates outside the configured upper viewport bounds.
    fn ensure_within_viewport(&self, x: f64, y: f64) -> HermesResult<()> {
        match self.viewport {
            Some(viewport) => ensure_in_viewport(viewport, x, y),
            None => Ok(()),
        }
    }

    /// Clear the previous input outcome before a new input can leave one.
    fn begin_input(&self) {
        self.lost_input_reply.store(0, Ordering::SeqCst);
    }

    /// Remember that an input command failed after it may have reached CDP.
    ///
    /// A timeout or transport failure cannot prove the input was not applied,
    /// so the backend must surface uncertainty instead of the default `Ok`.
    fn note_input_reply<T>(&self, result: HermesResult<T>) -> HermesResult<T> {
        if result.is_err() {
            self.lost_input_reply.store(1, Ordering::SeqCst);
        }
        result
    }

    /// Measure the focused editable element's text length through the page.
    ///
    /// Returns `None` when there is no editable target or the observation is
    /// unavailable, so delivery falls back to zero instead of being guessed.
    async fn active_text_length(&self) -> Option<usize> {
        let response = self
            .transport
            .evaluate_js(BROWSER_ACTIVE_TEXT_LENGTH_EXPRESSION)
            .await
            .ok()?;
        let value = browser_evaluation_value(&response).ok()?;
        let length = value.as_u64()?;
        usize::try_from(length).ok()
    }
}

impl std::fmt::Debug for BrowserDesktopBackend {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BrowserDesktopBackend")
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl DesktopBackend for BrowserDesktopBackend {
    async fn mouse_move(&self, x: f64, y: f64) -> HermesResult<()> {
        self.begin_input();
        ensure_finite_coordinate(x, "x")?;
        ensure_finite_coordinate(y, "y")?;
        self.ensure_within_viewport(x, y)?;
        self.note_input_reply(
            self.transport
                .command(
                    "Input.dispatchMouseEvent",
                    json!({"type": "mouseMoved", "x": x, "y": y}),
                )
                .await,
        )
        .map(|_| ())
    }

    async fn click(
        &self,
        x: f64,
        y: f64,
        button: MouseButton,
        click_count: u8,
    ) -> HermesResult<()> {
        self.begin_input();
        ensure_finite_coordinate(x, "x")?;
        ensure_finite_coordinate(y, "y")?;
        self.ensure_within_viewport(x, y)?;
        if !(1..=2).contains(&click_count) {
            return Err(HermesError::Validation(
                "desktop click count must be one or two".to_owned(),
            ));
        }
        for count in 1..=click_count {
            for event_type in ["mousePressed", "mouseReleased"] {
                self.note_input_reply(
                    self.transport
                        .command(
                            "Input.dispatchMouseEvent",
                            json!({
                                "type": event_type,
                                "x": x,
                                "y": y,
                                "button": button.as_str(),
                                "clickCount": count,
                            }),
                        )
                        .await,
                )?;
            }
        }
        Ok(())
    }

    async fn click_with_modifiers(
        &self,
        x: f64,
        y: f64,
        button: MouseButton,
        click_count: u8,
        modifiers: &[String],
    ) -> HermesResult<()> {
        if modifiers.is_empty() {
            return self.click(x, y, button, click_count).await;
        }
        let modifier_mask = cdp_modifier_mask(modifiers)?;
        self.begin_input();
        ensure_finite_coordinate(x, "x")?;
        ensure_finite_coordinate(y, "y")?;
        self.ensure_within_viewport(x, y)?;
        if !(1..=2).contains(&click_count) {
            return Err(HermesError::Validation(
                "desktop click count must be one or two".to_owned(),
            ));
        }
        let buttons = cdp_buttons_mask(button);
        for count in 1..=click_count {
            for event_type in ["mousePressed", "mouseReleased"] {
                self.note_input_reply(
                    self.transport
                        .command(
                            "Input.dispatchMouseEvent",
                            json!({
                                "type": event_type,
                                "x": x,
                                "y": y,
                                "button": button.as_str(),
                                "buttons": buttons,
                                "clickCount": count,
                                "modifiers": modifier_mask,
                            }),
                        )
                        .await,
                )?;
            }
        }
        Ok(())
    }

    async fn drag(
        &self,
        from_x: f64,
        from_y: f64,
        to_x: f64,
        to_y: f64,
        button: MouseButton,
        modifiers: &[String],
    ) -> HermesResult<()> {
        let modifier_mask = cdp_modifier_mask(modifiers)?;
        self.begin_input();
        ensure_finite_coordinate(from_x, "from_x")?;
        ensure_finite_coordinate(from_y, "from_y")?;
        ensure_finite_coordinate(to_x, "to_x")?;
        ensure_finite_coordinate(to_y, "to_y")?;
        self.ensure_within_viewport(from_x, from_y)?;
        self.ensure_within_viewport(to_x, to_y)?;
        let buttons = cdp_buttons_mask(button);
        for (event_type, x, y) in [
            ("mousePressed", from_x, from_y),
            ("mouseMoved", to_x, to_y),
            ("mouseReleased", to_x, to_y),
        ] {
            self.note_input_reply(
                self.transport
                    .command(
                        "Input.dispatchMouseEvent",
                        json!({
                            "type": event_type,
                            "x": x,
                            "y": y,
                            "button": button.as_str(),
                            "buttons": buttons,
                            "clickCount": 1,
                            "modifiers": modifier_mask,
                        }),
                    )
                    .await,
            )?;
        }
        Ok(())
    }

    async fn type_text(&self, text: &str) -> HermesResult<()> {
        self.begin_input();
        required_text_value(text, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        self.note_input_reply(self.transport.type_text(text).await)
    }

    async fn type_text_delivery(&self, text: &str) -> HermesResult<TextDelivery> {
        required_text_value(text, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        let requested = text.chars().count();
        let before = self.active_text_length().await;
        self.type_text(text).await?;
        let after = self.active_text_length().await;
        let delivered = match (before, after) {
            (Some(before), Some(after)) => after.saturating_sub(before).min(requested),
            _ => 0,
        };
        Ok(TextDelivery::new(delivered, requested))
    }

    async fn key(&self, key: &str) -> HermesResult<()> {
        self.begin_input();
        let key = KeyStroke::parse(key)?;
        let down_type = if key.text.is_some() {
            "keyDown"
        } else {
            "rawKeyDown"
        };
        let mut down = json!({
            "type": down_type,
            "key": key.key.as_str(),
            "code": key.code.as_str(),
            "windowsVirtualKeyCode": key.virtual_code,
            "nativeVirtualKeyCode": key.virtual_code,
        });
        if let Some(text) = key.text.as_deref() {
            down["text"] = Value::String(text.to_owned());
            down["unmodifiedText"] = Value::String(text.to_owned());
        }
        self.note_input_reply(self.transport.command("Input.dispatchKeyEvent", down).await)?;
        self.note_input_reply(
            self.transport
                .command(
                    "Input.dispatchKeyEvent",
                    json!({
                        "type": "keyUp",
                        "key": key.key.as_str(),
                        "code": key.code.as_str(),
                        "windowsVirtualKeyCode": key.virtual_code,
                        "nativeVirtualKeyCode": key.virtual_code,
                    }),
                )
                .await,
        )?;
        Ok(())
    }

    async fn key_combo(&self, key: &str, modifiers: &[String]) -> HermesResult<()> {
        if modifiers.is_empty() {
            return self.key(key).await;
        }
        let modifier_mask = cdp_modifier_mask(modifiers)?;
        let modifier_strokes: Vec<KeyStroke> = modifiers
            .iter()
            .filter_map(|modifier| combo_modifier_stroke(modifier))
            .collect();
        if modifier_strokes.len() != modifiers.len() {
            return Err(HermesError::Validation(
                "unsupported modifier for key combo; no input was sent".to_owned(),
            ));
        }
        self.begin_input();
        let key = KeyStroke::parse(&normalize_combo_key(key))?;
        for stroke in &modifier_strokes {
            self.note_input_reply(
                self.transport
                    .command(
                        "Input.dispatchKeyEvent",
                        json!({
                            "type": "rawKeyDown",
                            "key": stroke.key.as_str(),
                            "code": stroke.code.as_str(),
                            "windowsVirtualKeyCode": stroke.virtual_code,
                            "nativeVirtualKeyCode": stroke.virtual_code,
                            "modifiers": modifier_mask,
                        }),
                    )
                    .await,
            )?;
        }
        let down_type = if key.text.is_some() {
            "keyDown"
        } else {
            "rawKeyDown"
        };
        let mut down = json!({
            "type": down_type,
            "key": key.key.as_str(),
            "code": key.code.as_str(),
            "windowsVirtualKeyCode": key.virtual_code,
            "nativeVirtualKeyCode": key.virtual_code,
            "modifiers": modifier_mask,
        });
        if let Some(text) = key.text.as_deref() {
            down["text"] = Value::String(text.to_owned());
            down["unmodifiedText"] = Value::String(text.to_owned());
        }
        self.note_input_reply(self.transport.command("Input.dispatchKeyEvent", down).await)?;
        self.note_input_reply(
            self.transport
                .command(
                    "Input.dispatchKeyEvent",
                    json!({
                        "type": "keyUp",
                        "key": key.key.as_str(),
                        "code": key.code.as_str(),
                        "windowsVirtualKeyCode": key.virtual_code,
                        "nativeVirtualKeyCode": key.virtual_code,
                        "modifiers": modifier_mask,
                    }),
                )
                .await,
        )?;
        for stroke in modifier_strokes.iter().rev() {
            self.note_input_reply(
                self.transport
                    .command(
                        "Input.dispatchKeyEvent",
                        json!({
                            "type": "keyUp",
                            "key": stroke.key.as_str(),
                            "code": stroke.code.as_str(),
                            "windowsVirtualKeyCode": stroke.virtual_code,
                            "nativeVirtualKeyCode": stroke.virtual_code,
                        }),
                    )
                    .await,
            )?;
        }
        Ok(())
    }

    async fn scroll(&self, x: f64, y: f64, delta_x: f64, delta_y: f64) -> HermesResult<()> {
        self.begin_input();
        ensure_finite_coordinate(x, "x")?;
        ensure_finite_coordinate(y, "y")?;
        self.ensure_within_viewport(x, y)?;
        validate_scroll_deltas(delta_x, delta_y)?;
        self.note_input_reply(
            self.transport
                .command(
                    "Input.dispatchMouseEvent",
                    json!({
                        "type": "mouseWheel",
                        "x": x,
                        "y": y,
                        "deltaX": delta_x,
                        "deltaY": delta_y,
                    }),
                )
                .await,
        )?;
        Ok(())
    }

    async fn screenshot(&self, full_page: bool) -> HermesResult<String> {
        self.transport.screenshot_png_base64(full_page).await
    }

    async fn capture_controls(&self, full_page: bool) -> HermesResult<CapturedControls> {
        let expression = browser_control_capture_expression(full_page);
        let response = self.transport.evaluate_js(&expression).await?;
        captured_controls_from_evaluation(&response)
    }

    async fn annotate_preview(&self, annotation: &str, full_page: bool) -> HermesResult<String> {
        let annotation = required_text_value(annotation, "annotation", MAX_ANNOTATION_CHARS)?;
        let encoded = serde_json::to_string(annotation)?;
        let element_id = next_annotation_element_id();
        let install = format!(
            "(()=>{{const old=document.getElementById('{element_id}');if(old)old.remove();const note=document.createElement('div');note.id='{element_id}';note.textContent={encoded};note.style.cssText='position:fixed;left:12px;top:12px;z-index:2147483647;max-width:80vw;padding:8px 12px;background:#111;color:#fff;border:1px solid #aaa;font:14px sans-serif;white-space:pre-wrap';document.documentElement.appendChild(note);return true;}})()"
        );
        // Arm cleanup before installing the overlay: cancellation during install
        // or the screenshot await must still remove this invocation's element.
        let mut cleanup = AnnotationCleanupGuard::arm(Arc::clone(&self.transport), element_id);
        self.transport.evaluate_js(&install).await?;
        let screenshot = self.screenshot(full_page).await;
        let cleanup_result = cleanup.cleanup().await;
        match (screenshot, cleanup_result) {
            (Ok(image), Ok(())) => Ok(image),
            (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        }
    }

    async fn set_value(&self, text: &str) -> HermesResult<TextDelivery> {
        self.begin_input();
        required_text_value(text, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        let requested = text.chars().count();
        let expression = browser_set_value_expression(text)?;
        let response = self.note_input_reply(self.transport.evaluate_js(&expression).await)?;
        let delivered = browser_evaluation_value(&response)?
            .as_u64()
            .and_then(|count| usize::try_from(count).ok())
            .unwrap_or(0)
            .min(requested);
        Ok(TextDelivery::new(delivered, requested))
    }

    fn take_last_verdict(&self) -> StepVerdict {
        if self.lost_input_reply.swap(0, Ordering::SeqCst) == 1 {
            StepVerdict::Uncertain
        } else {
            StepVerdict::Ok
        }
    }

    fn supports_gesture_property(&self, _tool: &str, _property: &str) -> bool {
        true
    }

    async fn observe_drift(&self) -> DriftObservation {
        // One bounded live read of the page this transport is bound to: the
        // frame's title and the loaded document's identity, so the drift
        // guard binds captures and batches to the real page. A failed,
        // timed-out, or unreadable read is explicit and refuses guarded input.
        let response = tokio::time::timeout(
            DEFAULT_CDP_TIMEOUT,
            self.transport.evaluate_js(DRIFT_IDENTITY_EXPRESSION),
        )
        .await;
        let Ok(Ok(response)) = response else {
            return DriftObservation::read_error();
        };
        let Ok(value) = browser_evaluation_value(&response) else {
            return DriftObservation::read_error();
        };
        let title = value.get("title").and_then(Value::as_str);
        let url = value.get("url").and_then(Value::as_str);
        let load = value.get("load").and_then(Value::as_f64);
        let (Some(title), Some(url), Some(load)) = (title, url, load) else {
            return DriftObservation::read_error();
        };
        if !load.is_finite() {
            return DriftObservation::read_error();
        }
        let title = title
            .chars()
            .take(MAX_WINDOW_TITLE_CHARS)
            .collect::<String>();
        // The connection owner stands in for the window row: one transport is
        // bound to one page target, so its owner id keeps the anchor stable
        // across reads of the same connection.
        let window_id = self
            .transport
            .dialog_owner_id()
            .and_then(|owner| i64::try_from(owner).ok())
            .unwrap_or(0);
        let anchor = WindowAnchor::new(0, window_id, DRIFT_WINDOW_APP, title.as_str());
        DriftObservation {
            listed: Some(anchor.clone()),
            frame_title: title,
            relisted: Some(anchor),
            page: CapturedPage::Loaded(PageIdentity::new(
                DRIFT_PAGE_BUS,
                url,
                vec![format!("load@{load}")],
            )),
        }
    }
}

/// In-page projection of the interactive controls a CDP page shows.
///
/// The expression returns the capture size in CSS pixels and one row per
/// visible control. The row count and roles are bounded in the page, while
/// labels are returned whole and bounded by the Rust capture boundary so a
/// label longer than the preview and listing caps still reaches recovery
/// files. It never marks a control as clickable: the tool applies
/// [`crate::computer_use_controls::click_center`] to each frame so an
/// off-window midpoint is omitted instead of clamped.
///
/// A control whose value is a credential is never labelled with that value:
/// the value of a password field, or of a field whose `autocomplete`, `name`,
/// or `id` names a password, a one-time code, or payment card data, is never
/// read. Such a control is labelled from its accessible name or other static
/// attributes and marked `[protected]`, so the model can still tell it apart
/// and fill it.
///
/// All three attributes are read through one normalizer. Camel case is
/// split, letters are lowercased, and every run of any other character ends
/// a word, so `cc_number`, `cc-number`, `ccNumber` and `cc number` are the
/// same name and none of them can slip past the matcher by its spelling.
/// A sensitive name is matched as whole words only, so `pan` protects a
/// field named `pan` and leaves one named `company` visible.
const BROWSER_CONTROL_CAPTURE_EXPRESSION: &str = r#"(()=>{
const full=__HERMES_FULL_PAGE__;
const maxControls=__HERMES_MAX_CONTROLS__;
const roleLimit=__HERMES_ROLE_CHARS__;
const sensitiveAutocomplete=__HERMES_SENSITIVE_AUTOCOMPLETE__;
const sensitivePhrases=__HERMES_SENSITIVE_PHRASES__;
const words=(value)=>String(value==null?'':value).replace(/([a-z])([A-Z])/g,'$1 $2').toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
const hasPhrase=(tokens,phrases)=>phrases.some((phrase)=>{const wanted=phrase.split(' ');return tokens.some((_,start)=>wanted.every((word,offset)=>tokens[start+offset]===word));});
const selector='a[href],area[href],button,input,select,textarea,summary,[contenteditable="true"],[role="button"],[role="link"],[role="checkbox"],[role="radio"],[role="switch"],[role="tab"],[role="menuitem"],[role="option"],[role="textbox"],[role="combobox"],[role="searchbox"],[tabindex]:not([tabindex="-1"])';
const clean=(value)=>String(value==null?'':value).replace(/\s+/g,' ').trim();
const protectedInput=(element)=>{
if(element.tagName!=='INPUT'&&element.tagName!=='TEXTAREA'&&element.tagName!=='SELECT')return false;
const type=(element.getAttribute('type')||'').toLowerCase();
if(type==='password')return true;
if(hasPhrase(words(element.getAttribute('autocomplete')),sensitiveAutocomplete))return true;
return hasPhrase(words((element.getAttribute('name')||'')+' '+(element.getAttribute('id')||'')),sensitivePhrases);
};
const protectedLabel=(label)=>label?'[protected] '+label:'[protected input]';
const labelOf=(element)=>{
const aria=clean(element.getAttribute('aria-label'));
if(aria)return aria;
const labelledBy=clean(element.getAttribute('aria-labelledby'));
if(labelledBy){
const labelled=clean(labelledBy.split(/\s+/).map((id)=>{const node=document.getElementById(id);return node?node.textContent:'';}).join(' '));
if(labelled)return labelled;
}
if(protectedInput(element)){
return clean(element.getAttribute('title')||element.getAttribute('placeholder')||element.getAttribute('name')||element.getAttribute('alt')||'');
}
if(element.tagName==='INPUT'||element.tagName==='TEXTAREA'||element.tagName==='SELECT'){
const value=clean(element.value);
if(value)return value;
}
const text=clean(element.innerText||element.textContent);
if(text)return text;
return clean(element.getAttribute('title')||element.getAttribute('placeholder')||element.getAttribute('name')||element.getAttribute('alt')||'');
};
const roleOf=(element)=>{
const explicit=clean(element.getAttribute('role'));
if(explicit)return explicit;
const tag=element.tagName.toLowerCase();
if(tag==='a'||tag==='area')return 'link';
if(tag==='button'||tag==='summary')return 'button';
if(tag==='select')return 'combobox';
if(tag==='textarea')return 'textbox';
if(tag==='input'){
const type=(element.getAttribute('type')||'text').toLowerCase();
if(type==='checkbox')return 'checkbox';
if(type==='radio')return 'radio';
if(type==='range')return 'slider';
if(type==='button'||type==='submit'||type==='reset'||type==='image')return 'button';
if(type==='search')return 'searchbox';
return 'textbox';
}
if(element.isContentEditable)return 'textbox';
return 'control';
};
const viewportWidth=Math.max(0,Math.floor(window.innerWidth||0));
const viewportHeight=Math.max(0,Math.floor(window.innerHeight||0));
const root=document.documentElement;
const body=document.body;
const documentWidth=Math.max(root?root.scrollWidth:0,body?body.scrollWidth:0,viewportWidth);
const documentHeight=Math.max(root?root.scrollHeight:0,body?body.scrollHeight:0,viewportHeight);
const width=full?Math.min(4096,documentWidth):viewportWidth;
const height=full?Math.min(8192,documentHeight):viewportHeight;
const scrollX=full?Math.floor(window.scrollX||window.pageXOffset||0):0;
const scrollY=full?Math.floor(window.scrollY||window.pageYOffset||0):0;
const rows=[];
const seen=new Set();
for(const element of document.querySelectorAll(selector)){
if(rows.length>=maxControls)break;
if(seen.has(element))continue;
seen.add(element);
if(element.getAttribute('aria-hidden')==='true')continue;
let style;
try{style=window.getComputedStyle(element);}catch(_){continue;}
if(!style||style.display==='none'||style.visibility==='hidden'||style.visibility==='collapse')continue;
if(Number.parseFloat(style.opacity)===0)continue;
const rect=element.getBoundingClientRect();
if(!rect||!Number.isFinite(rect.width)||!Number.isFinite(rect.height)||rect.width<=0||rect.height<=0)continue;
const frameWidth=Math.round(rect.width);
const frameHeight=Math.round(rect.height);
if(frameWidth<=0||frameHeight<=0)continue;
rows.push({
	index:rows.length+1,
	role:roleOf(element).slice(0,roleLimit),
	label:protectedInput(element)?protectedLabel(labelOf(element)):labelOf(element),
frame:{x:Math.round(rect.left+scrollX),y:Math.round(rect.top+scrollY),width:frameWidth,height:frameHeight},
enabled:!element.disabled&&element.getAttribute('aria-disabled')!=='true'
});
}
return {width,height,controls:rows};
})()"#;

/// Length in characters of the focused editable element's text.
///
/// Returns `null` when there is no active element or it cannot receive text,
/// so a non-editable target never reports an increase.
const BROWSER_ACTIVE_TEXT_LENGTH_EXPRESSION: &str = r"(()=>{const element=document.activeElement;if(!element)return null;if(element.isContentEditable){return Array.from(element.textContent||'').length;}if(element.tagName==='INPUT'||element.tagName==='TEXTAREA'){return Array.from(String(element.value||'')).length;}return null;})()";

/// In-page replacement of the focused control's value.
///
/// The text is inserted as a JSON string literal, so page content can never
/// change the expression's shape. The returned count is what the control holds
/// after the event handlers ran, not what the caller asked to write.
const BROWSER_SET_VALUE_EXPRESSION: &str = r"(()=>{const element=document.activeElement;if(!element)return 0;const text=__HERMES_TEXT__;if(element.isContentEditable){element.textContent=text;element.dispatchEvent(new Event('input',{bubbles:true}));return Array.from(element.textContent||'').length;}if('value' in element){try{element.value=text;}catch(_){return 0;}element.dispatchEvent(new Event('input',{bubbles:true}));element.dispatchEvent(new Event('change',{bubbles:true}));return Array.from(String(element.value||'')).length;}return 0;})()";

/// `autocomplete` tokens whose field value is a credential or payment detail.
///
/// The list follows the HTML specification's payment and sign-in fields
/// together with the spellings browsers accept for one-time codes. A field
/// carrying any of them is labelled without its value, exactly like a
/// password field. The tokens are given in their specification spelling;
/// [`sensitive_field_words`] reads them the same way it reads the attribute,
/// so `cc-number`, `cc_number` and `ccNumber` are all recognized.
const SENSITIVE_AUTOCOMPLETE_TOKENS: &[&str] = &[
    "cc-name",
    "cc-given-name",
    "cc-additional-name",
    "cc-family-name",
    "cc-number",
    "cc-exp",
    "cc-exp-month",
    "cc-exp-year",
    "cc-csc",
    "cc-type",
    "current-password",
    "new-password",
    "one-time-code",
    "one-time-password",
    "otp",
    "sms-otp",
];

/// Words that name a password, a one-time code, or payment card data on
/// their own.
///
/// Each entry is a run of whole words in the spelling [`sensitive_field_words`]
/// gives an attribute, so `cc_number`, `cc-number`, `ccNumber` and
/// `cc number` all match the entry `cc number`, while `pan` matches a field
/// named exactly that and never one that merely contains the letters, such
/// as `company`. The vocabulary is the one [`crate::page_refs::page_list`]
/// applies when it hides the value of a sensitive field.
const SENSITIVE_FIELD_PHRASES: &[&str] = &[
    "card number",
    "card no",
    "cardnumber",
    "ccnumber",
    "ccnum",
    "cc num",
    "cc number",
    "pan",
    "cvc",
    "cvc 2",
    "cvc2",
    "cvv",
    "cvv 2",
    "cvv2",
    "csc",
    "security code",
    "securitycode",
    "card code",
    "cardcode",
    "verificationcode",
    "exp month",
    "expmonth",
    "expiry month",
    "expirymonth",
    "expiration month",
    "expirationmonth",
    "exp mm",
    "expmm",
    "ccmonth",
    "exp year",
    "expyear",
    "expiry year",
    "expiryyear",
    "expiration year",
    "expirationyear",
    "exp yy",
    "expyy",
    "exp yyyy",
    "expyyyy",
    "ccyear",
    "exp",
    "expiry",
    "expiration",
    "expiry date",
    "expirydate",
    "expiration date",
    "expirationdate",
    "mm yy",
    "mmyy",
    "mm yyyy",
    "mmyyyy",
    "valid thru",
    "validthru",
    "onetime",
    "twofactor",
    "onetimecode",
    "twofactorcode",
    "password",
    "passwd",
    "passcode",
    "passphrase",
    "pin",
    "pw",
    "pwd",
    "secret",
    "token",
    "auth code",
    "6 digit code",
    "otp",
    "totp",
    "2fa",
    "mfa",
    "verification code",
];

/// Words that name a credential only together with one of
/// [`SENSITIVE_FIELD_SUFFIXES`], as `sms` does in `sms code`.
const SENSITIVE_FIELD_QUALIFIERS: &[&str] = &[
    "one time",
    "two factor",
    "onetime",
    "twofactor",
    "otp",
    "totp",
    "2fa",
    "mfa",
    "verification",
    "security",
    "passcode",
    "auth",
    "authentication",
    "authenticator",
    "sms",
];

/// Words that name a credential behind any of [`SENSITIVE_FIELD_QUALIFIERS`].
const SENSITIVE_FIELD_SUFFIXES: &[&str] = &["code", "pin", "token"];

/// Every phrase the capture expression treats as the name of a credential:
/// the phrases that stand alone and each qualifier alone and followed by
/// each suffix, in the spelling [`sensitive_field_words`] produces.
fn sensitive_field_phrases() -> Vec<String> {
    let mut phrases: Vec<String> = SENSITIVE_FIELD_PHRASES
        .iter()
        .map(|phrase| (*phrase).to_owned())
        .collect();
    for qualifier in SENSITIVE_FIELD_QUALIFIERS {
        phrases.push((*qualifier).to_owned());
        for suffix in SENSITIVE_FIELD_SUFFIXES {
            phrases.push(format!("{qualifier} {suffix}"));
        }
    }
    phrases
}

/// Words an attribute value is read as by the capture expression.
///
/// This mirrors the in-page normalizer exactly: camel case is split, letters
/// are lowercased, and every run of any other character ends a word. The
/// vocabulary is read the same way, so a separator in an attribute or in an
/// entry never changes what matches.
fn sensitive_field_words(value: &str) -> Vec<String> {
    let mut split = String::with_capacity(value.len().saturating_add(8));
    let mut previous_lower = false;
    for character in value.chars() {
        if previous_lower && character.is_ascii_uppercase() {
            split.push(' ');
        }
        previous_lower = character.is_ascii_lowercase();
        split.push(character);
    }
    split
        .to_ascii_lowercase()
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Render `entries` as the JavaScript array of string literals the capture
/// expression reads. The entries are words and digits only, so nothing in
/// them can end a string literal early.
fn javascript_string_array<I, E>(entries: I) -> String
where
    I: IntoIterator<Item = E>,
    E: AsRef<str>,
{
    let entries: Vec<String> = entries
        .into_iter()
        .map(|entry| format!("'{}'", entry.as_ref()))
        .collect();
    format!("[{}]", entries.join(","))
}

/// Render the sensitive token list as the JavaScript array the expression reads.
fn sensitive_autocomplete_literal() -> String {
    javascript_string_array(
        SENSITIVE_AUTOCOMPLETE_TOKENS
            .iter()
            .map(|token| sensitive_field_words(token).join(" ")),
    )
}

/// Render every sensitive phrase as the JavaScript array the expression reads.
fn sensitive_phrase_literal() -> String {
    javascript_string_array(sensitive_field_phrases())
}

fn browser_control_capture_expression(full_page: bool) -> String {
    let full_page = if full_page { "true" } else { "false" };
    let max_controls = MAX_REMEMBERED_CONTROLS.to_string();
    let role_chars = MAX_CAPTURED_CONTROL_ROLE_CHARS.to_string();
    BROWSER_CONTROL_CAPTURE_EXPRESSION
        .replace("__HERMES_FULL_PAGE__", full_page)
        .replace("__HERMES_MAX_CONTROLS__", max_controls.as_str())
        .replace("__HERMES_ROLE_CHARS__", role_chars.as_str())
        .replace(
            "__HERMES_SENSITIVE_AUTOCOMPLETE__",
            &sensitive_autocomplete_literal(),
        )
        .replace("__HERMES_SENSITIVE_PHRASES__", &sensitive_phrase_literal())
}

fn browser_set_value_expression(text: &str) -> HermesResult<String> {
    let encoded = serde_json::to_string(text)?;
    Ok(BROWSER_SET_VALUE_EXPRESSION.replace("__HERMES_TEXT__", encoded.as_str()))
}

fn browser_evaluation_value(response: &Value) -> HermesResult<Value> {
    if response.get("exceptionDetails").is_some() {
        return Err(HermesError::Protocol(
            "browser control projection evaluation failed".to_owned(),
        ));
    }
    response
        .get("result")
        .and_then(|result| result.get("value"))
        .cloned()
        .ok_or_else(|| HermesError::Protocol("CDP evaluation returned no plain value".to_owned()))
}

fn captured_controls_from_evaluation(response: &Value) -> HermesResult<CapturedControls> {
    let value = browser_evaluation_value(response)?;
    let object = value.as_object().ok_or_else(|| {
        HermesError::Protocol("CDP control projection did not return an object".to_owned())
    })?;
    let size = CaptureSize::from_wire(
        object.get("width").unwrap_or(&Value::Null),
        object.get("height").unwrap_or(&Value::Null),
    );
    let controls: Vec<Control> = object
        .get("controls")
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |rows| {
            rows.iter()
                .take(MAX_REMEMBERED_CONTROLS)
                .enumerate()
                .filter_map(|(position, row)| {
                    let fallback = u32::try_from(position.saturating_add(1)).ok()?;
                    captured_control_from_wire(row, fallback)
                })
                .collect()
        });
    Ok(CapturedControls { controls, size })
}

fn captured_control_from_wire(row: &Value, fallback_index: u32) -> Option<Control> {
    let object = row.as_object()?;
    let index = object
        .get("index")
        .and_then(Value::as_u64)
        .and_then(|index| u32::try_from(index).ok())
        .filter(|index| *index > 0)
        .unwrap_or(fallback_index);
    let role = bounded_control_text(
        object.get("role"),
        "control",
        MAX_CAPTURED_CONTROL_ROLE_CHARS,
    );
    let label = bounded_control_text(object.get("label"), "", MAX_CAPTURED_CONTROL_LABEL_CHARS);
    let enabled = object
        .get("enabled")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let frame = object.get("frame").and_then(frame_from_wire);
    Some(Control {
        index,
        role,
        label,
        frame,
        enabled,
    })
}

/// Copy one CDP-returned control string, capped at `maximum` characters.
fn bounded_control_text(value: Option<&Value>, fallback: &str, maximum: usize) -> String {
    value
        .and_then(Value::as_str)
        .unwrap_or(fallback)
        .chars()
        .take(maximum)
        .collect()
}

fn frame_from_wire(value: &Value) -> Option<Frame> {
    let object = value.as_object()?;
    let x = object.get("x")?.as_i64()?;
    let y = object.get("y")?.as_i64()?;
    let width = object.get("width")?.as_i64()?;
    let height = object.get("height")?.as_i64()?;
    if width <= 0 || height <= 0 {
        return None;
    }
    Some(Frame::new(x, y, width, height))
}

/// Return a process-unique overlay element ID so concurrent previews cannot
/// remove or replace each other's annotation.
fn next_annotation_element_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    format!(
        "hermes-preview-annotation-{}",
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

fn annotation_cleanup_expression(element_id: &str) -> String {
    format!(
        "(()=>{{const note=document.getElementById('{element_id}');if(note)note.remove();return true;}})()"
    )
}

/// RAII cleanup for one annotation preview overlay.
///
/// It is armed before the overlay is installed, keeps the awaited cleanup on the
/// normal and error paths, and disarms only after that cleanup succeeds. If the
/// preview future is cancelled first, dropping the guard spawns a bounded
/// best-effort removal of exactly this invocation's element ID.
struct AnnotationCleanupGuard {
    transport: Arc<dyn CdpTransport>,
    element_id: String,
    armed: bool,
}

impl AnnotationCleanupGuard {
    fn arm(transport: Arc<dyn CdpTransport>, element_id: String) -> Self {
        Self {
            transport,
            element_id,
            armed: true,
        }
    }

    async fn cleanup(&mut self) -> HermesResult<()> {
        if !self.armed {
            return Ok(());
        }
        let expression = annotation_cleanup_expression(&self.element_id);
        let result = self.transport.evaluate_js(&expression).await.map(|_| ());
        if result.is_ok() {
            self.armed = false;
        }
        result
    }
}

impl Drop for AnnotationCleanupGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let transport = Arc::clone(&self.transport);
        let expression = annotation_cleanup_expression(&self.element_id);
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                let _cleanup = handle.spawn(async move {
                    let _ =
                        tokio::time::timeout(CDP_CLOSE_TIMEOUT, transport.evaluate_js(&expression))
                            .await;
                });
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    "cancelled annotation preview dropped outside a runtime; skipping overlay cleanup"
                );
            }
        }
    }
}

/// Object-safe lifecycle seam for one attached embedded `cua-driver`.
///
/// The tool never executes a driver command itself: it asks a host to
/// preflight, start, stop, and reap. [`CuaDriverRuntime`] is the production
/// host over [`SystemCuaDriverRunner`]; a deterministic runner can be injected
/// through [`CuaDriverRuntime::new`] instead.
pub trait CuaDriverHost: Send + Sync {
    /// Verify code identity and the advertised runtime contract.
    ///
    /// On macOS the `.app` bundle must pass `/usr/bin/codesign --verify
    /// --strict` before the driver manifest is executed at all. The
    /// `--requirement` argument is included unless the local ad-hoc signing
    /// opt-in is enabled; `--verify`, `--strict`, the bundle identifier, and
    /// the executable binding remain mandatory in both modes. The advertised
    /// version must be at least `0.20.0`, every required `mcp`/`serve`/`stop`
    /// flag must be present, and the advertised command must bind to the
    /// selected executable inside the verified `Contents/MacOS` directory.
    fn preflight(&self) -> HermesResult<CuaDriverContractStatus>;

    /// Start one private embedded daemon bound to `token`.
    ///
    /// The daemon owns a `0700` owner directory and runs with a sanitized
    /// environment under a bounded probe budget.
    fn start_daemon(&self, token: &str) -> HermesResult<EmbeddedCuaDaemon>;

    /// Stop a daemon returned by [`Self::start_daemon`].
    ///
    /// The daemon is borrowed mutably because stopping retires its socket and
    /// owner marker and releases its retained child handle and owner lock in
    /// place. The host must verify daemon ownership and driver identity before
    /// any status or stop command is attempted.
    fn stop_daemon(&self, daemon: &mut EmbeddedCuaDaemon) -> HermesResult<()>;

    /// Retire daemons whose owner markers are stale at `now`.
    fn reap_orphans(&self, now: SystemTime) -> HermesResult<CuaOrphanReaperReport>;

    /// Return the exact driver executable bound to this host.
    fn driver_command(&self) -> &Path;
}

/// Validated static configuration for one embedded `cua-driver` runtime.
///
/// The driver executable and the owner directory must be absolute and free of
/// `.`/`..` segments. The environment captured here is sanitized on
/// construction, so an instance never retains a credential-bearing process
/// variable, and the daemon controller sanitizes it again before every spawn.
#[derive(Clone)]
pub struct CuaDriverToolConfig {
    driver_command: PathBuf,
    owner_directory: PathBuf,
    daemon_config: EmbeddedCuaDaemonConfig,
    platform: CuaDriverPlatform,
    is_wsl: bool,
    budget: CuaDaemonProbeBudget,
    allow_unsigned_driver: bool,
    environment: BTreeMap<String, String>,
}

impl std::fmt::Debug for CuaDriverToolConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CuaDriverToolConfig")
            .field("driver_command", &self.driver_command)
            .field("owner_directory", &self.owner_directory)
            .field("daemon_config", &self.daemon_config)
            .field("platform", &self.platform)
            .field("is_wsl", &self.is_wsl)
            .field("budget", &self.budget)
            .field("allow_unsigned_driver", &self.allow_unsigned_driver)
            .field("environment_entries", &self.environment.len())
            .finish_non_exhaustive()
    }
}

impl CuaDriverToolConfig {
    /// Validate the driver executable, owner directory, and daemon profile.
    pub fn new(
        driver_command: PathBuf,
        owner_directory: PathBuf,
        daemon_config: EmbeddedCuaDaemonConfig,
    ) -> HermesResult<Self> {
        validate_cua_absolute_path("cua-driver executable", &driver_command)?;
        validate_cua_absolute_path("cua-driver owner directory", &owner_directory)?;
        Ok(Self {
            driver_command,
            owner_directory,
            daemon_config,
            platform: CuaDriverPlatform::current(),
            is_wsl: false,
            budget: CuaDaemonProbeBudget::default(),
            allow_unsigned_driver: false,
            environment: sanitize_cua_driver_env(&process_environment()),
        })
    }

    /// Select the host family used for manifest timing and launch behavior.
    ///
    /// Production configuration always follows [`CuaDriverPlatform::current`].
    /// The override exists only for deterministic cross-platform tests.
    #[cfg(test)]
    #[must_use]
    pub fn with_platform(mut self, platform: CuaDriverPlatform) -> Self {
        self.platform = platform;
        self
    }

    /// Mark the host as Windows Subsystem for Linux.
    #[must_use]
    pub fn with_wsl(mut self, is_wsl: bool) -> Self {
        self.is_wsl = is_wsl;
        self
    }

    /// Replace the bounded daemon lifecycle budget.
    #[must_use]
    pub fn with_budget(mut self, budget: CuaDaemonProbeBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Accept an ad-hoc signed local build of the driver bundle.
    ///
    /// This option omits the `--requirement` argument from the codesign
    /// verification command. The `/usr/bin/codesign --verify --strict`
    /// arguments, the exact bundle identifier, `Contents/MacOS` bundle
    /// containment, and the executable binding remain mandatory; this only
    /// relaxes the team-requirement check for an explicitly local build.
    #[must_use]
    pub fn with_allow_unsigned_driver(mut self, allow_unsigned_driver: bool) -> Self {
        self.allow_unsigned_driver = allow_unsigned_driver;
        self
    }

    /// Replace the captured parent environment with sanitized `source_env`.
    #[must_use]
    pub fn with_environment(mut self, source_env: &BTreeMap<String, String>) -> Self {
        self.environment = sanitize_cua_driver_env(source_env);
        self
    }

    /// Return the verified driver executable.
    #[must_use]
    pub fn driver_command(&self) -> &Path {
        &self.driver_command
    }

    /// Return the private owner directory holding sockets and owner markers.
    #[must_use]
    pub fn owner_directory(&self) -> &Path {
        &self.owner_directory
    }

    /// Return the validated embedded daemon profile.
    #[must_use]
    pub const fn daemon_config(&self) -> &EmbeddedCuaDaemonConfig {
        &self.daemon_config
    }

    /// Return the host family used for manifest timing and launch behavior.
    #[must_use]
    pub const fn platform(&self) -> CuaDriverPlatform {
        self.platform
    }

    /// Return whether the host is Windows Subsystem for Linux.
    #[must_use]
    pub const fn is_wsl(&self) -> bool {
        self.is_wsl
    }

    /// Return the bounded daemon lifecycle budget.
    #[must_use]
    pub const fn budget(&self) -> CuaDaemonProbeBudget {
        self.budget
    }

    /// Return whether an ad-hoc signed local build is accepted.
    #[must_use]
    pub const fn allow_unsigned_driver(&self) -> bool {
        self.allow_unsigned_driver
    }
}

/// Embedded `cua-driver` lifecycle over an injected process runner.
///
/// The runtime is the production [`CuaDriverHost`]. It never shells out: every
/// command is a direct argument vector with a freshly sanitized environment,
/// and every decision that could start or stop a daemon is gated on a verified
/// code identity plus the driver's advertised runtime contract.
///
/// On macOS, `/usr/bin/open -a` hands the verified bundle to LaunchServices,
/// which is a same-owner boundary: another process owned by the same user can
/// participate in that launch even though this runtime verifies the selected
/// bundle and re-checks its executable fingerprint immediately before spawn.
pub struct CuaDriverRuntime<R = SystemCuaDriverRunner> {
    controller: EmbeddedCuaDaemonController<R>,
    config: CuaDriverToolConfig,
}

impl<R> std::fmt::Debug for CuaDriverRuntime<R> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CuaDriverRuntime")
            .field("driver_command", &self.config.driver_command)
            .field("owner_directory", &self.config.owner_directory)
            .field("platform", &self.config.platform)
            .field("is_wsl", &self.config.is_wsl)
            .field("allow_unsigned_driver", &self.config.allow_unsigned_driver)
            .finish_non_exhaustive()
    }
}

impl CuaDriverRuntime<SystemCuaDriverRunner> {
    /// Build the production runtime from validated configuration.
    ///
    /// On macOS the configured platform must remain the detected canonical
    /// platform so production configuration can never disable bundle and code
    /// signature verification.
    pub fn system(config: CuaDriverToolConfig) -> HermesResult<Self> {
        #[cfg(target_os = "macos")]
        {
            if config.platform != CuaDriverPlatform::MacOs {
                return Err(HermesError::Security(
                    "cua-driver runtime platform must match the macOS host".to_owned(),
                ));
            }
        }
        Ok(Self::new(SystemCuaDriverRunner, config))
    }
}

impl<R: CuaDriverProcessRunner> CuaDriverRuntime<R> {
    /// Build a runtime over `runner` from validated configuration.
    ///
    /// Production callers should use [`CuaDriverRuntime::system`]. This
    /// constructor remains available so deterministic runners can exercise the
    /// same lifecycle on every host, including cross-platform macOS CI.
    #[must_use]
    pub fn new(runner: R, config: CuaDriverToolConfig) -> Self {
        let controller = EmbeddedCuaDaemonController::new(
            runner,
            config.budget,
            config.platform,
            config.is_wsl,
            &config.environment,
        );
        Self { controller, config }
    }

    /// Return the configuration this runtime was built from.
    #[must_use]
    pub const fn config(&self) -> &CuaDriverToolConfig {
        &self.config
    }

    /// Return the injected process runner.
    #[must_use]
    pub const fn runner(&self) -> &R {
        self.controller.runner()
    }

    /// Verify code identity and the advertised runtime contract.
    pub fn preflight(&self) -> HermesResult<CuaDriverContractStatus> {
        self.verify_driver()
    }

    /// Start one private embedded daemon bound to `token`.
    pub fn start_daemon(&self, token: &str) -> HermesResult<EmbeddedCuaDaemon> {
        self.launch_daemon(token)
    }

    /// Stop a daemon returned by `start_daemon`.
    ///
    /// The daemon is borrowed mutably because stopping retires its socket and
    /// owner marker and releases its retained child handle and owner lock in
    /// place.
    pub fn stop_daemon(&self, daemon: &mut EmbeddedCuaDaemon) -> HermesResult<()> {
        self.retire_daemon(daemon)
    }

    /// Retire daemons whose owner markers are stale at `now`.
    pub fn reap_orphans(&self, now: SystemTime) -> HermesResult<CuaOrphanReaperReport> {
        self.reap_stale(now)
    }

    fn verify_driver(&self) -> HermesResult<CuaDriverContractStatus> {
        #[cfg(unix)]
        let fingerprint = capture_executable_fingerprint(&self.config.driver_command)?;
        let macos_bundle = if self.config.platform == CuaDriverPlatform::MacOs {
            // Code identity is established before the driver is executed at
            // all, so a tampered bundle never reaches its own manifest.
            Some(self.controller.verify_macos_app_bundle(
                &self.config.driver_command,
                self.config.allow_unsigned_driver,
            )?)
        } else {
            verify_cua_driver_path_security(&self.config.driver_command, None)?;
            None
        };
        #[cfg(unix)]
        verify_executable_fingerprint(
            &self.config.driver_command,
            fingerprint.as_ref(),
            "during code-signature verification",
        )?;
        let status = self
            .controller
            .check_runtime_contract(&self.config.driver_command);
        if !status.ready {
            return Err(HermesError::Security(status.reason.clone().unwrap_or_else(
                || "cua-driver runtime contract is incomplete".to_owned(),
            )));
        }
        verify_manifest_command(
            &self.config.driver_command,
            status.command.as_deref(),
            macos_bundle.as_deref(),
        )?;
        Ok(status)
    }

    fn launch_daemon(&self, token: &str) -> HermesResult<EmbeddedCuaDaemon> {
        validate_daemon_token(token)?;
        // Refuse an incomplete or mismatched driver before any filesystem or
        // process work; the controller repeats both checks on its own path.
        self.verify_driver()?;
        self.controller.start_embedded_daemon_with_unsigned(
            &self.config.driver_command,
            &self.config.owner_directory,
            token,
            &self.config.daemon_config,
            self.config.allow_unsigned_driver,
        )
    }

    fn retire_daemon(&self, daemon: &mut EmbeddedCuaDaemon) -> HermesResult<()> {
        if daemon.driver_command() != self.config.driver_command() {
            return Err(HermesError::Security(
                "daemon does not belong to this cua-driver runtime".to_owned(),
            ));
        }
        // Codesign, manifest, and bundle checks run before any status or stop
        // command can reach a possibly replaced executable.
        self.verify_driver()?;
        if self.controller.stop_embedded_daemon(daemon)? {
            return Ok(());
        }
        Err(HermesError::Conflict(
            "embedded cua-driver did not retire its socket and owner marker within the stop budget"
                .to_owned(),
        ))
    }

    fn reap_stale(&self, now: SystemTime) -> HermesResult<CuaOrphanReaperReport> {
        self.verify_driver()?;
        self.controller.reap_orphaned_daemons(
            &self.config.driver_command,
            &self.config.owner_directory,
            now,
        )
    }
}

impl<R: CuaDriverProcessRunner> CuaDriverHost for CuaDriverRuntime<R> {
    fn preflight(&self) -> HermesResult<CuaDriverContractStatus> {
        self.verify_driver()
    }

    fn start_daemon(&self, token: &str) -> HermesResult<EmbeddedCuaDaemon> {
        self.launch_daemon(token)
    }

    fn stop_daemon(&self, daemon: &mut EmbeddedCuaDaemon) -> HermesResult<()> {
        self.retire_daemon(daemon)
    }

    fn reap_orphans(&self, now: SystemTime) -> HermesResult<CuaOrphanReaperReport> {
        self.reap_stale(now)
    }

    fn driver_command(&self) -> &Path {
        &self.config.driver_command
    }
}

/// Reject a path that is relative or carries a traversal segment.
fn validate_cua_absolute_path(label: &str, path: &Path) -> HermesResult<()> {
    reject_raw_dot_segments(path, label)?;
    let absolute_without_dot_segments = path.is_absolute()
        && path
            .components()
            .all(|component| !matches!(component, Component::CurDir | Component::ParentDir));
    if absolute_without_dot_segments {
        return Ok(());
    }
    Err(HermesError::Validation(format!(
        "{label} must be an absolute path without '.' or '..' segments"
    )))
}

/// Capture the parent environment as UTF-8 pairs for later sanitization.
fn process_environment() -> BTreeMap<String, String> {
    std::env::vars_os()
        .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?)))
        .collect()
}

/// Screen state observed after an input was delivered.
enum FollowUpObservation {
    /// A frame the model can look at, or one this session was already shown.
    Seen {
        /// Result fields describing the frame.
        fields: Map<String, Value>,
        /// Delivery ticket of a carried frame, pending confirmation.
        ticket: Option<DeliveryTicket>,
    },
    /// Nothing the model can look at reached the result.
    Missing(MissingObservation),
}

#[derive(Default)]
struct CaptureGuardStore {
    guards: BTreeMap<String, CaptureGuard>,
    insertion_order: VecDeque<String>,
    recorded_evicted: bool,
}

impl CaptureGuardStore {
    fn remember_capture(
        &mut self,
        session: &str,
        observed: bool,
        anchor: Option<WindowAnchor>,
        hidden: Option<WindowAnchor>,
        page: CapturedPage,
    ) {
        if let Some(guard) = self.guards.get_mut(session) {
            guard.remember_capture(observed, anchor, hidden, page);
            return;
        }
        if self.guards.len() >= MAX_CAPTURE_GUARD_SESSIONS {
            let unrecorded = self.insertion_order.iter().position(|session| {
                self.guards
                    .get(session)
                    .is_some_and(|guard| !guard.has_capture())
            });
            let evicted = match unrecorded {
                Some(index) => self.insertion_order.remove(index),
                None => self.insertion_order.pop_front(),
            };
            if let Some(evicted) = evicted
                && self
                    .guards
                    .remove(&evicted)
                    .is_some_and(|guard| guard.has_capture())
            {
                self.recorded_evicted = true;
            }
        }
        let session = session.to_owned();
        self.insertion_order.push_back(session.clone());
        let mut guard = CaptureGuard::default();
        guard.remember_capture(observed, anchor, hidden, page);
        self.guards.insert(session, guard);
    }

    fn invalidate(&mut self, session: &str) {
        if let Some(guard) = self.guards.get_mut(session) {
            guard.invalidate();
        }
    }

    fn input_state(&self, session: &str) -> (Option<CaptureGuard>, bool) {
        let recorded = self
            .guards
            .get(session)
            .filter(|guard| guard.has_capture())
            .cloned();
        let evicted = self.recorded_evicted && !self.guards.contains_key(session);
        (recorded, evicted)
    }
}

/// Coordinate-bounded, secret-safe desktop and browser computer-use tool.
///
/// An optional [`CuaDriverHost`] can be attached with
/// [`ComputerUseTool::with_cua_driver`] to preflight, start, stop, and reap the
/// embedded macOS `cua-driver` daemon. Without one, every existing desktop
/// action behaves exactly as before and the driver lifecycle methods fail
/// closed with [`HermesError::Config`].
#[derive(Clone)]
pub struct ComputerUseTool {
    backend: Arc<dyn DesktopBackend>,
    viewport: Viewport,
    redactor: VaultPreviewRedactor,
    lease_fence: Arc<dyn LeaseFence>,
    session_lease: Option<Arc<SessionLeaseFence>>,
    /// Serializes single input actions against whole batches so backend
    /// verdicts cannot be stolen across overlapping invocations.
    input_lock: Arc<tokio::sync::Mutex<()>>,
    /// Session-scoped record of the screenshots a model was actually shown.
    screenshots: Arc<ScreenshotLedger>,
    /// What each session's last capture saw, binding its later input.
    capture_guards: Arc<std::sync::Mutex<CaptureGuardStore>>,
    /// Element rows from each session's last capture, used to verify element
    /// drags against fresh window state taken immediately before input.
    window_snapshots: Arc<std::sync::Mutex<WindowSnapshotStore>>,
    /// Optional embedded driver lifecycle, absent for browser-only tools.
    cua_driver: Option<Arc<dyn CuaDriverHost>>,
}

/// Rows recorded at capture time for element-drag verification.
#[derive(Clone)]
struct CapturedWindowSnapshot {
    rows: BTreeMap<i64, UiElement>,
}

#[derive(Default)]
struct WindowSnapshotStore {
    snapshots: BTreeMap<String, Option<CapturedWindowSnapshot>>,
    insertion_order: VecDeque<String>,
}

impl WindowSnapshotStore {
    fn record(&mut self, session: &str, snapshot: Option<CapturedWindowSnapshot>) {
        if let Some(recorded) = self.snapshots.get_mut(session) {
            *recorded = snapshot;
            return;
        }
        if self.snapshots.len() >= MAX_CAPTURE_GUARD_SESSIONS
            && let Some(oldest) = self.insertion_order.pop_front()
        {
            self.snapshots.remove(&oldest);
        }
        let session = session.to_owned();
        self.insertion_order.push_back(session.clone());
        self.snapshots.insert(session, snapshot);
    }

    fn get(&self, session: &str) -> Option<CapturedWindowSnapshot> {
        self.snapshots.get(session).cloned().flatten()
    }
}

impl ComputerUseTool {
    /// Construct a computer-use tool over an injected desktop backend.
    ///
    /// The tool starts with a shared [`SessionLeaseFence`] in bot control.
    /// Retain the handle from [`Self::session_lease_fence`] to signal a human
    /// takeover, or install an externally owned fence with
    /// [`Self::with_lease_fence`].
    #[must_use]
    pub fn new(backend: Arc<dyn DesktopBackend>, viewport: Viewport) -> Self {
        let session_lease = Arc::new(SessionLeaseFence::new());
        Self {
            backend,
            viewport,
            redactor: VaultPreviewRedactor::new(),
            lease_fence: Arc::clone(&session_lease) as Arc<dyn LeaseFence>,
            session_lease: Some(session_lease),
            input_lock: Arc::new(tokio::sync::Mutex::new(())),
            screenshots: Arc::new(ScreenshotLedger::new()),
            capture_guards: Arc::new(std::sync::Mutex::new(CaptureGuardStore::default())),
            window_snapshots: Arc::new(std::sync::Mutex::new(WindowSnapshotStore::default())),
            cua_driver: None,
        }
    }

    /// Construct the default headless implementation over an existing CDP transport.
    ///
    /// The backend shares the tool's viewport so direct and tool-mediated
    /// coordinate dispatch are bounded identically.
    #[must_use]
    pub fn browser(transport: Arc<dyn CdpTransport>, viewport: Viewport) -> Self {
        Self::new(
            Arc::new(BrowserDesktopBackend::with_viewport(transport, viewport)),
            viewport,
        )
    }

    /// Add values which must always be removed from previews and annotations.
    #[must_use]
    pub fn with_redactor(mut self, redactor: VaultPreviewRedactor) -> Self {
        self.redactor = redactor;
        self
    }

    /// Install an externally owned fence for every input action.
    ///
    /// Retain the shared handle used to signal takeover. Installing a custom
    /// fence replaces the default [`SessionLeaseFence`].
    #[must_use]
    pub fn with_lease_fence(mut self, lease_fence: Arc<dyn LeaseFence>) -> Self {
        self.lease_fence = lease_fence;
        self.session_lease = None;
        self
    }

    /// Install an embedded `cua-driver` runtime for this tool.
    ///
    /// The runtime is shared, so a clone of the tool drives the same owner
    /// directory, probe budget, and sanitized environment.
    #[must_use]
    pub fn with_cua_driver<R>(mut self, runtime: Arc<CuaDriverRuntime<R>>) -> Self
    where
        R: CuaDriverProcessRunner + 'static,
    {
        let host: Arc<dyn CuaDriverHost> = runtime;
        self.cua_driver = Some(host);
        self
    }

    /// Install an already type-erased driver host.
    ///
    /// Used by callers that own a custom [`CuaDriverHost`] implementation, and
    /// by tests that need a deterministic lifecycle without a process runner.
    #[must_use]
    pub fn with_cua_driver_host(mut self, host: Arc<dyn CuaDriverHost>) -> Self {
        self.cua_driver = Some(host);
        self
    }

    /// Return the fence checked before every input action.
    #[must_use]
    pub fn lease_fence(&self) -> &Arc<dyn LeaseFence> {
        &self.lease_fence
    }

    /// Return the default controllable session fence, if none was replaced.
    #[must_use]
    pub fn session_lease_fence(&self) -> Option<&Arc<SessionLeaseFence>> {
        self.session_lease.as_ref()
    }

    /// Return the bounds applied to pointer and scroll coordinates.
    #[must_use]
    pub const fn viewport(&self) -> Viewport {
        self.viewport
    }

    /// Return the injected desktop backend.
    #[must_use]
    pub const fn backend(&self) -> &Arc<dyn DesktopBackend> {
        &self.backend
    }

    /// Return whether an embedded driver host is attached.
    #[must_use]
    pub fn has_cua_driver(&self) -> bool {
        self.cua_driver.is_some()
    }

    /// Return the driver executable attached to this tool, when present.
    ///
    /// The host itself stays private so no lifecycle call can bypass this
    /// tool's redaction boundary.
    #[must_use]
    pub fn cua_driver_command(&self) -> Option<&Path> {
        self.cua_driver
            .as_deref()
            .map(CuaDriverHost::driver_command)
    }

    /// Verify the attached driver's code identity and runtime contract.
    ///
    /// On macOS the pinned `/usr/bin/codesign --verify --strict` check runs
    /// before the driver manifest is executed, so a tampered bundle never
    /// reaches the manifest, let alone a daemon spawn. The `--requirement`
    /// argument is added unless the local ad-hoc signing opt-in is enabled;
    /// bundle identifier, executable binding, and bundle containment remain
    /// mandatory. The returned status carries the accepted version, the bound
    /// driver command, and the advertised MCP argument vector.
    ///
    /// Returns [`HermesError::Config`] when no driver is attached. Every error
    /// is scrubbed by the shared browser error redactor before it reaches the
    /// caller.
    pub fn preflight_cua_driver(&self) -> HermesResult<CuaDriverContractStatus> {
        let host = self.cua_driver_host()?;
        host.preflight()
            .map_err(|error| self.redact_cua_failure(error))
    }

    /// Start one private embedded daemon bound to `token`.
    ///
    /// Startup fails closed unless the preflight contract holds, the verified
    /// owner directory is private (`0700`), and an orphan reaper pass has
    /// already retired stale markers. The returned daemon must be passed to
    /// [`Self::stop_cua_daemon`] so its socket and owner marker are removed
    /// under the bounded stop budget.
    ///
    /// Returns [`HermesError::Config`] when no driver is attached. Every error
    /// is scrubbed by the shared browser error redactor before it reaches the
    /// caller.
    pub fn start_cua_daemon(&self, token: &str) -> HermesResult<EmbeddedCuaDaemon> {
        let host = self.cua_driver_host()?;
        host.start_daemon(token)
            .map_err(|error| self.redact_cua_failure(error))
    }

    /// Stop a daemon returned by [`Self::start_cua_daemon`].
    ///
    /// The daemon is borrowed mutably because stopping releases its retained
    /// child handle and owner lock in place; the caller keeps ownership of the
    /// value and is expected to drop it after a successful stop. Socket and
    /// marker removal refuses symbolic links, so a planted symlink can never
    /// redirect the cleanup.
    ///
    /// Returns [`HermesError::Config`] when no driver is attached. Every error
    /// is scrubbed by the shared browser error redactor before it reaches the
    /// caller.
    pub fn stop_cua_daemon(&self, daemon: &mut EmbeddedCuaDaemon) -> HermesResult<()> {
        let host = self.cua_driver_host()?;
        host.stop_daemon(daemon)
            .map_err(|error| self.redact_cua_failure(error))
    }

    /// Reap orphaned daemons whose owner markers are stale at `now`.
    ///
    /// The driver is preflighted first, so the reaper never executes an
    /// unverified binary. Markers younger than the late-bind grace are
    /// preserved, and a marker or socket that is not a plain file is kept as
    /// well instead of being removed through a symbolic link.
    ///
    /// Returns [`HermesError::Config`] when no driver is attached. Every error
    /// is scrubbed by the shared browser error redactor before it reaches the
    /// caller.
    pub fn reap_orphaned_cua_daemons(
        &self,
        now: SystemTime,
    ) -> HermesResult<CuaOrphanReaperReport> {
        let host = self.cua_driver_host()?;
        host.reap_orphans(now)
            .map_err(|error| self.redact_cua_failure(error))
    }

    fn cua_driver_host(&self) -> HermesResult<&Arc<dyn CuaDriverHost>> {
        let Some(host) = self.cua_driver.as_ref() else {
            // Routed through the same barrier as every other lifecycle
            // failure so no lifecycle path can bypass the redactor.
            return Err(self.redact_cua_failure(HermesError::Config(
                "computer use has no embedded cua-driver attached".to_owned(),
            )));
        };
        Ok(host)
    }

    /// Scrub one lifecycle failure at the tool boundary.
    ///
    /// Lifecycle calls carry no invocation secret scope, so the tool's
    /// configured redactor and the URL credential scrubber are applied over an
    /// empty scope. No layer below echoes the daemon token, and this boundary
    /// never adds it back.
    fn redact_cua_failure(&self, error: HermesError) -> HermesError {
        redact_browser_error(&self.redactor, &SecretScope::in_memory(), error)
    }

    /// Return the session-scoped screenshot delivery ledger.
    ///
    /// Each delivered screenshot carries a pending ticket in
    /// [`SCREENSHOT_DELIVERY_TICKET_FIELD`]. The runner confirms that ticket
    /// with [`Self::confirm_delivered_screenshot`] only after the image is in
    /// the model request it actually sent. A caller that drops a confirmed
    /// screenshot from a later request (an image-rejecting model, a
    /// corrupt-image retry) must call [`Self::forget_delivered_screenshots`]
    /// for that session so the next identical capture delivers it again.
    #[must_use]
    pub const fn screenshot_ledger(&self) -> &Arc<ScreenshotLedger> {
        &self.screenshots
    }

    /// Confirm that a pending screenshot reached the model.
    ///
    /// `ticket` is the opaque value from
    /// [`SCREENSHOT_DELIVERY_TICKET_FIELD`] on the screenshot result. Returns
    /// whether the ticket was still pending for `session`; an unconfirmed
    /// capture is deliberately never omitted by the next identical one.
    pub fn confirm_delivered_screenshot(&self, session: &str, ticket: &str) -> bool {
        self.screenshots.confirm(session, ticket)
    }

    /// Forget the frame this session was last shown.
    ///
    /// Returns whether a record or pending ticket was dropped. Used when a
    /// request-level image strip removed the screenshot, and when a person
    /// takes control.
    pub fn forget_delivered_screenshots(&self, session: &str) -> bool {
        self.screenshots.forget(session)
    }

    /// Forget a delivered screenshot after its request dropped the pixels.
    pub fn forget_delivered_screenshot(&self, session: &str, ticket: &str) -> bool {
        self.screenshots
            .forget_delivered_screenshot(session, ticket)
    }

    fn check_lease(&self) -> HermesResult<()> {
        self.lease_fence
            .check()
            .map_err(|error| HermesError::Cancelled(error.to_string()))
    }

    /// Record what one capture saw, so later input in this session is bound to it.
    ///
    /// The window rows and the frame's title are reconciled with
    /// [`match_frame_title`]: a page loading between the two inventory reads
    /// retitles the recorded row only once a list carries the new title too.
    async fn record_capture(&self, observed: bool, ctx: &ToolContext) {
        let observation = self.backend.observe_drift().await;
        let mut listed = observation.listed;
        let hidden = match_frame_title(
            &mut listed,
            &observation.frame_title,
            observation.relisted.as_ref(),
        );
        self.capture_guards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remember_capture(
                ctx.session_id.as_str(),
                observed,
                listed,
                hidden,
                observation.page,
            );
        self.record_window_snapshot(ctx).await;
    }

    /// Record the element rows a capture showed for later drag verification.
    async fn record_window_snapshot(&self, ctx: &ToolContext) {
        let session = ctx.session_id.as_str();
        let snapshot = self
            .backend
            .observe_window_state()
            .await
            .and_then(|state| capture_window_snapshot(&state));
        self.window_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .record(session, snapshot);
    }

    /// Drop this session's recorded capture facts after a capture failed, so a
    /// failed capture never vouches for a later frame.
    fn invalidate_capture(&self, ctx: &ToolContext) {
        let session = ctx.session_id.as_str();
        self.capture_guards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .invalidate(session);
        self.window_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .record(session, None);
    }

    /// Invalidate every older capture when a driver refused a stale element.
    fn invalidate_recapture_result(&self, mut result: ToolResult, ctx: &ToolContext) -> ToolResult {
        if requires_recapture(&result.metadata) {
            self.screenshots.forget(ctx.session_id.as_str());
            self.invalidate_capture(ctx);
            annotate_recapture_required(&mut result.metadata);
            result.is_error = true;
        }
        result
    }

    async fn single_input_refusal(
        &self,
        action: &str,
        ctx: &ToolContext,
    ) -> HermesResult<Option<ToolResult>> {
        let (recorded, evicted) = self
            .capture_guards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .input_state(ctx.session_id.as_str());
        if recorded.is_none() && !evicted {
            return Ok(None);
        }
        let recorded = recorded.unwrap_or_default();
        let guard = LiveCaptureGuard {
            recorded: &recorded,
            backend: self.backend.as_ref(),
            evicted,
        };
        let Some(message) = guard.input_verdict(true).await else {
            return Ok(None);
        };
        let mut refusal = self.redacted_output(
            json!({
                "action": action,
                "error": message,
                "error_kind": StepErrorKind::StaleCapture,
                "code": "stale_capture",
                "hint": STALE_CAPTURE_HINT,
            }),
            ctx,
        )?;
        refusal.is_error = true;
        Ok(Some(refusal))
    }

    /// Attach the follow-up observation an input action asked for.
    ///
    /// The capture runs while the input lock held by `execute_action` is
    /// still held, so no later input can change the screen between the input
    /// and the capture that shows its effect.
    async fn follow_up(
        &self,
        capture_after: bool,
        result: ToolResult,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        if !capture_after {
            return Ok(result);
        }
        let observation = self.observe_after_input(ctx).await?;
        let (metadata, has_image, ticket) = match observation {
            FollowUpObservation::Seen { fields, ticket } => {
                let mut metadata = match result.metadata {
                    Value::Object(metadata) => metadata,
                    _ => Map::new(),
                };
                let has_image = fields.contains_key("image_base64");
                metadata.extend(fields);
                (Value::Object(metadata), has_image, ticket)
            }
            FollowUpObservation::Missing(missing) => {
                // A backend that reports zero delivered characters proves
                // nothing landed, so its action advice such as set_value stays
                // in force. A backend that reports no count is treated as
                // delivered: input that may have landed must never be sent
                // twice, and the hint still asks the model to check the effect
                // before any retry.
                let delivery = InputDelivery::from_payload(&result.metadata);
                (
                    missing_observation(result.metadata, &missing, delivery),
                    false,
                    None,
                )
            }
        };
        match self.render_follow_up(metadata, has_image, ctx).await {
            Ok(result) => Ok(result),
            Err(error) => {
                // A result that could not be built never reaches the model,
                // so its frame must not count as delivered.
                if let Some(ticket) = ticket {
                    ticket.abandon();
                }
                Err(error)
            }
        }
    }

    /// Capture the screen after an input was delivered.
    ///
    /// A frame is evidence only when it reaches the model or repeats one this
    /// session was already shown. A frame taken after a takeover reaches
    /// neither the model nor the ledger.
    async fn observe_after_input(&self, ctx: &ToolContext) -> HermesResult<FollowUpObservation> {
        let image = match self.backend.screenshot(false).await {
            Ok(image) => image,
            Err(error) => {
                self.invalidate_capture(ctx);
                return Ok(FollowUpObservation::Missing(
                    MissingObservation::capture_failed(&error),
                ));
            }
        };
        if let Err(error) = ensure_bounded_screenshot(&image) {
            self.invalidate_capture(ctx);
            return Ok(FollowUpObservation::Missing(
                MissingObservation::capture_failed(&error),
            ));
        }
        self.record_capture(true, ctx).await;
        if let Err(error) = self.check_lease() {
            self.screenshots.forget(ctx.session_id.as_str());
            return Err(error);
        }
        if image.is_empty() {
            return Ok(FollowUpObservation::Missing(MissingObservation::Empty));
        }
        let (controls, size) = self.capture_controls(false, ctx).await;
        let mut fields = Map::new();
        let mut ticket = None;
        match self
            .screenshots
            .observe(ctx.session_id.as_str(), FrameKey::new(&image, "viewport"))
        {
            ScreenshotDelivery::Omit { .. } => {
                fields.insert("screen_unchanged".to_owned(), Value::Bool(true));
                fields.insert(
                    "note".to_owned(),
                    Value::String(SCREEN_UNCHANGED_NOTE.to_owned()),
                );
                fields.extend(Self::capture_control_fields(
                    &controls,
                    size,
                    CaptureRoute::UnchangedScreen,
                    ctx,
                ));
            }
            ScreenshotDelivery::Deliver(delivery) => {
                if delivery.is_tracked() {
                    fields.insert(
                        SCREENSHOT_DELIVERY_PENDING_FIELD.to_owned(),
                        Value::Bool(true),
                    );
                    fields.insert(
                        SCREENSHOT_DELIVERY_TICKET_FIELD.to_owned(),
                        Value::String(delivery.id().to_owned()),
                    );
                }
                fields.insert(
                    "mime_type".to_owned(),
                    Value::String("image/png".to_owned()),
                );
                fields.insert("image_base64".to_owned(), Value::String(image));
                fields.extend(Self::capture_control_fields(
                    &controls,
                    size,
                    CaptureRoute::NativeImage,
                    ctx,
                ));
                ticket = Some(delivery);
            }
        }
        Ok(FollowUpObservation::Seen { fields, ticket })
    }

    /// Redact a result carrying a follow-up observation.
    ///
    /// The pixels of a carried frame stay exempt from redaction, exactly as
    /// for a plain screenshot.
    async fn render_follow_up(
        &self,
        metadata: Value,
        has_image: bool,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        if has_image {
            redacted_screenshot_output(metadata, &self.redactor, &ctx.secrets).await
        } else {
            self.redacted_output(metadata, ctx)
        }
    }

    async fn execute_action(
        &self,
        action: &str,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        let input_action = matches!(
            action,
            "mouse_move"
                | "click"
                | "left_click"
                | "right_click"
                | "middle_click"
                | "double_click"
                | "drag"
                | "type"
                | "set_value"
                | "key"
                | "scroll"
        );
        // Checked before any input leaves, so a malformed request never
        // delivers input it cannot then observe.
        let capture_after =
            input_action && optional_bool(args, CAPTURE_AFTER_FIELD)?.unwrap_or(false);
        // Hold the exclusive input lock across the lease check, backend dispatch,
        // and verdict drain so a single input can never interleave with a batch
        // or another single input. `run_steps` acquires the same lock inside
        // `run_steps_action`; the batch's inner dispatches stay unlocked.
        let _input_guard = if input_action {
            Some(self.input_lock.lock().await)
        } else {
            None
        };
        if input_action && let Err(error) = self.check_lease() {
            // A person now holds the screen: whatever frame this session
            // was shown before the takeover may no longer match it.
            self.screenshots.forget(ctx.session_id.as_str());
            return Err(error);
        }
        if input_action && let Some(refusal) = self.single_input_refusal(action, ctx).await? {
            return Ok(refusal);
        }
        let result = self
            .execute_action_inner(action, args, ctx)
            .await
            .map(|result| self.invalidate_recapture_result(result, ctx));
        if !input_action {
            return result;
        }
        // Drain the verdict the input left behind so it cannot leak into a
        // later action or batch, then report a lost reply in this result.
        let verdict = self.backend.take_last_verdict();
        match result {
            Ok(result) if verdict != StepVerdict::Uncertain => {
                self.follow_up(capture_after, result, ctx).await
            }
            Ok(result) => self.uncertain_input_result(result, None, ctx),
            Err(error) if verdict == StepVerdict::Uncertain => {
                // The call could not answer and cannot say whether the input
                // landed. Reporting only the failure would invite the caller to
                // repeat input that may already have taken effect, so the
                // uncertain outcome wins and the redacted failure rides along.
                let detail = redact_browser_error(&self.redactor, &ctx.secrets, error).to_string();
                let payload = ToolResult {
                    output: String::new(),
                    is_error: true,
                    metadata: json!({"action": action}),
                };
                self.uncertain_input_result(payload, Some(detail.as_str()), ctx)
            }
            Err(error) => Err(error),
        }
    }

    /// Annotate one input whose reply was lost: it may have taken effect.
    ///
    /// The payload keeps what the action reported (coordinates, character
    /// count) and gains the bounded fresh-state instruction, so a single action
    /// carries the same outcome a batch step does instead of a bare success.
    /// The whole object goes through the tool's redaction before it is
    /// rendered, so a failure detail can never carry a secret out.
    fn uncertain_input_result(
        &self,
        result: ToolResult,
        detail: Option<&str>,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        let mut metadata = result.metadata;
        if let Value::Object(fields) = &mut metadata {
            fields.insert("outcome".to_owned(), Value::String("unknown".to_owned()));
            fields.insert(
                "next_step".to_owned(),
                Value::String("fresh_state".to_owned()),
            );
            fields.insert(
                "note".to_owned(),
                Value::String(UNCERTAIN_OUTCOME_NOTE.to_owned()),
            );
            if let Some(detail) = detail.map(str::trim).filter(|detail| !detail.is_empty()) {
                let bounded: String = detail.chars().take(MAX_UNCERTAIN_DETAIL_CHARS).collect();
                fields.insert("detail".to_owned(), Value::String(bounded));
            }
        }
        let mut annotated = self.redacted_output(metadata, ctx)?;
        annotated.is_error = true;
        Ok(annotated)
    }

    /// Dispatch one action without the lease check.
    ///
    /// Batch steps are fenced by [`run_steps_guarded`] immediately before
    /// dispatch, so [`ComputerUseStepDispatcher`] calls this directly; a
    /// second check here would race a takeover and collapse the
    /// human-has-control abort into an ordinary step failure.
    async fn execute_action_inner(
        &self,
        action: &str,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        Viewport::new(self.viewport.width, self.viewport.height)?;
        match action {
            "mouse_move" => self.mouse_move(args, ctx).await,
            "click" => {
                self.click_action(args, ctx, MouseButton::Left, 1, "click")
                    .await
            }
            "left_click" => {
                self.click_action(args, ctx, MouseButton::Left, 1, "left_click")
                    .await
            }
            "right_click" => {
                self.click_action(args, ctx, MouseButton::Right, 1, "right_click")
                    .await
            }
            "middle_click" => {
                self.click_action(args, ctx, MouseButton::Middle, 1, "middle_click")
                    .await
            }
            "double_click" => {
                self.click_action(args, ctx, MouseButton::Left, 2, "double_click")
                    .await
            }
            "drag" => self.drag_action(args, ctx).await,
            "type" => self.type_action(args, ctx).await,
            "set_value" => self.set_value_action(args, ctx).await,
            "key" => self.key_action(args, ctx).await,
            "scroll" => self.scroll_action(args, ctx).await,
            "screenshot" => self.screenshot_action(args, ctx).await,
            "controls" => self.controls_action(args, ctx).await,
            "annotate_preview" => self.annotate_action(args, ctx).await,
            "run_steps" => self.run_steps_action(args, ctx).await,
            other => Err(HermesError::Validation(format!(
                "unknown computer_use action '{other}'; expected mouse_move, click, left_click, right_click, middle_click, double_click, drag, type, set_value, key, scroll, screenshot, controls, annotate_preview, or run_steps"
            ))),
        }
    }

    async fn run_steps_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        // Hold the exclusive input lock for the whole batch, including the
        // initial verdict drain, so backend actions stay contiguous and no
        // single input or other batch can steal a step verdict.
        let _input_guard = self.input_lock.lock().await;
        // Drain any verdict left by an earlier action so it cannot leak into step 1.
        let _ = self.backend.take_last_verdict();
        let batch = StepBatch::preflight(args, self.viewport)
            .map_err(|error| HermesError::Validation(error.to_string()))?;
        let capture_after = optional_bool(args, CAPTURE_AFTER_FIELD)?.unwrap_or(false);
        let dispatcher = ComputerUseStepDispatcher { tool: self, ctx };
        // The batch is bound to the window and page its last capture
        // recorded: the guard re-samples live drift before every non-wait
        // input step, so a title or page change between steps stops the
        // batch with the stale-capture code and hint before the input.
        let (recorded, evicted) = self
            .capture_guards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .input_state(ctx.session_id.as_str());
        let recorded = recorded.unwrap_or_default();
        let guard = LiveCaptureGuard {
            recorded: &recorded,
            backend: self.backend.as_ref(),
            evicted,
        };
        let receipt = run_steps_guarded(&batch, &dispatcher, self.lease_fence.as_ref(), &guard)
            .await
            .map_err(|error| HermesError::Cancelled(error.to_string()))?;
        let failed = !receipt.succeeded();
        let mut result = self.redacted_output(receipt.to_json(), ctx)?;
        // Only a batch that dispatched at least one input takes the capture,
        // and only once its last step's input was delivered: a screen
        // captured after input that did not land would look like the effect
        // of that input, and a wait-only batch sent nothing to observe.
        if capture_after && receipt.last_input_delivered() && receipt.any_input_executed {
            result = self.follow_up(capture_after, result, ctx).await?;
        }
        result.is_error = failed;
        Ok(result)
    }

    async fn mouse_move(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "x", "y", CAPTURE_AFTER_FIELD])?;
        let (x, y) = self.coordinates(args)?;
        self.backend.mouse_move(x, y).await?;
        self.redacted_output(json!({"action": "mouse_move", "x": x, "y": y}), ctx)
    }

    async fn click_action(
        &self,
        args: &Value,
        ctx: &ToolContext,
        default_button: MouseButton,
        click_count: u8,
        action: &str,
    ) -> HermesResult<ToolResult> {
        ensure_fields(
            args,
            &[
                "action",
                "x",
                "y",
                "button",
                "modifiers",
                CAPTURE_AFTER_FIELD,
            ],
        )?;
        let (x, y) = self.coordinates(args)?;
        let fixed_button = matches!(action, "left_click" | "right_click" | "middle_click");
        let explicit_button = optional_button_name(args)?
            .as_deref()
            .map(parse_mouse_button)
            .transpose()?;
        if fixed_button
            && let Some(explicit) = explicit_button
            && explicit != default_button
        {
            return Err(HermesError::Validation(format!(
                "{action} clicks the {} button, so 'button' cannot be '{}'. No input was sent.",
                default_button.as_str(),
                explicit.as_str()
            )));
        }
        let button = if fixed_button {
            default_button
        } else {
            explicit_button.unwrap_or(default_button)
        };
        let modifiers = parse_modifiers(args)?;
        let normalized_modifiers = normalize_modifiers(&modifiers);
        let gesture_tool = if click_count == 2 {
            "double_click"
        } else {
            "click"
        };
        let mut gesture_args = args.as_object().cloned().unwrap_or_default();
        let inspector =
            |tool: &str, property: &str| self.backend.supports_gesture_property(tool, property);
        apply_gesture_args(
            gesture_tool,
            &mut gesture_args,
            Some(button.as_str()),
            &normalized_modifiers,
            &inspector,
        )
        .map_err(input_refusal_error)?;
        self.backend
            .click_with_modifiers(x, y, button, click_count, &normalized_modifiers)
            .await?;
        let mut value = json!({
            "action": action,
            "x": x,
            "y": y,
            "button": button.as_str(),
            "click_count": click_count,
        });
        if !normalized_modifiers.is_empty()
            && let Value::Object(fields) = &mut value
        {
            fields.insert(
                "modifiers".to_owned(),
                Value::Array(
                    normalized_modifiers
                        .into_iter()
                        .map(Value::String)
                        .collect(),
                ),
            );
        }
        self.redacted_output(value, ctx)
    }

    async fn verify_element_drag(
        &self,
        fields: &mut Map<String, Value>,
        ctx: &ToolContext,
    ) -> HermesResult<bool> {
        let from_element = fields
            .get("from_element")
            .is_some_and(|value| !value.is_null());
        let to_element = fields
            .get("to_element")
            .is_some_and(|value| !value.is_null());
        if !(from_element || to_element) {
            return Ok(false);
        }
        if from_element != to_element {
            return Err(HermesError::Validation(
                "drag requires both from_element and to_element.".to_owned(),
            ));
        }
        let original = self
            .window_snapshots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(ctx.session_id.as_str());
        let Some(original) = original else {
            return Err(input_refusal_error(
                InputRefusal::new(
                    "drag",
                    "No captured element snapshot is available for the element drag. No input was sent. Capture again before dragging by visible coordinates.",
                )
                .with_code("element_not_visible"),
            ));
        };
        // Always verify against a fresh live read. A caller-supplied
        // window_state row can be replayed after the UI changed, so it is
        // never trusted as evidence for a live element drag.
        let Some(state) = self.backend.observe_window_state().await else {
            return Err(input_refusal_error(
                InputRefusal::new(
                    "drag",
                    "No fresh window state was supplied for the element drag. No input was sent. Capture again before dragging by visible coordinates.",
                )
                .with_code("element_not_visible"),
            ));
        };
        let Some(read) = verified_window_state(&state) else {
            return Err(input_refusal_error(
                InputRefusal::new(
                    "drag",
                    "The fresh window state could not describe the captured window. No input was sent. Capture again before dragging by visible coordinates.",
                )
                .with_code("element_not_visible"),
            ));
        };
        let fresh_rows: BTreeMap<i64, UiElement> = read
            .elements
            .iter()
            .map(|element| (element.index, element.clone()))
            .collect();
        let snapshot_id = window_state_snapshot_id(&state);
        let verified = matching_rows(&original.rows, &fresh_rows, snapshot_id.as_deref());
        let from_index = fields.get("from_element").and_then(Value::as_i64);
        let to_index = fields.get("to_element").and_then(Value::as_i64);
        let endpoints_verified = from_index
            .zip(to_index)
            .is_some_and(|(from, to)| verified.contains_key(&from) && verified.contains_key(&to));
        if !endpoints_verified {
            return Err(input_refusal_error(
                InputRefusal::new(
                    "drag",
                    "The element moved, changed, or was replaced since capture. No input was sent. Capture again before dragging by visible coordinates.",
                )
                .with_code("element_not_visible"),
            ));
        }
        place_element_drag(fields, &read).map_err(input_refusal_error)?;
        Ok(true)
    }

    async fn drag_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(
            args,
            &[
                "action",
                "from_x",
                "from_y",
                "to_x",
                "to_y",
                "from_coordinate",
                "to_coordinate",
                "from_element",
                "to_element",
                "window_state",
                "button",
                "modifiers",
                CAPTURE_AFTER_FIELD,
            ],
        )?;
        let mut fields = args.as_object().cloned().ok_or_else(|| {
            HermesError::Validation("tool arguments must be a JSON object".to_owned())
        })?;
        let button_name = optional_button_name(args)?;
        let button = match button_name.as_deref() {
            Some(raw) => parse_mouse_button(raw)?,
            None => MouseButton::Left,
        };
        let modifiers = parse_modifiers(args)?;
        let normalized_modifiers = normalize_modifiers(&modifiers);
        let inspector =
            |tool: &str, property: &str| self.backend.supports_gesture_property(tool, property);
        apply_gesture_args(
            "drag",
            &mut fields,
            Some(button.as_str()),
            &normalized_modifiers,
            &inspector,
        )
        .map_err(input_refusal_error)?;
        let element_drag = self.verify_element_drag(&mut fields, ctx).await?;
        let (from_x, from_y, to_x, to_y) = drag_endpoints(&fields)?;
        ensure_in_viewport(self.viewport, from_x, from_y)?;
        ensure_in_viewport(self.viewport, to_x, to_y)?;
        self.backend
            .drag(from_x, from_y, to_x, to_y, button, &normalized_modifiers)
            .await?;
        let mut value = json!({
            "action": "drag",
            "from_x": from_x,
            "from_y": from_y,
            "to_x": to_x,
            "to_y": to_y,
            "button": button.as_str(),
        });
        if element_drag {
            value["element_drag_verified"] = Value::Bool(true);
        }
        if !normalized_modifiers.is_empty()
            && let Value::Object(output_fields) = &mut value
        {
            output_fields.insert(
                "modifiers".to_owned(),
                Value::Array(
                    normalized_modifiers
                        .into_iter()
                        .map(Value::String)
                        .collect(),
                ),
            );
        }
        self.redacted_output(value, ctx)
    }

    async fn type_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "text", CAPTURE_AFTER_FIELD])?;
        let text = required_text(args, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        let requested = text.chars().count();
        let delivery = self.backend.type_text_delivery(text).await?;
        let delivered = delivery.delivered_chars.min(requested);
        let mut value = json!({
            "action": "type",
            "characters": requested,
            "requested_chars": requested,
            "delivered_chars": delivered,
        });
        if delivered == 0
            && let Value::Object(fields) = &mut value
        {
            fields.insert(
                "code".to_owned(),
                Value::String("type_text_incomplete".to_owned()),
            );
            fields.insert(
                "verdict".to_owned(),
                json!({
                    "decision": "escalate",
                    "recommended": "set_value",
                    "hint": format!(
                        "{delivered} characters landed of {requested} requested; use set_value."
                    ),
                }),
            );
        }
        self.redacted_output(value, ctx)
    }

    async fn set_value_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "text", CAPTURE_AFTER_FIELD])?;
        let text = required_text(args, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        let requested = text.chars().count();
        let delivery = self.backend.set_value(text).await?;
        let delivered = delivery.delivered_chars.min(requested);
        let mut value = json!({
            "action": "set_value",
            "characters": requested,
            "requested_chars": requested,
            "delivered_chars": delivered,
        });
        if delivered == 0
            && let Value::Object(fields) = &mut value
        {
            fields.insert(
                "code".to_owned(),
                Value::String("set_value_incomplete".to_owned()),
            );
        }
        self.redacted_output(value, ctx)
    }

    async fn controls_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action"])?;
        self.record_window_snapshot(ctx).await;
        let (controls, size) = self.capture_controls(false, ctx).await;
        let mut value = json!({
            "action": "controls",
            "total_controls": controls.len(),
        });
        let fields = Self::capture_control_fields(&controls, size, CaptureRoute::TextOnly, ctx);
        if let Value::Object(object) = &mut value {
            object.extend(fields);
        }
        self.redacted_output(value, ctx)
    }

    async fn key_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "key", CAPTURE_AFTER_FIELD])?;
        let raw = args.get("key").and_then(Value::as_str).ok_or_else(|| {
            HermesError::Validation("'key' must be a non-empty string".to_owned())
        })?;
        let combo = parse_key_combo(raw).map_err(HermesError::Validation)?;
        if combo.modifiers.is_empty() {
            let key = required_key(raw)?;
            self.backend.key(key).await?;
            return self.redacted_output(json!({"action": "key", "key": key}), ctx);
        }
        let key = combo.key.ok_or_else(|| {
            HermesError::Validation("'key' must name a key besides its modifiers".to_owned())
        })?;
        let canonical = normalize_combo_key(&key);
        KeyStroke::parse(&canonical)?;
        self.backend.key_combo(&key, &combo.modifiers).await?;
        self.redacted_output(
            json!({
                "action": "key",
                "key": key,
                "modifiers": combo.modifiers,
            }),
            ctx,
        )
    }

    async fn scroll_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(
            args,
            &[
                "action",
                "x",
                "y",
                "delta_x",
                "delta_y",
                CAPTURE_AFTER_FIELD,
            ],
        )?;
        let (x, y) = self.coordinates(args)?;
        let delta_x = optional_f64(args, "delta_x")?.unwrap_or(0.0);
        let delta_y = optional_f64(args, "delta_y")?.unwrap_or(0.0);
        validate_scroll_deltas(delta_x, delta_y)?;
        self.backend.scroll(x, y, delta_x, delta_y).await?;
        self.redacted_output(
            json!({
                "action": "scroll",
                "x": x,
                "y": y,
                "delta_x": delta_x,
                "delta_y": delta_y,
            }),
            ctx,
        )
    }

    async fn screenshot_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "full_page"])?;
        let full_page = optional_bool(args, "full_page")?.unwrap_or(false);
        let image = match self.backend.screenshot(full_page).await {
            Ok(image) => image,
            Err(error) => {
                self.invalidate_capture(ctx);
                return Err(error);
            }
        };
        // Fail closed on an oversized payload before it is hashed or cloned
        // into the output JSON, and before it can anchor a capture: a
        // rejected screenshot never leaves a fresh capture anchor behind.
        if let Err(error) = ensure_bounded_screenshot(&image) {
            self.invalidate_capture(ctx);
            return Err(error);
        }
        self.record_capture(true, ctx).await;
        let (controls, size) = self.capture_controls(full_page, ctx).await;
        let target = if full_page { "page" } else { "viewport" };
        match self
            .screenshots
            .observe(ctx.session_id.as_str(), FrameKey::new(&image, target))
        {
            ScreenshotDelivery::Omit { .. } => {
                let mut value = json!({
                    "action": "screenshot",
                    "full_page": full_page,
                    "screen_unchanged": true,
                    "note": SCREEN_UNCHANGED_NOTE,
                });
                let fields = Self::capture_control_fields(
                    &controls,
                    size,
                    CaptureRoute::UnchangedScreen,
                    ctx,
                );
                if let Value::Object(object) = &mut value {
                    object.extend(fields);
                }
                self.redacted_output(value, ctx)
            }
            ScreenshotDelivery::Deliver(ticket) => {
                let ticket_id = if ticket.is_tracked() {
                    Some(ticket.id().to_owned())
                } else {
                    None
                };
                let controls_fields =
                    Self::capture_control_fields(&controls, size, CaptureRoute::NativeImage, ctx);
                match screenshot_output(
                    "screenshot",
                    None,
                    image,
                    full_page,
                    ticket_id.as_deref(),
                    None,
                    controls_fields,
                    &self.redactor,
                    ctx,
                )
                .await
                {
                    Ok(result) => {
                        // The pixels are in the tool response, but they are not
                        // confirmed as model-visible yet. The caller must use
                        // `confirm_delivered_screenshot` after the image is in
                        // the request it actually sends.
                        Ok(result)
                    }
                    Err(error) => {
                        ticket.abandon();
                        Err(error)
                    }
                }
            }
        }
    }

    async fn annotate_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "annotation", "full_page"])?;
        let annotation = required_text(args, "annotation", MAX_ANNOTATION_CHARS)?;
        if annotation.trim().is_empty() {
            return Err(HermesError::Validation(
                "'annotation' must not be empty".to_owned(),
            ));
        }
        let full_page = optional_bool(args, "full_page")?.unwrap_or(true);
        // Redact before the backend paints anything: whatever the preview
        // renderer draws becomes pixels in the returned PNG and can never be
        // un-redacted afterwards.
        let redacted = self.redactor.redact_with_scope(annotation, &ctx.secrets);
        let image = self.backend.annotate_preview(&redacted, full_page).await?;
        ensure_bounded_screenshot(&image)?;
        redacted_screenshot_output(
            json!({
                "action": "annotate_preview",
                "annotation": redacted,
                "mime_type": "image/png",
                "image_base64": image,
                "full_page": full_page,
            }),
            &self.redactor,
            &ctx.secrets,
        )
        .await
    }

    fn coordinates(&self, args: &Value) -> HermesResult<(f64, f64)> {
        let x = required_f64(args, "x")?;
        let y = required_f64(args, "y")?;
        ensure_in_viewport(self.viewport, x, y)?;
        Ok((x, y))
    }

    async fn capture_controls(
        &self,
        full_page: bool,
        ctx: &ToolContext,
    ) -> (Vec<Control>, CaptureSize) {
        match self.backend.capture_controls(full_page).await {
            Ok(captured) => (
                captured
                    .controls
                    .into_iter()
                    .take(MAX_REMEMBERED_CONTROLS)
                    .map(|control| Control {
                        index: control.index,
                        role: self.redactor.redact_with_scope(&control.role, &ctx.secrets),
                        label: self
                            .redactor
                            .redact_with_scope(&control.label, &ctx.secrets),
                        frame: control.frame,
                        enabled: control.enabled,
                    })
                    .collect(),
                captured.size,
            ),
            Err(_) => (Vec::new(), CaptureSize::default()),
        }
    }

    fn capture_control_fields(
        controls: &[Control],
        size: CaptureSize,
        route: CaptureRoute,
        ctx: &ToolContext,
    ) -> Map<String, Value> {
        let mut fields = Map::new();
        if controls.is_empty() {
            return fields;
        }
        let view = CaptureView::new(controls, DEFAULT_MAX_CONTROLS);
        fields.insert(
            "controls".to_owned(),
            Value::Array(control_rows(view.visible(), size)),
        );
        if route.preview_is_the_only_control_list() {
            fields.insert(
                "controls_preview".to_owned(),
                Value::String(view.preview().join("\n")),
            );
        }
        let store = RecoveryStore::new(ctx.hermes_home.cache_dir().join("computer_use_controls"));
        if let Some(path) = view.recovery_file(route, &store) {
            fields.insert(
                "recovery_file".to_owned(),
                Value::String(path.to_string_lossy().into_owned()),
            );
        }
        fields
    }

    fn redacted_output(&self, value: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        redacted_output(value, &self.redactor, &ctx.secrets)
    }
}

/// Input guard binding single actions and batches to their recorded capture
/// while re-sampling live drift immediately before every dispatch, so a title
/// or page change stops the input before it reaches the backend.
struct LiveCaptureGuard<'a> {
    recorded: &'a CaptureGuard,
    backend: &'a dyn DesktopBackend,
    evicted: bool,
}

#[async_trait]
impl BatchInputGuard for LiveCaptureGuard<'_> {
    async fn input_verdict(&self, first_input: bool) -> Option<&'static str> {
        // An evicted capture cannot be compared with the live page, so input
        // stays stopped without even a drift read until this session captures again.
        if self.evicted {
            return Some(STALE_CAPTURE_ERROR);
        }
        // A fresh read before every non-wait input: drift that occurred
        // since the previous step stops this batch too.
        let current = self.backend.observe_drift().await;
        CapturedDriftGuard::new(self.recorded, &current)
            .input_verdict(first_input)
            .await
    }
}

struct ComputerUseStepDispatcher<'a> {
    tool: &'a ComputerUseTool,
    ctx: &'a ToolContext,
}

impl ComputerUseStepDispatcher<'_> {
    fn outcome_from_result(&self, result: ToolResult) -> Result<StepOutcome, StepErrorKind> {
        let result = self.tool.invalidate_recapture_result(result, self.ctx);
        let verdict = step_verdict(&result, self.tool.backend.as_ref())?;
        Ok(StepOutcome::with_metadata(
            verdict,
            batch_delivery_metadata(&result.metadata),
        ))
    }
}

#[async_trait]
impl StepDispatcher for ComputerUseStepDispatcher<'_> {
    async fn dispatch(&self, step: &BatchStep) -> Result<StepVerdict, StepErrorKind> {
        self.dispatch_outcome(step)
            .await
            .map(|outcome| outcome.verdict)
    }

    async fn dispatch_outcome(&self, step: &BatchStep) -> Result<StepOutcome, StepErrorKind> {
        if step.action == StepAction::Wait {
            // A wait step is a pause between inputs, not an action on the
            // page: it sends nothing, observes nothing, and never touches
            // the backend or its verdict.
            if let Some(wait_ms) = step.wait_ms {
                tokio::time::sleep(std::time::Duration::from_millis(wait_ms)).await;
            }
            return Ok(StepOutcome::from_verdict(StepVerdict::Ok));
        }
        let result = match self
            .tool
            .execute_action_inner(step.action.as_str(), &step.arguments(), self.ctx)
            .await
        {
            Ok(result) => result,
            Err(error) => {
                // The action failed, but an input whose reply was lost may
                // already have landed. Surface that verdict instead of
                // collapsing it into a retryable transport error.
                if self.tool.backend.take_last_verdict() == StepVerdict::Uncertain {
                    return Ok(StepOutcome::from_verdict(StepVerdict::Uncertain));
                }
                return Err(step_error_kind(&error));
            }
        };
        self.outcome_from_result(result)
    }
}

/// Keep only bounded delivery facts a batch receipt may expose.
fn batch_delivery_metadata(metadata: &Value) -> Map<String, Value> {
    let mut fields = Map::new();
    if let Some(object) = metadata.as_object() {
        for key in ["delivered_chars", "requested_chars", "code", "verdict"] {
            if let Some(value) = object.get(key).cloned() {
                fields.insert(key.to_owned(), value);
            }
        }
    }
    fields
}

fn step_error_kind(error: &HermesError) -> StepErrorKind {
    match error {
        HermesError::Config(_) | HermesError::Validation(_) => StepErrorKind::Validation,
        HermesError::Security(_) => StepErrorKind::Security,
        HermesError::Timeout(_) => StepErrorKind::Timeout,
        HermesError::Cancelled(_) => StepErrorKind::Cancelled,
        HermesError::Serialization(_) | HermesError::Protocol(_) => StepErrorKind::Protocol,
        HermesError::NotFound(_) | HermesError::Conflict(_) => StepErrorKind::Unavailable,
        HermesError::Io(_)
        | HermesError::Provider(_)
        | HermesError::Tool(_)
        | HermesError::Storage(_) => StepErrorKind::Backend,
    }
}

fn step_verdict(
    result: &ToolResult,
    backend: &dyn DesktopBackend,
) -> Result<StepVerdict, StepErrorKind> {
    // Always drain so a verdict left by an earlier action cannot leak into a
    // later step.
    let backend_verdict = backend.take_last_verdict();
    let reported = result
        .metadata
        .get("verdict")
        .and_then(Value::as_str)
        .and_then(parse_verdict);
    // An error result fails closed before any metadata can upgrade it. Only a
    // genuine lost-reply signal may reconcile it as uncertain.
    if result.is_error {
        if backend_verdict == StepVerdict::Uncertain || result_has_lost_reply(&result.metadata) {
            return Ok(StepVerdict::Uncertain);
        }
        return Err(StepErrorKind::Backend);
    }
    // An independently verified effect is the answer for a successful result
    // even when the reply that carried it was late or retried.
    if reported == Some(StepVerdict::Verified) {
        return Ok(StepVerdict::Verified);
    }
    // A lost reply is checked before success is accepted: the input may have
    // taken effect without an answer.
    if backend_verdict == StepVerdict::Uncertain || result_has_lost_reply(&result.metadata) {
        return Ok(StepVerdict::Uncertain);
    }
    Ok(reported.unwrap_or(backend_verdict))
}

/// Whether one action result reports an input reply that never arrived.
///
/// Device and driver transports name the lost reply in `code` (the wire field)
/// and may also stamp `outcome: unknown`; either proves the input was sent
/// without an answer, so it is never treated as a plain success or a refusal.
fn result_has_lost_reply(metadata: &Value) -> bool {
    if metadata.get("outcome").and_then(Value::as_str) == Some("unknown") {
        return true;
    }
    metadata
        .get("code")
        .and_then(Value::as_str)
        .and_then(LostReply::from_code)
        .is_some()
}

fn parse_verdict(raw: &str) -> Option<StepVerdict> {
    match raw {
        "ok" => Some(StepVerdict::Ok),
        "verified" => Some(StepVerdict::Verified),
        "suspected_noop" => Some(StepVerdict::SuspectedNoop),
        "uncertain" => Some(StepVerdict::Uncertain),
        _ => None,
    }
}

impl std::fmt::Debug for ComputerUseTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ComputerUseTool")
            .field("viewport", &self.viewport)
            .field("redactor", &self.redactor)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl Tool for ComputerUseTool {
    fn name(&self) -> &str {
        "computer_use"
    }

    fn description(&self) -> &str {
        "Perform bounded mouse, keyboard, scroll, screenshot, and annotated-preview actions through an isolated desktop backend. For pixels use click(...row.center) only if present; otherwise scroll and recapture. Bounds may be native/absolute."
    }

    fn toolset(&self) -> &str {
        "computer_use"
    }

    fn parameters_schema(&self) -> Value {
        let mut schema = Map::new();
        schema.insert(
            "$schema".to_owned(),
            Value::String("https://json-schema.org/draft/2020-12/schema".to_owned()),
        );
        schema.insert(
            "description".to_owned(),
            Value::String(
                "For pixels use click(...row.center) only if present; otherwise scroll and recapture. Bounds may be native/absolute."
                    .to_owned(),
            ),
        );
        schema.insert("type".to_owned(), Value::String("object".to_owned()));
        schema.insert(
            "properties".to_owned(),
            Value::Object(self.computer_use_properties_schema()),
        );
        schema.insert("required".to_owned(), json!(["action"]));
        schema.insert("additionalProperties".to_owned(), Value::Bool(false));
        Value::Object(schema)
    }

    fn redact_preview_arguments(&self, arguments: &mut Value) {
        let typed_input = arguments
            .get("action")
            .and_then(Value::as_str)
            .is_some_and(|action| action.trim().eq_ignore_ascii_case("type"));
        if typed_input
            && let Some(text) = arguments.get_mut("text")
            && text.is_string()
        {
            *text = Value::String("[REDACTED_INPUT]".to_owned());
        }
        if let Some(steps) = arguments.get_mut("steps").and_then(Value::as_array_mut) {
            for step in steps {
                if let Some(text) = step.get_mut("text")
                    && text.is_string()
                {
                    *text = Value::String("[REDACTED_INPUT]".to_owned());
                }
            }
        }
    }

    fn prepare_approval(
        &self,
        args: &Value,
        _ctx: &ToolContext,
    ) -> HermesResult<Option<PreparedApproval>> {
        let action = normalized_action(args)?;
        if action == "run_steps" {
            StepBatch::preflight(args, self.viewport)
                .map_err(|error| HermesError::Validation(error.to_string()))?;
        }
        let description = self.approval_description(args)?;
        let summary_fields = Map::from_iter([
            ("action".to_owned(), Value::String(action)),
            ("description".to_owned(), Value::String(description)),
        ]);
        Ok(Some(PreparedApproval {
            summary_fields,
            grant: Box::new(ComputerUseApprovalGrant),
            routine_offer: false,
        }))
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        match self.execute_validated(&args, ctx).await {
            Ok(result) => Ok(result),
            Err(error) => Err(redact_browser_error(&self.redactor, &ctx.secrets, error)),
        }
    }

    fn confirm_delivered_screenshot(&self, session: &str, ticket: &str) -> bool {
        self.screenshots.confirm(session, ticket)
    }

    fn forget_delivered_screenshot(&self, session: &str, ticket: &str) -> bool {
        Self::forget_delivered_screenshot(self, session, ticket)
    }
}

impl ComputerUseTool {
    fn computer_use_properties_schema(&self) -> Map<String, Value> {
        let mut properties = Map::new();
        properties.insert(
            "action".to_owned(),
            json!({
                "type": "string",
                "enum": ["mouse_move", "click", "left_click", "right_click", "middle_click", "double_click", "drag", "type", "set_value", "key", "scroll", "screenshot", "controls", "annotate_preview", "run_steps"]
            }),
        );
        properties.insert(
            "x".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.width}),
        );
        properties.insert(
            "y".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.height}),
        );
        properties.insert(
            "button".to_owned(),
            json!({"type": "string", "enum": ["left", "right", "middle"]}),
        );
        properties.insert(
            "modifiers".to_owned(),
            json!({"type": "array", "items": {"type": "string"}, "maxItems": 8}),
        );
        properties.insert(
            "from_x".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.width}),
        );
        properties.insert(
            "from_y".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.height}),
        );
        properties.insert(
            "to_x".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.width}),
        );
        properties.insert(
            "to_y".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.height}),
        );
        properties.insert(
            "from_coordinate".to_owned(),
            json!({"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}),
        );
        properties.insert(
            "to_coordinate".to_owned(),
            json!({"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}),
        );
        properties.insert("from_element".to_owned(), json!({"type": "integer"}));
        properties.insert("to_element".to_owned(), json!({"type": "integer"}));
        properties.insert("window_state".to_owned(), json!({"type": "object"}));
        properties.insert(
            "text".to_owned(),
            json!({"type": "string", "maxLength": MAX_DOM_SNAPSHOT_CHARS}),
        );
        properties.insert(
            "key".to_owned(),
            json!({
                "type": "string",
                "description": "One Unicode character or Enter, Escape, Tab, Backspace, Delete, Space, Home, End, PageUp, PageDown, or an arrow key, optionally combined with modifiers such as ctrl+alt+t."
            }),
        );
        properties.insert(
            "delta_x".to_owned(),
            json!({"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA}),
        );
        properties.insert(
            "delta_y".to_owned(),
            json!({"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA}),
        );
        properties.insert("full_page".to_owned(), json!({"type": "boolean"}));
        properties.insert(
            "annotation".to_owned(),
            json!({"type": "string", "maxLength": MAX_ANNOTATION_CHARS}),
        );
        properties.insert(
            "capture_after".to_owned(),
            json!({
                "type": "boolean",
                "description": "Capture the screen once the input is on its way, or after the last step of a batch, and report it next to the delivery facts."
            }),
        );
        properties.insert(
            "steps".to_owned(),
            json!({
                "type": "array",
                "items": self.computer_use_step_schema(),
                "minItems": 1,
                "maxItems": MAX_BATCH_STEPS
            }),
        );
        properties
    }

    fn computer_use_step_schema(&self) -> Value {
        let mut properties = Map::new();
        properties.insert(
            "action".to_owned(),
            json!({
                "type": "string",
                "enum": ["mouse_move", "click", "left_click", "right_click", "middle_click", "double_click", "drag", "type", "key", "scroll", "wait"]
            }),
        );
        properties.insert(
            "x".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.width}),
        );
        properties.insert(
            "y".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.height}),
        );
        properties.insert(
            "button".to_owned(),
            json!({"type": "string", "enum": ["left", "right", "middle"]}),
        );
        properties.insert(
            "modifiers".to_owned(),
            json!({"type": "array", "items": {"type": "string"}, "maxItems": 8}),
        );
        properties.insert(
            "from_x".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.width}),
        );
        properties.insert(
            "from_y".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.height}),
        );
        properties.insert(
            "to_x".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.width}),
        );
        properties.insert(
            "to_y".to_owned(),
            json!({"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.height}),
        );
        properties.insert(
            "from_coordinate".to_owned(),
            json!({"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}),
        );
        properties.insert(
            "to_coordinate".to_owned(),
            json!({"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}),
        );
        properties.insert("from_element".to_owned(), json!({"type": "integer"}));
        properties.insert("to_element".to_owned(), json!({"type": "integer"}));
        properties.insert("window_state".to_owned(), json!({"type": "object"}));
        properties.insert(
            "text".to_owned(),
            json!({"type": "string", "minLength": 1, "maxLength": MAX_DOM_SNAPSHOT_CHARS}),
        );
        properties.insert("key".to_owned(), json!({"type": "string", "minLength": 1}));
        properties.insert(
            "delta_x".to_owned(),
            json!({"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA}),
        );
        properties.insert(
            "delta_y".to_owned(),
            json!({"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA}),
        );
        properties.insert(
            "wait_ms".to_owned(),
            json!({"type": "integer", "minimum": 1, "maximum": MAX_STEP_WAIT_MS}),
        );
        let mut step = Map::new();
        step.insert("type".to_owned(), Value::String("object".to_owned()));
        step.insert("properties".to_owned(), Value::Object(properties));
        step.insert("required".to_owned(), json!(["action"]));
        step.insert("additionalProperties".to_owned(), Value::Bool(false));
        Value::Object(step)
    }

    /// Format the one-line approval description for `args`.
    ///
    /// Names a non-left button and any held keys, including for each step of
    /// a batch, so a modified gesture never asks for approval with the same
    /// words as a plain left one.
    pub fn approval_description(&self, args: &Value) -> HermesResult<String> {
        let action = normalized_action(args)?;
        let foreground = if args
            .get("delivery_mode")
            .and_then(Value::as_str)
            .is_some_and(|mode| mode.eq_ignore_ascii_case("foreground"))
        {
            " [FOREGROUND]"
        } else {
            ""
        };
        if action == "run_steps" {
            let batch = StepBatch::preflight(args, self.viewport)
                .map_err(|error| HermesError::Validation(error.to_string()))?;
            let summaries: Vec<String> = batch
                .steps()
                .iter()
                .filter(|step| step.action != StepAction::Wait)
                .map(|step| approval_summary(step.action.as_str(), &step.arguments(), foreground))
                .collect();
            if summaries.is_empty() {
                return Ok(format!("run_steps{foreground}"));
            }
            return Ok(summaries.join("; "));
        }
        Ok(approval_summary(&action, args, foreground))
    }

    /// Normalize and dispatch one action; [`ComputerUseTool::execute`] redacts
    /// every propagated error.
    async fn execute_validated(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_real_profile_route(&ctx.hermes_home)?;
        let action = normalized_action(args)?;
        self.execute_action(action.as_str(), args, ctx).await
    }
}

struct ComputerUseApprovalGrant;

impl ApprovalGrantHandle for ComputerUseApprovalGrant {
    fn issue(&self) -> HermesResult<()> {
        Ok(())
    }
}

/// Map a normalized combo key name to the canonical spelling [`KeyStroke`] knows.
fn normalize_combo_key(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "enter" => "Enter".to_owned(),
        "escape" => "Escape".to_owned(),
        "tab" => "Tab".to_owned(),
        "backspace" => "Backspace".to_owned(),
        "delete" => "Delete".to_owned(),
        "space" => "Space".to_owned(),
        "home" => "Home".to_owned(),
        "end" => "End".to_owned(),
        "pageup" => "PageUp".to_owned(),
        "pagedown" => "PageDown".to_owned(),
        "arrowup" => "ArrowUp".to_owned(),
        "arrowdown" => "ArrowDown".to_owned(),
        "arrowleft" => "ArrowLeft".to_owned(),
        "arrowright" => "ArrowRight".to_owned(),
        other => other.to_owned(),
    }
}

/// CDP modifier bit mask for normalized modifier names.
///
/// An unknown modifier is a validation failure, never a silent bitmask zero.
fn cdp_modifier_mask(modifiers: &[String]) -> HermesResult<i64> {
    let mut mask = 0;
    for modifier in modifiers {
        let bit = match modifier.as_str() {
            "alt" | "option" => 1,
            "ctrl" | "control" => 2,
            "cmd" | "command" | "meta" => 4,
            "shift" => 8,
            "fn" => 0,
            other => {
                return Err(HermesError::Validation(format!(
                    "unknown modifier '{other}'; expected alt, ctrl, shift, cmd, meta, or fn."
                )));
            }
        };
        mask |= bit;
    }
    Ok(mask)
}

/// CDP `buttons` bit mask for one mouse button.
const fn cdp_buttons_mask(button: MouseButton) -> i64 {
    match button {
        MouseButton::Left => 1,
        MouseButton::Right => 2,
        MouseButton::Middle => 4,
    }
}

/// Key stroke carrying one held modifier during a chord.
fn combo_modifier_stroke(modifier: &str) -> Option<KeyStroke> {
    let (key, code, virtual_code) = match modifier {
        "alt" | "option" => ("Alt", "AltLeft", 18),
        "ctrl" | "control" => ("Control", "ControlLeft", 17),
        "cmd" | "command" | "meta" => ("Meta", "MetaLeft", 91),
        "shift" => ("Shift", "ShiftLeft", 16),
        "fn" => ("Fn", "Fn", 0),
        _ => return None,
    };
    Some(KeyStroke {
        key: key.to_owned(),
        code: code.to_owned(),
        virtual_code,
        text: None,
    })
}

struct KeyStroke {
    key: String,
    code: String,
    virtual_code: u32,
    text: Option<String>,
}

impl KeyStroke {
    fn parse(raw: &str) -> HermesResult<Self> {
        let (key, code, virtual_code, text) = match raw {
            "Enter" => ("Enter", "Enter", 13, Some("\r")),
            "Escape" => ("Escape", "Escape", 27, None),
            "Tab" => ("Tab", "Tab", 9, None),
            "Backspace" => ("Backspace", "Backspace", 8, None),
            "Delete" => ("Delete", "Delete", 46, None),
            "Space" => (" ", "Space", 32, Some(" ")),
            "Home" => ("Home", "Home", 36, None),
            "End" => ("End", "End", 35, None),
            "PageUp" => ("PageUp", "PageUp", 33, None),
            "PageDown" => ("PageDown", "PageDown", 34, None),
            "ArrowUp" => ("ArrowUp", "ArrowUp", 38, None),
            "ArrowDown" => ("ArrowDown", "ArrowDown", 40, None),
            "ArrowLeft" => ("ArrowLeft", "ArrowLeft", 37, None),
            "ArrowRight" => ("ArrowRight", "ArrowRight", 39, None),
            _ => return Self::character(raw),
        };
        Ok(Self {
            key: key.to_owned(),
            code: code.to_owned(),
            virtual_code,
            text: text.map(str::to_owned),
        })
    }

    fn character(raw: &str) -> HermesResult<Self> {
        let mut chars = raw.chars();
        let Some(character) = chars.next() else {
            return Err(HermesError::Validation(
                "'key' must not be empty".to_owned(),
            ));
        };
        if chars.next().is_some() || character.is_control() {
            return Err(HermesError::Validation(
                "'key' must be one non-control Unicode character or a supported named key"
                    .to_owned(),
            ));
        }
        let key = character.to_string();
        let code = if character.is_ascii_alphabetic() {
            format!("Key{}", character.to_ascii_uppercase())
        } else if character.is_ascii_digit() {
            format!("Digit{character}")
        } else {
            String::new()
        };
        let virtual_code = if character.is_ascii() {
            u32::from(character.to_ascii_uppercase() as u8)
        } else {
            0
        };
        Ok(Self {
            key: key.clone(),
            code,
            virtual_code,
            text: Some(key),
        })
    }
}

#[allow(clippy::needless_pass_by_value, clippy::too_many_arguments)]
async fn screenshot_output(
    action: &str,
    tab: Option<(&str, &str)>,
    image_base64: String,
    full_page: bool,
    delivery_ticket: Option<&str>,
    native_tool_image_budget: Option<usize>,
    extra: Map<String, Value>,
    redactor: &VaultPreviewRedactor,
    ctx: &ToolContext,
) -> HermesResult<ToolResult> {
    ensure_bounded_screenshot(&image_base64)?;
    let (session_id, tab_name) = tab.unzip();
    let mut value = json!({
        "action": action,
        "session_id": session_id,
        "tab": tab_name,
        "mime_type": "image/png",
        "image_base64": image_base64,
        "full_page": full_page,
    });
    if let Value::Object(fields) = &mut value {
        if let Some(ticket) = delivery_ticket {
            fields.insert(
                SCREENSHOT_DELIVERY_PENDING_FIELD.to_owned(),
                Value::Bool(true),
            );
            fields.insert(
                SCREENSHOT_DELIVERY_TICKET_FIELD.to_owned(),
                Value::String(ticket.to_owned()),
            );
        }
        fields.extend(extra);
    }
    let mut result = redacted_screenshot_output(value, redactor, &ctx.secrets).await?;
    if let Some(budget_bytes) = native_tool_image_budget {
        let _ = embed_native_screenshot(&mut result, ctx, budget_bytes).await;
    }
    Ok(result)
}

/// Attach the exact PNG to a native screenshot result and name its kept copy.
///
/// The model-visible output keeps a compact JSON summary followed by the
/// `[Image attached at: <path>]` hint and `[screenshot]` marker, so the base64
/// payload is never persisted in session history and a rebuilt turn re-attaches
/// byte-identical pixels. The metadata copy stays available to UIs. Decode,
/// hashing, and atomic publication run on the blocking pool, and a frame above
/// the configured target is skipped instead of retained.
async fn embed_native_screenshot(
    result: &mut ToolResult,
    ctx: &ToolContext,
    budget_bytes: usize,
) -> Option<()> {
    let image_base64 = result.metadata.get("image_base64")?.as_str()?.to_owned();
    let home = ctx.hermes_home.clone();
    let retained = tokio::task::spawn_blocking(move || {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&image_base64)
            .ok()?;
        if bytes.len() > budget_bytes {
            return None;
        }
        let image = ImageInput::from_bytes("image/png", &bytes, None).ok()?;
        ToolImageStore::for_home(&home).retain(&image).ok()?
    })
    .await
    .ok()??;
    let mut summary = result.metadata.clone();
    if let Value::Object(fields) = &mut summary {
        fields.remove("image_base64");
    }
    let summary = serialize_bounded_json(&summary, DEFAULT_MAX_PAYLOAD_BYTES).ok()?;
    result.output = format!("{summary}\n\n{}\n[screenshot]", retained.hint());
    let hint = retained.hint().to_owned();
    *result = result
        .clone()
        .with_native_image(retained.into_image(), hint);
    Some(())
}

struct BoundedJsonWriter {
    buf: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl BoundedJsonWriter {
    const fn new(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            limit,
            exceeded: false,
        }
    }
}

impl std::io::Write for BoundedJsonWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "serialized JSON exceeded maximum size",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn serialize_bounded_json(value: &Value, limit: usize) -> HermesResult<String> {
    let mut writer = BoundedJsonWriter::new(limit);
    if let Err(error) = serde_json::to_writer(&mut writer, value) {
        if writer.exceeded {
            return Err(HermesError::Protocol(format!(
                "browser tool output exceeds {limit}-byte limit"
            )));
        }
        return Err(error.into());
    }
    String::from_utf8(writer.buf).map_err(|error| {
        HermesError::Protocol(format!("browser tool output is not valid UTF-8: {error}"))
    })
}

#[allow(clippy::needless_pass_by_value)]
fn redacted_output(
    value: Value,
    redactor: &VaultPreviewRedactor,
    secrets: &SecretScope,
) -> HermesResult<ToolResult> {
    let value = redactor.redact_json_with_scope(&value, secrets);
    finish_tool_output(value)
}

#[allow(clippy::needless_pass_by_value)]
async fn redacted_screenshot_output(
    value: Value,
    redactor: &VaultPreviewRedactor,
    secrets: &SecretScope,
) -> HermesResult<ToolResult> {
    let value = crate::url_policy::redact_screenshot_result(redactor.clone(), value, secrets).await;
    finish_tool_output(value)
}

fn finish_tool_output(value: Value) -> HermesResult<ToolResult> {
    let output = serialize_bounded_json(&value, DEFAULT_MAX_PAYLOAD_BYTES)?;
    Ok(ToolResult {
        output,
        is_error: false,
        metadata: value,
    })
}

/// Redact secrets and URL credentials from an error leaving a browser or
/// computer-use tool boundary, preserving the original [`HermesError`] variant.
///
/// Applied at the single `execute` chokepoint of [`BrowserTool`] and
/// [`ComputerUseTool`] so transport, session, and backend failures can never
/// echo raw credentials, active scope secrets, or URL userinfo and query
/// strings to the model regardless of which inner layer produced them.
fn redact_browser_error(
    redactor: &VaultPreviewRedactor,
    secrets: &SecretScope,
    error: HermesError,
) -> HermesError {
    let redact =
        |message: &str| scrub_url_credentials(&redactor.redact_with_scope(message, secrets));
    match error {
        HermesError::Config(message) => HermesError::Config(redact(&message)),
        HermesError::Io(error) => HermesError::Io(std::io::Error::new(
            error.kind(),
            redact(&error.to_string()),
        )),
        HermesError::Serialization(message) => HermesError::Serialization(redact(&message)),
        HermesError::NotFound(message) => HermesError::NotFound(redact(&message)),
        HermesError::Security(message) => HermesError::Security(redact(&message)),
        HermesError::Provider(message) => HermesError::Provider(redact(&message)),
        HermesError::Tool(message) => HermesError::Tool(redact(&message)),
        HermesError::Storage(message) => HermesError::Storage(redact(&message)),
        HermesError::Conflict(message) => HermesError::Conflict(redact(&message)),
        HermesError::Protocol(message) => HermesError::Protocol(redact(&message)),
        HermesError::Validation(message) => HermesError::Validation(redact(&message)),
        HermesError::Cancelled(message) => HermesError::Cancelled(redact(&message)),
        HermesError::Timeout(message) => HermesError::Timeout(redact(&message)),
    }
}

/// Strip URL-shaped substrings to their scheme, host, and optional port.
///
/// Applied after scope and credential-shape redaction so an error echoing a
/// navigated URL cannot disclose embedded credentials, query parameters, paths,
/// or fragments even when they match no registered secret. The scheme, host,
/// and explicit port are retained for diagnostics.
pub(crate) fn scrub_url_credentials(message: &str) -> String {
    let spans = url_spans(message);
    if spans.is_empty() {
        return message.to_owned();
    }
    let mut sanitized = String::with_capacity(message.len());
    let mut cursor = 0_usize;
    for (start, end) in spans {
        if start < cursor {
            continue;
        }
        if let Some(prefix) = message.get(cursor..start) {
            sanitized.push_str(prefix);
        }
        let rendered = match message.get(start..end) {
            Some(candidate) => scrub_one_url(candidate),
            None => "[REDACTED_URL]".to_owned(),
        };
        sanitized.push_str(&rendered);
        cursor = end;
    }
    if let Some(tail) = message.get(cursor..) {
        sanitized.push_str(tail);
    }
    sanitized
}

pub(crate) fn scrub_url_value(value: &str) -> String {
    if value == "about:blank" {
        return "about:blank".to_owned();
    }
    match Url::parse(value) {
        Ok(mut url) if url.host_str().is_some() => {
            if url.set_username("").is_err() || url.set_password(None).is_err() {
                return "[REDACTED_URL]".to_owned();
            }
            url.set_query(None);
            url.set_fragment(None);
            url.to_string()
        }
        Ok(url) => format!("{}://[REDACTED_URL]", url.scheme()),
        Err(_) => scrub_url_credentials(value),
    }
}

fn scrub_one_url(candidate: &str) -> String {
    match Url::parse(candidate) {
        Ok(url) => match (url.host_str(), url.port()) {
            (Some(host), Some(port)) => format!("{}://{host}:{port}", url.scheme()),
            (Some(host), None) => format!("{}://{host}", url.scheme()),
            _ => format!("{}://[REDACTED_URL]", url.scheme()),
        },
        // A matched URL span that still fails to parse must fail closed rather
        // than leave its raw userinfo, query, or malformed authority visible.
        Err(_) => "[REDACTED_URL]".to_owned(),
    }
}

const URL_SCHEMES: &[&str] = &[
    "http://",
    "https://",
    "ws://",
    "wss://",
    "ftp://",
    "socks5://",
    "file://",
];
const URL_SPLIT_PREDECESSORS: [char; 9] = [',', ';', ')', ']', '}', '>', '"', '\'', '('];

/// Return the ordered, non-overlapping byte spans of URL-shaped substrings in
/// `message` in one left-to-right scan.
///
/// Whitespace-delimited tokens are scanned for every supported scheme
/// occurrence, ASCII case-insensitively (`HTTPS://` matches `https://`).
/// A scheme occurrence preceded by a separator (`,`, `;`, `)`, `]`, `}`, `>`,
/// `"`, `'`, `(`) starts a new candidate, so `https://a:b@h1,https://c:d@h2`
/// yields two spans while a scheme nested inside a longer URL (`?url=` in a
/// query) keeps the token intact for exact parsing.
fn url_spans(message: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut in_token = false;
    let mut starts: Vec<usize> = Vec::new();
    let mut previous: Option<char> = None;
    for (index, character) in message.char_indices() {
        if character.is_whitespace() {
            if in_token {
                push_token_url_spans(message, index, &starts, &mut spans);
            }
            in_token = false;
            starts.clear();
            previous = None;
            continue;
        }
        in_token = true;
        if url_scheme_at(message, index) {
            let splits = starts.is_empty()
                || previous.is_some_and(|previous| URL_SPLIT_PREDECESSORS.contains(&previous));
            if splits {
                starts.push(index);
            }
        }
        previous = Some(character);
    }
    if in_token {
        push_token_url_spans(message, message.len(), &starts, &mut spans);
    }
    spans
}

fn push_token_url_spans(
    message: &str,
    token_end: usize,
    starts: &[usize],
    spans: &mut Vec<(usize, usize)>,
) {
    for (index, &start) in starts.iter().enumerate() {
        let candidate_end = starts.get(index + 1).copied().unwrap_or(token_end);
        let Some(candidate) = message.get(start..candidate_end) else {
            continue;
        };
        let candidate = trim_url_candidate(candidate);
        if candidate.is_empty() {
            continue;
        }
        let end = start.saturating_add(candidate.len());
        if start < end {
            spans.push((start, end));
        }
    }
}

fn url_scheme_at(message: &str, offset: usize) -> bool {
    URL_SCHEMES.iter().any(|scheme| {
        message
            .get(offset..)
            .and_then(|rest| rest.as_bytes().get(..scheme.len()))
            .is_some_and(|bytes| bytes.eq_ignore_ascii_case(scheme.as_bytes()))
    })
}

#[cfg(test)]
fn url_candidates(message: &str) -> Vec<String> {
    url_spans(message)
        .into_iter()
        .filter_map(|(start, end)| message.get(start..end).map(str::to_owned))
        .collect()
}

/// Trim trailing sentence punctuation from one candidate URL while preserving
/// brackets that belong to the URL itself.
///
/// A trailing `]`, `)`, or `}` is stripped only while its closing count
/// exceeds the matching opening count inside the candidate. This keeps a bare
/// IPv6 authority such as `https://user:pass@[::1]` parseable, removes the
/// enclosing punctuation in `[https://user:pass@[::1]]`, and leaves balanced
/// path parentheses intact.
fn trim_url_candidate(candidate: &str) -> &str {
    const TRAILING_DELIMITERS: [char; 10] = ['!', '.', ',', ';', ':', '?', '"', '\'', '>', '`'];

    // Net closing-bracket balance per bracket kind: square, round, curly.
    let mut balance = [0_isize; 3];
    for character in candidate.chars() {
        match character {
            '[' => balance[0] -= 1,
            ']' => balance[0] += 1,
            '(' => balance[1] -= 1,
            ')' => balance[1] += 1,
            '{' => balance[2] -= 1,
            '}' => balance[2] += 1,
            _ => {}
        }
    }
    let mut end = candidate.len();
    for character in candidate.chars().rev() {
        let bracket = match character {
            ']' => Some(0),
            ')' => Some(1),
            '}' => Some(2),
            _ => None,
        };
        let strip = match bracket {
            Some(index) => balance[index] > 0,
            None => TRAILING_DELIMITERS.contains(&character),
        };
        if !strip {
            break;
        }
        end = end.saturating_sub(character.len_utf8());
        if let Some(index) = bracket {
            balance[index] = balance[index].saturating_sub(1);
        }
    }
    candidate.get(..end).unwrap_or(candidate)
}

/// Render the operator-configured CDP endpoint for model-visible output.
///
/// Only the scheme survives: the endpoint authority (host, port, userinfo,
/// query, and path) is internal infrastructure and must not reach the model.
fn redacted_endpoint(endpoint: &str) -> String {
    match Url::parse(endpoint.trim()) {
        Ok(url) => format!("{}://[REDACTED_URL]", url.scheme()),
        Err(_) => "[REDACTED_URL]".to_owned(),
    }
}

/// Refuse a screenshot payload above [`MAX_SCREENSHOT_BASE64_BYTES`] before it
/// is cloned into the output JSON or scanned by the redactor.
fn ensure_bounded_screenshot(image_base64: &str) -> HermesResult<()> {
    if image_base64.len() > MAX_SCREENSHOT_BASE64_BYTES {
        return Err(HermesError::Protocol(format!(
            "screenshot base64 payload of {} bytes exceeds the {MAX_SCREENSHOT_BASE64_BYTES}-byte limit",
            image_base64.len()
        )));
    }
    Ok(())
}

fn ensure_object(args: &Value) -> HermesResult<()> {
    if args.is_object() {
        return Ok(());
    }
    Err(HermesError::Validation(
        "tool arguments must be a JSON object".to_owned(),
    ))
}

fn normalized_action(args: &Value) -> HermesResult<String> {
    ensure_object(args)?;
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|action| !action.is_empty())
        .ok_or_else(|| HermesError::Validation("'action' must be a non-empty string".to_owned()))?
        .to_ascii_lowercase();
    if matches!(
        action.as_str(),
        "mouse_move"
            | "click"
            | "left_click"
            | "right_click"
            | "middle_click"
            | "double_click"
            | "drag"
            | "type"
            | "set_value"
            | "key"
            | "scroll"
            | "screenshot"
            | "controls"
            | "annotate_preview"
            | "run_steps"
    ) {
        return Ok(action);
    }
    Err(HermesError::Validation(format!(
        "unknown computer_use action '{action}'; expected mouse_move, click, left_click, right_click, middle_click, double_click, drag, type, set_value, key, scroll, screenshot, controls, annotate_preview, or run_steps"
    )))
}

fn ensure_fields(args: &Value, allowed: &[&str]) -> HermesResult<()> {
    let object = args.as_object().ok_or_else(|| {
        HermesError::Validation("tool arguments must be a JSON object".to_owned())
    })?;
    if let Some(field) = object
        .keys()
        .find(|field| !allowed.contains(&field.as_str()))
    {
        return Err(HermesError::Validation(format!(
            "unknown argument '{field}' for this action"
        )));
    }
    Ok(())
}

fn required_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

/// Trim and validate a `key` argument exactly as it is dispatched to the backend.
///
/// Shared with batch preflight in [`crate::run_steps`] so single actions and
/// batch steps accept and reject exactly the same keys. A chord such as
/// `ctrl-alt-t` or `option+Tab` is accepted when it has one valid non-modifier
/// key token and every other token is a known modifier.
pub(crate) fn required_key(raw: &str) -> HermesResult<&str> {
    let key = raw.trim();
    if key.is_empty() {
        return Err(HermesError::Validation(
            "'key' must be a non-empty string".to_owned(),
        ));
    }
    let combo = parse_key_combo(key).map_err(HermesError::Validation)?;
    if combo.modifiers.is_empty() {
        KeyStroke::parse(key)?;
    } else {
        let combo_key = combo.key.ok_or_else(|| {
            HermesError::Validation("'key' must name a key besides its modifiers".to_owned())
        })?;
        KeyStroke::parse(&normalize_combo_key(&combo_key))?;
    }
    Ok(key)
}

fn input_refusal_error(refusal: InputRefusal) -> HermesError {
    HermesError::Validation(refusal.message)
}

fn optional_button_name(args: &Value) -> HermesResult<Option<String>> {
    match args.get("button") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(button)) if !button.trim().is_empty() => {
            Ok(Some(button.trim().to_owned()))
        }
        Some(_) => Err(HermesError::Validation(
            "'button' must be left, right, or middle".to_owned(),
        )),
    }
}

fn parse_mouse_button(raw: &str) -> HermesResult<MouseButton> {
    match GestureButton::parse(raw) {
        Some(GestureButton::Left) => Ok(MouseButton::Left),
        Some(GestureButton::Right) => Ok(MouseButton::Right),
        Some(GestureButton::Middle) => Ok(MouseButton::Middle),
        None => Err(HermesError::Validation(format!(
            "unknown button '{raw}'; expected left, right, middle."
        ))),
    }
}

fn parse_modifiers(args: &Value) -> HermesResult<Vec<String>> {
    match args.get("modifiers") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| match item {
                Value::String(modifier) if !modifier.trim().is_empty() => {
                    let modifier = modifier.trim();
                    if !is_known_modifier(modifier) {
                        return Err(HermesError::Validation(format!(
                            "unknown modifier '{modifier}'; expected alt, ctrl, shift, cmd, meta, or fn."
                        )));
                    }
                    Ok(modifier.to_owned())
                }
                _ => Err(HermesError::Validation(
                    "'modifiers' must be an array of non-empty strings".to_owned(),
                )),
            })
            .collect(),
        Some(_) => Err(HermesError::Validation(
            "'modifiers' must be an array of non-empty strings".to_owned(),
        )),
    }
}

fn window_state_snapshot_id(state: &Value) -> Option<String> {
    state
        .get("snapshot_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
}

fn capture_window_snapshot(state: &Value) -> Option<CapturedWindowSnapshot> {
    let read = verified_window_state(state)?;
    let rows = read
        .elements
        .into_iter()
        .map(|element| (element.index, element))
        .collect();
    Some(CapturedWindowSnapshot { rows })
}

fn map_coordinate_pair(
    fields: &Map<String, Value>,
    x_key: &str,
    y_key: &str,
) -> HermesResult<Option<(f64, f64)>> {
    match (fields.get(x_key), fields.get(y_key)) {
        (None | Some(Value::Null), None | Some(Value::Null)) => Ok(None),
        (Some(x), Some(y)) => {
            let x = x.as_f64().ok_or_else(|| {
                HermesError::Validation(format!("'{x_key}' must be a finite number"))
            })?;
            let y = y.as_f64().ok_or_else(|| {
                HermesError::Validation(format!("'{y_key}' must be a finite number"))
            })?;
            ensure_finite(x, x_key)?;
            ensure_finite(y, y_key)?;
            Ok(Some((x, y)))
        }
        _ => Err(HermesError::Validation(format!(
            "'{x_key}' and '{y_key}' must be supplied together"
        ))),
    }
}

fn map_coordinate_array(
    fields: &Map<String, Value>,
    key: &str,
) -> HermesResult<Option<(f64, f64)>> {
    let Some(value) = fields.get(key).filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let Some([x, y]) = value.as_array().map(Vec::as_slice) else {
        return Err(HermesError::Validation(format!(
            "'{key}' must be a two-number coordinate pair"
        )));
    };
    let (Some(x), Some(y)) = (x.as_f64(), y.as_f64()) else {
        return Err(HermesError::Validation(format!(
            "'{key}' must be a two-number coordinate pair"
        )));
    };
    ensure_finite(x, key)?;
    ensure_finite(y, key)?;
    Ok(Some((x, y)))
}

fn drag_endpoints(fields: &Map<String, Value>) -> HermesResult<(f64, f64, f64, f64)> {
    let from = match map_coordinate_pair(fields, "from_x", "from_y")? {
        Some(pair) => Some(pair),
        None => map_coordinate_array(fields, "from_coordinate")?,
    };
    let to = match map_coordinate_pair(fields, "to_x", "to_y")? {
        Some(pair) => Some(pair),
        None => map_coordinate_array(fields, "to_coordinate")?,
    };
    let (Some((from_x, from_y)), Some((to_x, to_y))) = (from, to) else {
        return Err(HermesError::Validation(
            "drag requires from_coordinate/to_coordinate or from_x/from_y and to_x/to_y or from_element/to_element."
                .to_owned(),
        ));
    };
    Ok((from_x, from_y, to_x, to_y))
}

fn required_text<'a>(args: &'a Value, key: &str, maximum: usize) -> HermesResult<&'a str> {
    let value = args
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a string")))?;
    required_text_value(value, key, maximum)
}

pub(crate) fn required_text_value<'a>(
    value: &'a str,
    key: &str,
    maximum: usize,
) -> HermesResult<&'a str> {
    if value.is_empty() {
        return Err(HermesError::Validation(format!(
            "'{key}' must not be empty"
        )));
    }
    if value.len() > maximum {
        return Err(HermesError::Validation(format!(
            "'{key}' exceeds {maximum} bytes"
        )));
    }
    Ok(value)
}

fn tab_name(args: &Value) -> HermesResult<String> {
    match args.get("tab") {
        None | Some(Value::Null) => Ok(DEFAULT_TAB.to_owned()),
        Some(Value::String(tab)) if !tab.trim().is_empty() => Ok(tab.trim().to_owned()),
        Some(_) => Err(HermesError::Validation(
            "'tab' must be a non-empty string".to_owned(),
        )),
    }
}

fn optional_bool(args: &Value, key: &str) -> HermesResult<Option<bool>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(HermesError::Validation(format!(
            "'{key}' must be a boolean"
        ))),
    }
}

fn optional_usize(args: &Value, key: &str) -> HermesResult<Option<usize>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(value)) => {
            let value = value.as_u64().ok_or_else(|| {
                HermesError::Validation(format!("'{key}' must be a non-negative integer"))
            })?;
            let value = usize::try_from(value).map_err(|_| {
                HermesError::Validation(format!("'{key}' exceeds this platform's size limit"))
            })?;
            Ok(Some(value))
        }
        Some(_) => Err(HermesError::Validation(format!(
            "'{key}' must be a non-negative integer"
        ))),
    }
}

fn required_f64(args: &Value, key: &str) -> HermesResult<f64> {
    let value = args
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a finite number")))?;
    ensure_finite(value, key)?;
    Ok(value)
}

fn optional_f64(args: &Value, key: &str) -> HermesResult<Option<f64>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(_) => required_f64(args, key).map(Some),
    }
}

fn ensure_finite(value: f64, key: &str) -> HermesResult<()> {
    if value.is_finite() {
        return Ok(());
    }
    Err(HermesError::Validation(format!("'{key}' must be finite")))
}

fn ensure_finite_coordinate(value: f64, key: &str) -> HermesResult<()> {
    ensure_finite(value, key)?;
    if value < 0.0 {
        return Err(HermesError::Validation(format!(
            "'{key}' must be non-negative"
        )));
    }
    Ok(())
}

fn ensure_in_viewport(viewport: Viewport, x: f64, y: f64) -> HermesResult<()> {
    ensure_finite_coordinate(x, "x")?;
    ensure_finite_coordinate(y, "y")?;
    if viewport.contains(x, y) {
        return Ok(());
    }
    Err(HermesError::Validation(format!(
        "coordinates ({x}, {y}) are outside viewport {}x{}",
        viewport.width, viewport.height
    )))
}

fn validate_scroll_deltas(delta_x: f64, delta_y: f64) -> HermesResult<()> {
    ensure_finite(delta_x, "delta_x")?;
    ensure_finite(delta_y, "delta_y")?;
    if delta_x.abs() > MAX_SCROLL_DELTA || delta_y.abs() > MAX_SCROLL_DELTA {
        return Err(HermesError::Validation(format!(
            "scroll deltas must be between -{MAX_SCROLL_DELTA} and {MAX_SCROLL_DELTA}"
        )));
    }
    if delta_x == 0.0 && delta_y == 0.0 {
        return Err(HermesError::Validation(
            "at least one scroll delta must be non-zero".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use hermes_core::{ApprovalConfig, ApprovalMode, HermesHome, SessionId};
    use hermes_security::{ApprovalEngine, PathPolicy};
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{BackgroundProcessRegistry, LocalTerminal, TerminalBackend};
    use tempfile::TempDir;

    use crate::computer_use_controls::{Frame, MAX_CONTROL_LABEL_CHARS};
    use crate::computer_use_followup::{MISSING_OBSERVATION_HINT, NOTHING_DELIVERED_HINT};
    use crate::page_identity_guard::{
        CapturedPage, PAGE_CHANGED_MESSAGE, PageIdentity, TITLE_CHANGED_MESSAGE, WindowAnchor,
    };
    use crate::run_steps::{AllowAllLease, StepAbort};

    #[test]
    fn browser_contract_exposes_every_action() {
        let tool = BrowserTool::new(
            Arc::new(BrowserSessionManager::default()),
            BrowserUrlPolicy::new(),
        );
        assert_eq!(tool.name(), "browser");
        assert_eq!(tool.toolset(), "browser");
        let schema = tool.parameters_schema();
        let actions = schema["properties"]["action"]["enum"].as_array().unwrap();
        assert_eq!(actions.len(), 13);
        assert!(actions.contains(&json!("open")));
        assert!(schema["properties"].get("endpoint").is_none());
        assert_eq!(schema["additionalProperties"], false);
    }

    #[test]
    fn browser_tool_with_cdp_config_keeps_new_backward_compatible() {
        let sessions = Arc::new(BrowserSessionManager::default());
        let lazy = BrowserTool::with_cdp_config(
            Arc::clone(&sessions),
            BrowserUrlPolicy::new(),
            CdpConfig::new("http://127.0.0.1:9222"),
        );
        assert!(
            lazy.cdp_config
                .as_ref()
                .is_some_and(|config| config.endpoint == "http://127.0.0.1:9222")
        );
        let plain = BrowserTool::new(sessions, BrowserUrlPolicy::new());
        assert!(plain.cdp_config.is_none());
        assert_eq!(lazy.name(), plain.name());
    }

    #[test]
    fn bounded_helpers_reject_invalid_coordinates_keys_and_fields() {
        let viewport = Viewport::new(100, 50).unwrap();
        assert!(ensure_in_viewport(viewport, 99.0, 49.0).is_ok());
        assert!(ensure_in_viewport(viewport, 100.0, 0.0).is_err());
        assert!(validate_scroll_deltas(0.0, 0.0).is_err());
        assert!(validate_scroll_deltas(0.0, 120.0).is_ok());
        assert!(KeyStroke::parse("Enter").is_ok());
        assert!(KeyStroke::parse("Ctrl+L").is_err());
        assert!(ensure_fields(&json!({"action": "tabs", "typo": true}), &["action"]).is_err());
    }

    #[test]
    fn redacted_output_is_compact_bounded_and_resists_nesting_amplification() {
        let mut nested = Value::Null;
        for _ in 0..126 {
            nested = Value::Array(vec![nested]);
        }
        let result = redacted_output(
            nested,
            &VaultPreviewRedactor::new(),
            &SecretScope::in_memory(),
        )
        .unwrap();
        assert!(!result.output.contains('\n'));
        // Compact 126-level nested array around `null` is 256 bytes (not ~30+ KiB pretty-printed).
        assert_eq!(result.output.len(), 126 * 2 + 4);

        let oversized = json!({"payload": "x".repeat(DEFAULT_MAX_PAYLOAD_BYTES + 1)});
        let error = redacted_output(
            oversized,
            &VaultPreviewRedactor::new(),
            &SecretScope::in_memory(),
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
    }

    fn test_context(root: &Path, secrets: SecretScope) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: Some("browser-tools-test".to_owned()),
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: PathPolicy::new(root).unwrap(),
            approval: ApprovalEngine::new(ApprovalConfig {
                mode: ApprovalMode::Yolo,
                ..ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(BackgroundProcessRegistry::new(root.to_path_buf())),
            session_id: SessionId::generate(),
            secrets: Arc::new(secrets),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            secret_prompt_run: hermes_skills::SecretPromptRun::default(),
            secret_capture: None,
        }
    }

    /// CDP transport whose every command fails with a fixed diagnostic.
    struct FailingTransport {
        message: String,
    }

    #[async_trait]
    impl CdpTransport for FailingTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Err(HermesError::Protocol(self.message.clone()))
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport serving one fixed DOM string for `Runtime.evaluate`.
    struct StaticDomTransport {
        dom: String,
    }

    #[async_trait]
    impl CdpTransport for StaticDomTransport {
        async fn command(&self, method: &str, _params: Value) -> HermesResult<Value> {
            match method {
                "Runtime.evaluate" => Ok(json!({
                    "result": {"type": "string", "value": self.dom.clone()}
                })),
                _ => Ok(json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport serving a fixed DOM while honoring the in-page
    /// `max_chars + 512` UTF-16 slice cap from the evaluated expression.
    struct SliceCapDomTransport {
        dom: String,
    }

    #[async_trait]
    impl CdpTransport for SliceCapDomTransport {
        async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
            match method {
                "Runtime.evaluate" => {
                    let expression = params
                        .get("expression")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let value = match expression_slice_limit(expression) {
                        Some(limit) => self.dom.chars().take(limit).collect(),
                        None => self.dom.clone(),
                    };
                    Ok(json!({"result": {"type": "string", "value": value}}))
                }
                _ => Ok(json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    fn expression_slice_limit(expression: &str) -> Option<usize> {
        let rest = expression.split_once("h.length>")?.1;
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    }

    /// CDP transport returning one fixed base64 screenshot payload.
    struct ScreenshotTransport {
        data: String,
    }

    #[async_trait]
    impl CdpTransport for ScreenshotTransport {
        async fn command(&self, method: &str, _params: Value) -> HermesResult<Value> {
            match method {
                "Page.captureScreenshot" => Ok(json!({"data": self.data.clone()})),
                _ => Ok(json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport serving one fixed page identity for the drift read.
    struct DriftIdentityTransport {
        title: String,
        url: String,
        load: f64,
    }

    #[async_trait]
    impl CdpTransport for DriftIdentityTransport {
        async fn command(&self, method: &str, _params: Value) -> HermesResult<Value> {
            match method {
                "Runtime.evaluate" => Ok(json!({
                    "result": {"type": "object", "value": {
                        "title": self.title,
                        "url": self.url,
                        "load": self.load,
                    }}
                })),
                _ => Ok(json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport serving one real screenshot and one control projection.
    struct ProductionCaptureTransport {
        data: String,
        controls: Value,
    }

    #[async_trait]
    impl CdpTransport for ProductionCaptureTransport {
        async fn command(&self, method: &str, _params: Value) -> HermesResult<Value> {
            match method {
                "Page.captureScreenshot" => Ok(json!({"data": self.data.clone()})),
                "Runtime.evaluate" => Ok(json!({
                    "result": {"type": "object", "value": self.controls.clone()}
                })),
                _ => Ok(json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport scripting active-element lengths around text insertion.
    struct TypingProbeTransport {
        lengths: std::sync::Mutex<std::collections::VecDeque<Option<u64>>>,
        evaluations: AtomicUsize,
        inserted: std::sync::Mutex<Vec<String>>,
    }

    impl TypingProbeTransport {
        fn new(lengths: impl IntoIterator<Item = Option<u64>>) -> Self {
            Self {
                lengths: std::sync::Mutex::new(lengths.into_iter().collect()),
                evaluations: AtomicUsize::new(0),
                inserted: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl CdpTransport for TypingProbeTransport {
        async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
            match method {
                "Runtime.evaluate" => {
                    self.evaluations.fetch_add(1, Ordering::SeqCst);
                    let length = self.lengths.lock().unwrap().pop_front().flatten();
                    let value = length.map_or(Value::Null, Value::from);
                    Ok(json!({"result": {"type": "object", "value": value}}))
                }
                "Input.insertText" => {
                    let text = params
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    self.inserted.lock().unwrap().push(text);
                    Ok(json!({}))
                }
                _ => Ok(json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport whose every command times out after it may have dispatched.
    struct TimeoutTransport;

    #[async_trait]
    impl CdpTransport for TimeoutTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Err(HermesError::Timeout(
                "input reply deadline elapsed".to_owned(),
            ))
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport counting dispatched commands.
    #[derive(Default)]
    struct CountingTransport {
        commands: AtomicUsize,
    }

    #[async_trait]
    impl CdpTransport for CountingTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            self.commands.fetch_add(1, Ordering::SeqCst);
            Ok(json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport counting best-effort closes.
    #[derive(Default)]
    struct CloseCountingTransport {
        closes: AtomicUsize,
    }

    #[async_trait]
    impl CdpTransport for CloseCountingTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Ok(json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            self.closes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    /// CDP transport which records evaluations and never finishes a screenshot.
    #[derive(Default)]
    struct HangingScreenshotTransport {
        evaluations: std::sync::Mutex<Vec<String>>,
    }

    #[async_trait]
    impl CdpTransport for HangingScreenshotTransport {
        async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
            match method {
                "Runtime.evaluate" => {
                    let expression = params
                        .get("expression")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    self.evaluations.lock().unwrap().push(expression);
                    Ok(json!({"result": {"type": "boolean", "value": true}}))
                }
                "Page.captureScreenshot" => std::future::pending::<HermesResult<Value>>().await,
                _ => Ok(json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// Desktop backend with observable action order and a per-action verdict.
    #[derive(Default)]
    struct SerializingBackend {
        actions: std::sync::Mutex<Vec<String>>,
        last_verdict: std::sync::atomic::AtomicU8,
    }

    #[async_trait]
    impl DesktopBackend for SerializingBackend {
        async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            _click_count: u8,
        ) -> HermesResult<()> {
            Ok(())
        }

        async fn type_text(&self, text: &str) -> HermesResult<()> {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            self.actions.lock().unwrap().push(format!("type:{text}"));
            let verdict = u8::from(text.starts_with('A'));
            self.last_verdict.store(verdict, Ordering::SeqCst);
            Ok(())
        }

        async fn key(&self, _key: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            Ok(String::new())
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Ok(String::new())
        }

        fn take_last_verdict(&self) -> StepVerdict {
            if self.last_verdict.swap(0, Ordering::SeqCst) == 1 {
                StepVerdict::Verified
            } else {
                StepVerdict::Ok
            }
        }
    }

    /// Desktop backend failing every primitive with a fixed diagnostic.
    struct FailingBackend {
        message: String,
    }

    #[async_trait]
    impl DesktopBackend for FailingBackend {
        async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            _click_count: u8,
        ) -> HermesResult<()> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn type_text(&self, _text: &str) -> HermesResult<()> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn key(&self, _key: &str) -> HermesResult<()> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            Err(HermesError::Provider(self.message.clone()))
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Err(HermesError::Provider(self.message.clone()))
        }
    }

    /// Desktop backend returning a fixed screenshot payload.
    struct FixedScreenshotBackend {
        data: String,
    }

    #[async_trait]
    impl DesktopBackend for FixedScreenshotBackend {
        async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            _click_count: u8,
        ) -> HermesResult<()> {
            Ok(())
        }

        async fn type_text(&self, _text: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn key(&self, _key: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            Ok(self.data.clone())
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Ok(self.data.clone())
        }
    }

    /// Desktop backend exposing a control list, capture size and delivery count.
    struct ControlsBackend {
        frame: String,
        controls: Vec<Control>,
        size: CaptureSize,
        delivered_chars: Option<usize>,
    }

    impl ControlsBackend {
        fn new(frame: &str, controls: Vec<Control>, size: CaptureSize) -> Self {
            Self {
                frame: frame.to_owned(),
                controls,
                size,
                delivered_chars: None,
            }
        }
    }

    #[async_trait]
    impl DesktopBackend for ControlsBackend {
        async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            _click_count: u8,
        ) -> HermesResult<()> {
            Ok(())
        }

        async fn type_text(&self, _text: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn type_text_delivery(&self, text: &str) -> HermesResult<TextDelivery> {
            let requested = text.chars().count();
            Ok(TextDelivery::new(
                self.delivered_chars.unwrap_or(requested),
                requested,
            ))
        }

        async fn key(&self, _key: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            Ok(self.frame.clone())
        }

        async fn capture_controls(&self, _full_page: bool) -> HermesResult<CapturedControls> {
            Ok(CapturedControls {
                controls: self.controls.clone(),
                size: self.size,
            })
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Ok(self.frame.clone())
        }
    }

    fn control_row_for_tests(index: u32, label: &str, frame: Option<Frame>) -> Control {
        Control {
            index,
            role: "button".to_owned(),
            label: label.to_owned(),
            frame,
            enabled: true,
        }
    }

    fn dense_controls_for_tests(rows: usize, extra: &str) -> Vec<Control> {
        let mut labels = vec![format!("{}{extra}", "A".repeat(60)), "A".repeat(60)];
        labels.extend((3..=rows).map(|row| format!("choice {row}")));
        labels
            .into_iter()
            .enumerate()
            .map(|(offset, label)| {
                let row = i64::try_from(offset).unwrap() + 1;
                control_row_for_tests(
                    u32::try_from(offset + 1).unwrap(),
                    &label,
                    Some(Frame::new(1, row, 9, 9)),
                )
            })
            .collect()
    }

    /// One complete 1x1 PNG payload used as a captured frame.
    const PNG_FRAME_A: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mP4z8AAAAMBAQD3A0FDAAAAAElFTkSuQmCC";
    /// A second, different complete 1x1 PNG payload.
    const PNG_FRAME_B: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mNgYPgPAAEDAQA2dBFAAAAAAElFTkSuQmCC";

    /// Desktop backend with a replaceable screenshot and scripted input verdicts.
    struct ScriptedBackend {
        frame: std::sync::Mutex<String>,
        verdicts: std::sync::Mutex<std::collections::VecDeque<StepVerdict>>,
    }

    impl ScriptedBackend {
        fn new(frame: &str, verdicts: impl IntoIterator<Item = StepVerdict>) -> Self {
            Self {
                frame: std::sync::Mutex::new(frame.to_owned()),
                verdicts: std::sync::Mutex::new(verdicts.into_iter().collect()),
            }
        }

        fn set_frame(&self, frame: &str) {
            let mut current = match self.frame.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            *current = frame.to_owned();
        }

        fn current_frame(&self) -> String {
            match self.frame.lock() {
                Ok(guard) => guard.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            }
        }
    }

    #[async_trait]
    impl DesktopBackend for ScriptedBackend {
        async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            _click_count: u8,
        ) -> HermesResult<()> {
            Ok(())
        }

        async fn type_text(&self, _text: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn key(&self, _key: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            Ok(self.current_frame())
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Ok(self.current_frame())
        }

        fn take_last_verdict(&self) -> StepVerdict {
            let mut verdicts = match self.verdicts.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            verdicts.pop_front().unwrap_or(StepVerdict::Ok)
        }
    }

    /// Follow-up capture a [`FollowUpBackend`] hands back.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Capture {
        /// A complete frame.
        Frame(&'static str),
        /// No pixels at all.
        Empty,
        /// A failure carrying detail that must stay out of a result.
        Fails,
    }

    impl Default for Capture {
        fn default() -> Self {
            Self::Frame(PNG_FRAME_A)
        }
    }

    /// Desktop backend with a scripted follow-up capture and input verdicts.
    #[derive(Default)]
    struct FollowUpBackend {
        inputs: AtomicUsize,
        captures: AtomicUsize,
        verdicts: std::sync::Mutex<std::collections::VecDeque<StepVerdict>>,
        capture: std::sync::Mutex<Capture>,
        delivered_chars: std::sync::Mutex<Option<usize>>,
    }

    impl FollowUpBackend {
        fn set_capture(&self, capture: Capture) {
            *self.capture.lock().unwrap() = capture;
        }

        fn set_delivered_chars(&self, delivered_chars: Option<usize>) {
            *self.delivered_chars.lock().unwrap() = delivered_chars;
        }

        fn inputs(&self) -> usize {
            self.inputs.load(Ordering::SeqCst)
        }

        fn captures(&self) -> usize {
            self.captures.load(Ordering::SeqCst)
        }

        fn queue_verdicts(&self, verdicts: impl IntoIterator<Item = StepVerdict>) {
            self.verdicts.lock().unwrap().extend(verdicts);
        }
    }

    #[async_trait]
    impl DesktopBackend for FollowUpBackend {
        async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
            self.inputs.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            _click_count: u8,
        ) -> HermesResult<()> {
            self.inputs.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn type_text(&self, _text: &str) -> HermesResult<()> {
            self.inputs.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn type_text_delivery(&self, text: &str) -> HermesResult<TextDelivery> {
            self.type_text(text).await?;
            let requested = text.chars().count();
            let delivered = self.delivered_chars.lock().unwrap().unwrap_or(requested);
            Ok(TextDelivery::new(delivered, requested))
        }

        async fn key(&self, _key: &str) -> HermesResult<()> {
            self.inputs.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
            self.inputs.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            self.captures.fetch_add(1, Ordering::SeqCst);
            let capture = *self.capture.lock().unwrap();
            match capture {
                Capture::Frame(frame) => Ok(frame.to_owned()),
                Capture::Empty => Ok(String::new()),
                Capture::Fails => Err(HermesError::Provider(
                    "capture failed for driver-secret-7788 at a private window".to_owned(),
                )),
            }
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Ok(String::new())
        }

        fn take_last_verdict(&self) -> StepVerdict {
            self.verdicts
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(StepVerdict::Ok)
        }
    }

    /// Backend whose drift reads a test drives by hand, standing in for a
    /// window-bound backend the production guard binds batches to.
    #[derive(Default)]
    struct DriftBackend {
        inputs: AtomicUsize,
        observation: std::sync::Mutex<DriftObservation>,
        /// Observation every live read reports once the first input was
        /// dispatched, standing in for drift that occurs mid-batch.
        after_first_input: std::sync::Mutex<Option<DriftObservation>>,
        /// Screenshot payload override; a test sets it to an oversized
        /// payload to drive the rejection path.
        frame: std::sync::Mutex<Option<String>>,
    }

    impl DriftBackend {
        fn inputs(&self) -> usize {
            self.inputs.load(Ordering::SeqCst)
        }

        /// Queue the observation every live read reports after the first
        /// input was dispatched.
        fn drift_after_first_input(&self, observation: DriftObservation) {
            *self.after_first_input.lock().unwrap() = Some(observation);
        }

        /// Serve an oversized screenshot payload from the next capture on.
        fn set_oversized_frame(&self) {
            *self.frame.lock().unwrap() = Some("A".repeat(MAX_SCREENSHOT_BASE64_BYTES + 4));
        }

        /// Count one dispatched input and apply any queued mid-batch drift.
        fn note_input(&self) {
            self.inputs.fetch_add(1, Ordering::SeqCst);
            if let Some(drifted) = self.after_first_input.lock().unwrap().take() {
                *self.observation.lock().unwrap() = drifted;
            }
        }
    }

    #[async_trait]
    impl DesktopBackend for DriftBackend {
        async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
            self.note_input();
            Ok(())
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            _click_count: u8,
        ) -> HermesResult<()> {
            self.note_input();
            Ok(())
        }

        async fn type_text(&self, _text: &str) -> HermesResult<()> {
            self.note_input();
            Ok(())
        }

        async fn key(&self, _key: &str) -> HermesResult<()> {
            self.note_input();
            Ok(())
        }

        async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
            self.note_input();
            Ok(())
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            let frame = self.frame.lock().unwrap().clone();
            Ok(frame.unwrap_or_else(|| PNG_FRAME_A.to_owned()))
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Ok(PNG_FRAME_A.to_owned())
        }

        async fn observe_drift(&self) -> DriftObservation {
            self.observation.lock().unwrap().clone()
        }
    }

    /// Desktop backend whose input fails after the driver may have run it.
    struct LostReplyThenFailure;

    #[async_trait]
    impl DesktopBackend for LostReplyThenFailure {
        async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
            Err(HermesError::Provider(
                "cua-driver transport failed for driver-secret-4321; reconnect also failed"
                    .to_owned(),
            ))
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            _click_count: u8,
        ) -> HermesResult<()> {
            Ok(())
        }

        async fn type_text(&self, _text: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn key(&self, _key: &str) -> HermesResult<()> {
            Ok(())
        }

        async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
            Ok(())
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            Ok(PNG_FRAME_A.to_owned())
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Ok(PNG_FRAME_A.to_owned())
        }

        fn take_last_verdict(&self) -> StepVerdict {
            StepVerdict::Uncertain
        }
    }

    #[tokio::test]
    async fn browser_tool_errors_redact_scope_secrets_and_url_credentials() {
        let directory = TempDir::new().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("TOOL_SECRET", "browser-secret-9911").unwrap();
        let ctx = test_context(directory.path(), secrets);
        let transport = Arc::new(FailingTransport {
            message: "CDP transport failed for https://user:leaky-pw@example.test/docs?state=opaquestring1 with scope value browser-secret-9911 embedded".to_owned(),
        });
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(ctx.session_id.as_str(), "main", transport)
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());

        let error = tool
            .execute(json!({"action": "evaluate", "expression": "1"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        let rendered = error.to_string();
        assert!(!rendered.contains("browser-secret-9911"), "{rendered}");
        assert!(!rendered.contains("leaky-pw"), "{rendered}");
        assert!(!rendered.contains("opaquestring1"), "{rendered}");
        assert!(!rendered.contains("user:"), "{rendered}");
        assert!(rendered.contains("https://example.test"), "{rendered}");
    }

    #[tokio::test]
    async fn computer_use_tool_errors_redact_scope_secrets_and_url_credentials() {
        let directory = TempDir::new().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("DESKTOP_SECRET", "desktop-secret-4422")
            .unwrap();
        let ctx = test_context(directory.path(), secrets);
        let tool = ComputerUseTool::new(
            Arc::new(FailingBackend {
                message: "desktop driver failed at https://user:desktop-pw@driver.example.test/v1?session=opaquevalue99 while desktop-secret-4422 was live".to_owned(),
            }),
            Viewport::new(640, 480).unwrap(),
        );

        let error = tool
            .execute(json!({"action": "mouse_move", "x": 10.0, "y": 20.0}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(!rendered.contains("desktop-secret-4422"), "{rendered}");
        assert!(!rendered.contains("desktop-pw"), "{rendered}");
        assert!(!rendered.contains("opaquevalue99"), "{rendered}");
        assert!(!rendered.contains("user:"), "{rendered}");
        assert!(
            rendered.contains("https://driver.example.test"),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn browser_snapshot_bounds_raw_reads_and_keeps_straddling_redaction() {
        let directory = TempDir::new().unwrap();

        // A raw DOM above the pre-redaction cap fails closed before any
        // redaction scan or truncation clone can run.
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(
                ctx.session_id.as_str(),
                "main",
                Arc::new(StaticDomTransport {
                    dom: "x".repeat(raw_dom_snapshot_bytes(1) + 1),
                }),
            )
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());
        let error = tool
            .execute(json!({"action": "snapshot", "max_chars": 1}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        assert!(error.to_string().contains("pre-redaction cap"), "{error}");

        // A secret straddling `max_chars` still redacts in full before the
        // output is truncated.
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("STRADDLE_SECRET", "straddle-secret-777")
            .unwrap();
        let ctx = test_context(directory.path(), secrets);
        let dom = format!("{}straddle-secret-777{}", "a".repeat(40), "b".repeat(40));
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(
                ctx.session_id.as_str(),
                "main",
                Arc::new(StaticDomTransport { dom }),
            )
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());

        let snapshot = tool
            .execute(json!({"action": "snapshot", "max_chars": 45}), &ctx)
            .await
            .unwrap();
        let html = snapshot.metadata["html"].as_str().unwrap();
        assert!(html.chars().count() <= 45, "{html}");
        assert!(!html.contains("straddle"), "{html}");
        assert!(!html.contains("secret-777"), "{html}");
        assert_eq!(snapshot.metadata["truncated"], true);

        let full = tool
            .execute(json!({"action": "snapshot", "max_chars": 120}), &ctx)
            .await
            .unwrap();
        assert_eq!(full.metadata["truncated"], false);
        assert_eq!(
            full.metadata["html"].as_str().unwrap(),
            format!("{}[REDACTED]{}", "a".repeat(40), "b".repeat(40))
        );
    }

    #[tokio::test]
    async fn oversized_screenshots_fail_closed_before_json_redaction() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let oversized = "A".repeat(MAX_SCREENSHOT_BASE64_BYTES + 4);

        // Browser screenshots are refused before the payload is cloned into
        // the output JSON or scanned by the redactor.
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(
                ctx.session_id.as_str(),
                "main",
                Arc::new(ScreenshotTransport {
                    data: oversized.clone(),
                }),
            )
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());
        let error = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        assert!(
            error.to_string().contains("screenshot base64 payload"),
            "{error}"
        );

        // Computer-use screenshots and annotated previews fail the same way.
        let tool = ComputerUseTool::new(
            Arc::new(FixedScreenshotBackend {
                data: oversized.clone(),
            }),
            Viewport::default(),
        );
        for args in [
            json!({"action": "screenshot"}),
            json!({"action": "annotate_preview", "annotation": "preview"}),
        ] {
            let error = tool.execute(args, &ctx).await.unwrap_err();
            assert!(matches!(error, HermesError::Protocol(_)), "{error}");
            assert!(
                error.to_string().contains("screenshot base64 payload"),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn native_screenshot_embeds_retained_copy_and_replay_hint() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(
                ctx.session_id.as_str(),
                "main",
                Arc::new(ScreenshotTransport {
                    data: PNG_FRAME_A.to_owned(),
                }),
            )
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private())
            .with_native_tool_images(true);
        let result = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert!(!result.output.contains(PNG_FRAME_A));
        assert!(result.output.contains("[Image attached at: "));
        assert!(result.output.contains("[screenshot]"));
        assert_eq!(result.metadata["image_base64"], PNG_FRAME_A);
        let native = result.native_image().expect("native screenshot transport");
        assert_eq!(native.image().media_type, "image/png");
        assert!(native.hint().contains("native-inputs"));
    }

    #[tokio::test]
    async fn a_refused_route_keeps_the_bounded_screenshot_payload() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(
                ctx.session_id.as_str(),
                "main",
                Arc::new(ScreenshotTransport {
                    data: PNG_FRAME_A.to_owned(),
                }),
            )
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private())
            .with_native_tool_images(true)
            .with_tool_images_refused(true);
        let result = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert!(result.native_image().is_none());
        assert!(result.output.contains(PNG_FRAME_A));
        assert!(!result.output.contains("[Image attached at: "));
    }

    #[tokio::test]
    async fn stale_element_refusal_forces_a_fresh_capture_and_screenshot_delivery() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(ScriptedBackend::new(PNG_FRAME_A, []));
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        tool.record_capture(true, &ctx).await;
        let ticket = match tool.screenshots.observe(
            ctx.session_id.as_str(),
            FrameKey::new(PNG_FRAME_A, "viewport"),
        ) {
            ScreenshotDelivery::Deliver(ticket) => ticket,
            ScreenshotDelivery::Omit { .. } => panic!("the initial frame must be delivered"),
        };
        assert!(tool.screenshots.commit(&ticket));
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 1);

        let refused = tool.invalidate_recapture_result(
            ToolResult {
                output: "stale element".to_owned(),
                is_error: false,
                metadata: json!({
                    "code": "stale_element_token",
                    "effect": "none",
                    "element_index": 7
                }),
            },
            &ctx,
        );

        assert!(refused.is_error);
        assert_eq!(
            refused.metadata["code"],
            hermes_tools::computer_use::STALE_ELEMENT_CODE
        );
        assert_eq!(refused.metadata["recapture_required"], true);
        assert_eq!(refused.metadata["element_index"], 7);
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 0);
        assert!(
            tool.capture_guards
                .lock()
                .unwrap()
                .input_state(ctx.session_id.as_str())
                .0
                .is_none(),
            "the refused element's old capture must not vouch for another input"
        );
        assert!(
            matches!(
                tool.screenshots.observe(
                    ctx.session_id.as_str(),
                    FrameKey::new(PNG_FRAME_A, "viewport")
                ),
                ScreenshotDelivery::Deliver(_)
            ),
            "even identical pixels must reach the model after invalidation"
        );
    }

    #[tokio::test]
    async fn batch_stale_element_result_invalidates_capture_before_the_step_fails() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(ScriptedBackend::new(PNG_FRAME_A, []));
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        tool.record_capture(true, &ctx).await;
        let ticket = match tool.screenshots.observe(
            ctx.session_id.as_str(),
            FrameKey::new(PNG_FRAME_A, "viewport"),
        ) {
            ScreenshotDelivery::Deliver(ticket) => ticket,
            ScreenshotDelivery::Omit { .. } => panic!("the initial frame must be delivered"),
        };
        assert!(tool.screenshots.commit(&ticket));
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 1);
        let dispatcher = ComputerUseStepDispatcher {
            tool: &tool,
            ctx: &ctx,
        };

        let error = dispatcher
            .outcome_from_result(ToolResult {
                output: "stale element".to_owned(),
                is_error: false,
                metadata: json!({
                    "code": "stale_element_token",
                    "effect": "none",
                    "element_index": 7
                }),
            })
            .unwrap_err();

        assert!(matches!(error, StepErrorKind::Backend));
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 0);
        assert!(
            tool.capture_guards
                .lock()
                .unwrap()
                .input_state(ctx.session_id.as_str())
                .0
                .is_none()
        );
    }

    #[tokio::test]
    async fn computer_use_screenshot_dedup_counts_a_frame_seen_only_after_delivery() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(ScriptedBackend::new(PNG_FRAME_A, []));
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );

        // The first capture hands the pixels back with a pending ticket. It is
        // not recorded as seen until the runner confirms model delivery.
        let first = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert_eq!(first.metadata["image_base64"], PNG_FRAME_A);
        assert_eq!(first.metadata[SCREENSHOT_DELIVERY_PENDING_FIELD], true);
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 0);
        let first_ticket = first.metadata[SCREENSHOT_DELIVERY_TICKET_FIELD]
            .as_str()
            .unwrap()
            .to_owned();

        // An unconfirmed capture must never suppress the next identical one.
        let second = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert_eq!(second.metadata["image_base64"], PNG_FRAME_A);
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 0);
        let second_ticket = second.metadata[SCREENSHOT_DELIVERY_TICKET_FIELD]
            .as_str()
            .unwrap()
            .to_owned();
        assert_ne!(first_ticket, second_ticket);
        assert!(
            !tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &first_ticket),
            "the newer unconfirmed capture supersedes the older ticket"
        );
        assert!(tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &second_ticket));
        assert!(!tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &second_ticket));
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 1);

        // The next two identical captures omit the image and never promise the
        // earlier screenshot is still in the request.
        for _ in 0..2 {
            let omitted = tool
                .execute(json!({"action": "screenshot"}), &ctx)
                .await
                .unwrap();
            assert_eq!(omitted.metadata["screen_unchanged"], true);
            assert_eq!(omitted.metadata.get("image_base64"), None);
            assert_eq!(omitted.metadata["note"], SCREEN_UNCHANGED_NOTE);
            assert_eq!(omitted.metadata.get(SCREENSHOT_DELIVERY_TICKET_FIELD), None);
            let note = omitted.metadata["note"].as_str().unwrap();
            assert!(!note.contains("still shows"), "{note}");
            assert!(note.is_ascii(), "{note}");
        }

        // The omission cap re-delivers the pixels even though nothing changed.
        let redelivered = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert_eq!(redelivered.metadata["image_base64"], PNG_FRAME_A);
        let redelivered_ticket = redelivered.metadata[SCREENSHOT_DELIVERY_TICKET_FIELD]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &redelivered_ticket));

        // A different target is its own frame.
        let page = tool
            .execute(json!({"action": "screenshot", "full_page": true}), &ctx)
            .await
            .unwrap();
        assert_eq!(page.metadata["image_base64"], PNG_FRAME_A);
        let page_ticket = page.metadata[SCREENSHOT_DELIVERY_TICKET_FIELD]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &page_ticket));

        // New pixels are delivered, and a request-level strip forgets the
        // confirmed record so the same pixels come back after it.
        backend.set_frame(PNG_FRAME_B);
        let changed = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert_eq!(changed.metadata["image_base64"], PNG_FRAME_B);
        let changed_ticket = changed.metadata[SCREENSHOT_DELIVERY_TICKET_FIELD]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &changed_ticket));
        assert!(tool.forget_delivered_screenshots(ctx.session_id.as_str()));
        assert!(!tool.forget_delivered_screenshots(ctx.session_id.as_str()));

        // A pending ticket invalidated by a strip can never confirm later.
        let after_strip = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert_eq!(after_strip.metadata["image_base64"], PNG_FRAME_B);
        let after_strip_ticket = after_strip.metadata[SCREENSHOT_DELIVERY_TICKET_FIELD]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(tool.forget_delivered_screenshots(ctx.session_id.as_str()));
        assert!(!tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &after_strip_ticket));
        let after_strip_again = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert_eq!(after_strip_again.metadata["image_base64"], PNG_FRAME_B);

        // Another session never inherits this session's record.
        let other = test_context(directory.path(), SecretScope::in_memory());
        let other_frame = tool
            .execute(json!({"action": "screenshot"}), &other)
            .await
            .unwrap();
        assert!(other_frame.metadata.get("image_base64").is_some());
    }

    #[tokio::test]
    async fn computer_use_delivery_confirmation_reaches_the_ledger_through_the_tool_trait() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(ScriptedBackend::new(PNG_FRAME_A, []));
        let tool: Arc<dyn Tool> = Arc::new(ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        ));

        // The capture delivers the pixels with a pending ticket, exactly as
        // the production engine sees the tool result.
        let captured = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert_eq!(captured.metadata["image_base64"], PNG_FRAME_A);
        assert_eq!(captured.metadata[SCREENSHOT_DELIVERY_PENDING_FIELD], true);
        let ticket = captured.metadata[SCREENSHOT_DELIVERY_TICKET_FIELD]
            .as_str()
            .unwrap()
            .to_owned();

        // The runner confirms through the shared tool trait - the same path
        // hermes-agent drives once a provider request carried the screenshot -
        // and the one-shot confirmation records the delivery exactly once.
        assert!(tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &ticket));
        assert!(
            !tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &ticket),
            "confirmation through the trait is one-shot"
        );

        // The confirmed frame now hits the dedup omission path: the next
        // identical capture answers with the note, not a second image.
        let omitted = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert_eq!(omitted.metadata["screen_unchanged"], true);
        assert_eq!(omitted.metadata.get("image_base64"), None);
        assert_eq!(omitted.metadata.get(SCREENSHOT_DELIVERY_TICKET_FIELD), None);
    }

    fn follow_up_tool(backend: &Arc<FollowUpBackend>) -> ComputerUseTool {
        ComputerUseTool::new(
            Arc::clone(backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        )
    }

    fn delivery_ticket(result: &ToolResult) -> String {
        result.metadata[SCREENSHOT_DELIVERY_TICKET_FIELD]
            .as_str()
            .unwrap()
            .to_owned()
    }

    #[tokio::test]
    async fn a_follow_up_capture_is_reported_next_to_the_delivery_facts() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        let tool = follow_up_tool(&backend);
        let click = json!({"action": "left_click", "x": 4, "y": 5, "capture_after": true});

        // An input that did not ask for a capture never takes one.
        let plain = tool
            .execute(json!({"action": "left_click", "x": 4, "y": 5}), &ctx)
            .await
            .unwrap();
        assert!(!plain.is_error);
        assert_eq!(plain.metadata["action"], "left_click");
        assert_eq!(backend.inputs(), 1);
        assert_eq!(backend.captures(), 0);

        // One capture is taken after the input, and its frame rides along with
        // a delivery ticket the caller confirms once the model receives it.
        let seen = tool.execute(click.clone(), &ctx).await.unwrap();
        assert!(!seen.is_error);
        assert_eq!(seen.metadata["action"], "left_click");
        assert_eq!(seen.metadata["x"], 4.0);
        assert_eq!(seen.metadata["y"], 5.0);
        assert_eq!(seen.metadata["image_base64"], PNG_FRAME_A);
        assert_eq!(seen.metadata["mime_type"], "image/png");
        assert_eq!(seen.metadata[SCREENSHOT_DELIVERY_PENDING_FIELD], true);
        assert_eq!(backend.inputs(), 2);
        assert_eq!(backend.captures(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&seen.output).unwrap(),
            seen.metadata
        );
        let ticket = delivery_ticket(&seen);
        assert!(tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &ticket));

        // A frame this session was already shown is evidence as well: the
        // delivery facts stay, the unchanged screen is named and no image is
        // sent again.
        let unchanged = tool.execute(click, &ctx).await.unwrap();
        assert!(!unchanged.is_error);
        assert_eq!(unchanged.metadata["action"], "left_click");
        assert_eq!(unchanged.metadata["x"], 4.0);
        assert_eq!(unchanged.metadata["screen_unchanged"], true);
        assert_eq!(unchanged.metadata["note"], SCREEN_UNCHANGED_NOTE);
        assert_eq!(unchanged.metadata.get("image_base64"), None);
        assert_eq!(unchanged.metadata.get("observation_error"), None);
        assert_eq!(
            serde_json::from_str::<Value>(&unchanged.output).unwrap(),
            unchanged.metadata
        );
        assert_eq!(backend.inputs(), 3);
        assert_eq!(backend.captures(), 2);
    }

    #[tokio::test]
    async fn a_missing_follow_up_capture_is_reported_without_its_detail() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        let tool = follow_up_tool(&backend);
        let click = json!({"action": "left_click", "x": 4, "y": 5, "capture_after": true});

        // The capture failed after the input was delivered. The result is not
        // an error, keeps every delivery fact and names only the category of
        // the failure, never its detail.
        backend.set_capture(Capture::Fails);
        let failed = tool.execute(click.clone(), &ctx).await.unwrap();
        assert!(!failed.is_error);
        assert_eq!(failed.metadata["action"], "left_click");
        assert_eq!(failed.metadata["x"], 4.0);
        assert_eq!(failed.metadata["button"], "left");
        assert_eq!(
            failed.metadata["observation_error"],
            "Follow-up capture failed (Provider)"
        );
        assert_eq!(failed.metadata["hint"], MISSING_OBSERVATION_HINT);
        assert_eq!(failed.metadata.get("image_base64"), None);
        assert!(
            !failed.output.contains("driver-secret-7788"),
            "{}",
            failed.output
        );
        assert!(
            !failed.output.contains("private window"),
            "{}",
            failed.output
        );
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 0);

        // The capture came back with nothing to look at.
        backend.set_capture(Capture::Empty);
        let empty = tool.execute(click, &ctx).await.unwrap();
        assert!(!empty.is_error);
        assert_eq!(empty.metadata["action"], "left_click");
        assert_eq!(
            empty.metadata["observation_error"],
            "Follow-up capture showed no image or controls"
        );
        assert_eq!(empty.metadata["hint"], MISSING_OBSERVATION_HINT);
        assert_eq!(empty.metadata.get("screen_unchanged"), None);
        assert_eq!(empty.metadata.get("image_base64"), None);
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 0);
        assert_eq!(backend.inputs(), 2);
        assert_eq!(backend.captures(), 2);
    }

    #[tokio::test]
    async fn a_missing_follow_up_keeps_a_stopped_batch_outcome() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        // The batch drains one verdict before its first step.
        backend.queue_verdicts([StepVerdict::SuspectedNoop, StepVerdict::SuspectedNoop]);
        backend.set_capture(Capture::Fails);
        let tool = follow_up_tool(&backend);

        // The input was delivered but did not land, and its capture failed.
        // The batch still reports where it stopped and why the step stopped it.
        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [{"action": "left_click", "x": 4, "y": 5}],
                    "capture_after": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.is_error);
        assert_eq!(result.metadata["completed"], 0);
        assert_eq!(result.metadata["failed_step"], 1);
        assert_eq!(result.metadata["verdict"], "suspected_noop");
        assert_eq!(result.metadata["steps"][0]["verdict"], "suspected_noop");
        assert_eq!(
            result.metadata["observation_error"],
            "Follow-up capture failed (Provider)"
        );
        assert_eq!(result.metadata["hint"], MISSING_OBSERVATION_HINT);
        assert!(
            !result.output.contains("driver-secret-7788"),
            "{}",
            result.output
        );
        assert_eq!(backend.inputs(), 1);
        assert_eq!(backend.captures(), 1);
    }

    #[tokio::test]
    async fn a_batch_takes_its_capture_after_the_last_delivered_step() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        let tool = follow_up_tool(&backend);
        let batch = json!({
            "action": "run_steps",
            "steps": [{"action": "left_click", "x": 4, "y": 5}, {"action": "key", "key": "Enter"}],
            "capture_after": true
        });

        // Both inputs were delivered, and one capture reports the final screen.
        let seen = tool.execute(batch.clone(), &ctx).await.unwrap();
        assert!(!seen.is_error);
        assert_eq!(seen.metadata["completed"], 2);
        assert_eq!(seen.metadata["image_base64"], PNG_FRAME_A);
        assert_eq!(backend.inputs(), 2);
        assert_eq!(backend.captures(), 1);
        assert!(
            tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &delivery_ticket(&seen))
        );

        // A step that did not land ends the batch at its last step. That input
        // was delivered, so its capture is taken: the screen repeats the frame
        // this session was shown, which is reported instead of the pixels.
        backend.queue_verdicts([StepVerdict::Ok, StepVerdict::Ok, StepVerdict::SuspectedNoop]);
        let stopped = tool.execute(batch, &ctx).await.unwrap();
        assert!(stopped.is_error);
        assert_eq!(stopped.metadata["completed"], 1);
        assert_eq!(stopped.metadata["failed_step"], 2);
        assert_eq!(stopped.metadata["verdict"], "suspected_noop");
        assert_eq!(stopped.metadata["screen_unchanged"], true);
        assert_eq!(stopped.metadata.get("image_base64"), None);
        assert_eq!(backend.captures(), 2);
        assert_eq!(backend.inputs(), 4);
    }

    fn drift_observation(anchor: WindowAnchor, page: CapturedPage) -> DriftObservation {
        DriftObservation {
            listed: Some(anchor.clone()),
            frame_title: anchor.title.clone(),
            relisted: Some(anchor),
            page,
        }
    }

    #[tokio::test]
    async fn the_wired_batch_path_stops_input_on_title_drift() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(DriftBackend::default());
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        let stable = WindowAnchor::new(7, 8, "Browser", "Draft");
        *backend.observation.lock().unwrap() = drift_observation(stable, CapturedPage::Unknown);

        // The capture records the window every later batch is bound to.
        tool.execute(json!({"action": "screenshot", "full_page": false}), &ctx)
            .await
            .unwrap();
        // The batch matches its capture, so its input is delivered.
        let delivered = tool
            .execute(
                json!({"action": "run_steps", "steps": [{"action": "key", "key": "Enter"}]}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!delivered.is_error);
        assert_eq!(backend.inputs(), 1);

        // The same window renames itself before the next batch, so the wired
        // path stops the batch before its first input and reports the
        // stale-capture code.
        *backend.observation.lock().unwrap() = drift_observation(
            WindowAnchor::new(7, 8, "Browser", "Draft - renamed"),
            CapturedPage::Unknown,
        );
        let stopped = tool
            .execute(
                json!({"action": "run_steps", "steps": [{"action": "key", "key": "Enter"}]}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(stopped.is_error);
        assert_eq!(stopped.metadata["error"], TITLE_CHANGED_MESSAGE);
        assert_eq!(stopped.metadata["error_kind"], "stale_capture");
        assert_eq!(stopped.metadata["code"], "stale_capture");
        assert_eq!(stopped.metadata["failed_step"], 1);
        assert_eq!(backend.inputs(), 1);
    }

    #[tokio::test]
    async fn the_wired_batch_path_stops_input_on_page_drift() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(DriftBackend::default());
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        let page = |document: &str| {
            CapturedPage::Loaded(PageIdentity::new(
                "1:42",
                "/org/a11y/atspi/accessible/frame",
                vec![document.to_owned()],
            ))
        };
        *backend.observation.lock().unwrap() =
            drift_observation(WindowAnchor::new(7, 8, "Browser", "Draft"), page("/doc/1"));

        // The capture records the loaded page the batch is bound to.
        tool.execute(json!({"action": "screenshot", "full_page": false}), &ctx)
            .await
            .unwrap();

        // The tab navigated to another document: same window, another page.
        // The wired path stops the batch before any input is sent.
        *backend.observation.lock().unwrap() =
            drift_observation(WindowAnchor::new(7, 8, "Browser", "Draft"), page("/doc/2"));
        let stopped = tool
            .execute(
                json!({"action": "run_steps", "steps": [{"action": "key", "key": "Enter"}]}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(stopped.is_error);
        assert_eq!(stopped.metadata["error"], PAGE_CHANGED_MESSAGE);
        assert_eq!(stopped.metadata["error_kind"], "stale_capture");
        assert_eq!(stopped.metadata["code"], "stale_capture");
        assert_eq!(stopped.metadata["failed_step"], 1);
        assert_eq!(backend.inputs(), 0);
    }

    #[tokio::test]
    async fn single_inputs_stop_on_page_drift_before_any_dispatch() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(DriftBackend::default());
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        let page = |document: &str| {
            CapturedPage::Loaded(PageIdentity::new(
                "1:42",
                "/org/a11y/atspi/accessible/frame",
                vec![document.to_owned()],
            ))
        };
        let anchor = WindowAnchor::new(7, 8, "Browser", "Draft");
        *backend.observation.lock().unwrap() = drift_observation(anchor.clone(), page("/doc/1"));
        tool.execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        *backend.observation.lock().unwrap() = drift_observation(anchor, page("/doc/2"));

        for args in [
            json!({"action": "click", "x": 1, "y": 2}),
            json!({"action": "type", "text": "changed"}),
            json!({"action": "key", "key": "Enter"}),
        ] {
            let stopped = tool.execute(args, &ctx).await.unwrap();
            assert!(stopped.is_error);
            assert_eq!(stopped.metadata["error"], PAGE_CHANGED_MESSAGE);
            assert_eq!(stopped.metadata["error_kind"], "stale_capture");
            assert_eq!(stopped.metadata["code"], "stale_capture");
        }
        assert_eq!(backend.inputs(), 0);
    }

    #[tokio::test]
    async fn identity_read_failures_stop_single_input_before_dispatch() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(DriftBackend::default());
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        let anchor = WindowAnchor::new(7, 8, "Browser", "Draft");
        let loaded = CapturedPage::Loaded(PageIdentity::new(
            "1:42",
            "/org/a11y/atspi/accessible/frame",
            vec!["/doc/1".to_owned()],
        ));
        *backend.observation.lock().unwrap() = drift_observation(anchor.clone(), loaded.clone());
        tool.execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();

        *backend.observation.lock().unwrap() = DriftObservation::read_error();
        let live_failure = tool
            .execute(json!({"action": "click", "x": 1, "y": 2}), &ctx)
            .await
            .unwrap();
        assert!(live_failure.is_error);
        assert_eq!(live_failure.metadata["code"], "stale_capture");
        assert_eq!(backend.inputs(), 0);

        tool.execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        *backend.observation.lock().unwrap() = drift_observation(anchor, loaded);
        let capture_failure = tool
            .execute(json!({"action": "key", "key": "Enter"}), &ctx)
            .await
            .unwrap();
        assert!(capture_failure.is_error);
        assert_eq!(capture_failure.metadata["code"], "stale_capture");
        assert_eq!(backend.inputs(), 0);
    }

    #[tokio::test]
    async fn capture_guards_are_isolated_between_sessions() {
        let directory = TempDir::new().unwrap();
        let first = test_context(directory.path(), SecretScope::in_memory());
        let second = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(DriftBackend::default());
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        let page = |document: &str| {
            CapturedPage::Loaded(PageIdentity::new(
                "1:42",
                "/org/a11y/atspi/accessible/frame",
                vec![document.to_owned()],
            ))
        };
        let anchor = WindowAnchor::new(7, 8, "Browser", "Draft");
        *backend.observation.lock().unwrap() = drift_observation(anchor.clone(), page("/doc/1"));
        tool.execute(json!({"action": "screenshot"}), &first)
            .await
            .unwrap();
        *backend.observation.lock().unwrap() = drift_observation(anchor.clone(), page("/doc/2"));
        tool.execute(json!({"action": "screenshot"}), &second)
            .await
            .unwrap();

        *backend.observation.lock().unwrap() = drift_observation(anchor.clone(), page("/doc/1"));
        let delivered = tool
            .execute(json!({"action": "key", "key": "Enter"}), &first)
            .await
            .unwrap();
        assert!(!delivered.is_error);
        assert_eq!(backend.inputs(), 1);

        backend.set_oversized_frame();
        tool.execute(json!({"action": "screenshot"}), &second)
            .await
            .unwrap_err();
        *backend.observation.lock().unwrap() = drift_observation(anchor, page("/doc/2"));
        let stopped = tool
            .execute(json!({"action": "click", "x": 1, "y": 2}), &first)
            .await
            .unwrap();
        assert!(stopped.is_error);
        assert_eq!(stopped.metadata["code"], "stale_capture");
        assert_eq!(backend.inputs(), 1);
    }

    #[test]
    fn capture_guard_store_evicts_the_oldest_session_at_its_bound_fail_closed() {
        let mut store = CaptureGuardStore::default();
        assert!(!store.input_state("uncaptured").1);
        for index in 0..=MAX_CAPTURE_GUARD_SESSIONS {
            store.remember_capture(
                &format!("session-{index}"),
                true,
                None,
                None,
                CapturedPage::Unknown,
            );
        }
        assert_eq!(store.guards.len(), MAX_CAPTURE_GUARD_SESSIONS);
        assert_eq!(store.insertion_order.len(), MAX_CAPTURE_GUARD_SESSIONS);
        assert!(!store.guards.contains_key("session-0"));
        assert!(store.recorded_evicted);
        assert!(store.input_state("session-0").1);
        assert!(store.input_state("uncaptured").1);
        assert!(
            store
                .guards
                .contains_key(&format!("session-{MAX_CAPTURE_GUARD_SESSIONS}"))
        );
        assert!(
            !store
                .input_state(&format!("session-{MAX_CAPTURE_GUARD_SESSIONS}"))
                .1
        );
    }

    #[test]
    fn capture_guard_store_evicts_unrecorded_sessions_before_recorded_captures() {
        let mut store = CaptureGuardStore::default();
        for index in 0..MAX_CAPTURE_GUARD_SESSIONS {
            store.remember_capture(
                &format!("session-{index}"),
                true,
                None,
                None,
                CapturedPage::Unknown,
            );
        }
        store.invalidate("session-10");
        store.remember_capture("session-new", true, None, None, CapturedPage::Unknown);

        assert!(store.guards.contains_key("session-0"));
        assert!(!store.guards.contains_key("session-10"));
        assert!(store.guards.contains_key("session-new"));
        assert!(!store.recorded_evicted);
        assert!(!store.input_state("session-10").1);
    }

    #[test]
    fn window_snapshots_are_session_scoped_and_bounded() {
        let mut store = WindowSnapshotStore::default();
        store.record(
            "first",
            Some(CapturedWindowSnapshot {
                rows: BTreeMap::new(),
            }),
        );
        assert!(store.get("first").is_some());
        assert!(store.get("second").is_none());
        store.record("second", None);
        assert!(store.get("first").is_some());

        for index in 0..MAX_CAPTURE_GUARD_SESSIONS {
            store.record(
                &format!("session-{index}"),
                Some(CapturedWindowSnapshot {
                    rows: BTreeMap::new(),
                }),
            );
        }
        assert_eq!(store.snapshots.len(), MAX_CAPTURE_GUARD_SESSIONS);
        assert_eq!(store.insertion_order.len(), MAX_CAPTURE_GUARD_SESSIONS);
        assert!(store.get("first").is_none());
        store.record("second", None);
        assert!(store.get("second").is_none());
    }

    #[tokio::test]
    async fn the_browser_backend_reports_live_drift_from_its_bound_page() {
        let transport = Arc::new(DriftIdentityTransport {
            title: "Draft".to_owned(),
            url: "https://example.test/docs/draft".to_owned(),
            load: 1700.25,
        });
        let backend = BrowserDesktopBackend::new(transport);

        // The live read reports the frame's title, the bound window row, and
        // the loaded page identity the production guard binds to.
        let observation = backend.observe_drift().await;
        assert_eq!(observation.frame_title, "Draft");
        let listed = observation.listed.as_ref().unwrap();
        assert_eq!(listed.title, "Draft");
        assert_eq!(listed.app, "cdp");
        assert_eq!(observation.relisted, observation.listed);
        assert_eq!(
            observation.page,
            CapturedPage::Loaded(PageIdentity::new(
                "cdp",
                "https://example.test/docs/draft",
                vec!["load@1700.25".to_owned()],
            ))
        );

        // A transport whose page read fails reports the error explicitly:
        // no rows or title are guessed, and the page remains unreadable.
        let failing = BrowserDesktopBackend::new(Arc::new(FailingTransport {
            message: "drift read failed".to_owned(),
        }));
        assert_eq!(
            failing.observe_drift().await,
            DriftObservation::read_error()
        );
    }

    #[tokio::test]
    async fn mid_batch_drift_stops_the_batch_before_the_next_input() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(DriftBackend::default());
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        *backend.observation.lock().unwrap() = drift_observation(
            WindowAnchor::new(7, 8, "Browser", "Draft"),
            CapturedPage::Unknown,
        );
        // The window renames itself between the batch's steps: the live
        // re-sample before step 2 must catch it.
        backend.drift_after_first_input(drift_observation(
            WindowAnchor::new(7, 8, "Browser", "Draft - renamed"),
            CapturedPage::Unknown,
        ));

        // The capture records the window every later batch is bound to.
        tool.execute(json!({"action": "screenshot", "full_page": false}), &ctx)
            .await
            .unwrap();
        let stopped = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "key", "key": "Enter"},
                        {"action": "key", "key": "Tab"}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(stopped.is_error);
        assert_eq!(stopped.metadata["completed"], 1);
        assert_eq!(stopped.metadata["failed_step"], 2);
        assert_eq!(stopped.metadata["error"], TITLE_CHANGED_MESSAGE);
        assert_eq!(stopped.metadata["error_kind"], "stale_capture");
        assert_eq!(stopped.metadata["code"], "stale_capture");
        // Only step 1's input was sent.
        assert_eq!(backend.inputs(), 1);
    }

    #[tokio::test]
    async fn an_oversized_screenshot_never_anchors_a_capture() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(DriftBackend::default());
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        *backend.observation.lock().unwrap() = drift_observation(
            WindowAnchor::new(7, 8, "Browser", "Draft"),
            CapturedPage::Loaded(PageIdentity::new(
                "1:42",
                "/org/a11y/atspi/accessible/frame",
                vec!["/doc/1".to_owned()],
            )),
        );
        // The capture the tool would record is rejected: an oversized
        // payload must never leave a fresh capture anchor behind.
        backend.set_oversized_frame();

        let error = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        assert!(
            error.to_string().contains("screenshot base64 payload"),
            "{error}"
        );

        // The next batch runs unbound: had the rejected capture anchored the
        // earlier page, this drifted read would have stopped it stale.
        *backend.observation.lock().unwrap() = drift_observation(
            WindowAnchor::new(7, 8, "Browser", "Draft - renamed"),
            CapturedPage::Loaded(PageIdentity::new(
                "1:42",
                "/org/a11y/atspi/accessible/frame",
                vec!["/doc/2".to_owned()],
            )),
        );
        let delivered = tool
            .execute(
                json!({"action": "run_steps", "steps": [{"action": "key", "key": "Enter"}]}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!delivered.is_error);
        assert_eq!(backend.inputs(), 1);
    }

    #[tokio::test]
    async fn a_wait_only_batch_takes_no_capture_after_its_pause() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        let tool = follow_up_tool(&backend);

        // A wait-only batch sent nothing, so a capture after it would
        // describe no input effect.
        let waited = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [{"action": "wait", "wait_ms": 1}],
                    "capture_after": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!waited.is_error);
        assert_eq!(waited.metadata["completed"], 1);
        assert_eq!(waited.metadata.get("image_base64"), None);
        assert_eq!(waited.metadata.get("observation_error"), None);
        assert_eq!(backend.inputs(), 0);
        assert_eq!(backend.captures(), 0);

        // An input followed by a trailing pause still takes its capture: the
        // pause ends the batch after the input was delivered.
        let seen = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "key", "key": "Enter"},
                        {"action": "wait", "wait_ms": 1}
                    ],
                    "capture_after": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!seen.is_error);
        assert_eq!(seen.metadata["completed"], 2);
        assert_eq!(seen.metadata["image_base64"], PNG_FRAME_A);
        assert_eq!(backend.inputs(), 1);
        assert_eq!(backend.captures(), 1);
    }

    #[tokio::test]
    async fn capture_after_must_be_a_boolean_and_only_follows_input() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        let tool = follow_up_tool(&backend);

        let schema = tool.parameters_schema();
        assert_eq!(schema["properties"]["capture_after"]["type"], "boolean");
        assert_eq!(schema["additionalProperties"], false);

        // A malformed request is refused before any input leaves.
        for args in [
            json!({"action": "left_click", "x": 1, "y": 2, "capture_after": "yes"}),
            json!({"action": "type", "text": "abc", "capture_after": "yes"}),
            json!({"action": "scroll", "x": 1, "y": 2, "delta_y": 10.0, "capture_after": "yes"}),
            json!({"action": "screenshot", "capture_after": true}),
            json!({"action": "annotate_preview", "annotation": "note", "capture_after": true}),
            json!({"action": "run_steps", "steps": [{"action": "key", "key": "Enter"}], "capture_after": "yes"}),
        ] {
            let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{args}: {error}"
            );
        }
        assert_eq!(backend.inputs(), 0);
        assert_eq!(backend.captures(), 0);

        // An absent or null value asks for no capture.
        for args in [
            json!({"action": "key", "key": "Enter"}),
            json!({"action": "key", "key": "Enter", "capture_after": null}),
            json!({"action": "key", "key": "Enter", "capture_after": false}),
        ] {
            let plain = tool.execute(args, &ctx).await.unwrap();
            assert!(!plain.is_error);
            assert_eq!(plain.metadata.get("image_base64"), None);
        }
        assert_eq!(backend.inputs(), 3);
        assert_eq!(backend.captures(), 0);
    }

    #[tokio::test]
    async fn an_input_whose_reply_was_lost_gets_no_follow_up_capture() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        // One verdict for the single action, then the batch's drain and steps.
        backend.queue_verdicts([
            StepVerdict::Uncertain,
            StepVerdict::Ok,
            StepVerdict::Ok,
            StepVerdict::Uncertain,
        ]);
        let tool = follow_up_tool(&backend);

        // The input may have landed, but its outcome is unknown and a screen
        // captured now would be read as a description of that outcome.
        let result = tool
            .execute(
                json!({"action": "left_click", "x": 4, "y": 5, "capture_after": true}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.is_error);
        assert_eq!(result.metadata["outcome"], "unknown");
        assert_eq!(result.metadata["next_step"], "fresh_state");
        assert_eq!(result.metadata.get("observation_error"), None);
        assert_eq!(backend.captures(), 0);

        // The same holds for a batch whose last step lost its reply.
        let batch = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [{"action": "key", "key": "Enter"}, {"action": "key", "key": "Space"}],
                    "capture_after": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(batch.is_error);
        assert_eq!(batch.metadata["verdict"], "uncertain");
        assert_eq!(batch.metadata.get("image_base64"), None);
        assert_eq!(backend.captures(), 0);
    }

    #[tokio::test]
    async fn a_frame_captured_after_a_takeover_reaches_neither_the_model_nor_the_ledger() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        // The lease holds for the input and is lost by the time the capture
        // returns.
        let checks = Arc::new(AtomicUsize::new(0));
        let fence = {
            let checks = Arc::clone(&checks);
            move || {
                if checks.fetch_add(1, Ordering::SeqCst) == 0 {
                    Ok(())
                } else {
                    Err(StepAbort::HumanHasControl { completed: 0 })
                }
            }
        };
        let tool = follow_up_tool(&backend).with_lease_fence(Arc::new(fence));
        let click = json!({"action": "left_click", "x": 4, "y": 5, "capture_after": true});

        let error = tool.execute(click.clone(), &ctx).await.unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        assert_eq!(backend.captures(), 1, "the input left before the takeover");
        assert_eq!(checks.load(Ordering::SeqCst), 2);
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 0);

        // The dropped frame left nothing behind: once control is back, the
        // same pixels are delivered instead of noted as already shown.
        let resumed = tool.clone().with_lease_fence(Arc::new(AllowAllLease));
        let seen = resumed.execute(click, &ctx).await.unwrap();
        assert_eq!(seen.metadata["image_base64"], PNG_FRAME_A);
        assert_eq!(seen.metadata.get("screen_unchanged"), None);
    }

    #[tokio::test]
    async fn a_follow_up_frame_that_never_reached_the_model_is_not_evidence() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        let tool = follow_up_tool(&backend);
        let click = json!({"action": "left_click", "x": 4, "y": 5, "capture_after": true});

        // The first frame was captured, but the model has not received it.
        let first = tool.execute(click.clone(), &ctx).await.unwrap();
        assert_eq!(first.metadata["image_base64"], PNG_FRAME_A);

        // So the identical frame is delivered again instead of being noted as
        // already shown, under a ticket of its own, and nothing is recorded.
        let second = tool.execute(click.clone(), &ctx).await.unwrap();
        assert_eq!(second.metadata["image_base64"], PNG_FRAME_A);
        assert_eq!(second.metadata.get("screen_unchanged"), None);
        assert_ne!(delivery_ticket(&first), delivery_ticket(&second));
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 0);

        // A missing observation is reported again every time. It never turns
        // into a note that an earlier frame is still in view.
        backend.set_capture(Capture::Empty);
        for _ in 0..2 {
            let missing = tool.execute(click.clone(), &ctx).await.unwrap();
            assert_eq!(
                missing.metadata["observation_error"],
                "Follow-up capture showed no image or controls"
            );
            assert_eq!(missing.metadata["hint"], MISSING_OBSERVATION_HINT);
            assert_eq!(missing.metadata.get("screen_unchanged"), None);
        }
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 0);

        // Only a frame the model received is evidence for the next action.
        backend.set_capture(Capture::Frame(PNG_FRAME_A));
        let shown = tool.execute(click.clone(), &ctx).await.unwrap();
        assert_eq!(shown.metadata["image_base64"], PNG_FRAME_A);
        assert!(
            tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &delivery_ticket(&shown))
        );
        let unchanged = tool.execute(click, &ctx).await.unwrap();
        assert_eq!(unchanged.metadata["screen_unchanged"], true);
        assert_eq!(tool.screenshot_ledger().tracked_sessions(), 1);
    }

    #[tokio::test]
    async fn a_missing_follow_up_keeps_the_facts_for_typing_whose_landed_count_is_unknown() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        backend.set_capture(Capture::Fails);
        let tool = follow_up_tool(&backend);
        let typing = json!({"action": "type", "text": "abc", "capture_after": true});

        // The capture failed after the text was sent. The count the action
        // reported is kept. The instruction withholds a repeat, because a
        // desktop backend reports no count of what landed and input that did
        // land must never be sent twice.
        let typed = tool.execute(typing, &ctx).await.unwrap();
        assert!(!typed.is_error);
        assert_eq!(typed.metadata["action"], "type");
        assert_eq!(typed.metadata["characters"], 3);
        assert_eq!(
            typed.metadata["observation_error"],
            "Follow-up capture failed (Provider)"
        );
        assert_eq!(typed.metadata["hint"], MISSING_OBSERVATION_HINT);

        // The same holds for a typed step that ends a batch.
        let batch = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [{"action": "type", "text": "abc"}],
                    "capture_after": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!batch.is_error);
        assert_eq!(batch.metadata["completed"], 1);
        assert_eq!(
            batch.metadata["observation_error"],
            "Follow-up capture failed (Provider)"
        );
        assert_eq!(batch.metadata["hint"], MISSING_OBSERVATION_HINT);
    }

    #[tokio::test]
    async fn off_window_control_centers_are_guarded_in_production_results() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let controls = vec![
            control_row_for_tests(1, "inside", Some(Frame::new(0, 0, 200, 100))),
            control_row_for_tests(2, "clipped", Some(Frame::new(180, 10, 100, 20))),
            control_row_for_tests(3, "left", Some(Frame::new(-90, 40, 100, 20))),
            control_row_for_tests(4, "below", Some(Frame::new(20, 160, 50, 20))),
        ];
        let backend = Arc::new(ControlsBackend::new(
            PNG_FRAME_A,
            controls,
            CaptureSize::new(200, 100),
        ));
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );

        let screenshot = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        let rows = screenshot.metadata["controls"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0]["center"], json!([100, 50]));
        for row in &rows[1..] {
            assert_eq!(row.get("center"), None, "{row}");
            assert!(row["frame"].is_object(), "{row}");
        }

        let listed = tool
            .execute(json!({"action": "controls"}), &ctx)
            .await
            .unwrap();
        let listed_rows = listed.metadata["controls"].as_array().unwrap();
        assert_eq!(listed_rows[0]["center"], json!([100, 50]));
        assert_eq!(listed_rows[1].get("center"), None);

        let phrase = "only if present; otherwise scroll and recapture";
        assert!(tool.description().contains(phrase));
        let schema = tool.parameters_schema();
        assert!(schema["description"].as_str().unwrap().contains(phrase));
    }

    #[tokio::test]
    async fn production_cdp_backend_populates_guarded_controls_previews_and_recovery() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let mut controls = dense_controls_for_tests(41, "x");
        // The first control straddles the right edge, fits in no preview, and
        // carries a label beyond the listing cap; the second one fits.
        controls[0].frame = Some(Frame::new(180, 10, 100, 20));
        controls[0].label = format!("{}tail", "A".repeat(MAX_CONTROL_LABEL_CHARS + 5));
        controls[1].frame = Some(Frame::new(0, 0, 200, 100));
        let first_label = controls[0].label.clone();
        let projection = json!({
            "width": 200,
            "height": 100,
            "controls": controls,
        });
        let transport = Arc::new(ProductionCaptureTransport {
            data: PNG_FRAME_A.to_owned(),
            controls: projection,
        });
        let backend = BrowserDesktopBackend::new(Arc::clone(&transport) as Arc<dyn CdpTransport>);
        let tool = ComputerUseTool::new(Arc::new(backend), Viewport::default());

        let screenshot = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        let rows = screenshot.metadata["controls"].as_array().unwrap();
        assert_eq!(rows.len(), 41);
        let clipped = &rows[0];
        assert_eq!(clipped.get("center"), None, "{clipped}");
        assert_eq!(
            clipped["label"].as_str().unwrap().chars().count(),
            MAX_CONTROL_LABEL_CHARS
        );
        assert_eq!(clipped["label_truncated"], true);
        assert_eq!(rows[1]["center"], json!([100, 50]));
        let preview = screenshot.metadata["controls_preview"].as_str().unwrap();
        assert_eq!(preview.matches("[label cut]").count(), 1, "{preview}");
        assert!(preview.contains("... +1 more"), "{preview}");

        let recovery = PathBuf::from(screenshot.metadata["recovery_file"].as_str().unwrap());
        assert!(recovery.exists());
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(&recovery).unwrap()).unwrap();
        assert_eq!(saved["total_controls"], 41);
        assert_eq!(saved["controls"][0]["label"], first_label);
        assert!(
            saved["controls"][0]["label"]
                .as_str()
                .unwrap()
                .chars()
                .count()
                > MAX_CONTROL_LABEL_CHARS
        );
    }

    #[test]
    fn control_capture_expression_keeps_labels_beyond_the_listing_cap() {
        let expression = browser_control_capture_expression(false);
        const { assert!(MAX_CAPTURED_CONTROL_LABEL_CHARS > MAX_CONTROL_LABEL_CHARS) };
        assert!(
            expression.contains(
                "label:protectedInput(element)?protectedLabel(labelOf(element)):labelOf(element),"
            ),
            "{expression}"
        );
        assert!(!expression.contains("labelOf(element).slice"));
        assert!(expression.contains(&format!(
            "const roleLimit={MAX_CAPTURED_CONTROL_ROLE_CHARS};"
        )));
    }

    #[test]
    fn control_capture_expression_never_labels_a_control_with_a_credential() {
        let expression = browser_control_capture_expression(false);

        // The only place a field value becomes a label sits after the branch
        // that labels a protected field from its static attributes alone.
        let guard = expression
            .find("if(protectedInput(element)){")
            .expect("protected-field branch");
        let value = expression.find("clean(element.value)").expect("value read");
        let text = expression
            .find("clean(element.innerText||element.textContent)")
            .expect("text read");
        assert!(
            guard < value,
            "value is read before the protected-field guard"
        );
        assert!(
            guard < text,
            "text is read before the protected-field guard"
        );
        assert_eq!(
            expression.matches("element.value").count(),
            1,
            "a value must be read in exactly one place: {expression}"
        );

        // Password type, a sensitive autocomplete token, and a credential
        // naming a field all mark it protected. Both attribute surfaces are
        // read through the one normalizer and matched as whole words; no
        // matcher reads a raw attribute or leans on a spelling.
        assert!(expression.contains("if(type==='password')return true;"));
        assert!(expression.contains("const words=(value)=>"));
        assert!(expression.contains(
            "if(hasPhrase(words(element.getAttribute('autocomplete')),sensitiveAutocomplete))return true;"
        ));
        assert!(expression.contains(
            "return hasPhrase(words((element.getAttribute('name')||'')+' '+(element.getAttribute('id')||'')),sensitivePhrases);"
        ));
        for raw_matcher in ["sensitiveName=", "sensitiveTokens", ".includes(token)"] {
            assert!(
                !expression.contains(raw_matcher),
                "{raw_matcher} reads a raw attribute"
            );
        }
        let literal = sensitive_autocomplete_literal();
        assert!(expression.contains(&format!("const sensitiveAutocomplete={literal};")));
        let phrases = sensitive_phrase_literal();
        assert!(expression.contains(&format!("const sensitivePhrases={phrases};")));
        assert_eq!(phrases, javascript_string_array(sensitive_field_phrases()));
        for token in [
            "cc-number",
            "cc-csc",
            "cc-exp",
            "one-time-code",
            "current-password",
            "new-password",
        ] {
            assert!(
                SENSITIVE_AUTOCOMPLETE_TOKENS.contains(&token),
                "{token} is not a sensitive token"
            );
            let words = sensitive_field_words(token).join(" ");
            assert!(
                literal.contains(&format!("'{words}'")),
                "{token} is not read as {words:?}: {literal}"
            );
        }
        for phrase in [
            "cc number",
            "card number",
            "pan",
            "cvv2",
            "verification code",
        ] {
            assert!(
                SENSITIVE_FIELD_PHRASES.contains(&phrase),
                "{phrase} is not a sensitive phrase"
            );
        }
        for ordinary in ["'username'", "'email'", "'name'", "'tel'"] {
            assert!(!literal.contains(ordinary), "{ordinary} must stay visible");
        }

        // A protected control is labelled from its static text and marked.
        assert!(expression.contains(
            "const protectedLabel=(label)=>label?'[protected] '+label:'[protected input]';"
        ));
        // Nothing in the expression reads a value anywhere else, such as a
        // password manager attribute or a value property by another name.
        for forbidden in ["getAttribute('value')", "innerHTML", "outerHTML"] {
            assert!(!expression.contains(forbidden), "{forbidden} in capture");
        }
    }

    /// The capture expression's phrase match, over the words
    /// [`sensitive_field_words`] produces.
    fn has_sensitive_phrase(tokens: &[String], phrases: &[impl AsRef<str>]) -> bool {
        phrases.iter().any(|phrase| {
            let phrase = phrase.as_ref();
            let wanted: Vec<&str> = phrase.split(' ').collect();
            // Every entry is a run of plain words, which is the only
            // spelling the normalizer can ever produce.
            assert!(
                wanted.iter().all(|word| !word.is_empty()
                    && word
                        .bytes()
                        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())),
                "{phrase:?} is not a run of normalized words"
            );
            tokens
                .windows(wanted.len())
                .any(|window| window.iter().map(String::as_str).eq(wanted.iter().copied()))
        })
    }

    /// Whether the expression's `protectedInput` marks a field with these
    /// attributes, read through the normalizer exactly as the page reads it.
    fn sensitive_surface_is_protected(autocomplete: &str, name: &str, id: &str) -> bool {
        let autocompletes: Vec<String> = SENSITIVE_AUTOCOMPLETE_TOKENS
            .iter()
            .map(|token| sensitive_field_words(token).join(" "))
            .collect();
        has_sensitive_phrase(&sensitive_field_words(autocomplete), &autocompletes)
            || has_sensitive_phrase(
                &sensitive_field_words(&format!("{name} {id}")),
                &sensitive_field_phrases(),
            )
    }

    #[test]
    fn sensitive_fields_match_however_their_separators_are_spelled() {
        assert_eq!(
            sensitive_field_words("ccNumber"),
            vec!["cc".to_owned(), "number".to_owned()]
        );
        assert_eq!(
            sensitive_field_words("CCNumber"),
            vec!["ccnumber".to_owned()]
        );
        assert_eq!(sensitive_field_words(" PAN "), vec!["pan".to_owned()]);
        assert_eq!(sensitive_field_words(" .-_ "), Vec::<String>::new());

        // A sensitive name is protected through every spelling of its
        // separators, on the `name` and the `id` surface alike.
        for name in [
            "cc_number",
            "cc-number",
            "ccNumber",
            "CC Number",
            "cc.number",
            "ccnumber",
            "cc/number",
            "cardNumber",
            "card_number",
            "card-no",
            "pan",
            "PAN",
            "pan-number",
            "cvv2",
            "cvv_2",
            "cvc-2",
            "exp_month",
            "expiry-year",
            "verification code",
            "VerificationCode",
            "one_time_code",
            "2fa",
            "passwd",
            "user_password",
            "token",
        ] {
            assert!(
                sensitive_surface_is_protected("", name, ""),
                "name {name:?} is not protected"
            );
            assert!(
                sensitive_surface_is_protected("", "", name),
                "id {name:?} is not protected"
            );
        }
        // A word that merely contains a sensitive one stays visible.
        for name in [
            "company", "spanish", "expand", "japan", "panel", "panda", "username", "email",
            "nickname", "account", "span", "city",
        ] {
            assert!(
                !sensitive_surface_is_protected("", name, ""),
                "{name:?} must stay visible"
            );
        }

        // The `autocomplete` surface reads the same way.
        for autocomplete in [
            "cc-number",
            "cc_number",
            "ccNumber",
            "CC NUMBER",
            "section-red cc-number",
            "one-time-code",
            "one_time_code",
            "sms-otp",
            "OTP",
            "current-password",
        ] {
            assert!(
                sensitive_surface_is_protected(autocomplete, "", ""),
                "autocomplete {autocomplete:?} is not protected"
            );
        }
        for ordinary in ["username", "email", "name", "tel", "street-address"] {
            assert!(
                !sensitive_surface_is_protected(ordinary, "", ""),
                "autocomplete {ordinary:?} must stay visible"
            );
        }
    }

    #[tokio::test]
    async fn browser_control_capture_bounds_wire_strings_and_rows() {
        let mut rows = vec![json!({
            "index": 1,
            "role": "R".repeat(MAX_CAPTURED_CONTROL_ROLE_CHARS + 100),
            "label": "L".repeat(MAX_CAPTURED_CONTROL_LABEL_CHARS + 100),
            "frame": {"x": 1, "y": 1, "width": 5, "height": 5},
            "enabled": true,
        })];
        for index in 2..=MAX_REMEMBERED_CONTROLS + 10 {
            rows.push(json!({
                "index": index,
                "role": "button",
                "label": "ok",
                "frame": {"x": 1, "y": 1, "width": 5, "height": 5},
                "enabled": true,
            }));
        }
        let transport = ProductionCaptureTransport {
            data: String::new(),
            controls: json!({"width": 100, "height": 100, "controls": rows}),
        };
        let backend = BrowserDesktopBackend::new(Arc::new(transport));

        let captured = backend.capture_controls(false).await.unwrap();
        assert_eq!(captured.controls.len(), MAX_REMEMBERED_CONTROLS);
        assert_eq!(
            captured.controls[0].role.chars().count(),
            MAX_CAPTURED_CONTROL_ROLE_CHARS
        );
        assert_eq!(
            captured.controls[0].label.chars().count(),
            MAX_CAPTURED_CONTROL_LABEL_CHARS
        );
    }

    #[tokio::test]
    async fn browser_desktop_backend_type_delivery_requires_observed_growth() {
        let non_editable = Arc::new(TypingProbeTransport::new([None, None]));
        let backend =
            BrowserDesktopBackend::new(Arc::clone(&non_editable) as Arc<dyn CdpTransport>);
        assert_eq!(
            backend.type_text_delivery("abc").await.unwrap(),
            TextDelivery::new(0, 3)
        );
        assert_eq!(non_editable.evaluations.load(Ordering::SeqCst), 2);
        {
            let inserted = non_editable.inserted.lock().unwrap();
            assert_eq!(inserted.len(), 1);
            assert_eq!(inserted[0], "abc");
        }

        let unchanged =
            BrowserDesktopBackend::new(Arc::new(TypingProbeTransport::new([Some(4), Some(4)])));
        assert_eq!(
            unchanged.type_text_delivery("abc").await.unwrap(),
            TextDelivery::new(0, 3)
        );

        let grown =
            BrowserDesktopBackend::new(Arc::new(TypingProbeTransport::new([Some(2), Some(5)])));
        assert_eq!(
            grown.type_text_delivery("abcde").await.unwrap(),
            TextDelivery::new(3, 5)
        );
    }

    #[tokio::test]
    async fn zero_landed_type_keeps_set_value_advice_when_capture_is_missing() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        backend.set_delivered_chars(Some(0));
        backend.set_capture(Capture::Fails);
        let tool = follow_up_tool(&backend);

        let typed = tool
            .execute(
                json!({"action": "type", "text": "abc", "capture_after": true}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(typed.metadata["action"], "type");
        assert_eq!(typed.metadata["characters"], 3);
        assert_eq!(typed.metadata["requested_chars"], 3);
        assert_eq!(typed.metadata["delivered_chars"], 0);
        assert_eq!(typed.metadata["code"], "type_text_incomplete");
        assert_eq!(typed.metadata["verdict"]["recommended"], "set_value");
        assert!(
            typed.metadata["verdict"]["hint"]
                .as_str()
                .unwrap()
                .contains("0 characters landed")
        );
        let hint = typed.metadata["hint"].as_str().unwrap();
        assert!(hint.contains("set_value"), "{hint}");
        assert!(hint.contains("do not type again"), "{hint}");
        assert_eq!(typed.metadata["hint"], NOTHING_DELIVERED_HINT);
        assert_eq!(
            typed.metadata["observation_error"],
            "Follow-up capture failed (Provider)"
        );

        backend.set_delivered_chars(None);
        backend.set_capture(Capture::Frame(PNG_FRAME_A));
        let replaced = tool
            .execute(json!({"action": "set_value", "text": "abc"}), &ctx)
            .await
            .unwrap();
        assert_eq!(replaced.metadata["action"], "set_value");
        assert_eq!(replaced.metadata["requested_chars"], 3);
        assert_eq!(replaced.metadata["delivered_chars"], 3);
    }

    #[tokio::test]
    async fn zero_landed_type_batch_keeps_counts_and_set_value_advice_when_followup_missing() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(FollowUpBackend::default());
        backend.set_delivered_chars(Some(0));
        backend.set_capture(Capture::Fails);
        let tool = follow_up_tool(&backend);

        let batch = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [{"action": "type", "text": "abc"}],
                    "capture_after": true,
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!batch.is_error);
        assert_eq!(batch.metadata["action"], "run_steps");
        assert_eq!(batch.metadata["completed"], 1);
        assert_eq!(batch.metadata["of"], 1);
        assert_eq!(batch.metadata["requested_chars"], 3);
        assert_eq!(batch.metadata["delivered_chars"], 0);
        assert_eq!(batch.metadata["code"], "type_text_incomplete");
        assert_eq!(batch.metadata["verdict"]["recommended"], "set_value");
        assert!(
            batch.metadata["verdict"]["hint"]
                .as_str()
                .unwrap()
                .contains("0 characters landed")
        );
        let hint = batch.metadata["hint"].as_str().unwrap();
        assert!(hint.contains("set_value"), "{hint}");
        assert!(hint.contains("do not type again"), "{hint}");
        assert_eq!(batch.metadata["hint"], NOTHING_DELIVERED_HINT);
        assert_eq!(
            batch.metadata["observation_error"],
            "Follow-up capture failed (Provider)"
        );
    }

    #[tokio::test]
    async fn clipped_screenshot_preview_recovers_only_on_the_image_route() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let controls = dense_controls_for_tests(41, "x");
        let labels: Vec<String> = controls
            .iter()
            .map(|control| control.label.clone())
            .collect();
        let backend = Arc::new(ControlsBackend::new(
            PNG_FRAME_A,
            controls,
            CaptureSize::new(400, 300),
        ));
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );

        let image = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        let preview = image.metadata["controls_preview"].as_str().unwrap();
        assert_eq!(preview.matches("[label cut]").count(), 1);
        assert!(preview.contains("... +1 more"), "{preview}");
        assert_eq!(image.metadata["controls"].as_array().unwrap().len(), 41);
        let recovery = PathBuf::from(image.metadata["recovery_file"].as_str().unwrap());
        assert!(recovery.exists());
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(&recovery).unwrap()).unwrap();
        assert_eq!(saved["total_controls"], 41);
        let saved_controls = saved["controls"].as_array().unwrap();
        assert_eq!(saved_controls[0]["label"], labels[0]);
        assert_eq!(saved_controls[40]["label"], labels[40]);

        assert!(
            tool.confirm_delivered_screenshot(ctx.session_id.as_str(), &delivery_ticket(&image))
        );
        let unchanged = tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert_eq!(unchanged.metadata["screen_unchanged"], true);
        assert_eq!(unchanged.metadata.get("controls_preview"), None);
        assert_eq!(unchanged.metadata.get("recovery_file"), None);
        assert_eq!(unchanged.metadata["controls"].as_array().unwrap().len(), 41);

        let listed = tool
            .execute(json!({"action": "controls"}), &ctx)
            .await
            .unwrap();
        assert_eq!(listed.metadata.get("controls_preview"), None);
        assert_eq!(listed.metadata.get("recovery_file"), None);

        let fitting = Arc::new(ControlsBackend::new(
            PNG_FRAME_B,
            dense_controls_for_tests(40, ""),
            CaptureSize::new(400, 300),
        ));
        let fitting_tool = ComputerUseTool::new(
            Arc::clone(&fitting) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        let plain = fitting_tool
            .execute(json!({"action": "screenshot"}), &ctx)
            .await
            .unwrap();
        assert_eq!(
            plain.metadata["controls_preview"]
                .as_str()
                .unwrap()
                .matches("[label cut]")
                .count(),
            0
        );
        assert_eq!(plain.metadata.get("recovery_file"), None);
    }

    #[tokio::test]
    async fn a_lost_input_reply_is_reported_instead_of_a_plain_success() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let unclear = Arc::new(ScriptedBackend::new(PNG_FRAME_A, [StepVerdict::Uncertain]));
        let tool = ComputerUseTool::new(
            Arc::clone(&unclear) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );

        let result = tool
            .execute(json!({"action": "left_click", "x": 4, "y": 5}), &ctx)
            .await
            .unwrap();
        assert!(result.is_error, "an unclear outcome is not a success");
        assert_eq!(result.metadata["action"], "left_click");
        assert_eq!(result.metadata["x"], 4.0);
        assert_eq!(result.metadata["outcome"], "unknown");
        assert_eq!(result.metadata["next_step"], "fresh_state");
        assert_eq!(result.metadata["note"], UNCERTAIN_OUTCOME_NOTE);
        assert_eq!(
            serde_json::from_str::<Value>(&result.output).unwrap(),
            result.metadata,
            "the rendered output matches the structured metadata"
        );

        // An answered input keeps its plain payload, and its verdict is drained
        // so the next action cannot inherit it.
        let answered = Arc::new(ScriptedBackend::new(
            PNG_FRAME_A,
            [StepVerdict::Uncertain, StepVerdict::Ok],
        ));
        let tool = ComputerUseTool::new(
            Arc::clone(&answered) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        );
        assert!(
            tool.execute(json!({"action": "mouse_move", "x": 1, "y": 2}), &ctx)
                .await
                .unwrap()
                .is_error
        );
        let plain = tool
            .execute(json!({"action": "mouse_move", "x": 1, "y": 2}), &ctx)
            .await
            .unwrap();
        assert!(!plain.is_error);
        assert_eq!(plain.metadata.get("outcome"), None);
        assert_eq!(plain.metadata.get("note"), None);
    }

    #[tokio::test]
    async fn a_failed_reconnect_never_hides_an_uncertain_input() {
        let directory = TempDir::new().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("DRIVER_TOKEN", "driver-secret-4321").unwrap();
        let ctx = test_context(directory.path(), secrets);
        let tool = ComputerUseTool::new(Arc::new(LostReplyThenFailure), Viewport::default());

        let result = tool
            .execute(json!({"action": "mouse_move", "x": 1, "y": 2}), &ctx)
            .await
            .unwrap();

        // The input may have landed, so the failure never replaces the
        // uncertain outcome with something the caller would retry.
        assert!(result.is_error);
        assert_eq!(result.metadata["action"], "mouse_move");
        assert_eq!(result.metadata["outcome"], "unknown");
        assert_eq!(result.metadata["next_step"], "fresh_state");
        assert_eq!(result.metadata["note"], UNCERTAIN_OUTCOME_NOTE);
        let detail = result.metadata["detail"].as_str().unwrap();
        assert!(detail.contains("reconnect"), "{detail}");
        // The detail rides through the tool's redaction like any other error.
        assert!(!detail.contains("driver-secret-4321"), "{detail}");
        assert!(detail.contains("[REDACTED]"), "{detail}");
        assert!(detail.chars().count() <= MAX_UNCERTAIN_DETAIL_CHARS);
        assert_eq!(
            serde_json::from_str::<Value>(&result.output).unwrap(),
            result.metadata
        );
    }

    #[tokio::test]
    async fn production_batch_surfaces_a_lost_builtin_cdp_input_reply_as_uncertain() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = BrowserDesktopBackend::new(Arc::new(FailingTransport {
            message: "CDP socket closed before the input reply arrived".to_owned(),
        }));
        let tool = ComputerUseTool::new(Arc::new(backend), Viewport::default());

        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "left_click", "x": 4, "y": 5},
                        {"action": "key", "key": "Enter"}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        // The failed input may still have landed, so the production batch
        // must stop with an uncertain verdict instead of a retryable CDP error.
        assert!(result.is_error);
        assert_eq!(result.metadata["completed"], 0);
        assert_eq!(result.metadata["failed_step"], 1);
        assert_eq!(result.metadata["verdict"], "uncertain");
        assert_eq!(result.metadata["next_step"], "fresh_state");
        assert_eq!(result.metadata["note"], UNCERTAIN_OUTCOME_NOTE);
        assert_eq!(result.metadata.get("error_kind"), None);
        assert_eq!(result.metadata["steps"][0]["verdict"], "uncertain");
    }

    /// Dispatcher returning the production verdict for a forged error result.
    struct VerifiedErrorDispatcher<'a> {
        backend: &'a ScriptedBackend,
        calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl StepDispatcher for VerifiedErrorDispatcher<'_> {
        async fn dispatch(&self, _step: &BatchStep) -> Result<StepVerdict, StepErrorKind> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let result = ToolResult {
                output: String::new(),
                is_error: true,
                metadata: json!({"verdict": "verified"}),
            };
            step_verdict(&result, self.backend)
        }
    }

    #[tokio::test]
    async fn an_error_result_claiming_verified_never_advances_a_batch() {
        let backend = ScriptedBackend::new(PNG_FRAME_A, []);
        let dispatcher = VerifiedErrorDispatcher {
            backend: &backend,
            calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let batch = StepBatch::preflight(
            &json!({
                "action": "run_steps",
                "steps": [
                    {"action": "key", "key": "Enter"},
                    {"action": "key", "key": "Space"}
                ]
            }),
            Viewport::default(),
        )
        .unwrap();

        let receipt =
            crate::run_steps::run_steps(&batch, &dispatcher, &crate::run_steps::AllowAllLease)
                .await
                .unwrap();

        assert_eq!(receipt.completed, 0);
        assert_eq!(receipt.failed_step, Some(1));
        assert_eq!(receipt.verdict, None);
        assert_eq!(receipt.error_kind, Some(StepErrorKind::Backend));
        assert_eq!(receipt.steps.len(), 0);
        assert_eq!(dispatcher.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_lost_reply_code_in_a_step_result_is_never_a_backend_error() {
        let backend = ScriptedBackend::new(PNG_FRAME_A, []);
        let mut result = ToolResult {
            output: String::new(),
            is_error: true,
            metadata: json!({"code": "transport_outcome_unknown"}),
        };
        assert_eq!(
            step_verdict(&result, &backend).unwrap(),
            StepVerdict::Uncertain
        );

        // The same outcome stamped as a plain field, and as a verdict name.
        result.is_error = false;
        result.metadata = json!({"outcome": "unknown"});
        assert_eq!(
            step_verdict(&result, &backend).unwrap(),
            StepVerdict::Uncertain
        );
        result.metadata = json!({"verdict": "uncertain"});
        assert_eq!(
            step_verdict(&result, &backend).unwrap(),
            StepVerdict::Uncertain
        );

        // An independently verified effect wins over a late lost-reply code
        // only when the result itself is not an error.
        result.is_error = false;
        result.metadata = json!({"verdict": "verified", "code": "timeout_outcome_unknown"});
        assert_eq!(
            step_verdict(&result, &backend).unwrap(),
            StepVerdict::Verified
        );

        // The same metadata on an error result must never upgrade it.
        result.is_error = true;
        result.metadata = json!({"verdict": "verified"});
        assert_eq!(
            step_verdict(&result, &backend).unwrap_err(),
            StepErrorKind::Backend
        );

        // A failure without a lost reply is still a backend failure.
        result.metadata = json!({"verdict": "ok"});
        result.is_error = true;
        assert_eq!(
            step_verdict(&result, &backend).unwrap_err(),
            StepErrorKind::Backend
        );
        assert_eq!(parse_verdict("mutable"), None);
        assert_eq!(parse_verdict("uncertain"), Some(StepVerdict::Uncertain));
    }

    #[tokio::test]
    async fn browser_desktop_backend_enforces_viewport_upper_bounds() {
        let transport = Arc::new(CountingTransport::default());
        let backend = BrowserDesktopBackend::with_viewport(
            Arc::clone(&transport) as Arc<dyn CdpTransport>,
            Viewport::new(100, 50).unwrap(),
        );

        assert!(backend.mouse_move(99.0, 49.0).await.is_ok());
        for (x, y) in [(100.0, 0.0), (0.0, 50.0), (f64::INFINITY, 1.0), (-1.0, 0.0)] {
            assert!(backend.mouse_move(x, y).await.is_err(), "({x}, {y})");
        }
        assert!(
            backend
                .click(101.0, 10.0, MouseButton::Left, 1)
                .await
                .is_err()
        );
        assert!(backend.scroll(10.0, 60.0, 0.0, -120.0).await.is_err());
        assert_eq!(transport.commands.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn browser_desktop_backend_marks_a_timed_out_input_as_uncertain() {
        let backend = BrowserDesktopBackend::new(Arc::new(TimeoutTransport));

        let error = backend.type_text("hello").await.unwrap_err();
        assert!(matches!(error, HermesError::Timeout(_)), "{error}");
        assert_eq!(backend.take_last_verdict(), StepVerdict::Uncertain);
        assert_eq!(
            backend.take_last_verdict(),
            StepVerdict::Ok,
            "taking a verdict drains it"
        );

        // A validation failure happens before any input is sent.
        assert!(backend.type_text("").await.is_err());
        assert_eq!(backend.take_last_verdict(), StepVerdict::Ok);
    }

    #[test]
    fn open_output_redacts_internal_endpoint_authority() {
        assert_eq!(
            redacted_endpoint("http://127.0.0.1:9222"),
            "http://[REDACTED_URL]"
        );
        assert_eq!(
            redacted_endpoint("https://browser.example.test:9222/json/version"),
            "https://[REDACTED_URL]"
        );
        for endpoint in [
            "http://user:pass@127.0.0.1:9222?token=abcdefgh",
            "ws://browser.example.test/devtools/browser/1",
            "not a url",
        ] {
            let rendered = redacted_endpoint(endpoint);
            assert!(!rendered.contains("user"), "{endpoint}: {rendered}");
            assert!(!rendered.contains("pass"), "{endpoint}: {rendered}");
            assert!(!rendered.contains("token"), "{endpoint}: {rendered}");
            assert!(
                !rendered.contains("browser.example.test"),
                "{endpoint}: {rendered}"
            );
            assert!(!rendered.contains("127.0.0.1"), "{endpoint}: {rendered}");
        }
    }

    #[test]
    fn url_candidates_extract_quoted_comma_separated_and_expanded_schemes() {
        // Enclosing quotes are stripped from a quoted URL token.
        assert_eq!(
            url_candidates("connect to \"https://svc:s3cr3t@10.2.3.4:8443\" failed"),
            vec!["https://svc:s3cr3t@10.2.3.4:8443".to_owned()]
        );

        // One whitespace-delimited token can carry several comma-separated
        // URLs, each extracted as its own candidate.
        assert_eq!(
            url_candidates("https://a:b@h1,https://c:d@h2"),
            vec!["https://a:b@h1".to_owned(), "https://c:d@h2".to_owned()]
        );

        // Trailing punctuation is stripped and the expanded schemes are
        // recognized.
        assert_eq!(
            url_candidates("dial socks5://user:pass@proxy:1080, then ftp://u:p@h.test/x)."),
            vec![
                "socks5://user:pass@proxy:1080".to_owned(),
                "ftp://u:p@h.test/x".to_owned()
            ]
        );
    }

    #[test]
    fn redact_browser_error_scrubs_quoted_comma_and_socks5_urls() {
        let error = HermesError::Tool(
            "connect to \"https://svc:s3cr3t@10.2.3.4:8443\" failed; fallback \
             https://a:b@h1,https://c:d@h2; proxy socks5://user:pass@proxy:1080"
                .to_owned(),
        );
        let rendered = redact_browser_error(
            &VaultPreviewRedactor::new(),
            &SecretScope::in_memory(),
            error,
        )
        .to_string();
        assert!(!rendered.contains("s3cr3t"), "{rendered}");
        assert!(!rendered.contains("svc:"), "{rendered}");
        assert!(!rendered.contains("user:pass"), "{rendered}");
        assert!(!rendered.contains("a:b@h1"), "{rendered}");
        assert!(!rendered.contains("c:d@h2"), "{rendered}");
        assert!(rendered.contains("https://10.2.3.4:8443"), "{rendered}");
        assert!(rendered.contains("https://h1"), "{rendered}");
        assert!(rendered.contains("https://h2"), "{rendered}");
        assert!(rendered.contains("socks5://proxy:1080"), "{rendered}");
    }

    #[test]
    fn url_candidates_strip_trailing_bang_and_match_uppercase_schemes() {
        // A sentence-final `!` is stripped from the extracted candidate.
        assert_eq!(
            url_candidates("dial https://svc:s3cr3t@example.invalid:443! now"),
            vec!["https://svc:s3cr3t@example.invalid:443".to_owned()]
        );
        // Schemes match ASCII case-insensitively, preserving the token's case.
        assert_eq!(
            url_candidates("dial HTTPS://svc:s3cr3t@example.invalid/ now"),
            vec!["HTTPS://svc:s3cr3t@example.invalid/".to_owned()]
        );
        assert_eq!(
            url_candidates("dial Ws://u:p@h.test:8080)."),
            vec!["Ws://u:p@h.test:8080".to_owned()]
        );
    }

    #[test]
    fn url_candidates_preserve_balanced_ipv6_brackets_in_credential_urls() {
        // A trailing `]` that balances the IPv6 authority opening bracket is
        // part of the URL: trimming it would produce an unparseable candidate
        // and leak the embedded credentials unredacted.
        for input in [
            "dial https://svc:s3cr3t@[::1] now",
            "dial https://svc:s3cr3t@[::1]! now",
            "[https://svc:s3cr3t@[::1]]",
        ] {
            assert_eq!(
                url_candidates(input),
                vec!["https://svc:s3cr3t@[::1]".to_owned()],
                "{input}"
            );
        }

        // The extracted candidates are parseable and their credentials are
        // removed from the diagnostic.
        for input in [
            "dial https://svc:s3cr3t@[::1] failed",
            "dial https://svc:s3cr3t@[::1]! failed",
            "[https://svc:s3cr3t@[::1]]",
        ] {
            let rendered = redact_browser_error(
                &VaultPreviewRedactor::new(),
                &SecretScope::in_memory(),
                HermesError::Tool(input.to_owned()),
            )
            .to_string();
            assert!(!rendered.contains("s3cr3t"), "{rendered}");
            assert!(!rendered.contains("svc:"), "{rendered}");
            assert!(rendered.contains("::1"), "{rendered}");
        }
    }

    #[test]
    fn redact_browser_error_scrubs_bang_terminated_and_uppercase_credential_urls() {
        let error = HermesError::Tool(
            "dial https://svc:s3cr3t@example.invalid:443! or HTTPS://svc:s3cr3t@example.invalid/ \
             failed"
                .to_owned(),
        );
        let rendered = redact_browser_error(
            &VaultPreviewRedactor::new(),
            &SecretScope::in_memory(),
            error,
        )
        .to_string();
        assert!(!rendered.contains("s3cr3t"), "{rendered}");
        assert!(!rendered.contains("svc:"), "{rendered}");
        assert!(rendered.contains("https://example.invalid!"), "{rendered}");
        assert_eq!(
            rendered.matches("https://example.invalid").count(),
            2,
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn snapshot_redacts_long_secret_straddling_max_chars() {
        let directory = TempDir::new().unwrap();
        let secret = "z".repeat(700);
        let mut secrets = SecretScope::in_memory();
        secrets.set("LONG_STRADDLE_SECRET", secret.clone()).unwrap();
        let ctx = test_context(directory.path(), secrets);
        let dom = format!("{}{}{}", "a".repeat(40), secret, "b".repeat(200));
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(
                ctx.session_id.as_str(),
                "main",
                Arc::new(StaticDomTransport { dom }),
            )
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());
        let snapshot = tool
            .execute(json!({"action": "snapshot", "max_chars": 130}), &ctx)
            .await
            .unwrap();
        let html = snapshot.metadata["html"].as_str().unwrap();
        let secret_prefix: String = secret.chars().take(64).collect();
        let secret_prefix = secret_prefix.as_str();
        assert!(html.chars().count() <= 130, "{html}");
        assert!(!html.contains(secret_prefix), "{html}");
        assert_eq!(snapshot.metadata["truncated"], true);

        // The boundary clamp alone must move a raw secret entirely out of the
        // visible prefix, even when it is longer than the old 512-char headroom.
        let raw = format!("{}{}{}", "a".repeat(40), secret, "b".repeat(200));
        let secret_values = VaultPreviewRedactor::new().combined_secret_values(&ctx.secrets);
        let (clamped, truncated) = truncate_redacted_snapshot(&raw, &secret_values, 130);
        assert!(truncated);
        assert!(!clamped.contains(secret_prefix), "{clamped}");
        let expected_prefix = "a".repeat(40);
        assert!(clamped.starts_with(expected_prefix.as_str()), "{clamped}");
    }

    #[tokio::test]
    async fn snapshot_configured_only_secret_beyond_lookahead_moves_truncation_cut() {
        let directory = TempDir::new().unwrap();
        let secret = "z".repeat(20_000);
        let mut configured = SecretScope::in_memory();
        configured
            .set("CONFIGURED_ONLY_LONG_SECRET", secret.clone())
            .unwrap();
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(configured));
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let dom = format!("{}{}{}", "a".repeat(40), secret, "b".repeat(200));
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session(
                ctx.session_id.as_str(),
                "main",
                Arc::new(SliceCapDomTransport { dom }),
            )
            .await
            .unwrap();
        let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private())
            .with_redactor(redactor);
        let snapshot = tool
            .execute(json!({"action": "snapshot", "max_chars": 130}), &ctx)
            .await
            .unwrap();
        let html = snapshot.metadata["html"].as_str().unwrap();
        let secret_prefix: String = secret.chars().take(64).collect();
        assert!(html.chars().count() <= 130, "{html}");
        assert!(!html.contains(secret_prefix.as_str()), "{html}");
        assert!(!html.contains('z'), "{html}");
        assert_eq!(snapshot.metadata["truncated"], true);
        let expected_prefix = "a".repeat(40);
        assert!(html.starts_with(expected_prefix.as_str()), "{html}");
    }

    #[test]
    fn truncation_strips_incomplete_pem_header_at_boundary() {
        let header = concat!("-----BEGIN ", "PRIVATE KEY-----\n");
        let text = format!("{}{}", "a".repeat(30), header);
        let (rendered, truncated) = truncate_redacted_snapshot(&text, &[], 48);
        assert!(truncated);
        assert!(!rendered.contains("-----BEGIN"), "{rendered}");
        assert!(!rendered.contains("PRIVATE"), "{rendered}");
        let expected_prefix = "a".repeat(30);
        assert!(rendered.starts_with(expected_prefix.as_str()), "{rendered}");
    }

    #[test]
    fn truncation_respects_non_bmp_character_boundaries() {
        let text = format!("{}{}", "😀".repeat(40), "secret-value-123456");
        let (rendered, truncated) = truncate_redacted_snapshot(&text, &[], 30);
        assert!(truncated);
        assert!(rendered.chars().count() <= 30, "{rendered}");
        let expected_prefix = "😀".repeat(17);
        assert!(rendered.starts_with(expected_prefix.as_str()), "{rendered}");
    }

    #[tokio::test]
    async fn cancelled_pending_tab_registration_closes_transport() {
        let transport = Arc::new(CloseCountingTransport::default());
        let inner = Arc::clone(&transport) as Arc<dyn CdpTransport>;
        let cancelled = tokio::time::timeout(std::time::Duration::from_millis(20), async move {
            let _pending = PendingTabRegistration::arm(inner);
            std::future::pending::<()>().await;
        })
        .await;
        assert!(cancelled.is_err());
        for _ in 0..100 {
            if transport.closes.load(Ordering::SeqCst) > 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(transport.closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn annotation_preview_cancellation_removes_its_unique_overlay() {
        let transport = Arc::new(HangingScreenshotTransport::default());
        let backend = BrowserDesktopBackend::new(Arc::clone(&transport) as Arc<dyn CdpTransport>);
        let cancelled = tokio::time::timeout(
            std::time::Duration::from_millis(20),
            backend.annotate_preview("preview note", false),
        )
        .await;
        assert!(cancelled.is_err());
        let mut evaluations = Vec::new();
        for _ in 0..100 {
            evaluations = transport.evaluations.lock().unwrap().clone();
            if evaluations.len() >= 2 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert!(evaluations.len() >= 2, "{evaluations:?}");
        let install = &evaluations[0];
        let cleanup = &evaluations[1];
        assert!(
            install.contains("note.id='hermes-preview-annotation-"),
            "{install}"
        );
        assert!(
            cleanup.contains("getElementById") && cleanup.contains("note.remove()"),
            "{cleanup}"
        );
        let install_id = install
            .split("note.id='")
            .nth(1)
            .and_then(|tail| tail.split('\'').next())
            .unwrap();
        let cleanup_id = cleanup
            .split("getElementById('")
            .nth(1)
            .and_then(|tail| tail.split('\'').next())
            .unwrap();
        assert_eq!(install_id, cleanup_id);
    }

    #[test]
    fn annotation_element_ids_are_unique() {
        assert_ne!(next_annotation_element_id(), next_annotation_element_id());
    }

    #[test]
    fn scrub_url_credentials_handles_overlapping_malformed_and_multiple_urls() {
        let overlapping = "first https://h/a second https://h/abc?private=opaque";
        let rendered = scrub_url_credentials(overlapping);
        assert!(!rendered.contains("private"), "{rendered}");
        assert!(!rendered.contains("opaque"), "{rendered}");
        assert_eq!(rendered.matches("https://h").count(), 2, "{rendered}");

        let malformed = concat!(
            "dial https://svc",
            ":",
            "s3cr3t@",
            "example.invalid:bad now"
        );
        let rendered = scrub_url_credentials(malformed);
        assert!(rendered.contains("[REDACTED_URL]"), "{rendered}");
        assert!(!rendered.contains("svc"), "{rendered}");
        assert!(!rendered.contains("s3cr3t"), "{rendered}");
        assert!(!rendered.contains("example.invalid"), "{rendered}");

        let multiple = concat!(
            "first https://svc",
            ":",
            "one@",
            "one.invalid/x?q=1",
            " second https://svc",
            ":",
            "two@",
            "two.invalid:8443"
        );
        let rendered = scrub_url_credentials(multiple);
        assert!(!rendered.contains("one@"), "{rendered}");
        assert!(!rendered.contains("two@"), "{rendered}");
        assert!(!rendered.contains("q=1"), "{rendered}");
        assert!(rendered.contains("https://one.invalid"), "{rendered}");
        assert!(rendered.contains("https://two.invalid:8443"), "{rendered}");
    }

    #[test]
    fn scrub_url_value_preserves_about_blank() {
        assert_eq!(scrub_url_value("about:blank"), "about:blank");
    }

    #[test]
    fn url_scrubbing_scales_linearly_with_repeated_schemes_and_urls() {
        let repeated_schemes = "http://".repeat(5_000);
        let repeated_urls = "https://h/a?private=x ".repeat(5_000);
        let started = std::time::Instant::now();
        assert_eq!(url_candidates(&repeated_schemes).len(), 1);
        let rendered = scrub_url_credentials(&repeated_urls);
        let elapsed = started.elapsed();
        assert_eq!(rendered.matches("https://h").count(), 5_000);
        assert!(elapsed < std::time::Duration::from_secs(10), "{elapsed:?}");
    }

    #[tokio::test]
    async fn computer_use_input_lock_serializes_batches_and_isolates_verdicts() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(SerializingBackend::default());
        let tool = Arc::new(ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::new(100, 100).unwrap(),
        ));
        let batch_a = json!({
            "action": "run_steps",
            "steps": [
                {"action": "type", "text": "A1"},
                {"action": "type", "text": "A2"}
            ]
        });
        let batch_b = json!({
            "action": "run_steps",
            "steps": [
                {"action": "type", "text": "B1"},
                {"action": "type", "text": "B2"}
            ]
        });

        let (result_a, result_b) =
            tokio::join!(tool.execute(batch_a, &ctx), tool.execute(batch_b, &ctx),);
        let result_a = result_a.unwrap();
        let result_b = result_b.unwrap();
        assert_eq!(result_a.metadata["steps"][0]["verdict"], "verified");
        assert_eq!(result_a.metadata["steps"][1]["verdict"], "verified");
        assert_eq!(result_b.metadata["steps"][0]["verdict"], "ok");
        assert_eq!(result_b.metadata["steps"][1]["verdict"], "ok");

        let actions = backend.actions.lock().unwrap().clone();
        assert_eq!(actions.len(), 4, "{actions:?}");
        let a_positions: Vec<usize> = actions
            .iter()
            .enumerate()
            .filter_map(|(index, action)| action.starts_with("type:A").then_some(index))
            .collect();
        let b_positions: Vec<usize> = actions
            .iter()
            .enumerate()
            .filter_map(|(index, action)| action.starts_with("type:B").then_some(index))
            .collect();
        assert_eq!(a_positions.len(), 2, "{actions:?}");
        assert_eq!(b_positions.len(), 2, "{actions:?}");
        let a_last = *a_positions.last().unwrap();
        let b_last = *b_positions.last().unwrap();
        let a_first = *a_positions.first().unwrap();
        let b_first = *b_positions.first().unwrap();
        assert!(
            a_last < b_first || b_last < a_first,
            "batches interleaved: {actions:?}"
        );
    }

    use std::collections::VecDeque;
    use std::ffi::OsString;
    use std::sync::Mutex;
    use std::time::Duration;

    use crate::cua_driver::{CuaDriverChild, CuaDriverRunOutput, EmbeddedCuaPermissionMode};

    /// Deterministic lifecycle test outcome.
    type CuaTestResult = Result<(), Box<dyn std::error::Error>>;

    /// Token bound to the first private daemon started by a test.
    const CUA_TOKEN: &str = "a1b2c3d4e5f60718";
    /// Second valid token, used for markers owned by another daemon.
    #[cfg(unix)]
    const CUA_OTHER_TOKEN: &str = "0f1e2d3c4b5a6978";
    /// Signing team accepted for the official driver bundle.
    const CUA_TEAM_ID: &str = "4YEC26S9KF";

    /// Scripted state observed by [`MockCuaRunner`].
    #[derive(Debug, Default)]
    struct MockCuaState {
        manifest: Vec<u8>,
        codesign_verify_code: i32,
        codesign_identity: String,
        run_argvs: Vec<Vec<OsString>>,
        spawn_argvs: Vec<Vec<OsString>>,
        listening: VecDeque<bool>,
        default_listening: bool,
        status_calls: usize,
        stop_calls: usize,
    }

    /// Process runner that never touches a real driver, socket, or signature.
    #[derive(Debug, Clone, Default)]
    struct MockCuaRunner {
        state: Arc<Mutex<MockCuaState>>,
    }

    impl MockCuaRunner {
        fn lock(&self) -> HermesResult<std::sync::MutexGuard<'_, MockCuaState>> {
            self.state.lock().map_err(|_| {
                HermesError::Tool("mock cua process runner state is unavailable".to_owned())
            })
        }
    }

    /// Retained daemon child that reports no exit until it is terminated.
    #[derive(Debug)]
    struct MockCuaChild {
        status: Arc<Mutex<Option<i32>>>,
    }

    impl CuaDriverChild for MockCuaChild {
        fn try_exit_code(&mut self) -> HermesResult<Option<i32>> {
            self.status
                .lock()
                .map(|status| *status)
                .map_err(|_| HermesError::Tool("mock cua child state is unavailable".to_owned()))
        }

        fn kill_and_wait(&mut self) -> HermesResult<()> {
            *self.status.lock().map_err(|_| {
                HermesError::Tool("mock cua child state is unavailable".to_owned())
            })? = Some(0);
            Ok(())
        }
    }

    /// Empty bounded command output used as the base for every mocked reply.
    fn empty_cua_output() -> CuaDriverRunOutput {
        CuaDriverRunOutput {
            exit_code: None,
            stdout: Vec::new(),
            stderr: Vec::new(),
            truncated: false,
            timed_out: false,
        }
    }

    fn cua_argv_strings(argv: &[OsString]) -> Vec<String> {
        argv.iter()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect()
    }

    impl CuaDriverProcessRunner for MockCuaRunner {
        fn run_argv(
            &self,
            argv: &[OsString],
            _source_env: &BTreeMap<String, String>,
            _timeout: Duration,
            _max_output_bytes: usize,
        ) -> HermesResult<CuaDriverRunOutput> {
            let mut state = self.lock()?;
            state.run_argvs.push(argv.to_vec());
            let program = argv.first().map_or_else(String::new, |argument| {
                argument.to_string_lossy().into_owned()
            });
            let subcommand = argv.get(1).map_or_else(String::new, |argument| {
                argument.to_string_lossy().into_owned()
            });
            match (program.as_str(), subcommand.as_str()) {
                ("/usr/bin/codesign", "--verify") => Ok(CuaDriverRunOutput {
                    exit_code: Some(state.codesign_verify_code),
                    ..empty_cua_output()
                }),
                ("/usr/bin/codesign", "-dv") => Ok(CuaDriverRunOutput {
                    exit_code: Some(0),
                    stderr: state.codesign_identity.clone().into_bytes(),
                    ..empty_cua_output()
                }),
                (_, "manifest") => Ok(CuaDriverRunOutput {
                    exit_code: Some(0),
                    stdout: state.manifest.clone(),
                    ..empty_cua_output()
                }),
                (_, "stop") => {
                    state.stop_calls = state.stop_calls.saturating_add(1);
                    Ok(CuaDriverRunOutput {
                        exit_code: Some(0),
                        ..empty_cua_output()
                    })
                }
                _ => Ok(CuaDriverRunOutput {
                    exit_code: Some(0),
                    ..empty_cua_output()
                }),
            }
        }

        fn spawn_argv(
            &self,
            argv: &[OsString],
            _source_env: &BTreeMap<String, String>,
        ) -> HermesResult<Box<dyn CuaDriverChild>> {
            self.lock()?.spawn_argvs.push(argv.to_vec());
            Ok(Box::new(MockCuaChild {
                status: Arc::new(Mutex::new(None)),
            }))
        }

        fn socket_listening(
            &self,
            _driver_command: &Path,
            _socket_path: &Path,
            _source_env: &BTreeMap<String, String>,
            _timeout: Duration,
        ) -> HermesResult<bool> {
            let mut state = self.lock()?;
            state.status_calls = state.status_calls.saturating_add(1);
            Ok(state
                .listening
                .pop_front()
                .unwrap_or(state.default_listening))
        }

        fn probe_sleep(&self, _interval: Duration) {}
    }

    /// One temporary driver bundle, owner directory, and scripted runner.
    struct CuaFixture {
        _directory: TempDir,
        driver: PathBuf,
        bundle: PathBuf,
        owner: PathBuf,
        runner: MockCuaRunner,
    }

    /// Serialized driver manifest.
    type CuaManifestBytes = Result<Vec<u8>, Box<dyn std::error::Error>>;

    fn cua_manifest(version: &str, command: &str) -> CuaManifestBytes {
        let subcommand = |name: &str, flags: &[&str]| {
            json!({
                "name": name,
                "args": flags.iter().map(|flag| json!({ "name": flag })).collect::<Vec<_>>(),
            })
        };
        Ok(serde_json::to_vec(&json!({
            "binary_version": version,
            "mcp_invocation": { "command": command, "args": ["mcp"] },
            "subcommands": [
                subcommand("mcp", &["--grant", "--socket"]),
                subcommand(
                    "serve",
                    &[
                        "--approve-capability-manifest",
                        "--capability-manifest",
                        "--embedded",
                        "--permission-mode",
                        "--socket",
                    ],
                ),
                subcommand("stop", &["--socket"]),
            ],
        }))?)
    }

    fn cua_codesign_identity(driver: &Path) -> String {
        format!(
            "Executable={}\nIdentifier=com.trycua.driver\nTeamIdentifier={CUA_TEAM_ID}\n",
            driver.to_string_lossy()
        )
    }

    /// Small but fully bounded lifecycle budget for deterministic tests.
    fn cua_budget() -> Result<CuaDaemonProbeBudget, Box<dyn std::error::Error>> {
        Ok(CuaDaemonProbeBudget::new(
            Duration::from_secs(1),
            Duration::from_secs(1),
            4,
            Duration::from_millis(100),
            Duration::from_secs(120),
        )?)
    }

    fn cua_fixture() -> Result<CuaFixture, Box<dyn std::error::Error>> {
        let directory = TempDir::new()?;
        let bundle = directory.path().join("CuaDriver.app");
        let macos = bundle.join("Contents").join("MacOS");
        std::fs::create_dir_all(&macos)?;
        let driver = macos.join("cua-driver");
        std::fs::write(&driver, b"#!/bin/sh\n")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // The temp root is an ancestor of the bundle. A permissive process
            // umask leaves it group-writable and the daemon path contract
            // rejects the whole fixture.
            std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700))?;
            std::fs::set_permissions(&bundle, std::fs::Permissions::from_mode(0o755))?;
            std::fs::set_permissions(
                bundle.join("Contents"),
                std::fs::Permissions::from_mode(0o755),
            )?;
            std::fs::set_permissions(&macos, std::fs::Permissions::from_mode(0o755))?;
            std::fs::set_permissions(&driver, std::fs::Permissions::from_mode(0o644))?;
        }
        let runner = MockCuaRunner::default();
        {
            let mut state = runner.lock()?;
            state.manifest = cua_manifest("0.20.0", &driver.to_string_lossy())?;
            state.codesign_identity = cua_codesign_identity(&driver);
            state.default_listening = true;
        }
        Ok(CuaFixture {
            owner: directory.path().join("daemon"),
            _directory: directory,
            driver,
            bundle,
            runner,
        })
    }

    fn cua_config(fixture: &CuaFixture) -> Result<CuaDriverToolConfig, Box<dyn std::error::Error>> {
        let daemon_config = EmbeddedCuaDaemonConfig::new(
            EmbeddedCuaPermissionMode::Bounded,
            Some(fixture.owner.join("capabilities.json")),
            false,
        )?;
        Ok(
            CuaDriverToolConfig::new(fixture.driver.clone(), fixture.owner.clone(), daemon_config)?
                .with_platform(CuaDriverPlatform::MacOs)
                .with_budget(cua_budget()?),
        )
    }

    fn cua_tool(runtime: &Arc<CuaDriverRuntime<MockCuaRunner>>) -> ComputerUseTool {
        ComputerUseTool::new(
            Arc::new(SerializingBackend::default()) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        )
        .with_cua_driver(Arc::clone(runtime))
    }

    #[test]
    fn computer_use_cua_driver_preflights_codesign_then_starts_and_stops_daemon() -> CuaTestResult {
        let fixture = cua_fixture()?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let tool = cua_tool(&runtime);

        let status = tool.preflight_cua_driver()?;
        assert!(status.ready, "{status:?}");
        assert_eq!(status.version.as_deref(), Some("0.20.0"));
        assert_eq!(status.command.as_deref(), Some(fixture.driver.as_path()));
        assert_eq!(status.mcp_args, vec!["mcp".to_owned()]);

        let mut daemon = tool.start_cua_daemon(CUA_TOKEN)?;
        assert!(tool.has_cua_driver());
        assert_eq!(tool.cua_driver_command(), Some(fixture.driver.as_path()));
        assert_eq!(daemon.token(), CUA_TOKEN);
        assert!(daemon.marker_path().is_file(), "{daemon:?}");
        assert_eq!(
            daemon
                .socket_path()
                .file_name()
                .and_then(|name| name.to_str()),
            Some("hc-a1b2c3d4e5f60718.sock")
        );

        let launched = fixture.runner.lock()?.spawn_argvs.clone();
        assert_eq!(launched.len(), 1, "{launched:?}");
        let launch = cua_argv_strings(&launched[0]);
        assert_eq!(launch.first().map(String::as_str), Some("/usr/bin/open"));
        assert!(launch.contains(&"--args".to_owned()), "{launch:?}");
        assert!(launch.contains(&"serve".to_owned()), "{launch:?}");
        assert!(launch.contains(&"--embedded".to_owned()), "{launch:?}");

        let recordings = fixture.runner.lock()?.run_argvs.clone();
        let is_command = |name: &str| {
            recordings
                .iter()
                .position(|argv| argv.get(1).and_then(|arg| arg.to_str()) == Some(name))
        };
        let Some(verify_index) = is_command("--verify") else {
            panic!("codesign --verify was never executed");
        };
        let Some(manifest_index) = is_command("manifest") else {
            panic!("the driver manifest was never executed");
        };
        assert!(
            verify_index < manifest_index,
            "codesign must run before manifest: {recordings:?}"
        );
        let verify = cua_argv_strings(&recordings[verify_index]);
        assert_eq!(verify.len(), 6, "{verify:?}");
        assert_eq!(
            verify.first().map(String::as_str),
            Some("/usr/bin/codesign")
        );
        assert_eq!(verify.get(1).map(String::as_str), Some("--verify"));
        assert_eq!(verify.get(2).map(String::as_str), Some("--strict"));
        assert_eq!(verify.get(3).map(String::as_str), Some("--requirement"));
        assert_eq!(
            verify.get(5).map(String::as_str),
            fixture.bundle.to_str(),
            "{verify:?}"
        );

        std::fs::write(daemon.socket_path(), b"")?;
        fixture.runner.lock()?.listening = VecDeque::from([true, false]);
        tool.stop_cua_daemon(&mut daemon)?;
        assert_eq!(fixture.runner.lock()?.stop_calls, 1);
        assert!(!daemon.socket_path().exists(), "{daemon:?}");
        assert!(!daemon.marker_path().exists(), "{daemon:?}");
        Ok(())
    }

    #[test]
    fn cua_driver_rejects_a_daemon_owned_by_another_runtime() -> CuaTestResult {
        let owner_fixture = cua_fixture()?;
        let owner_runtime = Arc::new(CuaDriverRuntime::new(
            owner_fixture.runner.clone(),
            cua_config(&owner_fixture)?,
        ));
        let mut daemon = owner_runtime.start_daemon(CUA_TOKEN)?;

        let other_fixture = cua_fixture()?;
        let other_runtime = Arc::new(CuaDriverRuntime::new(
            other_fixture.runner.clone(),
            cua_config(&other_fixture)?,
        ));
        let error = other_runtime
            .stop_daemon(&mut daemon)
            .err()
            .ok_or("a daemon from another runtime was accepted")?;
        assert!(
            matches!(
                &error,
                HermesError::Security(message)
                    if message.as_str() == "daemon does not belong to this cua-driver runtime"
            ),
            "{error}"
        );
        let state = other_fixture.runner.lock()?;
        assert_eq!(state.status_calls, 0);
        assert_eq!(state.stop_calls, 0);
        assert_eq!(state.run_argvs, Vec::<Vec<OsString>>::new());
        assert_eq!(state.spawn_argvs, Vec::<Vec<OsString>>::new());
        Ok(())
    }

    #[test]
    fn macos_stop_reverifies_codesign_before_status_or_stop() -> CuaTestResult {
        let fixture = cua_fixture()?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let tool = cua_tool(&runtime);
        let mut daemon = tool.start_cua_daemon(CUA_TOKEN)?;
        std::fs::write(daemon.socket_path(), b"")?;
        {
            let mut state = fixture.runner.lock()?;
            state.codesign_verify_code = 1;
            state.status_calls = 0;
            state.stop_calls = 0;
            state.run_argvs.clear();
        }

        let error = tool
            .stop_cua_daemon(&mut daemon)
            .err()
            .ok_or("a failed stop-side codesign verification was accepted")?;
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let state = fixture.runner.lock()?;
        assert_eq!(state.status_calls, 0);
        assert_eq!(state.stop_calls, 0);
        assert_eq!(state.run_argvs.len(), 1, "{state:?}");
        let verification = state.run_argvs.first().ok_or("missing verification argv")?;
        assert_eq!(
            verification.get(1).and_then(|argument| argument.to_str()),
            Some("--verify")
        );
        assert!(daemon.marker_path().is_file(), "{daemon:?}");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_daemon_socket_is_refused_before_status_or_stop() -> CuaTestResult {
        use std::os::unix::fs::symlink;

        use crate::cua_driver::{cua_lock_path_for_token, cua_socket_path_for_token};

        let fixture = cua_fixture()?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let tool = cua_tool(&runtime);
        let mut daemon = tool.start_cua_daemon(CUA_TOKEN)?;
        let target = fixture.owner.join("socket-target");
        std::fs::write(&target, b"target")?;
        let socket = daemon.socket_path().to_path_buf();
        symlink(&target, &socket)?;
        {
            let mut state = fixture.runner.lock()?;
            state.status_calls = 0;
            state.stop_calls = 0;
        }

        let error = tool
            .stop_cua_daemon(&mut daemon)
            .err()
            .ok_or("a symlinked daemon socket was accepted by stop")?;
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let state = fixture.runner.lock()?;
        assert_eq!(state.status_calls, 0);
        assert_eq!(state.stop_calls, 0);
        drop(state);
        assert!(daemon.marker_path().is_file(), "{daemon:?}");
        assert!(std::fs::symlink_metadata(&socket)?.file_type().is_symlink());

        let other_marker = cua_lock_path_for_token(&fixture.owner, CUA_OTHER_TOKEN)?;
        std::fs::write(&other_marker, b"owner")?;
        let other_socket = cua_socket_path_for_token(&fixture.owner, CUA_OTHER_TOKEN)?;
        symlink(&target, &other_socket)?;
        let error = tool
            .reap_orphaned_cua_daemons(SystemTime::now() + Duration::from_secs(600))
            .err()
            .ok_or("a symlinked daemon socket was accepted by the reaper")?;
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let state = fixture.runner.lock()?;
        assert_eq!(state.status_calls, 0);
        assert_eq!(state.stop_calls, 0);
        drop(state);
        assert!(other_marker.is_file());
        assert!(
            std::fs::symlink_metadata(&other_socket)?
                .file_type()
                .is_symlink()
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn directory_daemon_socket_is_refused_by_stop_and_reaper() -> CuaTestResult {
        use std::os::unix::fs::PermissionsExt;

        use crate::cua_driver::{cua_lock_path_for_token, cua_socket_path_for_token};

        let fixture = cua_fixture()?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let tool = cua_tool(&runtime);
        let mut daemon = tool.start_cua_daemon(CUA_TOKEN)?;
        let socket = daemon.socket_path().to_path_buf();
        std::fs::create_dir(&socket)?;
        {
            let mut state = fixture.runner.lock()?;
            state.status_calls = 0;
            state.stop_calls = 0;
        }

        let error = tool
            .stop_cua_daemon(&mut daemon)
            .err()
            .ok_or("a directory at the daemon socket path was accepted by stop")?;
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let state = fixture.runner.lock()?;
        assert_eq!(state.status_calls, 0);
        assert_eq!(state.stop_calls, 0);
        drop(state);
        assert!(daemon.marker_path().is_file(), "{daemon:?}");
        assert!(std::fs::symlink_metadata(&socket)?.is_dir());

        let fixture = cua_fixture()?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let tool = cua_tool(&runtime);
        std::fs::create_dir(&fixture.owner)?;
        std::fs::set_permissions(&fixture.owner, std::fs::Permissions::from_mode(0o700))?;
        let marker = cua_lock_path_for_token(&fixture.owner, CUA_OTHER_TOKEN)?;
        let socket = cua_socket_path_for_token(&fixture.owner, CUA_OTHER_TOKEN)?;
        std::fs::write(&marker, b"owner")?;
        std::fs::create_dir(&socket)?;
        let error = tool
            .reap_orphaned_cua_daemons(SystemTime::now() + Duration::from_secs(600))
            .err()
            .ok_or("a directory at the daemon socket path was accepted by the reaper")?;
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let state = fixture.runner.lock()?;
        assert_eq!(state.status_calls, 0);
        assert_eq!(state.stop_calls, 0);
        drop(state);
        assert!(marker.is_file());
        assert!(std::fs::symlink_metadata(&socket)?.is_dir());
        Ok(())
    }

    #[test]
    fn ready_macos_daemon_with_missing_socket_preserves_its_marker() -> CuaTestResult {
        let fixture = cua_fixture()?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let tool = cua_tool(&runtime);
        let mut daemon = tool.start_cua_daemon(CUA_TOKEN)?;
        assert!(!daemon.socket_path().exists());
        {
            let mut state = fixture.runner.lock()?;
            state.status_calls = 0;
            state.stop_calls = 0;
        }

        let error = tool
            .stop_cua_daemon(&mut daemon)
            .err()
            .ok_or("a ready macOS daemon without a socket was silently unmarked")?;
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        assert!(daemon.marker_path().is_file(), "{daemon:?}");
        let state = fixture.runner.lock()?;
        assert_eq!(state.status_calls, 0);
        assert_eq!(state.stop_calls, 0);
        Ok(())
    }

    #[test]
    fn embedded_cua_daemon_debug_redacts_token_and_token_paths() -> CuaTestResult {
        let fixture = cua_fixture()?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let tool = cua_tool(&runtime);
        let daemon = tool.start_cua_daemon(CUA_TOKEN)?;
        let rendered = format!("{daemon:?}");
        assert!(!rendered.contains(CUA_TOKEN), "{rendered}");
        assert!(
            !rendered.contains(&format!("hc-{CUA_TOKEN}.sock")),
            "{rendered}"
        );
        assert!(
            !rendered.contains(&format!("{CUA_TOKEN}.lock")),
            "{rendered}"
        );
        assert!(rendered.contains("<redacted>"), "{rendered}");
        Ok(())
    }

    #[test]
    fn cua_paths_reject_raw_dot_segments() {
        for path in [
            "/tmp/./CuaDriver.app/Contents/MacOS/cua-driver",
            "/tmp/./daemon",
            "/tmp/../CuaDriver.app/Contents/MacOS/cua-driver",
            "/tmp/../daemon",
        ] {
            assert!(
                matches!(
                    validate_cua_absolute_path("test path", Path::new(path)),
                    Err(HermesError::Validation(_))
                ),
                "accepted {path}"
            );
        }
        let valid = std::env::temp_dir()
            .join("CuaDriver.app")
            .join("Contents")
            .join("MacOS")
            .join("cua-driver");
        assert!(validate_cua_absolute_path("test path", &valid).is_ok());
        #[cfg(windows)]
        assert!(
            matches!(
                validate_cua_absolute_path(
                    "test path",
                    Path::new("/tmp/CuaDriver.app/Contents/MacOS/cua-driver"),
                ),
                Err(HermesError::Validation(_))
            ),
            "accepted a drive-relative POSIX path"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn production_runtime_rejects_a_non_macos_platform_on_macos() -> CuaTestResult {
        let fixture = cua_fixture()?;
        let error =
            CuaDriverRuntime::system(cua_config(&fixture)?.with_platform(CuaDriverPlatform::Linux))
                .err()
                .ok_or("a non-macOS platform override reached the production runtime")?;
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(CuaDriverRuntime::system(cua_config(&fixture)?).is_ok());
        Ok(())
    }

    #[test]
    fn computer_use_cua_driver_fails_closed_on_tampered_manifest_and_codesign() -> CuaTestResult {
        let fixture = cua_fixture()?;
        fixture.runner.lock()?.manifest = cua_manifest("0.20.0", "/tmp/evil")?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let tool = cua_tool(&runtime);

        let error = tool
            .preflight_cua_driver()
            .err()
            .ok_or("a mismatched manifest command was accepted")?;
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("does not match the verified driver executable"),
            "{error}"
        );
        let error = tool
            .start_cua_daemon(CUA_TOKEN)
            .err()
            .ok_or("a mismatched manifest command still spawned a daemon")?;
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert_eq!(fixture.runner.lock()?.spawn_argvs.len(), 0);
        assert!(
            !fixture.owner.exists(),
            "a refused start must not create the owner directory"
        );

        let fixture = cua_fixture()?;
        fixture.runner.lock()?.codesign_verify_code = 1;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let tool = cua_tool(&runtime);
        let error = tool
            .preflight_cua_driver()
            .err()
            .ok_or("a failed code-signature verification was accepted")?;
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("failed cryptographic code-signature verification"),
            "{error}"
        );
        let error = tool
            .start_cua_daemon(CUA_TOKEN)
            .err()
            .ok_or("a failed code-signature verification still spawned a daemon")?;
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let error = tool
            .start_cua_daemon("A1B2C3D4E5F60718")
            .err()
            .ok_or("an uppercase daemon token was accepted")?;
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let state = fixture.runner.lock()?;
        assert_eq!(state.spawn_argvs.len(), 0);
        assert!(
            !state
                .run_argvs
                .iter()
                .any(|argv| argv.get(1).and_then(|argument| argument.to_str()) == Some("manifest")),
            "the manifest ran before code-signature verification"
        );
        drop(state);

        let fixture = cua_fixture()?;
        fixture.runner.lock()?.manifest =
            cua_manifest("0.19.0", &fixture.driver.to_string_lossy())?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let tool = cua_tool(&runtime);
        let error = tool
            .preflight_cua_driver()
            .err()
            .ok_or("an out-of-contract driver version was accepted")?;
        assert!(error.to_string().contains("0.20.0"), "{error}");
        assert!(tool.start_cua_daemon(CUA_TOKEN).is_err());
        assert_eq!(fixture.runner.lock()?.spawn_argvs.len(), 0);
        Ok(())
    }

    #[test]
    fn computer_use_cua_driver_reaps_stale_markers_and_preserves_fresh_ones() -> CuaTestResult {
        let fixture = cua_fixture()?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?.with_platform(CuaDriverPlatform::Linux),
        ));
        let tool = cua_tool(&runtime);
        std::fs::create_dir(&fixture.owner)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&fixture.owner, std::fs::Permissions::from_mode(0o700))?;
        }
        let stale = fixture.owner.join(format!("{CUA_TOKEN}.lock"));
        let invalid = fixture.owner.join("not-a-token.lock");
        std::fs::write(&stale, b"owner")?;
        std::fs::write(&invalid, b"owner")?;

        let fresh = tool.reap_orphaned_cua_daemons(SystemTime::now())?;
        assert_eq!(fresh.preserved, vec![CUA_TOKEN.to_owned()]);
        assert_eq!(fresh.reaped.len(), 0);
        assert_eq!(fresh.invalid_markers, vec!["not-a-token.lock".to_owned()]);
        assert!(stale.is_file(), "an in-grace marker must be preserved");
        assert!(invalid.is_file(), "an invalid marker must never be removed");

        let aged = tool.reap_orphaned_cua_daemons(SystemTime::now() + Duration::from_secs(121))?;
        assert_eq!(aged.reaped, vec![CUA_TOKEN.to_owned()]);
        assert_eq!(aged.invalid_markers, vec!["not-a-token.lock".to_owned()]);
        assert!(!stale.exists(), "a stale marker must be reaped");
        assert!(invalid.is_file(), "an invalid marker must never be removed");

        #[cfg(unix)]
        {
            let planted = fixture.owner.join(format!("{CUA_OTHER_TOKEN}.lock"));
            let target = fixture.owner.join("target");
            std::fs::write(&target, b"owner")?;
            std::os::unix::fs::symlink(&target, &planted)?;
            let refused =
                tool.reap_orphaned_cua_daemons(SystemTime::now() + Duration::from_secs(600))?;
            assert_eq!(refused.preserved, vec![CUA_OTHER_TOKEN.to_owned()]);
            assert_eq!(refused.reaped.len(), 0);
            assert!(
                std::fs::symlink_metadata(&planted).is_ok(),
                "a symlinked marker must never be removed"
            );
            assert!(target.is_file(), "a symlink target must stay untouched");
        }
        Ok(())
    }

    #[tokio::test]
    async fn computer_use_desktop_actions_are_unchanged_without_a_cua_driver() -> CuaTestResult {
        let directory = TempDir::new()?;
        let ctx = test_context(directory.path(), SecretScope::in_memory());
        let backend = Arc::new(ScriptedBackend::new(PNG_FRAME_A, []));
        let tool = ComputerUseTool::new(
            Arc::clone(&backend) as Arc<dyn DesktopBackend>,
            Viewport::new(320, 200)?,
        );
        assert!(!tool.has_cua_driver());
        assert_eq!(tool.cua_driver_command(), None);

        let moved = tool
            .execute(
                json!({ "action": "mouse_move", "x": 10.0, "y": 20.0 }),
                &ctx,
            )
            .await?;
        assert!(!moved.is_error, "{moved:?}");
        assert_eq!(moved.metadata["action"], "mouse_move");
        let typed = tool
            .execute(json!({ "action": "type", "text": "hello" }), &ctx)
            .await?;
        assert_eq!(typed.metadata["characters"], json!(5));
        let captured = tool
            .execute(json!({ "action": "screenshot", "full_page": false }), &ctx)
            .await?;
        assert_eq!(captured.metadata["mime_type"], "image/png");

        let error = tool
            .preflight_cua_driver()
            .err()
            .ok_or("an unattached driver was accepted")?;
        assert!(matches!(error, HermesError::Config(_)), "{error}");
        assert!(tool.start_cua_daemon(CUA_TOKEN).is_err());
        assert!(tool.reap_orphaned_cua_daemons(SystemTime::now()).is_err());

        let fixture = cua_fixture()?;
        let runtime = Arc::new(CuaDriverRuntime::new(
            fixture.runner.clone(),
            cua_config(&fixture)?,
        ));
        let mut daemon = runtime.start_daemon(CUA_TOKEN)?;
        let error = tool
            .stop_cua_daemon(&mut daemon)
            .err()
            .ok_or("an unattached driver still stopped a daemon")?;
        assert!(matches!(error, HermesError::Config(_)), "{error}");
        Ok(())
    }

    /// Driver host that fails with a credential-bearing diagnostic.
    struct FailingCuaHost;

    impl CuaDriverHost for FailingCuaHost {
        fn preflight(&self) -> HermesResult<CuaDriverContractStatus> {
            Err(HermesError::Tool(
                "driver failed at https://user:cua-driver-pw@driver.example.test/v1?session=opaque-session-42 while cua-driver-secret-5513 was loaded"
                    .to_owned(),
            ))
        }

        fn start_daemon(&self, _token: &str) -> HermesResult<EmbeddedCuaDaemon> {
            Err(HermesError::Tool("driver start failed".to_owned()))
        }

        fn stop_daemon(&self, _daemon: &mut EmbeddedCuaDaemon) -> HermesResult<()> {
            Err(HermesError::Tool("driver stop failed".to_owned()))
        }

        fn reap_orphans(&self, _now: SystemTime) -> HermesResult<CuaOrphanReaperReport> {
            Err(HermesError::Tool("driver reap failed".to_owned()))
        }

        fn driver_command(&self) -> &Path {
            Path::new("/opt/CuaDriver.app/Contents/MacOS/cua-driver")
        }
    }

    #[test]
    fn computer_use_cua_driver_errors_are_redacted_at_the_tool_boundary() -> CuaTestResult {
        let mut scope = SecretScope::in_memory();
        scope.set("CUA_DRIVER_SECRET", "cua-driver-secret-5513")?;
        let tool = ComputerUseTool::new(
            Arc::new(SerializingBackend::default()) as Arc<dyn DesktopBackend>,
            Viewport::default(),
        )
        .with_redactor(VaultPreviewRedactor::with_secrets(Arc::new(scope)))
        .with_cua_driver_host(Arc::new(FailingCuaHost));

        let error = tool
            .preflight_cua_driver()
            .err()
            .ok_or("the failing driver host was accepted")?;
        assert!(matches!(error, HermesError::Tool(_)), "{error}");
        let rendered = error.to_string();
        assert!(!rendered.contains("cua-driver-secret-5513"), "{rendered}");
        assert!(!rendered.contains("cua-driver-pw"), "{rendered}");
        assert!(!rendered.contains("opaque-session-42"), "{rendered}");
        assert!(!rendered.contains("user:"), "{rendered}");
        assert!(
            rendered.contains("https://driver.example.test"),
            "{rendered}"
        );
        Ok(())
    }
}
