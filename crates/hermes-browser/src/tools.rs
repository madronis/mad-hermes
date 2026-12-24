//! Hermes browser and desktop tool adapters.

#![allow(clippy::unnecessary_literal_bound)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_tools::{Tool, ToolContext, ToolResult};
// Re-exported so the crate-level path for the shared delivery metadata
// fields stays stable now that the contract lives in `hermes-tools`.
pub use hermes_tools::{SCREENSHOT_DELIVERY_PENDING_FIELD, SCREENSHOT_DELIVERY_TICKET_FIELD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use url::Url;

use crate::cdp::{BrowserContextRegistry, CDP_CLOSE_TIMEOUT, dom_snapshot_untruncated};
use crate::real_profile::ensure_real_profile_route;
use crate::run_steps::{
    BatchStep, LeaseFence, LostReply, MAX_BATCH_STEPS, SessionLeaseFence, StepBatch,
    StepDispatcher, StepErrorKind, StepVerdict, UNCERTAIN_OUTCOME_NOTE, run_steps as execute_steps,
};
use crate::screenshot_dedup::{FrameKey, ScreenshotDelivery, ScreenshotLedger};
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
        }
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
            "screenshot" => self.screenshot(args, ctx).await,
            "click" => self.click(args, ctx).await,
            "type" => self.type_text(args, ctx).await,
            "evaluate" => self.evaluate(args, ctx).await,
            "dialog" => self.dialog(args, ctx).await,
            "tabs" => self.tabs(args, ctx).await,
            "close" => self.close(args, ctx).await,
            other => Err(HermesError::Validation(format!(
                "unknown browser action '{other}'; expected open, navigate, snapshot, screenshot, click, type, evaluate, dialog, tabs, or close"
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
            &self.redactor,
            ctx,
        )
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
                    "enum": ["open", "navigate", "snapshot", "screenshot", "click", "type", "evaluate", "dialog", "tabs", "close"]
                },
                "tab": {"type": "string", "default": DEFAULT_TAB},
                "url": {"type": "string", "description": "Absolute HTTP(S) URL or about:blank for navigate."},
                "max_chars": {"type": "integer", "minimum": 1, "maximum": MAX_DOM_SNAPSHOT_CHARS},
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
}

impl MouseButton {
    /// Return the CDP wire name for this button.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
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

    /// Press and release one named key or Unicode character.
    async fn key(&self, key: &str) -> HermesResult<()>;

    /// Scroll at a viewport coordinate using CSS-pixel wheel deltas.
    async fn scroll(&self, x: f64, y: f64, delta_x: f64, delta_y: f64) -> HermesResult<()>;

    /// Capture a PNG screenshot as base64 without a data-URL prefix.
    async fn screenshot(&self, full_page: bool) -> HermesResult<String>;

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

    async fn type_text(&self, text: &str) -> HermesResult<()> {
        self.begin_input();
        required_text_value(text, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        self.note_input_reply(self.transport.type_text(text).await)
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

    fn take_last_verdict(&self) -> StepVerdict {
        if self.lost_input_reply.swap(0, Ordering::SeqCst) == 1 {
            StepVerdict::Uncertain
        } else {
            StepVerdict::Ok
        }
    }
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

/// Coordinate-bounded, secret-safe desktop and browser computer-use tool.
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

    fn check_lease(&self) -> HermesResult<()> {
        self.lease_fence
            .check()
            .map_err(|error| HermesError::Cancelled(error.to_string()))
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
                | "left_click"
                | "right_click"
                | "double_click"
                | "type"
                | "key"
                | "scroll"
        );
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
        let result = self.execute_action_inner(action, args, ctx).await;
        if !input_action {
            return result;
        }
        // Drain the verdict the input left behind so it cannot leak into a
        // later action or batch, then report a lost reply in this result.
        let verdict = self.backend.take_last_verdict();
        match result {
            Ok(result) if verdict != StepVerdict::Uncertain => Ok(result),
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
    /// Batch steps are fenced by [`execute_steps`] immediately before dispatch,
    /// so [`ComputerUseStepDispatcher`] calls this directly; a second check
    /// here would race a takeover and collapse the human-has-control abort
    /// into an ordinary step failure.
    async fn execute_action_inner(
        &self,
        action: &str,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        Viewport::new(self.viewport.width, self.viewport.height)?;
        match action {
            "mouse_move" => self.mouse_move(args, ctx).await,
            "left_click" => {
                self.click_action(args, ctx, MouseButton::Left, 1, "left_click")
                    .await
            }
            "right_click" => {
                self.click_action(args, ctx, MouseButton::Right, 1, "right_click")
                    .await
            }
            "double_click" => {
                self.click_action(args, ctx, MouseButton::Left, 2, "double_click")
                    .await
            }
            "type" => self.type_action(args, ctx).await,
            "key" => self.key_action(args, ctx).await,
            "scroll" => self.scroll_action(args, ctx).await,
            "screenshot" => self.screenshot_action(args, ctx).await,
            "annotate_preview" => self.annotate_action(args, ctx).await,
            "run_steps" => self.run_steps_action(args, ctx).await,
            other => Err(HermesError::Validation(format!(
                "unknown computer_use action '{other}'; expected mouse_move, left_click, right_click, double_click, type, key, scroll, screenshot, annotate_preview, or run_steps"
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
        let dispatcher = ComputerUseStepDispatcher { tool: self, ctx };
        let receipt = execute_steps(&batch, &dispatcher, self.lease_fence.as_ref())
            .await
            .map_err(|error| HermesError::Cancelled(error.to_string()))?;
        let failed = !receipt.succeeded();
        let mut result = self.redacted_output(receipt.to_json(), ctx)?;
        result.is_error = failed;
        Ok(result)
    }

    async fn mouse_move(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "x", "y"])?;
        let (x, y) = self.coordinates(args)?;
        self.backend.mouse_move(x, y).await?;
        self.redacted_output(json!({"action": "mouse_move", "x": x, "y": y}), ctx)
    }

    async fn click_action(
        &self,
        args: &Value,
        ctx: &ToolContext,
        button: MouseButton,
        click_count: u8,
        action: &str,
    ) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "x", "y"])?;
        let (x, y) = self.coordinates(args)?;
        self.backend.click(x, y, button, click_count).await?;
        self.redacted_output(
            json!({
                "action": action,
                "x": x,
                "y": y,
                "button": button.as_str(),
                "click_count": click_count,
            }),
            ctx,
        )
    }

    async fn type_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "text"])?;
        let text = required_text(args, "text", MAX_DOM_SNAPSHOT_CHARS)?;
        self.backend.type_text(text).await?;
        self.redacted_output(
            json!({"action": "type", "characters": text.chars().count()}),
            ctx,
        )
    }

    async fn key_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "key"])?;
        let raw = args.get("key").and_then(Value::as_str).ok_or_else(|| {
            HermesError::Validation("'key' must be a non-empty string".to_owned())
        })?;
        let key = required_key(raw)?;
        self.backend.key(key).await?;
        self.redacted_output(json!({"action": "key", "key": key}), ctx)
    }

    async fn scroll_action(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_fields(args, &["action", "x", "y", "delta_x", "delta_y"])?;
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
        let image = self.backend.screenshot(full_page).await?;
        // Fail closed on an oversized payload before it is hashed or cloned
        // into the output JSON.
        ensure_bounded_screenshot(&image)?;
        let target = if full_page { "page" } else { "viewport" };
        match self
            .screenshots
            .observe(ctx.session_id.as_str(), FrameKey::new(&image, target))
        {
            ScreenshotDelivery::Omit { .. } => self.redacted_output(
                json!({
                    "action": "screenshot",
                    "full_page": full_page,
                    "screen_unchanged": true,
                    "note": SCREEN_UNCHANGED_NOTE,
                }),
                ctx,
            ),
            ScreenshotDelivery::Deliver(ticket) => {
                let ticket_id = if ticket.is_tracked() {
                    Some(ticket.id().to_owned())
                } else {
                    None
                };
                match screenshot_output(
                    "screenshot",
                    None,
                    image,
                    full_page,
                    ticket_id.as_deref(),
                    &self.redactor,
                    ctx,
                ) {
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
    }

    fn coordinates(&self, args: &Value) -> HermesResult<(f64, f64)> {
        let x = required_f64(args, "x")?;
        let y = required_f64(args, "y")?;
        ensure_in_viewport(self.viewport, x, y)?;
        Ok((x, y))
    }

    fn redacted_output(&self, value: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        redacted_output(value, &self.redactor, &ctx.secrets)
    }
}

struct ComputerUseStepDispatcher<'a> {
    tool: &'a ComputerUseTool,
    ctx: &'a ToolContext,
}

#[async_trait]
impl StepDispatcher for ComputerUseStepDispatcher<'_> {
    async fn dispatch(&self, step: &BatchStep) -> Result<StepVerdict, StepErrorKind> {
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
                    return Ok(StepVerdict::Uncertain);
                }
                return Err(step_error_kind(&error));
            }
        };
        step_verdict(&result, self.tool.backend.as_ref())
    }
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
        "Perform bounded mouse, keyboard, scroll, screenshot, and annotated-preview actions through an isolated desktop backend."
    }

    fn toolset(&self) -> &str {
        "computer_use"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["mouse_move", "left_click", "right_click", "double_click", "type", "key", "scroll", "screenshot", "annotate_preview", "run_steps"]
                },
                "x": {"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.width},
                "y": {"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.height},
                "text": {"type": "string", "maxLength": MAX_DOM_SNAPSHOT_CHARS},
                "key": {"type": "string", "description": "One Unicode character or Enter, Escape, Tab, Backspace, Delete, Space, Home, End, PageUp, PageDown, or an arrow key."},
                "delta_x": {"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA},
                "delta_y": {"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA},
                "full_page": {"type": "boolean"},
                "annotation": {"type": "string", "maxLength": MAX_ANNOTATION_CHARS},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["mouse_move", "left_click", "right_click", "double_click", "type", "key", "scroll"]
                            },
                            "x": {"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.width},
                            "y": {"type": "number", "minimum": 0, "exclusiveMaximum": self.viewport.height},
                            "text": {"type": "string", "minLength": 1, "maxLength": MAX_DOM_SNAPSHOT_CHARS},
                            "key": {"type": "string", "minLength": 1},
                            "delta_x": {"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA},
                            "delta_y": {"type": "number", "minimum": -MAX_SCROLL_DELTA, "maximum": MAX_SCROLL_DELTA}
                        },
                        "required": ["action"],
                        "additionalProperties": false
                    },
                    "minItems": 1,
                    "maxItems": MAX_BATCH_STEPS
                }
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    fn prepare_approval(
        &self,
        args: &Value,
        _ctx: &ToolContext,
    ) -> HermesResult<Option<hermes_tools::PreparedApproval>> {
        let action = normalized_action(args)?;
        if action == "run_steps" {
            StepBatch::preflight(args, self.viewport)
                .map_err(|error| HermesError::Validation(error.to_string()))?;
        }
        Ok(None)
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
}

impl ComputerUseTool {
    /// Normalize and dispatch one action; [`ComputerUseTool::execute`] redacts
    /// every propagated error.
    async fn execute_validated(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        ensure_real_profile_route(&ctx.hermes_home)?;
        let action = normalized_action(args)?;
        self.execute_action(action.as_str(), args, ctx).await
    }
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

#[allow(clippy::needless_pass_by_value)]
fn screenshot_output(
    action: &str,
    tab: Option<(&str, &str)>,
    image_base64: String,
    full_page: bool,
    delivery_ticket: Option<&str>,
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
    if let Some(ticket) = delivery_ticket
        && let Value::Object(fields) = &mut value
    {
        fields.insert(
            SCREENSHOT_DELIVERY_PENDING_FIELD.to_owned(),
            Value::Bool(true),
        );
        fields.insert(
            SCREENSHOT_DELIVERY_TICKET_FIELD.to_owned(),
            Value::String(ticket.to_owned()),
        );
    }
    redacted_screenshot_output(value, redactor, &ctx.secrets)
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
fn redacted_screenshot_output(
    value: Value,
    redactor: &VaultPreviewRedactor,
    secrets: &SecretScope,
) -> HermesResult<ToolResult> {
    let value = redactor.redact_json_with_scope_exempt_image(&value, secrets);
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

/// Strip userinfo, query strings, and fragments from URL-shaped substrings.
///
/// Applied after scope and credential-shape redaction so an error echoing a
/// navigated URL cannot disclose embedded credentials or query parameters
/// even when they match no registered secret. The scheme, host, and explicit
/// port are retained for diagnostics.
fn scrub_url_credentials(message: &str) -> String {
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
            | "left_click"
            | "right_click"
            | "double_click"
            | "type"
            | "key"
            | "scroll"
            | "screenshot"
            | "annotate_preview"
            | "run_steps"
    ) {
        return Ok(action);
    }
    Err(HermesError::Validation(format!(
        "unknown computer_use action '{action}'; expected mouse_move, left_click, right_click, double_click, type, key, scroll, screenshot, annotate_preview, or run_steps"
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

/// Trim and parse a `key` argument exactly as it is dispatched to the backend.
///
/// Shared with batch preflight in [`crate::run_steps`] so single actions and
/// batch steps accept and reject exactly the same keys.
pub(crate) fn required_key(raw: &str) -> HermesResult<&str> {
    let key = raw.trim();
    if key.is_empty() {
        return Err(HermesError::Validation(
            "'key' must be a non-empty string".to_owned(),
        ));
    }
    KeyStroke::parse(key)?;
    Ok(key)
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
        assert_eq!(actions.len(), 10);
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

        let receipt = execute_steps(&batch, &dispatcher, &crate::run_steps::AllowAllLease)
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
}
