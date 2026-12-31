//! Truncation seams, billing classification, stopped children, prompt guidance, and auth routes.
//!
//! This module ports the pure behavioral contracts around continuation joins,
//! Anthropic spend-cap billing errors, deliberate subagent stops, GPT reply
//! guidance, device-code backoff, MiniMax approval URLs, headless Nous sign-in
//! instructions, and `${VAR}` route preservation when dashboard settings save.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use hermes_providers::responses::{
    CONTENT_FILTER_REASON, StreamEndKind, StreamEnding, classify_responses_value_ending,
};
use serde_json::Value;

use crate::turn_retry_receipt::{CODEX_RECONNECTING_NOTICE, STREAM_RECONNECTING_NOTICE};

/// Minimum overlap length before a continuation seam deduplicates repeated text.
pub const MIN_CONTINUATION_OVERLAP: usize = 32;

/// RFC 8628 `slow_down` growth step in seconds.
pub const DEVICE_CODE_SLOW_DOWN_STEP: u64 = 5;

/// Maximum device-code poll interval in seconds.
pub const DEVICE_CODE_MAX_INTERVAL: u64 = 30;

/// Platforms where progress notes would leak into a program's API stream.
pub const NO_PROGRESS_NOTES_PLATFORMS: &[&str] = &[
    "api_server",
    "curator",
    "batch",
    "homeassistant",
    "raft",
    "a2a",
];

/// GPT guidance asking for complete answers and sparing progress updates.
pub const GPT_REPLY_GUIDANCE: &str = "# Answers and updates\n\
Answer the question first, then give what the user needs to act on it: the default that applies, the setting or command that changes it, the exception likely to catch them, and how to check. Look at the real code, config or data in reach before you answer from general knowledge. A one-line factual question gets a one-line answer; otherwise be as short as a complete answer allows. Write for someone who has not seen your work: no shorthand from your notes, and explain a term the first time.\n\
When a request needs tools, first say in a sentence what you are going to check. On longer work, send a short update when you learn something that matters, about once a minute. That is not narrating tool calls; skip play-by-play of single calls. The final answer must stand on its own, because earlier updates are collapsed.";

/// Return the last `count` Unicode scalar values of `text`.
fn last_chars(text: &str, count: usize) -> &str {
    if count == 0 {
        return "";
    }
    text.char_indices()
        .rev()
        .nth(count - 1)
        .map_or(text, |(index, _)| &text[index..])
}

/// Longest continuation prefix that repeats the previous suffix.
pub fn continuation_overlap_length(previous: &str, continuation: &str) -> usize {
    let previous_chars: Vec<char> = previous.chars().collect();
    let continuation_chars: Vec<char> = continuation.chars().collect();
    if previous_chars.len() < MIN_CONTINUATION_OVERLAP
        || continuation_chars.len() < MIN_CONTINUATION_OVERLAP
    {
        return 0;
    }
    let mut prefix = vec![0_usize; continuation_chars.len()];
    let mut matched = 0_usize;
    for (index, &current) in continuation_chars.iter().enumerate().skip(1) {
        while matched > 0 && current != continuation_chars[matched] {
            matched = prefix[matched - 1];
        }
        if current == continuation_chars[matched] {
            matched += 1;
            prefix[index] = matched;
        }
    }
    matched = 0;
    let last_index = previous_chars.len() - 1;
    for (index, current) in previous_chars.iter().enumerate() {
        while matched > 0 && *current != continuation_chars[matched] {
            matched = prefix[matched - 1];
        }
        if *current == continuation_chars[matched] {
            matched += 1;
            if matched == continuation_chars.len() {
                if index == last_index {
                    return matched;
                }
                matched = prefix[matched - 1];
            }
        }
    }
    if matched >= MIN_CONTINUATION_OVERLAP {
        matched
    } else {
        0
    }
}

/// Join continuation fragments, verbatim after a real output-limit cut.
///
/// A loose seam (`true`) is a stream interrupt or a stop misread as a length
/// cut: repeated overlap is removed and glued words get a newline. A real cut
/// (`false`) resumes at the exact cut point so JSON string values stay intact.
pub fn join_truncated_parts(parts: &[(String, bool)]) -> String {
    let mut joined = String::new();
    let mut previous_loose = false;
    for (part, seam_loose) in parts {
        let part_chars = part.chars().count();
        let tail = last_chars(&joined, part_chars);
        let overlap = continuation_overlap_length(tail, part);
        let needs_separator = previous_loose != (overlap != 0)
            && joined
                .chars()
                .last()
                .is_some_and(|character| !character.is_whitespace())
            && part
                .chars()
                .next()
                .is_some_and(|character| !character.is_whitespace());
        if needs_separator {
            joined.push('\n');
        }
        if previous_loose {
            for character in part.chars().skip(overlap) {
                joined.push(character);
            }
        } else {
            joined.push_str(part);
        }
        previous_loose = *seam_loose;
    }
    joined
}

/// Marker carried by a persisted continuation fragment row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragmentMarker {
    /// Ordinary transcript row, not a continuation fragment.
    None,
    /// A real output-limit cut.
    Cut,
    /// A loose seam: stream interrupt or stop misread as length.
    Loose,
}

/// One persisted transcript row relevant to continuation rebuilding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FragmentRow {
    /// Message role.
    pub role: String,
    /// Text content.
    pub content: String,
    /// Continuation marker carried by the row.
    pub marker: FragmentMarker,
}

/// Loose-seam decision for a new continuation fragment.
pub fn continuation_seam_loose(is_partial_stub: bool, stop_read_as_length: bool) -> bool {
    is_partial_stub || stop_read_as_length
}

/// Marker recorded on a continuation row for a loose or exact seam.
pub fn continuation_marker(loose: bool) -> FragmentMarker {
    if loose {
        FragmentMarker::Loose
    } else {
        FragmentMarker::Cut
    }
}

/// Read continuation fragments directly from persisted message rows.
pub fn continuation_parts_from_rows(messages: &[FragmentRow]) -> Vec<(String, bool)> {
    messages
        .iter()
        .filter_map(|message| match message.marker {
            FragmentMarker::None => None,
            FragmentMarker::Cut => {
                (!message.content.is_empty()).then(|| (message.content.clone(), false))
            }
            FragmentMarker::Loose => {
                (!message.content.is_empty()).then(|| (message.content.clone(), true))
            }
        })
        .collect()
}

/// A tool round answered a pending cut: the later text starts on its own line.
pub fn loosen_open_seam(messages: &mut [FragmentRow], parts: &mut [(String, bool)]) {
    let Some(last) = parts.last_mut() else {
        return;
    };
    last.1 = true;
    for message in messages.iter_mut().rev() {
        if message.marker != FragmentMarker::None {
            message.marker = FragmentMarker::Loose;
            break;
        }
    }
}

/// Stable failover reason categories used by API error classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailoverReason {
    /// Transient authentication failure.
    Auth,
    /// Authentication failed permanently; a fresh sign-in is required.
    AuthPermanent,
    /// Account or workspace spend cap exhausted.
    Billing,
    /// Provider or account rate limit.
    RateLimit,
    /// Malformed request.
    FormatError,
    /// Unclassified provider error.
    Unknown,
}

/// Structured classification of one provider API error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifiedError {
    /// Why the call failed.
    pub reason: FailoverReason,
    /// HTTP status code when known.
    pub status_code: Option<u16>,
    /// Provider identifier.
    pub provider: String,
    /// Model identifier.
    pub model: String,
    /// Error text used for matching.
    pub message: String,
    /// Whether retrying unchanged can succeed.
    pub retryable: bool,
    /// Whether another provider credential/model should serve the request.
    pub should_fallback: bool,
    /// Whether the current credential should be rotated.
    pub should_rotate_credential: bool,
}

/// Billing exhaustion substrings, including Anthropic account and workspace caps.
pub const BILLING_PATTERNS: &[&str] = &[
    "insufficient credits",
    "insufficient_quota",
    "insufficient balance",
    "credit balance",
    "credits exhausted",
    "credits have been exhausted",
    "requires available credits",
    "account balance is too low",
    "no usable credits",
    "top up your credits",
    "payment required",
    "billing hard limit",
    "exceeded your current quota",
    "account is deactivated",
    "plan does not include",
    "out of extra usage",
    "out of funds",
    "run out of funds",
    "balance_depleted",
    "insufficient funds",
    "can only afford",
    "specified api usage limits",
    "specified workspace api usage limits",
    "budget limit exceeded",
    "model_not_supported_on_free_tier",
    "not available on the free tier",
    "isn't available on the free tier",
    "hard billing limit",
];

/// Classify an API error, matching Anthropic spend caps before format errors.
pub fn classify_api_error(
    status_code: Option<u16>,
    message: &str,
    body: Option<&str>,
    provider: &str,
    model: &str,
) -> ClassifiedError {
    let combined = match body {
        Some(body_text) => format!("{message} {body_text}").to_lowercase(),
        None => message.to_lowercase(),
    };
    if BILLING_PATTERNS
        .iter()
        .any(|pattern| combined.contains(pattern))
    {
        return ClassifiedError {
            reason: FailoverReason::Billing,
            status_code,
            provider: provider.to_owned(),
            model: model.to_owned(),
            message: message.to_owned(),
            retryable: false,
            should_fallback: true,
            should_rotate_credential: true,
        };
    }
    if status_code == Some(400) || combined.contains("invalid_request_error") {
        return ClassifiedError {
            reason: FailoverReason::FormatError,
            status_code,
            provider: provider.to_owned(),
            model: model.to_owned(),
            message: message.to_owned(),
            retryable: false,
            should_fallback: false,
            should_rotate_credential: false,
        };
    }
    if matches!(status_code, Some(401 | 403)) {
        return ClassifiedError {
            reason: FailoverReason::Auth,
            status_code,
            provider: provider.to_owned(),
            model: model.to_owned(),
            message: message.to_owned(),
            retryable: false,
            should_fallback: true,
            should_rotate_credential: true,
        };
    }
    if status_code == Some(429) || combined.contains("rate limit") {
        return ClassifiedError {
            reason: FailoverReason::RateLimit,
            status_code,
            provider: provider.to_owned(),
            model: model.to_owned(),
            message: message.to_owned(),
            retryable: true,
            should_fallback: false,
            should_rotate_credential: true,
        };
    }
    ClassifiedError {
        reason: FailoverReason::Unknown,
        status_code,
        provider: provider.to_owned(),
        model: model.to_owned(),
        message: message.to_owned(),
        retryable: true,
        should_fallback: false,
        should_rotate_credential: false,
    }
}

/// Who deliberately stopped a subagent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoppedBy {
    /// A person pressed Stop or used the agents overlay/RPC.
    User,
    /// The parent model called `delegate_task(action='stop')`.
    Parent,
}

impl StoppedBy {
    /// Stable wire value recorded in `stopped_by`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Parent => "parent",
        }
    }

    fn wording(self) -> &'static str {
        match self {
            Self::User => "the user",
            Self::Parent => "you (delegate_task action='stop')",
        }
    }
}

/// Parent-visible outcome of one subagent task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentResultEntry {
    /// Final status: completed, failed, interrupted, or timeout.
    pub status: String,
    /// Stable exit reason.
    pub exit_reason: String,
    /// Last usable assistant summary.
    pub summary: String,
    /// Failure or deliberate-cancellation explanation.
    pub error: Option<String>,
    /// Who deliberately stopped the child, when applicable.
    pub stopped_by: Option<StoppedBy>,
    /// Whether the run exhausted its iteration budget.
    pub truncated: bool,
}

/// Inputs used to build one parent-visible subagent result entry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResultEntryInput<'a> {
    /// Whether the child was interrupted.
    pub interrupted: bool,
    /// Whether the child failed explicitly.
    pub failed: bool,
    /// Explicit error text from the child loop.
    pub error: Option<&'a str>,
    /// Whether the child completed its run.
    pub completed: bool,
    /// Child final response or placeholder.
    pub final_response: &'a str,
    /// Last real assistant text before interruption.
    pub partial: Option<&'a str>,
    /// Heartbeat stale-stop threshold in seconds, when the watchdog stopped it.
    pub stale_stop_seconds: Option<u64>,
    /// Deliberate stop stamp on the child.
    pub stopped_by: Option<StoppedBy>,
}

/// Build the parent-visible result entry for a stopped or finished subagent.
pub fn build_result_entry(input: &ResultEntryInput<'_>) -> SubagentResultEntry {
    let mut summary = input.final_response.to_owned();
    let usable_summary = !summary.is_empty() && summary.trim() != "(empty)";
    let mut interrupt_note = String::new();
    let stopped_by = if input.interrupted && input.stale_stop_seconds.is_none() {
        input.stopped_by
    } else {
        None
    };
    let (status, exit_reason) = if input.interrupted {
        if let Some(partial) = input.partial {
            let trimmed = partial.trim();
            let placeholder = trimmed.is_empty()
                || trimmed == summary.trim()
                || trimmed == "Operation interrupted.";
            if !placeholder {
                summary.trim().clone_into(&mut interrupt_note);
                trimmed.clone_into(&mut summary);
            }
        }
        if let Some(stale_after) = input.stale_stop_seconds {
            interrupt_note = format!(
                "Subagent stopped making progress - no activity for {stale_after}s (heartbeat stale threshold); it was stopped."
            );
            ("timeout".to_owned(), "timeout".to_owned())
        } else if let Some(who) = stopped_by {
            let mut note = format!(
                "Stopped by {} before it finished. This was a deliberate cancellation, not a failure: do not re-dispatch or retry this task unless the user asks for it.",
                who.wording()
            );
            if !interrupt_note.is_empty() {
                note.push_str(" (");
                note.push_str(&interrupt_note);
                note.push(')');
            }
            interrupt_note = note;
            ("interrupted".to_owned(), "interrupted".to_owned())
        } else {
            ("interrupted".to_owned(), "interrupted".to_owned())
        }
    } else if input.failed || input.error.is_some() {
        ("failed".to_owned(), "error".to_owned())
    } else {
        let reason = if input.completed {
            "completed"
        } else {
            "max_iterations"
        };
        let state = if usable_summary {
            "completed"
        } else {
            "failed"
        };
        (state.to_owned(), reason.to_owned())
    };
    let error = if status == "failed" {
        Some(
            input
                .error
                .unwrap_or("Subagent did not produce a response.")
                .to_owned(),
        )
    } else if interrupt_note.is_empty() {
        None
    } else {
        Some(interrupt_note)
    };
    let truncated = exit_reason == "max_iterations";
    SubagentResultEntry {
        status,
        exit_reason,
        summary,
        error,
        stopped_by,
        truncated,
    }
}

/// Whether `model` is a GPT or Codex family identifier.
pub fn model_is_gpt_like(model: &str) -> bool {
    let lowered = model.to_ascii_lowercase();
    lowered.contains("gpt") || lowered.contains("codex")
}

/// Whether a GPT turn should receive the answers-and-updates block.
///
/// Only attended sessions with tools, a person reading progress notes, and a
/// non-one-shot run receive the block.
pub fn gpt_reply_guidance_applies(
    model: &str,
    platform: Option<&str>,
    oneshot: bool,
    attended_follow_through: bool,
    has_tools: bool,
) -> bool {
    if !has_tools || !attended_follow_through || oneshot || !model_is_gpt_like(model) {
        return false;
    }
    match platform {
        Some(platform_name) => !NO_PROGRESS_NOTES_PLATFORMS
            .iter()
            .any(|excluded| platform_name.eq_ignore_ascii_case(excluded)),
        None => true,
    }
}

/// The GPT reply guidance block, when it applies to this turn.
pub fn gpt_guidance_block(
    model: &str,
    platform: Option<&str>,
    oneshot: bool,
    attended_follow_through: bool,
    has_tools: bool,
) -> Option<&'static str> {
    gpt_reply_guidance_applies(model, platform, oneshot, attended_follow_through, has_tools)
        .then_some(GPT_REPLY_GUIDANCE)
}

/// Mutable RFC 8628 device-code polling cadence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DevicePollBackoff {
    interval_seconds: u64,
}

impl DevicePollBackoff {
    /// Start polling at `initial_interval_seconds`.
    pub fn new(initial_interval_seconds: u64) -> Self {
        Self {
            interval_seconds: initial_interval_seconds,
        }
    }

    /// Current poll interval in seconds.
    pub fn interval_seconds(&self) -> u64 {
        self.interval_seconds
    }

    /// Wait for an `authorization_pending` response, keeping the cadence.
    pub fn authorization_pending(&self, remaining_seconds: u64) -> u64 {
        self.interval_seconds.min(remaining_seconds)
    }

    /// Grow the interval by five seconds after `slow_down`, capped at 30s.
    pub fn slow_down(&mut self, remaining_seconds: u64) -> u64 {
        self.interval_seconds = self
            .interval_seconds
            .saturating_add(DEVICE_CODE_SLOW_DOWN_STEP)
            .min(DEVICE_CODE_MAX_INTERVAL);
        self.interval_seconds.min(remaining_seconds)
    }
}

/// One scripted token endpoint response used to simulate polling cadence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceTokenResponse {
    /// The user has not approved yet.
    AuthorizationPending,
    /// The client must back off and poll more slowly.
    SlowDown,
    /// The device code was approved and a token was returned.
    Success,
}

/// Why a simulated device-code poll ended without success.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePollError {
    /// The device code expired before a success response arrived.
    Expired,
}

/// Compute the waits a device-code poller chooses for a scripted response list.
pub fn device_poll_sleeps(
    initial_interval_seconds: u64,
    expires_in_seconds: u64,
    responses: &[DeviceTokenResponse],
) -> Result<Vec<u64>, DevicePollError> {
    let mut backoff = DevicePollBackoff::new(initial_interval_seconds);
    let mut remaining = expires_in_seconds;
    let mut sleeps = Vec::new();
    for response in responses {
        match response {
            DeviceTokenResponse::Success => return Ok(sleeps),
            DeviceTokenResponse::AuthorizationPending => {
                if remaining == 0 {
                    return Err(DevicePollError::Expired);
                }
                let wait = backoff.authorization_pending(remaining);
                sleeps.push(wait);
                remaining = remaining.saturating_sub(wait);
            }
            DeviceTokenResponse::SlowDown => {
                if remaining == 0 {
                    return Err(DevicePollError::Expired);
                }
                let wait = backoff.slow_down(remaining);
                sleeps.push(wait);
                remaining = remaining.saturating_sub(wait);
            }
        }
    }
    Err(DevicePollError::Expired)
}

/// Rewrite MiniMax's stale approval URL host while keeping its path and query.
pub fn normalize_minimax_verification_uri(uri: &str) -> String {
    let Some(scheme_end) = uri.find("://") else {
        return uri.to_owned();
    };
    let scheme = &uri[..scheme_end];
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return uri.to_owned();
    }
    let rest = &uri[scheme_end + 3..];
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if !authority.eq_ignore_ascii_case("www.minimax.io") {
        return uri.to_owned();
    }
    let after_authority = &rest[authority_end..];
    let path_end = after_authority
        .find(['?', '#'])
        .unwrap_or(after_authority.len());
    let path = &after_authority[..path_end];
    if path.trim_end_matches('/') != "/oauth-authorize" {
        return uri.to_owned();
    }
    format!("{scheme}://platform.minimax.io{after_authority}")
}

/// Host platform class for browser availability checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostPlatform {
    /// Linux or another X11/Wayland desktop.
    Linux,
    /// macOS desktop.
    Macos,
    /// Windows desktop.
    Windows,
}

/// Environment facts used to decide whether a graphical browser can open.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BrowserEnvironment {
    /// Whether the shell or cloud IDE reports a remote session.
    pub is_remote_session: bool,
    /// Whether `$DISPLAY` is set and non-empty.
    pub has_display: bool,
    /// Whether `$WAYLAND_DISPLAY` is set and non-empty.
    pub has_wayland_display: bool,
    /// `$BROWSER` value, when set.
    pub browser: Option<String>,
    /// Name of the browser resolved by the host controller, when any.
    pub resolved_browser: Option<String>,
}

/// Whether a browser candidate names a terminal-hijacking console browser.
pub fn names_console_browser(value: &str) -> bool {
    let trimmed = value.trim();
    let token = trimmed.split_whitespace().next().unwrap_or("");
    let basename = token.rsplit(['/', '\\']).next().unwrap_or(token);
    matches!(
        basename.to_ascii_lowercase().as_str(),
        "w3m" | "lynx" | "links" | "links2" | "elinks" | "www-browser" | "browsh"
    )
}

/// Whether a graphical browser is likely available to open on this host.
pub fn can_open_graphical_browser(
    platform: HostPlatform,
    environment: &BrowserEnvironment,
) -> bool {
    if let Some(browser) = &environment.browser
        && !browser.is_empty()
        && names_console_browser(browser)
    {
        return false;
    }
    if platform == HostPlatform::Linux {
        let has_display = environment.has_display || environment.has_wayland_display;
        let has_browser_env = environment
            .browser
            .as_deref()
            .is_some_and(|value| !value.is_empty());
        if !has_display && !has_browser_env {
            return false;
        }
    }
    let Some(candidate) = environment.resolved_browser.as_deref() else {
        return false;
    };
    candidate.is_empty() || !names_console_browser(candidate)
}

/// Outcome of deciding whether the Nous device flow opens a browser or prints a link.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NousBrowserPlan {
    /// Whether the flow should call the browser opener.
    pub open_browser: bool,
    /// Whether the link must be opened on another device.
    pub use_separate_device: bool,
    /// Extra guidance lines printed after the verification URL and code.
    pub extra_instructions: Vec<String>,
}

/// Plan the Nous device-code verification display for the current host.
pub fn nous_device_browser_plan(
    open_browser: bool,
    platform: HostPlatform,
    environment: &BrowserEnvironment,
) -> NousBrowserPlan {
    let use_separate_device = open_browser
        && (environment.is_remote_session || !can_open_graphical_browser(platform, environment));
    let mut extra_instructions = Vec::new();
    if use_separate_device {
        extra_instructions
            .push("  Open this URL on a separate device (phone or laptop).".to_owned());
        extra_instructions
            .push("  The verification page may block requests from server IPs.".to_owned());
    }
    NousBrowserPlan {
        open_browser: open_browser && !use_separate_device,
        use_separate_device,
        extra_instructions,
    }
}

/// The prefix of `input` in which a complete `${VAR}` reference can occur.
///
/// Text after the final closing brace cannot contain a complete reference.
/// Restricting scans to this prefix avoids rescanning a long unclosed suffix.
pub fn env_ref_scan_text(input: &str) -> &str {
    input.rfind('}').map_or("", |end| {
        input.get(..end.saturating_add(1)).unwrap_or(input)
    })
}

/// Expand `${VAR}` and `${env:VAR}` references against a deterministic
/// environment map.
///
/// Whitespace inside `${ ... }` is ignored, an unknown or empty variable keeps
/// the reference verbatim, and each slice is visited once: the first unclosed
/// opening token is copied with the rest of the input verbatim and finishes
/// the scan in linear time.
pub fn expand_env_vars(input: &str, environment: &BTreeMap<String, String>) -> String {
    let mut output = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("${") {
        output.push_str(&rest[..start]);
        let after_start = &rest[start + 2..];
        let Some(end) = after_start.find('}') else {
            output.push_str(&rest[start..]);
            return output;
        };
        let name = after_start[..end].trim();
        let lookup = name.strip_prefix("env:").unwrap_or(name).trim();
        let whole_end = start + 2 + end + 1;
        if lookup.is_empty() {
            output.push_str(&rest[start..whole_end]);
        } else if let Some(value) = environment.get(lookup) {
            output.push_str(value);
        } else {
            output.push_str(&rest[start..whole_end]);
        }
        rest = &after_start[end + 1..];
    }
    output.push_str(rest);
    output
}

/// Model prefixes for which a supporting native host accepts `developer` role.
pub const DEVELOPER_ROLE_MODELS: &[&str] = &["gpt-5", "codex"];

/// Native hosts known to accept and preserve the `developer` message role.
pub const DEVELOPER_ROLE_HOSTS: &[&str] = &[
    "openai.com",
    "azure.com",
    "openrouter.ai",
    "nousresearch.com",
];

/// API role used for the system prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemPromptRole {
    /// Standard OpenAI-compatible system role.
    System,
    /// Higher-priority role accepted only by selected native hosts.
    Developer,
}

impl SystemPromptRole {
    /// Wire value for this role.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
        }
    }
}

/// Inputs to the system-role and prompt-cache compatibility decision.
#[derive(Debug, Clone, Default)]
pub struct RequestCompatInputs<'a> {
    /// Requested model identifier.
    pub model: &'a str,
    /// Explicit relay endpoint, blank when using the provider default.
    pub base_url: &'a str,
    /// Profile endpoint used when `base_url` is blank.
    pub profile_base_url: Option<&'a str>,
    /// Requested named provider, including any `custom:` prefix.
    pub requested_provider: &'a str,
    /// Optional model identifier used specifically for role selection.
    pub role_model: Option<&'a str>,
    /// Validated named-provider role declaration, when present.
    pub named_provider_system_role: Option<SystemPromptRole>,
    /// Call-site prompt-cache capability.
    pub supports_prompt_cache_key: bool,
    /// Profile prompt-cache capability, absent when no profile was resolved.
    pub profile_supports_prompt_cache_key: Option<bool>,
}

/// Compatibility choices made at the provider request boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestCompatDecision {
    /// Role to use for the system prompt.
    pub system_role: SystemPromptRole,
    /// Whether a prompt cache key may be sent.
    pub prompt_cache_key: bool,
}

fn base_url_host_matches(raw: &str, expected_host: &str) -> bool {
    let parsed = parse_url(raw.trim());
    hostname_of(parsed.authority).is_some_and(|host| {
        host == expected_host
            || host
                .strip_suffix(expected_host)
                .is_some_and(|prefix| prefix.ends_with('.'))
    })
}

/// Resolve relay-safe system role and prompt-cache behavior.
#[must_use]
pub fn resolve_request_compat(inputs: &RequestCompatInputs<'_>) -> RequestCompatDecision {
    let role_name = inputs
        .role_model
        .unwrap_or(inputs.model)
        .to_ascii_lowercase();
    let role_url = if inputs.base_url.trim().is_empty() {
        inputs.profile_base_url.unwrap_or_default()
    } else {
        inputs.base_url
    };
    let developer_capable_model = DEVELOPER_ROLE_MODELS
        .iter()
        .any(|prefix| role_name.contains(prefix));
    let host_honours_developer = role_url.trim().is_empty()
        || DEVELOPER_ROLE_HOSTS
            .iter()
            .any(|host| base_url_host_matches(role_url, host));
    let default_role = if developer_capable_model && host_honours_developer {
        SystemPromptRole::Developer
    } else {
        SystemPromptRole::System
    };
    let cache = inputs.profile_supports_prompt_cache_key.unwrap_or_else(|| {
        inputs.supports_prompt_cache_key || base_url_host_matches(inputs.base_url, "api.openai.com")
    });
    RequestCompatDecision {
        system_role: inputs.named_provider_system_role.unwrap_or(default_role),
        prompt_cache_key: cache,
    }
}

/// One case-aware named custom-provider model declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedProviderRoleDeclaration {
    /// Named custom-provider section.
    pub provider: String,
    /// Exact declared model name. A `_default` row is a section placeholder
    /// that never matches a requested model, and `*` carries no wildcard
    /// meaning: only the spelled model name matches.
    pub model: String,
    /// Explicit system role for that model.
    pub system_role: SystemPromptRole,
}

fn normalized_named_provider(provider: &str) -> String {
    let normalized = provider.trim().to_ascii_lowercase();
    normalized
        .strip_prefix("custom:")
        .unwrap_or(normalized.as_str())
        .to_owned()
}

/// Find the system role declared for one named-provider model.
///
/// Mirrors the upstream `_named_provider_role`: the requested provider is
/// normalized with or without a `custom:` prefix and must be non-empty, an
/// exact model name wins over an ASCII-case-insensitive match, `_default`
/// placeholder rows never match, and declaration order never decides (the
/// first exact match, then the first case-insensitive match, wins).
#[must_use]
pub fn named_provider_system_role(
    requested_provider: &str,
    model: &str,
    declarations: &[NamedProviderRoleDeclaration],
) -> Option<SystemPromptRole> {
    let wanted = normalized_named_provider(requested_provider);
    if wanted.is_empty() {
        return None;
    }
    let matches_provider =
        |entry: &NamedProviderRoleDeclaration| normalized_named_provider(&entry.provider) == wanted;
    declarations
        .iter()
        .find(|entry| matches_provider(entry) && entry.model == model && entry.model != "_default")
        .or_else(|| {
            declarations.iter().find(|entry| {
                matches_provider(entry)
                    && entry.model != "_default"
                    && entry.model.eq_ignore_ascii_case(model)
            })
        })
        .map(|entry| entry.system_role)
}

struct ParsedUrl<'a> {
    scheme: &'a str,
    authority: &'a str,
    path: &'a str,
    query: &'a str,
    had_query_delimiter: bool,
    has_scheme: bool,
}

fn parse_url(raw: &str) -> ParsedUrl<'_> {
    let (scheme, rest, has_scheme) = if let Some(position) = raw.find("://") {
        (&raw[..position], &raw[position + 3..], true)
    } else if let Some(stripped) = raw.strip_prefix("//") {
        ("", stripped, false)
    } else {
        ("", raw, false)
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let remainder = &rest[authority_end..];
    let before_fragment = match remainder.find('#') {
        Some(position) => &remainder[..position],
        None => remainder,
    };
    let (path, query, had_query_delimiter) = match before_fragment.find('?') {
        Some(position) => (
            &before_fragment[..position],
            &before_fragment[position + 1..],
            true,
        ),
        None => (before_fragment, "", false),
    };
    ParsedUrl {
        scheme,
        authority,
        path,
        query,
        had_query_delimiter,
        has_scheme,
    }
}

struct AuthorityParts<'a> {
    userinfo: Option<&'a str>,
    host: &'a str,
    port: Option<u16>,
}

fn split_authority(authority: &str) -> Option<AuthorityParts<'_>> {
    let (userinfo, hostport) = match authority.rfind('@') {
        Some(position) => (Some(&authority[..position]), &authority[position + 1..]),
        None => (None, authority),
    };
    let (host, port_text) = if hostport.starts_with('[') {
        let close = hostport.find(']')?;
        let host = &hostport[..=close];
        let remainder = &hostport[close + 1..];
        let port_digits = if let Some(stripped) = remainder.strip_prefix(':') {
            Some(stripped)
        } else if remainder.is_empty() {
            None
        } else {
            return None;
        };
        (host, port_digits)
    } else {
        match hostport.rfind(':') {
            Some(position) => (&hostport[..position], Some(&hostport[position + 1..])),
            None => (hostport, None),
        }
    };
    if host.is_empty() {
        return None;
    }
    let port = match port_text {
        Some(text) => Some(text.parse::<u16>().ok()?),
        None => None,
    };
    Some(AuthorityParts {
        userinfo,
        host,
        port,
    })
}

fn hostname_of(authority: &str) -> Option<String> {
    let parts = split_authority(authority)?;
    let host = if parts.host.starts_with('[') && parts.host.ends_with(']') {
        &parts.host[1..parts.host.len().saturating_sub(1)]
    } else {
        parts.host
    };
    Some(host.trim_end_matches('.').to_ascii_lowercase())
}

/// Canonicalize only proven-equivalent endpoint URL components.
pub fn normalize_route_base_url(raw: &str) -> String {
    if raw.is_empty() || raw.chars().any(|character| u32::from(character) <= 0x20) {
        return raw.to_owned();
    }
    let parsed = parse_url(raw);
    if !parsed.has_scheme || parsed.scheme.is_empty() {
        return raw.to_owned();
    }
    let Some(parts) = split_authority(parsed.authority) else {
        return raw.to_owned();
    };
    let scheme = parsed.scheme.to_ascii_lowercase();
    let bracketed = parts.host.starts_with('[');
    let raw_host = if bracketed && parts.host.ends_with(']') {
        &parts.host[1..parts.host.len().saturating_sub(1)]
    } else {
        parts.host
    };
    if raw_host.is_empty() {
        return raw.to_owned();
    }
    let mut host = if let Some(position) = raw_host.find('%') {
        format!(
            "{}%{}",
            raw_host[..position].to_ascii_lowercase(),
            &raw_host[position + 1..]
        )
    } else {
        raw_host.to_ascii_lowercase()
    };
    if bracketed || host.contains(':') {
        host = format!("[{host}]");
    }
    if let Some(port) = parts.port {
        let default = (scheme == "http" && port == 80) || (scheme == "https" && port == 443);
        if !default {
            host = format!("{host}:{port}");
        }
    }
    if let Some(userinfo) = parts.userinfo {
        host = format!("{userinfo}@{host}");
    }
    let mut path = parsed.path.to_owned();
    if path.ends_with('/') && !parsed.had_query_delimiter {
        path.pop();
    }
    let mut normalized = format!("{scheme}://{host}{path}");
    if !parsed.query.is_empty() {
        normalized.push('?');
        normalized.push_str(parsed.query);
    } else if parsed.had_query_delimiter {
        normalized.push('?');
    }
    normalized
}

/// Normalized route identity: `(provider, base_url)`.
pub fn route_identity(provider: &str, base_url: &str) -> (String, String) {
    let normalized_provider = provider.trim().to_ascii_lowercase();
    let provider_value = if normalized_provider == "auto" {
        String::new()
    } else {
        normalized_provider
    };
    (provider_value, normalize_route_base_url(base_url.trim()))
}

fn base_url_origin(raw: &str) -> Option<(String, String, u16)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed = parse_url(trimmed);
    let hostname = hostname_of(parsed.authority)?;
    if hostname.is_empty() {
        return None;
    }
    let scheme = parsed.scheme.to_ascii_lowercase();
    let default_port = match scheme.as_str() {
        "http" => 80,
        "https" => 443,
        _ => 0,
    };
    let port = split_authority(parsed.authority)?
        .port
        .unwrap_or(default_port);
    Some((scheme, hostname, port))
}

/// Whether two URLs resolve to the same scheme, hostname, and port origin.
pub fn same_base_url_origin(first: &str, second: &str) -> bool {
    let Some(left) = base_url_origin(first) else {
        return false;
    };
    !left.1.is_empty() && left == base_url_origin(second).unwrap_or_default()
}

/// One named custom provider entry with a base URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedBaseUrl {
    /// Provider entry name.
    pub name: String,
    /// Provider endpoint base URL.
    pub base_url: String,
}

/// Provider and custom-provider entries used for route ownership checks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProviderRouteEntries {
    /// Named entries under `custom_providers`.
    pub custom_providers: Vec<NamedBaseUrl>,
    /// Map entries under `providers`.
    pub providers: BTreeMap<String, String>,
}

fn expand_provider_entries(
    entries: &ProviderRouteEntries,
    environment: &BTreeMap<String, String>,
) -> ProviderRouteEntries {
    ProviderRouteEntries {
        custom_providers: entries
            .custom_providers
            .iter()
            .map(|entry| NamedBaseUrl {
                name: expand_env_vars(&entry.name, environment),
                base_url: expand_env_vars(&entry.base_url, environment),
            })
            .collect(),
        providers: entries
            .providers
            .iter()
            .map(|(key, value)| {
                (
                    expand_env_vars(key, environment),
                    expand_env_vars(value, environment),
                )
            })
            .collect(),
    }
}

/// Whether `base_url` is owned by `provider`, when the entries can decide.
pub fn provider_owns_route(
    provider: &str,
    base_url: &str,
    entries: &ProviderRouteEntries,
) -> Option<bool> {
    let parsed = parse_url(base_url.trim());
    let host = hostname_of(parsed.authority)?;
    if host.is_empty() {
        return None;
    }
    let raw = provider.trim().to_ascii_lowercase();
    if raw == "custom" || raw == "local" {
        return Some(true);
    }
    if let Some(name) = raw.strip_prefix("custom:") {
        let entry = entries
            .custom_providers
            .iter()
            .find(|entry| entry.name.eq_ignore_ascii_case(name));
        return entry
            .map(|entry| base_url_origin(&entry.base_url).is_some_and(|origin| origin.1 == host));
    }
    if let Some(entry_url) = entries.providers.get(&raw) {
        return Some(base_url_origin(entry_url).is_some_and(|origin| origin.1 == host));
    }
    let known_hosts: &[&str] = match raw.as_str() {
        "anthropic" => &["api.anthropic.com"],
        "openai" => &["api.openai.com"],
        "openrouter" => &["openrouter.ai"],
        _ => return None,
    };
    Some(known_hosts.iter().any(|owned| *owned == host))
}

/// Route fields of one `model` or `auxiliary.<task>` block.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RouteBlock {
    /// Provider identifier or `${VAR}` reference.
    pub provider: String,
    /// Endpoint base URL or `${VAR}` reference.
    pub base_url: String,
    /// Inline API key.
    pub api_key: Option<String>,
    /// Alternate inline API key field.
    pub api: Option<String>,
    /// Environment key pointer.
    pub key_env: Option<String>,
    /// Alternate environment key pointer.
    pub api_key_env: Option<String>,
    /// Wire API mode of the old route.
    pub api_mode: Option<String>,
}

fn clear_carried_field(
    old: &RouteBlock,
    new: &mut RouteBlock,
    field: &str,
    environment: &BTreeMap<String, String>,
) -> bool {
    let (old_value, new_value) = match field {
        "api_key" => (&old.api_key, &mut new.api_key),
        "api" => (&old.api, &mut new.api),
        "key_env" => (&old.key_env, &mut new.key_env),
        "api_key_env" => (&old.api_key_env, &mut new.api_key_env),
        "api_mode" => (&old.api_mode, &mut new.api_mode),
        _ => return false,
    };
    let Some(carried) = new_value.as_deref() else {
        return false;
    };
    let Some(old_text) = old_value.as_deref() else {
        return false;
    };
    let old_expanded = expand_env_vars(old_text, environment);
    let should_clear = carried == old_text || carried == old_expanded;
    if should_clear {
        *new_value = None;
        true
    } else {
        false
    }
}

/// Drop carried route credentials when a dashboard save changes the endpoint.
///
/// Both old and new provider/base_url values are expanded and normalized in
/// the same form before comparison, so a `${VAR}` reference that the form
/// re-sends expanded is still the same endpoint and keeps its key.
pub fn drop_carried_route_state(
    old: &RouteBlock,
    new: &mut RouteBlock,
    entries: &ProviderRouteEntries,
    environment: &BTreeMap<String, String>,
) -> bool {
    let old_provider = expand_env_vars(&old.provider, environment);
    let old_base = expand_env_vars(&old.base_url, environment);
    let new_provider_raw = expand_env_vars(&new.provider, environment);
    let new_base_raw = expand_env_vars(&new.base_url, environment);
    let old_route = route_identity(&old_provider, &old_base);
    let new_route = route_identity(&new_provider_raw, &new_base_raw);
    if old_route == new_route {
        return false;
    }
    let (new_provider, new_base) = new_route;
    let mut carried_url = !new_base.is_empty() && new_base == old_route.1;
    let mut changed = false;
    if carried_url && new_provider != old_route.0 {
        let expanded_entries = expand_provider_entries(entries, environment);
        if provider_owns_route(&new_provider, &new_base, &expanded_entries) != Some(true) {
            new.base_url.clear();
            carried_url = false;
            changed = true;
        }
    }
    if carried_url {
        return changed;
    }
    if new_provider == "custom" && same_base_url_origin(&old_route.1, &new_base) {
        return changed;
    }
    let fields: &[&str] = if old_route.0.is_empty() && old_route.1.is_empty() {
        &["key_env", "api_key_env", "api_mode"]
    } else {
        &["api_key", "api", "key_env", "api_key_env", "api_mode"]
    };
    for field in fields {
        if clear_carried_field(old, new, field, environment) {
            changed = true;
        }
    }
    changed
}

/// Canonical model route after moving root-level legacy keys and `api_base` aliases.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NormalizedModelConfig {
    /// Provider id, when set.
    pub provider: Option<String>,
    /// Endpoint base URL, when set.
    pub base_url: Option<String>,
}

fn non_empty(value: Option<&str>) -> Option<String> {
    value.filter(|text| !text.is_empty()).map(str::to_owned)
}

/// Normalize the `model` section layout used on both sides of a config save.
pub fn normalize_model_layout(
    model_provider: Option<&str>,
    model_base_url: Option<&str>,
    model_api_base: Option<&str>,
    root_provider: Option<&str>,
    root_base_url: Option<&str>,
    root_api_base: Option<&str>,
) -> NormalizedModelConfig {
    let provider = non_empty(model_provider).or_else(|| non_empty(root_provider));
    let base_url = non_empty(model_base_url)
        .or_else(|| non_empty(root_base_url))
        .or_else(|| non_empty(root_api_base))
        .or_else(|| non_empty(model_api_base));
    NormalizedModelConfig { provider, base_url }
}

/// Whether `final_text` is `shown` with, at most, the newline a continued cut stream's join
/// puts between two non-space characters ([`join_truncated_parts`]); any other difference,
/// whitespace included, is a correction the user has not seen.
///
/// Ports `gateway/stream_consumer.py::_matches_but_for_cut_seams`. The caller strips both
/// strings, as the gateway does with the recorded delivery and the final payload.
#[must_use]
pub fn matches_but_for_cut_seams(shown: &str, final_text: &str) -> bool {
    let shown_chars: Vec<char> = shown.chars().collect();
    let final_chars: Vec<char> = final_text.chars().collect();
    let mut shown_index = 0_usize;
    let mut final_index = 0_usize;
    while final_index < final_chars.len() {
        if shown_index < shown_chars.len() && final_chars[final_index] == shown_chars[shown_index] {
            final_index += 1;
            shown_index += 1;
        } else if final_chars[final_index] == '\n'
            && final_index > 0
            && final_index + 1 < final_chars.len()
            && !final_chars[final_index - 1].is_whitespace()
            && !final_chars[final_index + 1].is_whitespace()
        {
            final_index += 1;
        } else {
            return false;
        }
    }
    shown_index == shown_chars.len()
}

/// Whether a response is the continuation stub for a stream that delivered text and then
/// stopped early: continue the answer, never take it as finished.
///
/// Ports `agent/turn_truncation.py::is_partial_stream_stub`.
#[must_use]
pub fn is_partial_stream_stub(response_id: Option<&str>) -> bool {
    response_id == Some(hermes_providers::stream_recovery::PARTIAL_STREAM_STUB_ID)
}

/// Normalize an already-derived finish-reason token for a Codex Responses answer.
///
/// This helper operates on a finish-reason token a caller has already derived; it
/// does not inspect Responses `status` or `incomplete_details`. Use
/// [`codex_finish_reason_for_response`] or [`codex_finish_reason_for_ending`] to
/// derive the Codex turn finish reason from raw Responses status and
/// incomplete_details.
///
/// A partial-stream stub is an answer cut mid-sentence: continue it (`"length"`),
/// never take it as finished. An output-cap token (`"max_output_tokens"`) is
/// normalized to `"length"`. `blank_stop` is always `false` for Codex. Ports
/// `agent/turn_response_check.py::_derive_finish_reason`'s Codex branch.
#[must_use]
pub fn codex_finish_reason(
    response_id: Option<&str>,
    finish_reason: &'static str,
) -> (&'static str, bool) {
    if is_partial_stream_stub(response_id) || finish_reason == "max_output_tokens" {
        ("length", false)
    } else {
        (finish_reason, false)
    }
}

/// Derive the finish reason for a Codex Responses answer from a classified ending.
///
/// This is the raw-ending path: it reads the classified Responses `status` and
/// `incomplete_details` through [`StreamEnding`], whereas [`codex_finish_reason`]
/// only normalizes an already-derived finish-reason token. A partial-stream stub
/// is an answer cut mid-sentence and is continued as `"length"`. A safety block
/// reports `"content_filter"`. Only an output-cap cut stays on the incomplete
/// continuation (`"incomplete"`) for text; a tool call cut by the cap goes to the
/// length retry path. Ports `agent/turn_response_check.py::_derive_finish_reason`'s
/// Codex branch.
#[must_use]
pub fn codex_finish_reason_for_ending(
    ending: &StreamEnding,
    has_tool_calls: bool,
) -> (&'static str, bool) {
    match ending.kind() {
        StreamEndKind::CutAnswer => ("length", false),
        StreamEndKind::ContentFilter => (CONTENT_FILTER_REASON, false),
        StreamEndKind::LengthCut if has_tool_calls => ("length", false),
        StreamEndKind::LengthCut => ("incomplete", false),
        _ => ("stop", false),
    }
}

/// Derive the finish reason for a raw Responses payload on the Codex route.
///
/// The partial-stream stub verdict is read from the payload id, the ending is
/// classified once through [`classify_responses_value_ending`], and the result maps
/// through [`codex_finish_reason_for_ending`].
#[must_use]
pub fn codex_finish_reason_for_response(
    response: &Value,
    has_tool_calls: bool,
) -> (&'static str, bool) {
    let partial_stub = is_partial_stream_stub(response.get("id").and_then(Value::as_str));
    let ending = classify_responses_value_ending(response, partial_stub, 0);
    codex_finish_reason_for_ending(&ending, has_tool_calls)
}

/// Where one chunk's text goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamTextRoute {
    /// The display.
    Emit,
    /// The suppressed-text route behind tool calls.
    Suppressed,
}

/// One streamed chat-completions chunk: its text and whether it carries tool-call deltas.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamChunk {
    /// Text content of the chunk.
    pub content: String,
    /// Whether the chunk carries tool-call deltas.
    pub tool_calls: bool,
}

/// The predicates that decide whether one chunk's text is held back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct StreamChunkPredicates {
    /// Whether a delta was already delivered to the display.
    pub deltas_were_sent: bool,
    /// Whether a tool call is already accumulated.
    pub tool_calls_acc: bool,
    /// Whether this chunk's text must be buffered (the caller judged the SSE-echo and
    /// shim-prefix predicates).
    pub hold: bool,
    /// Whether the joined buffer can now be released.
    pub flush: bool,
}

/// What processing one chunk delivered and what it still holds back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamChunkOutcome {
    /// Text delivered now.
    pub delivered: Vec<String>,
    /// Where the delivered text goes.
    pub route: StreamTextRoute,
    /// Text still held back after the chunk.
    pub pending: Vec<String>,
    /// Whether the chunk's tool-call deltas reached the accumulator.
    pub tool_calls_fed: bool,
}

/// Process one chunk against the held-back text buffer.
///
/// Text that may be an echoed SSE block or a prefix of the router timeout shim is buffered
/// until it can be judged. Two contracts are pinned:
///
/// - A chunk that holds back text also opens a tool call: the held-back branch has no
///   `continue`, so the call's deltas still reach the accumulator (#158731).
/// - Blank text alone delivers nothing: a drop after it is a failed request, not a partial
///   reply, so it never counts as a partly delivered answer.
pub fn process_stream_chunk(
    chunk: &StreamChunk,
    pending: &[String],
    predicates: StreamChunkPredicates,
) -> StreamChunkOutcome {
    let mut pending = pending.to_vec();
    let mut delivered = Vec::new();
    if !chunk.content.is_empty() {
        if predicates.tool_calls_acc {
            delivered.push(chunk.content.clone());
        } else if predicates.hold {
            pending.push(chunk.content.clone());
            if predicates.flush {
                delivered.extend(delivered_pending_text(
                    &pending,
                    predicates.deltas_were_sent,
                ));
                pending.clear();
            }
        } else {
            delivered.push(chunk.content.clone());
        }
    }
    let route = if predicates.tool_calls_acc {
        StreamTextRoute::Suppressed
    } else {
        StreamTextRoute::Emit
    };
    if chunk.tool_calls {
        delivered.extend(delivered_pending_text(
            &pending,
            predicates.deltas_were_sent,
        ));
        pending.clear();
    }
    StreamChunkOutcome {
        delivered,
        route,
        pending,
        tool_calls_fed: chunk.tool_calls,
    }
}

/// The text one flush delivers: every held-back part when a delta was already sent or the
/// joined pending text is not blank, and nothing otherwise.
///
/// Blank text alone delivers nothing: a drop after it is a failed request, not a partial
/// reply, so it must not count as a partly delivered answer.
#[must_use]
pub fn delivered_pending_text(pending_parts: &[String], deltas_were_sent: bool) -> Vec<String> {
    let joined = pending_parts.concat();
    if deltas_were_sent || !joined.trim().is_empty() {
        pending_parts.to_vec()
    } else {
        Vec::new()
    }
}

/// Why a non-streaming Codex request's stream ended, as the worker that drains it sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEndReason {
    /// The stream ended normally.
    Normal,
    /// A watchdog closed the socket before the stream ended.
    Killed,
}

/// The watchdog state of one non-streaming Codex request.
///
/// `killed` is set before the socket closes, so the worker that drains the stream knows why it
/// ended: a watchdog kill is not a partial reply. Ports
/// `agent/chat_completion_nonstream.py`'s `codex_watchdog_state.killed`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CodexWatchdogState {
    killed: bool,
}

impl CodexWatchdogState {
    /// An armed watchdog that has not killed anything.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the watchdog killed the connection.
    #[must_use]
    pub const fn is_killed(&self) -> bool {
        self.killed
    }

    /// Retire the request: set before the socket closes, so the worker knows why its stream
    /// ended.
    pub const fn retire(&mut self) {
        self.killed = true;
    }

    /// The reason a worker should report for its ended stream: a watchdog kill that the user
    /// did not interrupt.
    #[must_use]
    pub const fn end_reason(&self, interrupt_requested: bool) -> StreamEndReason {
        if self.killed && !interrupt_requested {
            StreamEndReason::Killed
        } else {
            StreamEndReason::Normal
        }
    }
}

/// Failure reason of a reply the provider refused for its content: its words are never kept.
pub const CONTENT_POLICY_BLOCKED_REASON: &str = "content_policy_blocked";
/// Key of the answer the model wrote before a turn failed, apart from the failure copy.
pub const ANSWER_TEXT_KEY: &str = "answer_text";
const STALLED_TOOL_NOTICE_HEAD: &str = "\u{26a0} Stream stalled mid tool-call (";
const STALLED_TOOL_NOTICE_TAIL: &str =
    "); the action was not executed. Ask me to retry if you want to continue.";
const STALLED_TOOL_NAMES_SHOWN: usize = 3;

pub(crate) static STREAM_NOTICES_RE: std::sync::LazyLock<Option<regex::Regex>> =
    std::sync::LazyLock::new(|| {
        regex::Regex::new(&format!(
            r"\s*(?:{}|{}|{}[^\n]*?{})\s*",
            regex::escape(STREAM_RECONNECTING_NOTICE),
            regex::escape(CODEX_RECONNECTING_NOTICE),
            regex::escape(STALLED_TOOL_NOTICE_HEAD),
            regex::escape(STALLED_TOOL_NOTICE_TAIL)
        ))
        .ok()
    });

/// The line a reply gets when its stream died inside a tool call.
///
/// At most three tool names are named; the rest are counted.
#[must_use]
pub fn stalled_tool_notice<S: AsRef<str>>(names: &[S]) -> String {
    let mut shown = names
        .iter()
        .take(STALLED_TOOL_NAMES_SHOWN)
        .map(|name| name.as_ref().to_owned())
        .collect::<Vec<_>>()
        .join(", ");
    if names.len() > STALLED_TOOL_NAMES_SHOWN {
        let _ = std::fmt::Write::write_fmt(
            &mut shown,
            format_args!(
                ", +{} more",
                names.len().saturating_sub(STALLED_TOOL_NAMES_SHOWN)
            ),
        );
    }
    format!("{STALLED_TOOL_NOTICE_HEAD}{shown}{STALLED_TOOL_NOTICE_TAIL}")
}

/// `text` without the stream notices, for a place where only the model's
/// words may appear.
#[must_use]
pub fn without_stream_notices(text: &str) -> String {
    match STREAM_NOTICES_RE.as_ref() {
        Some(notices) if notices.is_match(text) => {
            notices.replace_all(text, "\n\n").trim().to_owned()
        }
        _ => text.to_owned(),
    }
}

/// Keep `written` (the text already kept) and `dropped` (the text of an
/// attempt that died unseen) as the turn's [`ANSWER_TEXT_KEY`], apart from
/// the failure copy in `final_response`: a public comment posts the one and
/// never the other.
///
/// Nothing is kept when both are blank, when the text is the failure copy
/// itself, or when the provider refused the reply for its content. Returns
/// whether the key was written.
pub fn record_answer_text(
    result: &mut Value,
    written: Option<&str>,
    dropped: Option<&str>,
) -> bool {
    let parts: Vec<(String, bool)> = [written, dropped]
        .into_iter()
        .flatten()
        .filter(|part| !part.is_empty())
        .map(|part| (part.to_owned(), true))
        .collect();
    let text = join_truncated_parts(&parts);
    let text = text.trim();
    let Some(object) = result.as_object_mut() else {
        return false;
    };
    if text.is_empty()
        || object
            .get("error")
            .and_then(Value::as_str)
            .is_some_and(|error| error.trim() == text)
        || object.get("failure_reason").and_then(Value::as_str)
            == Some(CONTENT_POLICY_BLOCKED_REASON)
    {
        return false;
    }
    object.insert(ANSWER_TEXT_KEY.to_owned(), Value::String(text.to_owned()));
    true
}

/// Set the turn's [`ANSWER_TEXT_KEY`] to a kept partial answer, without the
/// notice that follows it: a public comment posts only the answer. Nothing is
/// written for blank text.
pub fn with_answer_text(result: &mut Value, answer: &str) -> bool {
    if answer.trim().is_empty() {
        return false;
    }
    result.as_object_mut().is_some_and(|object| {
        object.insert(ANSWER_TEXT_KEY.to_owned(), Value::String(answer.to_owned()));
        true
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::useless_vec,
    clippy::indexing_slicing,
    clippy::similar_names
)]
mod tests {
    use hermes_providers::responses::classify_stream_ending;
    use serde_json::json;

    use super::*;

    fn part(text: &str, loose: bool) -> (String, bool) {
        (text.to_owned(), loose)
    }

    fn join(parts: &[(&str, bool)]) -> String {
        let owned: Vec<(String, bool)> = parts
            .iter()
            .map(|(text, loose)| ((*text).to_owned(), *loose))
            .collect();
        join_truncated_parts(&owned)
    }

    #[test]
    fn exact_length_cut_joins_verbatim_without_corrupting_json() {
        let joined = join(&[("{\"value\":\"abc", false), ("def\"}", false)]);
        assert_eq!(joined, "{\"value\":\"abcdef\"}");
        let parsed: serde_json::Value = serde_json::from_str(&joined).unwrap();
        assert_eq!(parsed["value"], "abcdef");
        assert_eq!(join(&[("hello", false), ("world", false)]), "helloworld");
        assert_eq!(join(&[("a", false), ("", false), ("b", false)]), "ab");
    }

    #[test]
    fn loose_seams_keep_the_newline_and_remove_overlap() {
        assert_eq!(join(&[("hello", true), ("world", false)]), "hello\nworld");
        assert_eq!(join(&[("hello ", true), ("world", false)]), "hello world");
        assert_eq!(join(&[("hello", true), (" world", false)]), "hello world");
        assert_eq!(join(&[("a", true), ("", true), ("b", false)]), "a\nb");
        let prefix = "x".repeat(MIN_CONTINUATION_OVERLAP);
        let first = format!("head{prefix}");
        let second = format!("{prefix}next");
        assert_eq!(
            join(&[(first.as_str(), true), (second.as_str(), false)]),
            format!("head{prefix}next")
        );
    }

    #[test]
    fn misreported_stop_is_a_loose_seam_and_real_cut_is_not() {
        assert!(continuation_seam_loose(false, true));
        assert!(continuation_seam_loose(true, false));
        assert!(!continuation_seam_loose(false, false));
        assert_eq!(continuation_marker(true), FragmentMarker::Loose);
        assert_eq!(continuation_marker(false), FragmentMarker::Cut);
        assert_eq!(
            join(&[
                ("Done, I edited index.html", true),
                ("Review the 5 changes.", false)
            ]),
            "Done, I edited index.html\nReview the 5 changes."
        );
    }

    #[test]
    fn loose_seam_survives_rebuilding_from_rows_after_error() {
        let rows = vec![
            FragmentRow {
                role: "assistant".to_owned(),
                content: "Done, I edited index.html".to_owned(),
                marker: FragmentMarker::Loose,
            },
            FragmentRow {
                role: "assistant".to_owned(),
                content: "Review the 5 changes in".to_owned(),
                marker: FragmentMarker::Cut,
            },
            FragmentRow {
                role: "user".to_owned(),
                content: "ignored".to_owned(),
                marker: FragmentMarker::None,
            },
        ];
        let parts = continuation_parts_from_rows(&rows);
        assert_eq!(
            join_truncated_parts(&parts),
            "Done, I edited index.html\nReview the 5 changes in"
        );
    }

    #[test]
    fn tool_round_loosens_the_open_seam_and_marker() {
        let mut rows = vec![FragmentRow {
            role: "assistant".to_owned(),
            content: "First part of the report".to_owned(),
            marker: FragmentMarker::Cut,
        }];
        let mut parts = vec![part("First part of the report", false)];
        loosen_open_seam(&mut rows, &mut parts);
        assert!(parts[0].1);
        assert_eq!(rows[0].marker, FragmentMarker::Loose);
        let later = continuation_seam_loose(false, false);
        let rebuilt = join_truncated_parts(&[
            parts[0].clone(),
            ("Here are the results.".to_owned(), later),
        ]);
        assert_eq!(rebuilt, "First part of the report\nHere are the results.");
    }

    #[test]
    fn empty_parts_leave_messages_untouched() {
        let mut rows = vec![FragmentRow {
            role: "assistant".to_owned(),
            content: "kept".to_owned(),
            marker: FragmentMarker::Cut,
        }];
        let mut parts: Vec<(String, bool)> = Vec::new();
        loosen_open_seam(&mut rows, &mut parts);
        assert_eq!(rows[0].marker, FragmentMarker::Cut);
    }

    #[test]
    fn anthropic_account_and_workspace_spend_caps_are_billing() {
        for scope in ["", "workspace "] {
            let message = format!(
                "You have reached your specified {scope}API usage limits. You will regain access on 2026-09-01"
            );
            let body = format!(
                "{{\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"{message}\"}}}}"
            );
            let classified = classify_api_error(
                Some(400),
                &message,
                Some(&body),
                "anthropic",
                "claude-opus-5",
            );
            assert_eq!(classified.reason, FailoverReason::Billing);
            assert!(!classified.retryable);
            assert!(classified.should_fallback);
            assert!(classified.should_rotate_credential);
        }
    }

    #[test]
    fn generic_bad_requests_still_classify_as_format_error() {
        let classified = classify_api_error(
            Some(400),
            "messages: invalid request field",
            Some("{\"error\":{\"type\":\"invalid_request_error\"}}"),
            "anthropic",
            "claude-opus-5",
        );
        assert_eq!(classified.reason, FailoverReason::FormatError);
    }

    fn entry_input<'a>() -> ResultEntryInput<'a> {
        ResultEntryInput {
            interrupted: true,
            failed: false,
            error: None,
            completed: false,
            final_response: "Operation interrupted.",
            partial: Some("Iteration 1 done."),
            stale_stop_seconds: None,
            stopped_by: None,
        }
    }

    #[test]
    fn plain_interrupt_does_not_claim_a_deliberate_stop() {
        let entry = build_result_entry(&entry_input());
        assert_eq!(entry.status, "interrupted");
        assert_eq!(entry.exit_reason, "interrupted");
        assert_eq!(entry.summary, "Iteration 1 done.");
        assert_eq!(entry.error.as_deref(), Some("Operation interrupted."));
        assert_eq!(entry.stopped_by, None);
    }

    #[test]
    fn deliberate_user_stop_tells_the_parent_not_to_redispatch() {
        let mut input = entry_input();
        input.stopped_by = Some(StoppedBy::User);
        let entry = build_result_entry(&input);
        assert_eq!(entry.status, "interrupted");
        assert_eq!(entry.summary, "Iteration 1 done.");
        assert_eq!(entry.stopped_by, Some(StoppedBy::User));
        let error = entry.error.unwrap();
        assert!(error.starts_with("Stopped by the user"), "{error}");
        assert!(error.contains("do not re-dispatch"), "{error}");
        assert!(error.contains("Operation interrupted."), "{error}");
    }

    #[test]
    fn parent_stop_and_stale_stop_are_distinguished() {
        let mut parent_input = entry_input();
        parent_input.stopped_by = Some(StoppedBy::Parent);
        let parent_entry = build_result_entry(&parent_input);
        assert_eq!(parent_entry.stopped_by, Some(StoppedBy::Parent));
        let error = parent_entry.error.unwrap();
        assert!(
            error.starts_with("Stopped by you (delegate_task action='stop')"),
            "{error}"
        );

        let mut stale_input = entry_input();
        stale_input.stopped_by = Some(StoppedBy::User);
        stale_input.stale_stop_seconds = Some(90);
        let stale_entry = build_result_entry(&stale_input);
        assert_eq!(stale_entry.status, "timeout");
        assert_eq!(stale_entry.exit_reason, "timeout");
        assert_eq!(stale_entry.stopped_by, None);
        let stale_error = stale_entry.error.unwrap();
        assert!(stale_error.contains("no activity for 90s"), "{stale_error}");
    }

    #[test]
    fn failed_child_still_reports_failure() {
        let input = ResultEntryInput {
            failed: true,
            error: Some("provider rejected the request"),
            final_response: "provider rejected the request",
            ..ResultEntryInput::default()
        };
        let entry = build_result_entry(&input);
        assert_eq!(entry.status, "failed");
        assert_eq!(entry.exit_reason, "error");
        assert_eq!(
            entry.error.as_deref(),
            Some("provider rejected the request")
        );
        assert_eq!(entry.stopped_by, None);
    }

    fn gpt_block(
        model: &str,
        platform: Option<&str>,
        oneshot: bool,
        attended: bool,
        tools: bool,
    ) -> Option<&'static str> {
        gpt_guidance_block(model, platform, oneshot, attended, tools)
    }

    #[test]
    fn gpt_guidance_applies_only_to_attended_watched_sessions_with_tools() {
        let model = "openai/gpt-6.3-astra";
        assert_eq!(
            gpt_block(model, Some("telegram"), false, true, true),
            Some(GPT_REPLY_GUIDANCE)
        );
        assert_eq!(
            gpt_block("codex-mini", None, false, true, true),
            Some(GPT_REPLY_GUIDANCE)
        );
        assert!(GPT_REPLY_GUIDANCE.starts_with("# Answers and updates\n"));
        assert!(GPT_REPLY_GUIDANCE.contains("The final answer must stand on its own"));
    }

    #[test]
    fn gpt_guidance_stays_out_of_api_streams_unwatched_and_oneshot_runs() {
        let model = "openai/gpt-6.3-astra";
        for platform in NO_PROGRESS_NOTES_PLATFORMS.iter().copied() {
            assert_eq!(
                gpt_block(model, Some(platform), false, true, true),
                None,
                "{platform}"
            );
        }
        assert_eq!(gpt_block(model, Some("cron"), false, false, true), None);
        assert_eq!(gpt_block(model, Some("subagent"), false, false, true), None);
        assert_eq!(gpt_block(model, Some("telegram"), true, true, true), None);
        assert_eq!(gpt_block(model, Some("telegram"), false, true, false), None);
        assert_eq!(
            gpt_block(
                "anthropic/claude-opus-5.6",
                Some("telegram"),
                false,
                true,
                true
            ),
            None
        );
        assert_eq!(
            gpt_block(
                "google/gemini-4-hydrogen",
                Some("telegram"),
                false,
                true,
                true
            ),
            None
        );
    }

    #[test]
    fn slow_down_grows_by_five_seconds_and_holds_for_later_polls() {
        let first = device_poll_sleeps(
            1,
            60,
            &[
                DeviceTokenResponse::SlowDown,
                DeviceTokenResponse::AuthorizationPending,
                DeviceTokenResponse::Success,
            ],
        )
        .unwrap();
        assert_eq!(first, vec![6, 6]);
        let second = device_poll_sleeps(
            5,
            60,
            &[
                DeviceTokenResponse::SlowDown,
                DeviceTokenResponse::AuthorizationPending,
                DeviceTokenResponse::Success,
            ],
        )
        .unwrap();
        assert_eq!(second, vec![10, 10]);
    }

    #[test]
    fn consecutive_slow_downs_accumulate_and_cap_at_thirty_seconds() {
        let consecutive = device_poll_sleeps(
            1,
            60,
            &[
                DeviceTokenResponse::SlowDown,
                DeviceTokenResponse::SlowDown,
                DeviceTokenResponse::Success,
            ],
        )
        .unwrap();
        assert_eq!(consecutive, vec![6, 11]);
        let capped = device_poll_sleeps(
            28,
            60,
            &[DeviceTokenResponse::SlowDown, DeviceTokenResponse::Success],
        )
        .unwrap();
        assert_eq!(capped, vec![30]);
        let pending = device_poll_sleeps(
            3,
            60,
            &[
                DeviceTokenResponse::AuthorizationPending,
                DeviceTokenResponse::AuthorizationPending,
                DeviceTokenResponse::Success,
            ],
        )
        .unwrap();
        assert_eq!(pending, vec![3, 3]);
    }

    #[test]
    fn slow_down_wait_is_clipped_to_the_device_code_lifetime() {
        let sleeps = device_poll_sleeps(
            1,
            3,
            &[DeviceTokenResponse::SlowDown, DeviceTokenResponse::Success],
        )
        .unwrap();
        assert_eq!(sleeps, vec![3]);
        let expired = device_poll_sleeps(
            1,
            2,
            &[
                DeviceTokenResponse::AuthorizationPending,
                DeviceTokenResponse::AuthorizationPending,
                DeviceTokenResponse::AuthorizationPending,
                DeviceTokenResponse::Success,
            ],
        );
        assert_eq!(expired, Err(DevicePollError::Expired));
    }

    #[test]
    fn minimax_stale_approval_url_is_rewritten_preserving_query() {
        assert_eq!(
            normalize_minimax_verification_uri(
                "https://www.minimax.io/oauth-authorize?user_code=ABC-123&client=Hermes"
            ),
            "https://platform.minimax.io/oauth-authorize?user_code=ABC-123&client=Hermes"
        );
        assert_eq!(
            normalize_minimax_verification_uri(
                "https://WWW.minimax.io/oauth-authorize/?user_code=ABC-123"
            ),
            "https://platform.minimax.io/oauth-authorize/?user_code=ABC-123"
        );
    }

    #[test]
    fn minimax_other_urls_are_shown_as_returned() {
        for uri in [
            "https://platform.minimax.io/oauth-authorize?user_code=ABC-123",
            "https://www.minimax.io/account?user_code=ABC-123",
            "https://minimax.io/verify",
            "https://www.minimaxi.com/oauth-authorize?user_code=ABC-123",
            "ftp://www.minimax.io/oauth-authorize?user_code=ABC-123",
        ] {
            assert_eq!(normalize_minimax_verification_uri(uri), uri);
        }
    }

    fn headless_linux_environment() -> BrowserEnvironment {
        BrowserEnvironment {
            is_remote_session: false,
            has_display: false,
            has_wayland_display: false,
            browser: None,
            resolved_browser: Some("www-browser".to_owned()),
        }
    }

    #[test]
    fn headless_linux_nous_login_prints_separate_device_instructions() {
        let environment = headless_linux_environment();
        assert!(!can_open_graphical_browser(
            HostPlatform::Linux,
            &environment
        ));
        let plan = nous_device_browser_plan(true, HostPlatform::Linux, &environment);
        assert!(!plan.open_browser);
        assert!(plan.use_separate_device);
        assert!(
            plan.extra_instructions
                .iter()
                .any(|line| line.contains("separate device"))
        );
        assert!(
            plan.extra_instructions
                .iter()
                .any(|line| line.contains("may block requests from server IPs"))
        );
    }

    #[test]
    fn macos_missing_display_can_still_open_the_native_browser() {
        let environment = BrowserEnvironment {
            is_remote_session: false,
            has_display: false,
            has_wayland_display: false,
            browser: None,
            resolved_browser: Some("Safari".to_owned()),
        };
        assert!(can_open_graphical_browser(
            HostPlatform::Macos,
            &environment
        ));
        let plan = nous_device_browser_plan(true, HostPlatform::Macos, &environment);
        assert!(plan.open_browser);
        assert!(!plan.use_separate_device);
        assert_eq!(plan.extra_instructions, Vec::<String>::new());
    }

    #[test]
    fn remote_session_and_console_browser_force_manual_verification() {
        let mut remote = BrowserEnvironment {
            is_remote_session: true,
            has_display: true,
            has_wayland_display: true,
            browser: None,
            resolved_browser: Some("Firefox".to_owned()),
        };
        let remote_plan = nous_device_browser_plan(true, HostPlatform::Linux, &remote);
        assert!(!remote_plan.open_browser);
        assert!(remote_plan.use_separate_device);

        remote.is_remote_session = false;
        remote.browser = Some("/usr/bin/lynx".to_owned());
        assert!(!can_open_graphical_browser(HostPlatform::Linux, &remote));
        assert!(names_console_browser("w3m"));
        assert!(!names_console_browser("Firefox"));
    }

    fn env(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[test]
    fn env_expansion_substitutes_variables_and_keeps_unknown_refs() {
        let environment = env(&[("MAIN_BASE_URL", "https://a.example/v1")]);
        assert_eq!(
            expand_env_vars("${MAIN_BASE_URL}", &environment),
            "https://a.example/v1"
        );
        assert_eq!(
            expand_env_vars("x-${UNKNOWN}-y", &environment),
            "x-${UNKNOWN}-y"
        );
        assert_eq!(expand_env_vars("${", &environment), "${");
    }

    #[test]
    fn normalized_url_comparison_matches_reference_and_form_values() {
        assert_eq!(
            normalize_route_base_url("HTTPS://Example.COM:443/v1/"),
            "https://example.com/v1"
        );
        assert_eq!(
            normalize_route_base_url("https://a.example/v1//"),
            "https://a.example/v1/"
        );
        assert_eq!(
            normalize_route_base_url("https://Example.com/v1?x=1"),
            "https://example.com/v1?x=1"
        );
        assert_eq!(
            normalize_route_base_url("https://example.com/v1/?"),
            "https://example.com/v1/?"
        );
        assert!(same_base_url_origin(
            "https://example.com/a",
            "https://example.com:443/b"
        ));
        assert!(!same_base_url_origin(
            "https://example.com/a",
            "http://example.com/a"
        ));
        assert!(!same_base_url_origin(
            "https://example.com/a",
            "https://example.com-other/a"
        ));
    }

    #[test]
    fn unrelated_save_keeps_key_for_referenced_base_url_and_provider() {
        let environment = env(&[
            ("MAIN_BASE_URL", "https://a.example/v1"),
            ("MAIN_API_KEY", "old-synthetic-key"),
            ("MAIN_PROVIDER", "openrouter"),
        ]);
        let old = RouteBlock {
            provider: "custom".to_owned(),
            base_url: "${MAIN_BASE_URL}".to_owned(),
            api_key: Some("${MAIN_API_KEY}".to_owned()),
            api_mode: Some("chat_completions".to_owned()),
            ..RouteBlock::default()
        };
        let mut new = RouteBlock {
            provider: "custom".to_owned(),
            base_url: "https://a.example/v1".to_owned(),
            api_key: Some("old-synthetic-key".to_owned()),
            api_mode: Some("chat_completions".to_owned()),
            ..RouteBlock::default()
        };
        assert!(!drop_carried_route_state(
            &old,
            &mut new,
            &ProviderRouteEntries::default(),
            &environment
        ));
        assert_eq!(new.api_key.as_deref(), Some("old-synthetic-key"));
        assert_eq!(new.api_mode.as_deref(), Some("chat_completions"));

        let old_provider = RouteBlock {
            provider: "${MAIN_PROVIDER}".to_owned(),
            base_url: String::new(),
            api_key: Some("${MAIN_API_KEY}".to_owned()),
            ..RouteBlock::default()
        };
        let mut new_provider = RouteBlock {
            provider: "openrouter".to_owned(),
            base_url: String::new(),
            api_key: Some("old-synthetic-key".to_owned()),
            ..RouteBlock::default()
        };
        assert!(!drop_carried_route_state(
            &old_provider,
            &mut new_provider,
            &ProviderRouteEntries::default(),
            &environment
        ));
        assert_eq!(new_provider.api_key.as_deref(), Some("old-synthetic-key"));
    }

    #[test]
    fn provider_change_drops_referenced_url_and_carried_key() {
        let environment = env(&[
            ("VISION_BASE_URL", "https://a.example/v1"),
            ("VISION_KEY", "old-synthetic-key"),
        ]);
        let old = RouteBlock {
            provider: "custom".to_owned(),
            base_url: "${VISION_BASE_URL}".to_owned(),
            api_key: Some("${VISION_KEY}".to_owned()),
            ..RouteBlock::default()
        };
        let mut new = RouteBlock {
            provider: "anthropic".to_owned(),
            base_url: "https://a.example/v1".to_owned(),
            api_key: Some("old-synthetic-key".to_owned()),
            ..RouteBlock::default()
        };
        assert!(drop_carried_route_state(
            &old,
            &mut new,
            &ProviderRouteEntries::default(),
            &environment
        ));
        assert_eq!(new.provider, "anthropic");
        assert_eq!(new.base_url, "");
        assert_eq!(new.api_key, None);
    }

    #[test]
    fn switching_to_named_owner_of_referenced_url_keeps_the_key() {
        let environment = env(&[("PROXY_URL", "https://a.example/v1")]);
        let entries = ProviderRouteEntries {
            custom_providers: vec![NamedBaseUrl {
                name: "proxy".to_owned(),
                base_url: "${PROXY_URL}".to_owned(),
            }],
            providers: BTreeMap::new(),
        };
        let old = RouteBlock {
            provider: "custom".to_owned(),
            base_url: "${PROXY_URL}".to_owned(),
            key_env: Some("OLD_ENDPOINT_KEY".to_owned()),
            ..RouteBlock::default()
        };
        let mut new = RouteBlock {
            provider: "custom:proxy".to_owned(),
            base_url: "${PROXY_URL}".to_owned(),
            key_env: Some("OLD_ENDPOINT_KEY".to_owned()),
            ..RouteBlock::default()
        };
        assert!(!drop_carried_route_state(
            &old,
            &mut new,
            &entries,
            &environment
        ));
        assert_eq!(new.provider, "custom:proxy");
        assert_eq!(new.base_url, "${PROXY_URL}");
        assert_eq!(new.key_env.as_deref(), Some("OLD_ENDPOINT_KEY"));
    }

    #[test]
    fn same_layout_comparison_keeps_legacy_api_base_and_root_base_url() {
        let normalized = normalize_model_layout(
            Some("openrouter"),
            Some(""),
            Some("${MAIN_BASE_URL}"),
            None,
            None,
            None,
        );
        assert_eq!(normalized.base_url.as_deref(), Some("${MAIN_BASE_URL}"));
        let legacy_root = normalize_model_layout(
            None,
            Some(""),
            None,
            Some("openrouter"),
            Some("${MAIN_BASE_URL}"),
            None,
        );
        assert_eq!(legacy_root, normalized);

        let environment = env(&[("MAIN_BASE_URL", "https://a.example/v1")]);
        let old = RouteBlock {
            provider: "custom".to_owned(),
            base_url: "https://a.example/v1//".to_owned(),
            key_env: Some("MAIN_API_KEY".to_owned()),
            ..RouteBlock::default()
        };
        let mut new = RouteBlock {
            provider: "custom".to_owned(),
            base_url: "https://a.example/v1/".to_owned(),
            key_env: Some("MAIN_API_KEY".to_owned()),
            ..RouteBlock::default()
        };
        assert!(!drop_carried_route_state(
            &old,
            &mut new,
            &ProviderRouteEntries::default(),
            &environment
        ));
        assert_eq!(new.key_env.as_deref(), Some("MAIN_API_KEY"));

        let same_raw = "https://a.example/v1//";
        let old_route = RouteBlock {
            provider: "openrouter".to_owned(),
            base_url: same_raw.to_owned(),
            key_env: Some("MAIN_API_KEY".to_owned()),
            ..RouteBlock::default()
        };
        let mut new_route = old_route.clone();
        assert!(!drop_carried_route_state(
            &old_route,
            &mut new_route,
            &ProviderRouteEntries::default(),
            &environment
        ));
        assert_eq!(new_route.key_env.as_deref(), Some("MAIN_API_KEY"));
    }

    #[test]
    fn cut_seam_newline_is_the_only_difference_a_continued_stream_may_gain() {
        assert!(matches_but_for_cut_seams("helloworld", "hello\nworld"));
        assert!(matches_but_for_cut_seams("helloworld", "helloworld"));
        assert!(!matches_but_for_cut_seams("helloworld", "hello\n\nworld"));
        assert!(!matches_but_for_cut_seams("helloworld", "helloworld!"));
        assert!(!matches_but_for_cut_seams("helloworld", "hello world"));
        assert!(!matches_but_for_cut_seams("world", "\nworld"));
        assert!(!matches_but_for_cut_seams("hello", "hello\n"));
        assert!(!matches_but_for_cut_seams("hello world", "hello \nworld"));
        assert!(!matches_but_for_cut_seams("hello world", "hello\n world"));
    }

    #[test]
    fn a_chunk_with_held_back_text_still_delivers_its_tool_call() {
        let chunk = StreamChunk {
            content: "\n\n".to_owned(),
            tool_calls: true,
        };
        let predicates = StreamChunkPredicates {
            deltas_were_sent: false,
            tool_calls_acc: false,
            hold: true,
            flush: false,
        };
        let outcome = process_stream_chunk(&chunk, &[], predicates);
        assert!(outcome.tool_calls_fed);
        assert_eq!(outcome.delivered, Vec::<String>::new());
        assert_eq!(outcome.pending, Vec::<String>::new());
    }

    #[test]
    fn blank_text_before_a_dropped_tool_call_does_not_count_as_delivered() {
        let predicates = StreamChunkPredicates {
            deltas_were_sent: false,
            tool_calls_acc: false,
            hold: true,
            flush: false,
        };
        let outcome = process_stream_chunk(
            &StreamChunk {
                content: "\n\n".to_owned(),
                tool_calls: false,
            },
            &[],
            predicates,
        );
        assert_eq!(outcome.delivered, Vec::<String>::new());
        assert_eq!(outcome.pending, vec!["\n\n".to_owned()]);
        // A later chunk that opens the tool call flushes the blank text, which still delivers
        // nothing.
        let outcome = process_stream_chunk(
            &StreamChunk {
                content: String::new(),
                tool_calls: true,
            },
            &outcome.pending,
            predicates,
        );
        assert!(outcome.tool_calls_fed);
        assert_eq!(outcome.delivered, Vec::<String>::new());
    }

    #[test]
    fn nonblank_held_back_text_is_delivered_when_it_can_be_judged() {
        let predicates = StreamChunkPredicates {
            deltas_were_sent: false,
            tool_calls_acc: false,
            hold: true,
            flush: true,
        };
        let outcome = process_stream_chunk(
            &StreamChunk {
                content: "Hello".to_owned(),
                tool_calls: false,
            },
            &[],
            predicates,
        );
        assert_eq!(outcome.delivered, vec!["Hello".to_owned()]);
        assert_eq!(outcome.pending, Vec::<String>::new());
    }

    #[test]
    fn a_complete_answer_labelled_tool_calls_is_still_delivered() {
        let predicates = StreamChunkPredicates {
            deltas_were_sent: true,
            tool_calls_acc: true,
            hold: false,
            flush: false,
        };
        let outcome = process_stream_chunk(
            &StreamChunk {
                content: "Found it.".to_owned(),
                tool_calls: true,
            },
            &[],
            predicates,
        );
        assert_eq!(outcome.delivered, vec!["Found it.".to_owned()]);
        assert_eq!(outcome.route, StreamTextRoute::Suppressed);
        assert!(outcome.tool_calls_fed);
    }

    #[test]
    fn a_watchdog_kill_is_set_before_the_socket_closes_and_survives_an_interrupt() {
        let mut watchdog = CodexWatchdogState::new();
        assert_eq!(watchdog.end_reason(false), StreamEndReason::Normal);
        watchdog.retire();
        assert!(watchdog.is_killed());
        assert_eq!(watchdog.end_reason(false), StreamEndReason::Killed);
        assert_eq!(watchdog.end_reason(true), StreamEndReason::Normal);
    }

    #[test]
    fn a_partial_stream_stub_is_a_length_cut_never_a_finished_codex_answer() {
        let stub = hermes_providers::stream_recovery::PARTIAL_STREAM_STUB_ID;
        assert!(is_partial_stream_stub(Some(stub)));
        assert!(!is_partial_stream_stub(Some("resp-1")));
        assert!(!is_partial_stream_stub(None));
        assert_eq!(
            codex_finish_reason(Some(stub), "completed"),
            ("length", false)
        );
        assert_eq!(
            codex_finish_reason(Some("resp-1"), "completed"),
            ("completed", false)
        );
        assert_eq!(
            codex_finish_reason(Some("resp-1"), "max_output_tokens"),
            ("length", false)
        );
    }

    #[test]
    fn codex_finish_reason_for_ending_maps_every_stream_end_kind() {
        let cases = [
            (
                classify_stream_ending(Some("completed"), None, true, 0),
                false,
                ("length", false),
            ),
            (
                classify_stream_ending(Some("incomplete"), Some("content_filter"), false, 0),
                false,
                (CONTENT_FILTER_REASON, false),
            ),
            (
                classify_stream_ending(Some("incomplete"), Some("max_output_tokens"), false, 0),
                true,
                ("length", false),
            ),
            (
                classify_stream_ending(Some("incomplete"), Some("length"), false, 0),
                false,
                ("incomplete", false),
            ),
            (
                classify_stream_ending(
                    Some("incomplete"),
                    Some("reasoning_deadline_exceeded"),
                    false,
                    0,
                ),
                false,
                ("stop", false),
            ),
            (
                classify_stream_ending(Some("incomplete"), None, false, 0),
                false,
                ("stop", false),
            ),
            (
                classify_stream_ending(Some("completed"), None, false, 0),
                true,
                ("stop", false),
            ),
            (
                classify_stream_ending(Some("failed"), None, false, 0),
                false,
                ("stop", false),
            ),
            (
                classify_stream_ending(Some("cancelled"), None, false, 0),
                false,
                ("stop", false),
            ),
            (
                classify_stream_ending(Some("queued"), None, false, 0),
                false,
                ("stop", false),
            ),
        ];
        for (ending, has_tool_calls, expected) in cases {
            assert_eq!(
                codex_finish_reason_for_ending(&ending, has_tool_calls),
                expected,
                "{:?} {has_tool_calls}",
                ending.kind()
            );
        }
    }

    #[test]
    fn codex_finish_reason_for_response_classifies_payloads_and_stub() {
        let stub = hermes_providers::stream_recovery::PARTIAL_STREAM_STUB_ID;
        assert_eq!(
            codex_finish_reason_for_response(&json!({"id": stub, "status": "completed"}), false),
            ("length", false)
        );

        let capped = json!({
            "id": stub,
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"}
        });
        let ending = classify_responses_value_ending(&capped, true, 0);
        assert_eq!(ending.kind(), StreamEndKind::CutAnswer);
        assert!(ending.hit_output_cap());
        assert_eq!(
            codex_finish_reason_for_response(&capped, false),
            ("length", false)
        );

        assert_eq!(
            codex_finish_reason_for_response(
                &json!({
                    "status": "incomplete",
                    "incomplete_details": {"reason": "content_filter"}
                }),
                false
            ),
            (CONTENT_FILTER_REASON, false)
        );
        assert_eq!(
            codex_finish_reason_for_response(
                &json!({
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"}
                }),
                false
            ),
            ("incomplete", false)
        );
        assert_eq!(
            codex_finish_reason_for_response(
                &json!({
                    "status": "incomplete",
                    "incomplete_details": {"reason": "length"}
                }),
                true
            ),
            ("length", false)
        );
        assert_eq!(
            codex_finish_reason_for_response(
                &json!({
                    "status": "incomplete",
                    "incomplete_details": {"reason": "reasoning_deadline_exceeded"}
                }),
                false
            ),
            ("stop", false)
        );
        assert_eq!(
            codex_finish_reason_for_response(&json!({"status": "completed"}), false),
            ("stop", false)
        );
        assert_eq!(
            codex_finish_reason_for_response(&json!({"status": "mystery"}), false),
            ("stop", false)
        );
    }

    #[test]
    fn codex_finish_reason_normalizes_status_and_reason_spelling() {
        assert_eq!(
            codex_finish_reason_for_response(
                &json!({
                    "status": " INCOMPLETE ",
                    "incomplete_details": {"reason": " Content_Filter "}
                }),
                false
            ),
            (CONTENT_FILTER_REASON, false)
        );
        assert_eq!(
            codex_finish_reason_for_ending(
                &classify_stream_ending(Some("INCOMPLETE"), Some("LENGTH"), false, 0),
                false
            ),
            ("incomplete", false)
        );
    }

    #[test]
    fn answer_text_keeps_the_model_words_apart_from_the_failure_copy() {
        let mut result = json!({
            "final_response": "Request failed after 3 attempts",
            "error": "Request failed after 3 attempts",
            "failed": true,
        });
        assert!(record_answer_text(
            &mut result,
            Some("Here is the half I finished."),
            Some(" and the unseen tail")
        ));
        assert_eq!(
            result[ANSWER_TEXT_KEY],
            "Here is the half I finished. and the unseen tail"
        );
        // The failure copy itself, a refused reply, and blank text keep nothing.
        let mut copy = json!({"error": "  the copy  ", "failed": true});
        assert!(!record_answer_text(&mut copy, Some("the copy"), None));
        let mut refused = json!({"error": "refused", "failure_reason": "content_policy_blocked"});
        assert!(!record_answer_text(
            &mut refused,
            Some("refused words"),
            Some("more")
        ));
        let mut blank = json!({"error": "x"});
        assert!(!record_answer_text(&mut blank, Some("  "), Some("")));
        assert!(blank.get(ANSWER_TEXT_KEY).is_none());
        // A non-object result cannot carry the key.
        assert!(!record_answer_text(&mut Value::Null, Some("words"), None));
        // An attempt that died unseen is the only text kept.
        let mut unseen = json!({"error": "provider failed"});
        assert!(record_answer_text(&mut unseen, None, Some("unseen words")));
        assert_eq!(unseen[ANSWER_TEXT_KEY], "unseen words");
    }

    #[test]
    fn a_kept_partial_answer_is_recorded_without_its_notice() {
        let mut result = json!({"final_response": "partial\n\n[notice]", "answer_kept": true});
        assert!(with_answer_text(&mut result, "partial"));
        assert_eq!(result[ANSWER_TEXT_KEY], "partial");
        let mut blank = json!({"final_response": "[notice]"});
        assert!(!with_answer_text(&mut blank, "  "));
        assert!(blank.get(ANSWER_TEXT_KEY).is_none());
        assert!(!with_answer_text(
            &mut Value::String("x".to_owned()),
            "words"
        ));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod wave66a_request_compat_tests {
    use super::*;

    fn request<'a>(model: &'a str, base_url: &'a str) -> RequestCompatInputs<'a> {
        RequestCompatInputs {
            model,
            base_url,
            ..RequestCompatInputs::default()
        }
    }

    fn env(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[test]
    fn unclosed_environment_tokens_stay_linear_and_verbatim() {
        let pathological = "${".repeat(20_000);
        let environment = BTreeMap::new();
        assert_eq!(expand_env_vars(&pathological, &environment), pathological);
        assert_eq!(env_ref_scan_text(&pathological), "");

        let mixed = format!("${{KNOWN}}-{pathological}");
        let environment = env(&[("KNOWN", "expanded")]);
        assert_eq!(
            expand_env_vars(&mixed, &environment),
            format!("expanded-{pathological}")
        );
        assert_eq!(env_ref_scan_text(&mixed), "${KNOWN}");
        assert_eq!(expand_env_vars("${}", &environment), "${}");
    }

    #[test]
    fn env_prefixed_and_whitespace_padded_references_expand() {
        let environment = env(&[("KNOWN", "expanded"), ("OTHER", "second")]);
        assert_eq!(
            expand_env_vars("${env:KNOWN}", &environment),
            "expanded",
            "Cursor-style SecretRef spellings resolve like bare names"
        );
        assert_eq!(
            expand_env_vars("${ env: KNOWN }", &environment),
            "expanded",
            "whitespace around the variable name is ignored"
        );
        assert_eq!(expand_env_vars("${ KNOWN }", &environment), "expanded");
        assert_eq!(
            expand_env_vars("a ${ env:KNOWN } b", &environment),
            "a expanded b"
        );
        assert_eq!(
            expand_env_vars("${env:MISSING}", &environment),
            "${env:MISSING}",
            "an unknown variable keeps its reference verbatim"
        );
        assert_eq!(
            expand_env_vars("${env:}", &environment),
            "${env:}",
            "an empty variable keeps its reference verbatim"
        );
        assert_eq!(
            expand_env_vars("${ env:KNOWN }-${KNOWN}", &environment),
            "expanded-expanded"
        );
        // Other SecretRef sources are never resolved here, matching upstream.
        assert_eq!(
            expand_env_vars("${file:KNOWN}", &environment),
            "${file:KNOWN}"
        );
    }

    #[test]
    fn only_native_hosts_receive_developer_system_prompts() {
        for endpoint in [
            "",
            "https://api.openai.com/v1",
            "https://sub.openai.com/v1",
            "https://service.azure.com/openai",
            "https://openrouter.ai/api/v1",
            "https://gateway.nousresearch.com/v1",
        ] {
            let decision = resolve_request_compat(&request("gpt-5-mini", endpoint));
            assert_eq!(
                decision.system_role,
                SystemPromptRole::Developer,
                "{endpoint}"
            );
        }
        for endpoint in [
            "https://relay.example/v1",
            "https://openai.com.evil.example/v1",
            "https://evilopenai.com/v1",
            "javascript:alert(1)",
        ] {
            let decision = resolve_request_compat(&request("gpt-5-mini", endpoint));
            assert_eq!(decision.system_role, SystemPromptRole::System, "{endpoint}");
        }
        assert_eq!(
            resolve_request_compat(&request("gpt-4o", "")).system_role,
            SystemPromptRole::System
        );
        assert_eq!(SystemPromptRole::Developer.as_str(), "developer");
        assert_eq!(SystemPromptRole::System.as_str(), "system");
    }

    #[test]
    fn profile_relay_and_role_model_participate_in_the_decision() {
        let inputs = RequestCompatInputs {
            model: "codex-mini",
            profile_base_url: Some("https://generic-relay.example/v1"),
            ..RequestCompatInputs::default()
        };
        assert_eq!(
            resolve_request_compat(&inputs).system_role,
            SystemPromptRole::System
        );

        let inputs = RequestCompatInputs {
            role_model: Some("vendor/gpt-5-custom"),
            ..request("other-model", "https://api.openai.com/v1")
        };
        assert_eq!(
            resolve_request_compat(&inputs).system_role,
            SystemPromptRole::Developer
        );
    }

    #[test]
    fn named_provider_role_overrides_the_relay_default() {
        let declarations = [
            NamedProviderRoleDeclaration {
                provider: "Team Relay".to_owned(),
                model: "_default".to_owned(),
                system_role: SystemPromptRole::System,
            },
            NamedProviderRoleDeclaration {
                provider: "custom:team relay".to_owned(),
                model: "GPT-5-MINI".to_owned(),
                system_role: SystemPromptRole::Developer,
            },
        ];
        let role = named_provider_system_role("CUSTOM:Team Relay", "gpt-5-mini", &declarations);
        assert_eq!(role, Some(SystemPromptRole::Developer));
        // A `_default` placeholder never matches a requested model, and `*`
        // is not a wildcard: only the spelled model name matches.
        assert_eq!(
            named_provider_system_role("custom:team relay", "other", &declarations),
            None
        );
        assert_eq!(
            named_provider_system_role("custom:team relay", "_default", &declarations),
            None
        );
        assert_eq!(
            named_provider_system_role("custom:unknown", "gpt-5-mini", &declarations),
            None
        );
        assert_eq!(
            named_provider_system_role("", "gpt-5-mini", &declarations),
            None,
            "an empty normalized provider never matches"
        );
        assert_eq!(
            named_provider_system_role("custom:", "gpt-5-mini", &declarations),
            None
        );

        let decision = resolve_request_compat(&RequestCompatInputs {
            requested_provider: "CUSTOM:Team Relay",
            named_provider_system_role: role,
            ..request("gpt-5-mini", "https://relay.example/v1")
        });
        assert_eq!(decision.system_role, SystemPromptRole::Developer);
    }

    #[test]
    fn exact_model_spelling_wins_over_a_later_case_insensitive_twin() {
        let declarations = [
            NamedProviderRoleDeclaration {
                provider: "relay".to_owned(),
                model: "Model".to_owned(),
                system_role: SystemPromptRole::System,
            },
            NamedProviderRoleDeclaration {
                provider: "relay".to_owned(),
                model: "MODEL".to_owned(),
                system_role: SystemPromptRole::Developer,
            },
        ];
        assert_eq!(
            named_provider_system_role("custom:relay", "MODEL", &declarations),
            Some(SystemPromptRole::Developer),
            "the first exact spelling wins regardless of declaration order"
        );
        assert_eq!(
            named_provider_system_role("custom:relay", "model", &declarations),
            Some(SystemPromptRole::System)
        );
        assert_eq!(
            named_provider_system_role("custom:relay", "missing", &declarations),
            None
        );
    }

    #[test]
    fn prompt_cache_capability_preserves_profile_precedence() {
        assert!(
            resolve_request_compat(&request("model", "https://api.openai.com/v1")).prompt_cache_key
        );
        assert!(
            !resolve_request_compat(&request("model", "https://api.openai.com.evil.example"))
                .prompt_cache_key
        );
        let inputs = RequestCompatInputs {
            supports_prompt_cache_key: true,
            profile_supports_prompt_cache_key: Some(false),
            ..RequestCompatInputs::default()
        };
        assert!(!resolve_request_compat(&inputs).prompt_cache_key);
        let inputs = RequestCompatInputs {
            profile_supports_prompt_cache_key: Some(true),
            ..RequestCompatInputs::default()
        };
        assert!(resolve_request_compat(&inputs).prompt_cache_key);
    }
}
