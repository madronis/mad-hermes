//! Native video file routing, request-budget stability, and refusal recovery.
//!
//! A live [`Message`] keeps the validated [`VideoInput`] exactly as it was
//! attached, while a persisted row stores only text and source-free markers.
//! The send path clones the in-memory history and decides, per route, whether
//! each clip goes out as a native video file or stays behind as a bounded text
//! note. Decisions are keyed by the clip payload, so replaying a conversation
//! sends the same bytes in the same position until a genuinely new clip needs
//! the room. A route refusal is classified by cause: an unsupported media type
//! retires native video for that endpoint, a size refusal retires only the
//! clips already sent, and transport or content-policy failures never trigger
//! a blind video fallback. Retained video and audio clips on later rebuilt
//! turns are restored by [`crate::image_replay`], which verifies the exact
//! admission path and SHA-256 before any file is opened.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Component, Path};

use hermes_core::{
    HermesConfig, HermesError, HermesResult, MAX_VIDEO_BASE64_BYTES, MAX_VIDEO_BYTES, Message,
    Role, VideoInput,
};
use hermes_providers::catalog;
use hermes_security::{PathPolicy, Redactor, check_raw_path, is_project_env_basename};

/// Video bytes one non-Portal request may carry before base64 expansion.
pub const REQUEST_VIDEO_BYTES: usize = 10 * 1024 * 1024;
/// Video bytes one Nous Portal request may carry before base64 expansion.
pub const NOUS_REQUEST_VIDEO_BYTES: usize = 5 * 1024 * 1024;
/// Whole request-body allowance used to keep room for text, tools, and images.
pub const REQUEST_BODY_BYTES: usize = 18_000_000;
/// Whole Nous Portal request-body allowance, below its 10 MB wire ceiling.
pub const NOUS_REQUEST_BODY_BYTES: usize = 9_500_000;
/// Routes whose per-clip decisions are retained for prompt-cache stability.
pub const MAX_VIDEO_ROUTES: usize = 32;
/// Per-route clip decisions retained for prompt-cache stability.
pub const MAX_VIDEO_DECISIONS: usize = 256;
/// Bounded context estimate for one native video part.
///
/// A video must never be priced by its base64 length: a 10 MB clip is not
/// millions of prompt tokens. The fixed estimate deliberately matches the
/// portable frame group it can replace.
pub const VIDEO_CONTEXT_TOKEN_ESTIMATE: usize = 4_096;

/// Configured policy for native video input.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VideoInputMode {
    /// Use the model catalog or an explicit capability override.
    #[default]
    Auto,
    /// Send native video wherever the active wire mode supports it.
    Native,
    /// Keep video out of the request and retain the portable history entry.
    Text,
}

impl VideoInputMode {
    /// Parse the upstream `agent.video_input_mode` spelling.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("native") {
            Self::Native
        } else if raw.trim().eq_ignore_ascii_case("text") {
            Self::Text
        } else {
            Self::Auto
        }
    }
}

/// Per-request byte ceilings for one route.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeVideoLimits {
    /// Maximum decoded video bytes carried by the request.
    pub max_video_bytes: usize,
    /// Approximate whole-body ceiling after base64 expansion.
    pub max_body_bytes: usize,
}

impl NativeVideoLimits {
    /// Return the limits for the endpoint host, not the provider label.
    ///
    /// The Portal is also reached through custom OpenAI-compatible provider
    /// names, so its smaller body budget follows an exact host match.
    #[must_use]
    pub fn for_base_url(base_url: &str) -> Self {
        if is_nous_portal(base_url) {
            Self {
                max_video_bytes: NOUS_REQUEST_VIDEO_BYTES,
                max_body_bytes: NOUS_REQUEST_BODY_BYTES,
            }
        } else {
            Self {
                max_video_bytes: REQUEST_VIDEO_BYTES,
                max_body_bytes: REQUEST_BODY_BYTES,
            }
        }
    }
}

/// One fully qualified chat route and its native video verdict.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct NativeVideoRoute {
    provider: String,
    model: String,
    base_url: String,
    api_mode: String,
    supports_video: bool,
}

impl NativeVideoRoute {
    /// Construct a route verdict for tests or an explicit provider adapter.
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
        base_url: impl Into<String>,
        api_mode: impl Into<String>,
        supports_video: bool,
    ) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            base_url: base_url.into(),
            api_mode: api_mode.into(),
            supports_video,
        }
    }

    /// Resolve the active route from typed config and the curated catalog.
    ///
    /// `agent.video_input_mode` controls the policy. An explicit
    /// `agent.supports_video` or `providers.<p>.models.<m>.supports_video`
    /// override wins in `auto`; otherwise the curated catalog must positively
    /// list video input. Unknown routes therefore fail closed.
    #[must_use]
    pub fn from_config(config: &HermesConfig, provider: &str, model: &str) -> Self {
        let mode = config
            .agent
            .upstream
            .get("video_input_mode")
            .and_then(serde_json::Value::as_str)
            .map_or(VideoInputMode::Auto, VideoInputMode::parse);
        let declared = configured_video_capability(config, provider, model);
        let supports_video = match mode {
            VideoInputMode::Native => true,
            VideoInputMode::Text => false,
            VideoInputMode::Auto => declared
                .or_else(|| catalog::model_supports_video_input(provider, model))
                .unwrap_or(false),
        };
        Self::new(
            provider,
            model,
            config.base_url.clone().unwrap_or_default(),
            config.api_mode.clone(),
            supports_video,
        )
    }

    /// Whether this route's chat-completions wire form carries `video_url`.
    #[must_use]
    pub fn takes_video(&self) -> bool {
        self.supports_video
            && self
                .api_mode
                .trim()
                .eq_ignore_ascii_case("chat_completions")
    }

    /// Provider label used only to separate route-specific decisions.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Model identifier used only to separate route-specific decisions.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Base URL used to select the request byte budget.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Byte ceilings for this endpoint.
    #[must_use]
    pub fn limits(&self) -> NativeVideoLimits {
        NativeVideoLimits::for_base_url(&self.base_url)
    }
}

fn configured_video_capability(config: &HermesConfig, provider: &str, model: &str) -> Option<bool> {
    configured_media_capability(config, provider, model, "supports_video")
}

/// Resolve the configured native-audio capability for a provider model.
///
/// The agent-wide key wins over the per-provider model override. Unknown
/// models stay unknown so the caller can fail closed.
#[must_use]
pub fn configured_audio_capability(
    config: &HermesConfig,
    provider: &str,
    model: &str,
) -> Option<bool> {
    configured_media_capability(config, provider, model, "supports_audio")
}

pub(crate) fn configured_media_capability(
    config: &HermesConfig,
    provider: &str,
    model: &str,
    key: &str,
) -> Option<bool> {
    let agent_override = if is_configured_main_model(config, provider, model) {
        config
            .agent
            .upstream
            .get(key)
            .and_then(serde_json::Value::as_bool)
    } else {
        None
    };
    agent_override.or_else(|| {
        config
            .upstream
            .get("providers")
            .and_then(|providers| providers.get(provider))
            .and_then(|entry| entry.get("models"))
            .and_then(|models| models.get(model))
            .and_then(|entry| entry.get(key))
            .and_then(serde_json::Value::as_bool)
    })
}

/// Whether the active route is the configured main provider/model pair.
///
/// A `model:`-level `supports_video` or `supports_audio` flag describes that
/// exact configured model, so it must never travel to a runtime model switch,
/// a fallback model, or a subagent that selects another route.
fn is_configured_main_model(config: &HermesConfig, provider: &str, model: &str) -> bool {
    config.provider.trim().eq_ignore_ascii_case(provider.trim())
        && config.model.trim() == model.trim()
}

/// One bounded video message selected for the wire.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeVideoPreparation {
    /// The request-only message clone. Canonical history is never mutated.
    pub messages: Vec<Message>,
    /// Whether at least one video file remains on this request.
    pub sent_native: bool,
    /// Number of video attachments replaced by a stable note.
    pub omitted: usize,
    /// Request-scoped token that names exactly this attempt's native files.
    pub attempt: PreparedMediaAttempt,
}

/// One request's native-video attempt, carried from preparation to recovery.
///
/// The token owns the route and the clip keys the request actually serialized,
/// so failure classification never consults shared mutable "last attempt"
/// state. Two sessions or two concurrent turns can therefore be prepared and
/// recover independently without clobbering each other.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedMediaAttempt {
    route: NativeVideoRoute,
    sent_keys: Vec<ClipKey>,
    sent_native: bool,
}

impl PreparedMediaAttempt {
    /// The route this attempt was prepared for.
    #[must_use]
    pub fn route(&self) -> &NativeVideoRoute {
        &self.route
    }

    /// Whether this attempt serialized at least one native video file.
    #[must_use]
    pub fn sent_native(&self) -> bool {
        self.sent_native
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VideoDelivery {
    NativeFile,
    PortableFrames,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct ClipKey {
    media_type: String,
    digest: String,
}

#[derive(Clone, Debug)]
struct VideoGroup<'a> {
    message_index: usize,
    video_index: usize,
    key: ClipKey,
    video: &'a VideoInput,
}

/// Per-agent decision memory for stable video history across requests.
#[derive(Clone, Debug, Default)]
pub struct NativeVideoState {
    decisions: BTreeMap<NativeVideoRoute, BTreeMap<ClipKey, VideoDelivery>>,
    refused_routes: BTreeSet<NativeVideoRoute>,
}

impl NativeVideoState {
    /// Whether the route accepts another native video file.
    #[must_use]
    pub fn route_takes_video(&self, route: &NativeVideoRoute) -> bool {
        route.takes_video() && !self.refused_routes.contains(route)
    }

    /// Prepare a request copy without mutating persisted history.
    #[must_use]
    pub fn attach_native_videos(
        &mut self,
        messages: &[Message],
        route: &NativeVideoRoute,
    ) -> NativeVideoPreparation {
        self.attach_native_videos_with_limits(messages, route, route.limits())
    }

    /// Prepare a request with explicit byte ceilings.
    ///
    /// Existing decisions are not recomputed merely because unrelated text
    /// grew. New clips are considered newest first; when they cannot fit and
    /// older clips occupy over a quarter of the video budget, the older set
    /// yields once and the newest clips take priority. A clip that appears more
    /// than once in the request is serialized once, so duplicate occurrences
    /// can never consume the video or body budget twice.
    #[must_use]
    pub fn attach_native_videos_with_limits(
        &mut self,
        messages: &[Message],
        route: &NativeVideoRoute,
        limits: NativeVideoLimits,
    ) -> NativeVideoPreparation {
        let mut out = messages.to_vec();
        let invalid_role_omitted = strip_non_user_videos(&mut out);
        let groups = scan_video_groups(messages);
        if groups.is_empty() {
            return preparation(out, invalid_role_omitted, route, Vec::new());
        }
        if !self.route_takes_video(route) {
            let omitted = invalid_role_omitted.saturating_add(omit_groups(
                &mut out,
                &groups,
                "this route does not accept video input",
            ));
            return preparation(out, omitted, route, Vec::new());
        }

        let current_keys: BTreeSet<ClipKey> =
            groups.iter().map(|group| group.key.clone()).collect();
        let mut decisions = self.decisions.get(route).cloned().unwrap_or_default();
        decisions.retain(|key, _| current_keys.contains(key));
        place_new_groups(messages, &groups, &mut decisions, limits);
        self.store_decisions(route, &decisions);

        let omitted =
            invalid_role_omitted.saturating_add(apply_decisions(&mut out, &groups, &decisions));
        let sent_keys = native_sent_keys(&groups, &decisions);
        preparation(out, omitted, route, sent_keys)
    }

    /// Copy stable video decisions and endpoint refusals to a fork.
    pub fn inherit_videos(&mut self, parent: &Self) {
        self.decisions.clone_from(&parent.decisions);
        self.refused_routes.clone_from(&parent.refused_routes);
    }

    /// Retire native video after a failure actually caused by one attempt.
    ///
    /// The caller passes the request-scoped [`PreparedMediaAttempt`] that
    /// produced the failed request, so a concurrent turn's route and clip
    /// decisions are never consulted or mutated. The method returns `None`
    /// when the failure was transport, policy, unrelated, or happened on a
    /// request that carried no native file. A size refusal retires only the
    /// clips that attempt already sent; an unsupported-file refusal also
    /// retires the endpoint. Both return a recovery that retries once with the
    /// portable representation.
    /// Content-policy and transport failures are never converted into a blind
    /// video fallback.
    pub fn recover_video_refused(
        &mut self,
        attempt: &PreparedMediaAttempt,
        status: Option<u16>,
        detail: &str,
    ) -> Option<VideoRefusal> {
        if !attempt.sent_native {
            return None;
        }
        let cause = classify_video_refusal(status, detail);
        let (retry_with_frames, retires_route) = match cause {
            VideoRefusalCause::TooLarge => (true, false),
            VideoRefusalCause::UnsupportedVideo => (true, true),
            VideoRefusalCause::Transport
            | VideoRefusalCause::Policy
            | VideoRefusalCause::NotAboutVideo => return None,
        };
        if let Some(decisions) = self.decisions.get_mut(&attempt.route) {
            for key in &attempt.sent_keys {
                decisions.insert(key.clone(), VideoDelivery::PortableFrames);
            }
        }
        if retires_route {
            self.retire_route(&attempt.route);
        }
        Some(VideoRefusal {
            cause,
            retry_with_frames,
            retires_route,
        })
    }

    fn retire_route(&mut self, route: &NativeVideoRoute) {
        if self.refused_routes.len() >= MAX_VIDEO_ROUTES
            && let Some(oldest) = self.refused_routes.iter().next().cloned()
        {
            self.refused_routes.remove(&oldest);
        }
        self.refused_routes.insert(route.clone());
    }

    fn store_decisions(
        &mut self,
        route: &NativeVideoRoute,
        decisions: &BTreeMap<ClipKey, VideoDelivery>,
    ) {
        if !self.decisions.contains_key(route)
            && self.decisions.len() >= MAX_VIDEO_ROUTES
            && let Some(oldest) = self.decisions.keys().next().cloned()
        {
            self.decisions.remove(&oldest);
        }
        let mut decisions = decisions.clone();
        while decisions.len() > MAX_VIDEO_DECISIONS {
            let Some(oldest) = decisions.keys().next().cloned() else {
                break;
            };
            decisions.remove(&oldest);
        }
        self.decisions.insert(route.clone(), decisions);
    }
}

/// The cause of a provider refusal, separated from the recovery action.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VideoRefusalCause {
    /// The provider rejected the video part, media type, or size.
    UnsupportedVideo,
    /// The provider refused the request body as too large.
    TooLarge,
    /// A transient transport or upstream failure unrelated to video support.
    Transport,
    /// A safety or content policy refusal.
    Policy,
    /// The failure does not name the video or its content parts.
    NotAboutVideo,
}

/// An actionable refusal recovery.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VideoRefusal {
    /// Classified cause that produced this recovery.
    pub cause: VideoRefusalCause,
    /// Whether retrying with the portable representation is appropriate.
    pub retry_with_frames: bool,
    /// Whether native video is retired for the endpoint for this session.
    pub retires_route: bool,
}

/// Classify a failed request that carried a native video file.
#[must_use]
pub fn classify_video_refusal(status: Option<u16>, detail: &str) -> VideoRefusalCause {
    let status = status.or_else(|| http_status_hint(detail));
    let lower = bounded_lowercase(detail);
    if status == Some(413) {
        return VideoRefusalCause::TooLarge;
    }
    if status.is_some_and(is_transport_status) {
        return VideoRefusalCause::Transport;
    }
    if status.is_none() && is_transport_text(&lower) {
        return VideoRefusalCause::Transport;
    }
    if is_policy_text(&lower) {
        return VideoRefusalCause::Policy;
    }
    if status == Some(415)
        || (matches!(status, Some(400 | 404 | 422)) && names_media_parts(&lower))
        || (status.is_none() && names_media_parts(&lower) && names_unsupported_media(&lower))
    {
        return VideoRefusalCause::UnsupportedVideo;
    }
    VideoRefusalCause::NotAboutVideo
}

fn names_unsupported_media(lower: &str) -> bool {
    ["support", "invalid", "unsupported", "reject"]
        .iter()
        .any(|marker| lower.contains(marker))
}

/// Extract the first HTTP status named by a provider error.
///
/// The scan is bounded and accepts the two stable wrappers used by the
/// provider transports: `HTTP <status>` and `Error code: <status>`.
#[must_use]
pub fn http_status_hint(detail: &str) -> Option<u16> {
    let lower = bounded_lowercase(detail);
    let (start, prefix_len) = lower
        .find("http ")
        .map(|index| (index, 5))
        .or_else(|| lower.find("error code: ").map(|index| (index, 12)))?;
    let digits: String = lower
        .get(start.saturating_add(prefix_len)..)?
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

fn is_transport_status(status: u16) -> bool {
    matches!(status, 408 | 425 | 429 | 500..=599)
}

fn is_transport_text(lower: &str) -> bool {
    [
        "connection reset",
        "connection refused",
        "connection closed",
        "timed out",
        "timeout",
        "temporarily unavailable",
        "transport",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

fn is_policy_text(lower: &str) -> bool {
    [
        "content policy",
        "content_policy",
        "content_filter",
        "safety",
        "moderation",
        "blocked by policy",
        "policy violation",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

fn names_media_parts(lower: &str) -> bool {
    if lower.contains("video") {
        return true;
    }
    if lower.contains("audio") {
        return false;
    }
    if lower.contains("multimodal")
        || lower.contains("content part")
        || lower.contains("content type")
        || lower.contains("content block")
    {
        return true;
    }
    lower
        .split(|character: char| !character.is_ascii_alphanumeric())
        .any(|word| matches!(word, "media" | "modality"))
}

fn bounded_lowercase(detail: &str) -> String {
    detail
        .chars()
        .take(4_096)
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Whether a message is the only kind that can carry a scan-eligible video.
///
/// The content type is narrowed to a user message with at least one typed
/// video attachment. A plain string that happens to mention frames, video,
/// or a path is never scanned or opened.
#[must_use]
pub fn message_may_carry_videos(message: &Message) -> bool {
    message.role == Role::User && !message.videos.is_empty()
}

fn strip_non_user_videos(messages: &mut [Message]) -> usize {
    messages.iter_mut().fold(0_usize, |omitted, message| {
        if message.role == Role::User || message.videos.is_empty() {
            return omitted;
        }
        let count = message.videos.len();
        message.videos.clear();
        omitted.saturating_add(count)
    })
}

fn scan_video_groups(messages: &[Message]) -> Vec<VideoGroup<'_>> {
    let mut groups = Vec::new();
    for (message_index, message) in messages.iter().enumerate() {
        if !message_may_carry_videos(message) {
            continue;
        }
        for (video_index, video) in message.videos.iter().enumerate() {
            groups.push(VideoGroup {
                message_index,
                video_index,
                key: clip_key(video),
                video,
            });
        }
    }
    groups
}

/// Build one preparation result and its request-scoped attempt token.
fn preparation(
    messages: Vec<Message>,
    omitted: usize,
    route: &NativeVideoRoute,
    sent_keys: Vec<ClipKey>,
) -> NativeVideoPreparation {
    let sent_native = !sent_keys.is_empty();
    NativeVideoPreparation {
        messages,
        sent_native,
        omitted,
        attempt: PreparedMediaAttempt {
            route: route.clone(),
            sent_keys,
            sent_native,
        },
    }
}

/// Return the distinct clip keys this request serializes natively.
fn native_sent_keys(
    groups: &[VideoGroup<'_>],
    decisions: &BTreeMap<ClipKey, VideoDelivery>,
) -> Vec<ClipKey> {
    let mut sent_keys = Vec::new();
    let mut seen = BTreeSet::new();
    for group in groups {
        if decisions.get(&group.key) == Some(&VideoDelivery::NativeFile)
            && seen.insert(group.key.clone())
        {
            sent_keys.push(group.key.clone());
        }
    }
    sent_keys
}

fn clip_key(video: &VideoInput) -> ClipKey {
    let encoded_len = video.data_base64.len();
    let digest = if encoded_len > MAX_VIDEO_BASE64_BYTES {
        format!("oversized:{encoded_len}")
    } else {
        Redactor::sha256_hex(video.data_base64.as_bytes())
    };
    ClipKey {
        media_type: video.media_type.clone(),
        digest,
    }
}

fn place_new_groups(
    messages: &[Message],
    groups: &[VideoGroup<'_>],
    decisions: &mut BTreeMap<ClipKey, VideoDelivery>,
    limits: NativeVideoLimits,
) {
    let mut new_groups = Vec::new();
    let mut seen = BTreeSet::new();
    for group in groups.iter().rev() {
        if !decisions.contains_key(&group.key) && seen.insert(group.key.clone()) {
            new_groups.push(group.clone());
        }
    }
    if new_groups.is_empty() {
        return;
    }

    let base_body = estimate_body_without_videos(messages);
    let (mut raw_used, mut encoded_used) = selected_payload(groups, decisions);
    let wanted = new_groups
        .iter()
        .map(|group| group.video.decoded_len())
        .fold(0_usize, usize::saturating_add);
    let remaining_video = limits.max_video_bytes.saturating_sub(raw_used);
    let remaining_body = limits
        .max_body_bytes
        .saturating_sub(base_body.saturating_add(encoded_used))
        .saturating_mul(3)
        / 4;
    if raw_used.saturating_mul(4) > limits.max_video_bytes
        && wanted > remaining_video.min(remaining_body)
    {
        for delivery in decisions.values_mut() {
            if *delivery == VideoDelivery::NativeFile {
                *delivery = VideoDelivery::PortableFrames;
            }
        }
        raw_used = 0;
        encoded_used = 0;
    }

    for (position, group) in new_groups.iter().enumerate() {
        let remaining_new = new_groups.len().saturating_sub(position);
        let share = limits.max_video_bytes.saturating_sub(raw_used).min(
            limits
                .max_body_bytes
                .saturating_sub(base_body.saturating_add(encoded_used))
                .saturating_mul(3)
                / 4,
        ) / remaining_new;
        let encoded_len = group.video.data_base64.len();
        let decoded_len = group.video.decoded_len();
        let delivery = if !group.video.data_base64.is_empty()
            && encoded_len <= MAX_VIDEO_BASE64_BYTES
            && decoded_len <= MAX_VIDEO_BYTES
            && decoded_len <= share
            && group.video.validate().is_ok()
        {
            VideoDelivery::NativeFile
        } else {
            VideoDelivery::PortableFrames
        };
        decisions.insert(group.key.clone(), delivery);
        if delivery == VideoDelivery::NativeFile {
            raw_used = raw_used.saturating_add(decoded_len);
            encoded_used = encoded_used.saturating_add(encoded_len);
        }
    }
}

/// Bytes already committed by distinct clips serialized natively.
///
/// A repeated occurrence is not counted again because [`apply_decisions`]
/// emits only the newest copy of each distinct clip.
fn selected_payload(
    groups: &[VideoGroup<'_>],
    decisions: &BTreeMap<ClipKey, VideoDelivery>,
) -> (usize, usize) {
    let mut seen = BTreeSet::new();
    groups
        .iter()
        .fold((0_usize, 0_usize), |(raw, encoded), group| {
            if decisions.get(&group.key) == Some(&VideoDelivery::NativeFile)
                && seen.insert(group.key.clone())
            {
                (
                    raw.saturating_add(group.video.decoded_len()),
                    encoded.saturating_add(group.video.data_base64.len()),
                )
            } else {
                (raw, encoded)
            }
        })
}

fn estimate_body_without_videos(messages: &[Message]) -> usize {
    messages.iter().fold(0_usize, |total, message| {
        let images = message.images.iter().fold(0_usize, |sum, image| {
            sum.saturating_add(image.data_base64.len())
        });
        let audio = message.audio.iter().fold(0_usize, |sum, audio| {
            sum.saturating_add(audio.data_base64.len())
        });
        let tool_arguments = message.tool_calls.iter().fold(0_usize, |sum, call| {
            sum.saturating_add(call.arguments.to_string().len())
        });
        total
            .saturating_add(message.content.len())
            .saturating_add(images)
            .saturating_add(audio)
            .saturating_add(tool_arguments)
            .saturating_add(256)
    })
}

fn apply_decisions(
    out: &mut [Message],
    groups: &[VideoGroup<'_>],
    decisions: &BTreeMap<ClipKey, VideoDelivery>,
) -> usize {
    let kept = kept_native_occurrences(groups, decisions);
    let mut omitted: usize = 0;
    let message_indexes: BTreeSet<usize> = groups.iter().map(|group| group.message_index).collect();
    for message_index in message_indexes {
        let Some(message) = out.get_mut(message_index) else {
            continue;
        };
        let mut budget_omitted: usize = 0;
        let mut duplicate_omitted: usize = 0;
        let mut retained = Vec::with_capacity(message.videos.len());
        for (video_index, video) in message.videos.iter().enumerate() {
            let key = clip_key(video);
            if decisions.get(&key) != Some(&VideoDelivery::NativeFile) {
                budget_omitted = budget_omitted.saturating_add(1);
            } else if kept.contains(&(message_index, video_index, key)) {
                retained.push(video.clone());
            } else {
                duplicate_omitted = duplicate_omitted.saturating_add(1);
            }
        }
        message.videos = retained;
        omitted = omitted
            .saturating_add(budget_omitted)
            .saturating_add(duplicate_omitted);
        if budget_omitted > 0 {
            append_omission_note(message, budget_omitted);
        }
        if duplicate_omitted > 0 {
            append_reason_note(
                message,
                duplicate_omitted,
                "an identical clip was already sent earlier in this request",
            );
        }
    }
    omitted
}

/// Choose the newest occurrence of every clip that is serialized natively.
///
/// A request may repeat one attachment in several history rows. The provider
/// receives exactly one copy, so both the video byte cap and the whole-body cap
/// account for one occurrence per distinct clip.
fn kept_native_occurrences(
    groups: &[VideoGroup<'_>],
    decisions: &BTreeMap<ClipKey, VideoDelivery>,
) -> BTreeSet<(usize, usize, ClipKey)> {
    let mut chosen = BTreeSet::new();
    let mut kept = BTreeSet::new();
    for group in groups.iter().rev() {
        if decisions.get(&group.key) == Some(&VideoDelivery::NativeFile)
            && chosen.insert(group.key.clone())
        {
            kept.insert((group.message_index, group.video_index, group.key.clone()));
        }
    }
    kept
}

fn omit_groups(out: &mut [Message], groups: &[VideoGroup<'_>], reason: &str) -> usize {
    let mut omitted: usize = 0;
    let message_indexes: BTreeSet<usize> = groups.iter().map(|group| group.message_index).collect();
    for message_index in message_indexes {
        let Some(message) = out.get_mut(message_index) else {
            continue;
        };
        let count = message.videos.len();
        if count == 0 {
            continue;
        }
        message.videos.clear();
        omitted = omitted.saturating_add(count);
        append_reason_note(message, count, reason);
    }
    omitted
}

fn append_omission_note(message: &mut Message, count: usize) {
    append_reason_note(
        message,
        count,
        "it exceeds this request's video budget or failed local validation",
    );
}

fn append_reason_note(message: &mut Message, count: usize, reason: &str) {
    if !message.content.is_empty() {
        message.content.push_str("\n\n");
    }
    let noun = if count == 1 {
        "video was"
    } else {
        "videos were"
    };
    let note = format!(
        "[{count} attached {noun} not sent as a native file because {reason}; the original attachment remains in history.]"
    );
    message.content.push_str(&note);
}

fn is_nous_portal(base_url: &str) -> bool {
    let Some(host) = base_url_host(base_url) else {
        return false;
    };
    host.eq_ignore_ascii_case("nousresearch.com")
        || host.to_ascii_lowercase().ends_with(".nousresearch.com")
}

fn base_url_host(base_url: &str) -> Option<&str> {
    let (scheme, rest) = base_url.split_once("://")?;
    if !(scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("http")) {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next()?;
    if authority.is_empty()
        || authority.contains('@')
        || authority.contains('\\')
        || authority
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
    {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        return rest.get(..end);
    }
    let host = authority.split(':').next().unwrap_or(authority);
    (!host.is_empty()).then_some(host)
}

/// Read one video from a confined regular file with bounded size and magic checks.
///
/// Remote URLs and data URLs are rejected: this path is exclusively for files
/// already inside the workspace. [`PathPolicy::open_read_resolved`] walks every
/// component with `O_NOFOLLOW`, refuses symlinks, non-regular files, FIFOs, and
/// paths outside the pinned root, and verifies the opened descriptor. The
/// extension selects the declared MIME type, but [`VideoInput::from_bytes`]
/// independently verifies container magic bytes before the bytes are accepted.
pub fn read_confined_native_video(
    path_policy: &PathPolicy,
    path: &Path,
    max_bytes: usize,
) -> HermesResult<VideoInput> {
    let raw = path.to_string_lossy();
    if raw.starts_with("data:") || raw.contains("://") {
        return Err(HermesError::Security(
            "native video input must be a confined local file, not a URL".to_owned(),
        ));
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(HermesError::Security(
            "native video path must not contain '..' components".to_owned(),
        ));
    }
    check_raw_path(path).map_err(|denial| {
        HermesError::Security(format!(
            "native video path refused by file-safety policy: {denial}"
        ))
    })?;
    if path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(is_project_env_basename)
    {
        return Err(HermesError::Security(
            "native video input must not name a credential file".to_owned(),
        ));
    }
    let limit = max_bytes.min(MAX_VIDEO_BYTES);
    if limit == 0 {
        return Err(HermesError::Validation(
            "native video byte limit must be greater than zero".to_owned(),
        ));
    }
    let media_type = video_mime_type(path).ok_or_else(|| {
        HermesError::Validation(
            "unsupported video format; expected MP4, WebM, MOV, AVI, MKV, or MPEG".to_owned(),
        )
    })?;
    let (file, _resolved) = path_policy.open_read_resolved(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(
            "native video input is not a regular file".to_owned(),
        ));
    }
    let length = metadata.len();
    if length == 0 || length > u64::try_from(limit).unwrap_or(u64::MAX) {
        return Err(HermesError::Validation(format!(
            "native video must be between 1 and {limit} bytes"
        )));
    }
    let mut bytes = Vec::with_capacity(limit.min(64 * 1024));
    let mut bounded = file.take(u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1));
    bounded.read_to_end(&mut bytes)?;
    if bytes.is_empty() || bytes.len() > limit {
        return Err(HermesError::Validation(format!(
            "native video must be between 1 and {limit} bytes"
        )));
    }
    VideoInput::from_bytes(media_type, &bytes)
}

/// Read one video under the canonical 37 MiB decoded attachment ceiling.
pub fn read_native_video(path_policy: &PathPolicy, path: &Path) -> HermesResult<VideoInput> {
    read_confined_native_video(path_policy, path, MAX_VIDEO_BYTES)
}

fn video_mime_type(path: &Path) -> Option<&'static str> {
    let extension = path.extension()?.to_str()?;
    if extension.eq_ignore_ascii_case("mp4") {
        Some("video/mp4")
    } else if extension.eq_ignore_ascii_case("webm") {
        Some("video/webm")
    } else if extension.eq_ignore_ascii_case("mov") {
        Some("video/mov")
    } else if extension.eq_ignore_ascii_case("mpeg") || extension.eq_ignore_ascii_case("mpg") {
        Some("video/mpeg")
    } else if extension.eq_ignore_ascii_case("avi") || extension.eq_ignore_ascii_case("mkv") {
        Some("video/mp4")
    } else {
        None
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use std::path::Path;

    use hermes_core::{HermesConfig, HermesError, Message, VideoInput};
    use hermes_security::PathPolicy;
    use serde_json::json;

    use super::*;

    const MP4: &[u8] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00";

    fn clip_of_len(length: usize, marker: u8) -> VideoInput {
        let mut bytes = MP4.to_vec();
        bytes.truncate(length.min(MP4.len()));
        bytes.resize(length, marker);
        VideoInput::from_bytes("video/mp4", &bytes).unwrap()
    }

    fn route() -> NativeVideoRoute {
        NativeVideoRoute::new(
            "custom",
            "sees-video",
            "https://api.example.invalid/v1",
            "chat_completions",
            true,
        )
    }

    fn generous_limits() -> NativeVideoLimits {
        NativeVideoLimits {
            max_video_bytes: 10 * 1024 * 1024,
            max_body_bytes: 18_000_000,
        }
    }

    #[test]
    fn route_capability_is_chat_only_and_config_overrides_fail_closed() {
        assert!(route().takes_video());
        assert!(
            !NativeVideoRoute::new("p", "m", "https://x.invalid", "responses", true).takes_video()
        );
        let mut config = HermesConfig::default();
        let unknown = NativeVideoRoute::from_config(&config, "custom", "unknown-model");
        assert!(!unknown.takes_video());
        let gemini = NativeVideoRoute::from_config(&config, "openrouter", "google/gemini-3");
        assert!(gemini.takes_video());
        config
            .agent
            .upstream
            .insert("video_input_mode".to_owned(), json!("text"));
        assert!(!NativeVideoRoute::from_config(&config, "custom", "sees-video").takes_video());
        config
            .agent
            .upstream
            .insert("video_input_mode".to_owned(), json!("native"));
        assert!(NativeVideoRoute::from_config(&config, "custom", "sees-video").takes_video());
        config
            .agent
            .upstream
            .insert("video_input_mode".to_owned(), json!("auto"));
        // The agent-wide override describes the configured main model only.
        config.provider = "custom".to_owned();
        config.model = "sees-video".to_owned();
        config
            .agent
            .upstream
            .insert("supports_video".to_owned(), json!(true));
        assert!(NativeVideoRoute::from_config(&config, "custom", "sees-video").takes_video());
        for switched in ["other-model", "fallback-video-model"] {
            assert!(
                !NativeVideoRoute::from_config(&config, "custom", switched).takes_video(),
                "{switched}"
            );
        }
        assert!(!NativeVideoRoute::from_config(&config, "openai", "gpt-4o").takes_video());
    }

    #[test]
    fn configured_audio_capability_prefers_agent_then_model() {
        let mut config = HermesConfig::default();
        assert_eq!(
            configured_audio_capability(&config, "custom", "hears-audio"),
            None
        );
        config.upstream.insert(
            "providers".to_owned(),
            json!({
                "custom": {
                    "models": {
                        "hears-audio": {"supports_audio": true},
                        "deaf": {"supports_audio": false}
                    }
                }
            }),
        );
        assert_eq!(
            configured_audio_capability(&config, "custom", "hears-audio"),
            Some(true)
        );
        assert_eq!(
            configured_audio_capability(&config, "custom", "deaf"),
            Some(false)
        );
        config
            .agent
            .upstream
            .insert("supports_audio".to_owned(), json!(false));
        // The agent-wide flag no longer leaks onto a non-configured route.
        assert_eq!(
            configured_audio_capability(&config, "custom", "hears-audio"),
            Some(true)
        );
        config.provider = "custom".to_owned();
        config.model = "hears-audio".to_owned();
        assert_eq!(
            configured_audio_capability(&config, "custom", "hears-audio"),
            Some(false)
        );
        assert_eq!(
            configured_audio_capability(&config, "custom", "switched-audio"),
            None
        );
        assert_eq!(
            configured_audio_capability(&config, "other", "fallback-audio"),
            None
        );
    }

    #[test]
    fn native_history_is_unchanged_and_only_user_video_fields_are_scanned() {
        let video = clip_of_len(32, b'a');
        let history = vec![Message::with_videos("what happens?", vec![video.clone()])];
        let mut state = NativeVideoState::default();
        let sent = state.attach_native_videos_with_limits(&history, &route(), generous_limits());
        assert!(sent.sent_native);
        assert_eq!(sent.omitted, 0);
        assert_eq!(sent.messages[0].videos, vec![video.clone()]);
        assert_eq!(history[0].videos, vec![video.clone()]);

        let mut labelled =
            Message::user("[Video frames from /sensitive/typed/path.mp4 | 2 frames]");
        labelled.images.push(
            hermes_core::ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap(),
        );
        let mut assistant = Message::assistant("answer", None, Vec::new());
        assistant.videos = vec![video];
        let messages = [labelled, assistant];
        let scanned = scan_video_groups(&messages);
        assert_eq!(scanned.len(), 0);
        assert!(!message_may_carry_videos(&Message::user(
            "plain video text"
        )));

        let mut tool = Message::tool_result("call-1", "inspect", "result");
        tool.videos = vec![clip_of_len(16, b't')];
        let stripped = state.attach_native_videos_with_limits(
            std::slice::from_ref(&tool),
            &route(),
            generous_limits(),
        );
        assert_eq!(stripped.omitted, 1);
        assert_eq!(stripped.messages[0].videos, [] as [VideoInput; 0]);
    }

    #[test]
    fn newest_video_wins_and_sent_history_repeats_byte_stably() {
        let first = Message::with_videos("one", vec![clip_of_len(40, b'1')]);
        let second = Message::with_videos("two", vec![clip_of_len(40, b'2')]);
        let third = Message::with_videos("three", vec![clip_of_len(90, b'3')]);
        let limits = NativeVideoLimits {
            max_video_bytes: 100,
            max_body_bytes: 9_000,
        };
        let mut state = NativeVideoState::default();
        let alone =
            state.attach_native_videos_with_limits(std::slice::from_ref(&first), &route(), limits);
        assert!(alone.sent_native);
        let both = state.attach_native_videos_with_limits(
            &[first.clone(), second.clone()],
            &route(),
            limits,
        );
        assert_eq!(both.messages[0], alone.messages[0]);
        assert_eq!(both.messages[1].videos.len(), 1);

        let crowded = state.attach_native_videos_with_limits(
            &[first.clone(), second.clone(), third.clone()],
            &route(),
            limits,
        );
        assert_eq!(crowded.messages[0].videos.len(), 0);
        assert_eq!(crowded.messages[1].videos.len(), 0);
        assert_eq!(crowded.messages[2].videos.len(), 1);
        assert!(crowded.messages[0].content.contains("remains in history"));
        let repeated = state.attach_native_videos_with_limits(
            &[
                first.clone(),
                second.clone(),
                third.clone(),
                Message::user("and?"),
            ],
            &route(),
            limits,
        );
        assert_eq!(repeated.messages[..3], crowded.messages[..3]);

        let mut fork = NativeVideoState::default();
        fork.inherit_videos(&state);
        let forked =
            fork.attach_native_videos_with_limits(&[first, second, third], &route(), limits);
        assert_eq!(forked, crowded);
    }

    #[test]
    fn refusal_causes_retire_only_the_scope_their_cause_justifies() {
        let clip = Message::with_videos("clip", vec![clip_of_len(32, b'x')]);
        let mut state = NativeVideoState::default();
        let no_attempt = PreparedMediaAttempt {
            route: route(),
            sent_keys: Vec::new(),
            sent_native: false,
        };
        assert!(
            state
                .recover_video_refused(&no_attempt, Some(413), "too large")
                .is_none()
        );
        let sent = state.attach_native_videos_with_limits(
            std::slice::from_ref(&clip),
            &route(),
            generous_limits(),
        );
        assert!(
            state
                .recover_video_refused(&sent.attempt, Some(500), "HTTP 500 upstream")
                .is_none()
        );
        assert!(
            state
                .recover_video_refused(
                    &sent.attempt,
                    Some(400),
                    "maximum context length is 8192 tokens"
                )
                .is_none()
        );
        let too_large = state
            .recover_video_refused(&sent.attempt, Some(413), "request too large")
            .unwrap();
        assert_eq!(too_large.cause, VideoRefusalCause::TooLarge);
        assert!(too_large.retry_with_frames);
        assert!(!too_large.retires_route);
        let after_large = state.attach_native_videos_with_limits(
            std::slice::from_ref(&clip),
            &route(),
            generous_limits(),
        );
        assert_eq!(after_large.messages[0].videos.len(), 0);
        let later = Message::with_videos("later", vec![clip_of_len(32, b'y')]);
        let with_later = state.attach_native_videos_with_limits(
            &[clip.clone(), later],
            &route(),
            generous_limits(),
        );
        assert_eq!(with_later.messages[0].videos.len(), 0);
        assert_eq!(with_later.messages[1].videos.len(), 1);
        let unsupported = state
            .recover_video_refused(
                &with_later.attempt,
                Some(400),
                "content part type 'video_url' is not supported",
            )
            .unwrap();
        assert_eq!(unsupported.cause, VideoRefusalCause::UnsupportedVideo);
        assert!(unsupported.retires_route);
        assert!(!state.route_takes_video(&route()));
        let blocked = state.attach_native_videos_with_limits(
            std::slice::from_ref(&clip),
            &route(),
            generous_limits(),
        );
        assert_eq!(blocked.messages[0].videos, [] as [VideoInput; 0]);
        assert!(
            state
                .recover_video_refused(&blocked.attempt, Some(400), "video_url rejected")
                .is_none()
        );
        let elsewhere = NativeVideoRoute::new(
            "custom",
            "sees-video",
            "https://other.example.invalid/v1",
            "chat_completions",
            true,
        );
        assert!(
            state
                .attach_native_videos_with_limits(&[clip], &elsewhere, generous_limits())
                .sent_native
        );
    }

    #[test]
    fn concurrent_attempts_recover_only_their_own_clips() {
        let first = Message::with_videos("a", vec![clip_of_len(48, b'a')]);
        let second = Message::with_videos("b", vec![clip_of_len(48, b'b')]);
        let mut state = NativeVideoState::default();
        let attempt_a = state.attach_native_videos_with_limits(
            std::slice::from_ref(&first),
            &route(),
            generous_limits(),
        );
        let attempt_b = state.attach_native_videos_with_limits(
            &[first.clone(), second.clone()],
            &route(),
            generous_limits(),
        );
        assert!(attempt_a.sent_native);
        assert!(attempt_b.sent_native);
        assert_ne!(attempt_a.attempt.sent_keys, Vec::new());
        assert_eq!(attempt_b.attempt.sent_keys.len(), 2);
        let refusal = state
            .recover_video_refused(&attempt_a.attempt, Some(413), "too large")
            .unwrap();
        assert_eq!(refusal.cause, VideoRefusalCause::TooLarge);
        // Attempt B's token still answers for its own clips: its first clip is
        // the same key as A's, but its second clip must remain untouched by A's
        // recovery and remain native on the next preparation.
        let after_a = state.attach_native_videos_with_limits(
            &[first.clone(), second.clone()],
            &route(),
            generous_limits(),
        );
        assert_eq!(after_a.messages[0].videos.len(), 0);
        assert_eq!(after_a.messages[1].videos.len(), 1);
        assert_eq!(
            state
                .decisions
                .get(&route())
                .map(std::collections::BTreeMap::len),
            Some(2)
        );
        // A transport failure on B is never converted into a video fallback.
        assert!(
            state
                .recover_video_refused(&attempt_b.attempt, Some(500), "HTTP 500 upstream")
                .is_none()
        );
    }

    #[test]
    fn two_copies_of_one_large_clip_serialize_once_and_respect_caps() {
        let nine_mib = 9 * 1024 * 1024;
        let clip = clip_of_len(nine_mib, b'z');
        let first = Message::with_videos("first copy", vec![clip.clone()]);
        let second = Message::with_videos("second copy", vec![clip.clone()]);
        let mut state = NativeVideoState::default();
        let prepared =
            state.attach_native_videos_with_limits(&[first, second], &route(), generous_limits());
        let serialized = prepared
            .messages
            .iter()
            .flat_map(|message| message.videos.iter())
            .collect::<Vec<_>>();
        assert_eq!(serialized.len(), 1);
        let decoded = serialized
            .iter()
            .map(|video| video.decoded_len())
            .fold(0_usize, usize::saturating_add);
        let encoded = serialized
            .iter()
            .map(|video| video.data_base64.len())
            .fold(0_usize, usize::saturating_add);
        assert!(decoded <= REQUEST_VIDEO_BYTES, "{decoded}");
        assert!(encoded <= REQUEST_BODY_BYTES, "{encoded}");
        assert_eq!(prepared.omitted, 1);
        assert!(
            prepared.messages[0].content.contains("identical clip")
                || prepared.messages[1].content.contains("identical clip")
        );
    }

    #[test]
    fn transport_and_policy_refusals_never_retry_as_a_video_fallback() {
        for (status, text, cause) in [
            (
                Some(500),
                "HTTP 500: upstream failed",
                VideoRefusalCause::Transport,
            ),
            (Some(429), "slow down", VideoRefusalCause::Transport),
            (
                Some(400),
                "content policy violation in video_url",
                VideoRefusalCause::Policy,
            ),
            (
                Some(404),
                "model not found",
                VideoRefusalCause::NotAboutVideo,
            ),
            (
                Some(415),
                "unsupported media type",
                VideoRefusalCause::UnsupportedVideo,
            ),
            (Some(413), "too large", VideoRefusalCause::TooLarge),
        ] {
            assert_eq!(classify_video_refusal(status, text), cause);
        }
        for audio_error in [
            "invalid input_audio",
            "unsupported content type: input_audio",
        ] {
            assert_eq!(
                classify_video_refusal(Some(400), audio_error),
                VideoRefusalCause::NotAboutVideo
            );
        }
        assert_eq!(http_status_hint("HTTP 413: body"), Some(413));
        assert_eq!(http_status_hint("Error code: 422 - invalid"), Some(422));
        assert_eq!(http_status_hint("transport dropped"), None);
        assert_eq!(
            classify_video_refusal(None, "HTTP 415: unsupported media type"),
            VideoRefusalCause::UnsupportedVideo
        );
        assert_eq!(
            classify_video_refusal(None, "connection reset by peer"),
            VideoRefusalCause::Transport
        );
    }

    #[test]
    fn confined_loader_rejects_urls_extensions_oversize_and_mislabeled_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        std::fs::write(directory.path().join("clip.mp4"), MP4).unwrap();
        let loaded = read_native_video(&policy, Path::new("clip.mp4")).unwrap();
        assert_eq!(loaded.decoded_len(), MP4.len());
        assert!(read_native_video(&policy, Path::new("https://example.invalid/clip.mp4")).is_err());
        std::fs::write(directory.path().join("clip.txt"), MP4).unwrap();
        assert!(read_native_video(&policy, Path::new("clip.txt")).is_err());
        assert!(read_confined_native_video(&policy, Path::new("clip.mp4"), MP4.len() - 1).is_err());
        std::fs::write(directory.path().join("bad.mp4"), b"not-a-video").unwrap();
        let error = read_native_video(&policy, Path::new("bad.mp4")).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        std::fs::write(directory.path().join(".env"), MP4).unwrap();
        let error = read_native_video(&policy, Path::new(".env")).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
        assert!(read_native_video(&policy, Path::new("../clip.mp4")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn confined_loader_refuses_symlink_escape() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("outside.mp4"), MP4).unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("outside.mp4"),
            workspace.path().join("linked.mp4"),
        )
        .unwrap();
        let policy = PathPolicy::new(workspace.path()).unwrap();
        let error = read_native_video(&policy, Path::new("linked.mp4")).unwrap_err();
        assert!(
            matches!(error, HermesError::Security(_) | HermesError::Io(_)),
            "{error}"
        );
    }

    #[test]
    fn portal_budget_follows_the_exact_hostname_and_state_is_bounded() {
        assert_eq!(
            NativeVideoLimits::for_base_url("https://inference-api.nousresearch.com/v1"),
            NativeVideoLimits {
                max_video_bytes: NOUS_REQUEST_VIDEO_BYTES,
                max_body_bytes: NOUS_REQUEST_BODY_BYTES,
            }
        );
        assert_eq!(
            NativeVideoLimits::for_base_url("https://evilnousresearch.com/v1"),
            NativeVideoLimits {
                max_video_bytes: REQUEST_VIDEO_BYTES,
                max_body_bytes: REQUEST_BODY_BYTES,
            }
        );
        let mut message = Message::user("many");
        for index in 0..(MAX_VIDEO_DECISIONS + 8) {
            let mut bytes = MP4.to_vec();
            bytes.extend_from_slice(&u32::try_from(index).unwrap_or(u32::MAX).to_le_bytes());
            message
                .videos
                .push(VideoInput::from_bytes("video/mp4", &bytes).unwrap());
        }
        let mut state = NativeVideoState::default();
        let _ = state.attach_native_videos_with_limits(&[message], &route(), generous_limits());
        assert_eq!(
            state
                .decisions
                .get(&route())
                .map(std::collections::BTreeMap::len),
            Some(MAX_VIDEO_DECISIONS)
        );
    }
}
