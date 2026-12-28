//! Safe replay of retained video and audio clips on later chat turns.
//!
//! Saved transcript rows are text only. When a chat is rebuilt from storage,
//! its newest user turn can still carry the clip it originally attached if a
//! retained copy exists. Replay is fail-closed:
//!
//! * a saved label is never proof: the exact path must be present in this
//!   chat's own admission set;
//! * the retained file is opened under a pinned root with `O_NOFOLLOW`,
//!   verified as a regular file, read with a hard byte bound, and hashed;
//! * the recorded SHA-256 must match before either provider bytes or a note
//!   are produced;
//! * the rebuilt clip must correspond to the saved marker text and kind.
//!
//! A clip that cannot be restored becomes a stable "not visible" note naming
//! only the sanitized basename. The note never exposes a full host path, and a
//! path typed into ordinary text is never opened. A route that returned HTTP
//! 413 for a re-sent clip latches that clip out for the route, so later turns
//! do not rebuild the same oversized request.
//!
//! Re-encoded copies live beside the retained digest directory, never inside
//! it, and are written once with a tight bound. Later turns reuse the exact
//! bytes, which keeps the provider prompt-cache prefix stable. A shared encode
//! stays until the last retained name of those bytes is removed and the digest
//! directory itself becomes empty. Captures, encode writes, removals, and
//! sweeps all serialize on an advisory `.media.lock` file inside the root, so
//! independent processes operating the same root cannot interleave those
//! steps with each other or with this process.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::fd::OwnedFd;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::Arc;
#[cfg(all(test, unix))]
use std::sync::atomic::AtomicI64;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, SystemTime};

use hermes_core::{
    AudioInput, HermesConfig, HermesError, HermesResult, ImageInput, MAX_AUDIO_BYTES,
    MAX_VIDEO_BYTES, Message, Role, SessionId, VideoInput, VisionConfig,
};
use hermes_security::{
    PathPolicy, Redactor, RetainedToolImage, Sha256Writer, ToolImageStore,
    parse_tool_image_hint_parts,
};

use crate::native_video::NativeVideoRoute;

/// Stable reason carried by every clip note that replaced unavailable media.
pub const NOT_VISIBLE: &str = "sent earlier in this chat and not visible in this request; if asked about it, say you cannot see or hear it now, never guess";

/// Saved audio marker the durable text projection writes for an omitted clip.
pub const AUDIO_OMITTED_MARKER: &str = "[audio omitted: not kept in saved history]";

/// Opening text of a saved video frame group.
pub const VIDEO_GROUP_LABEL_PREFIX: &str = "[Video frames from ";

/// Opening text of a saved audio hint.
pub const AUDIO_HINT_PREFIX: &str = "[Audio attached at: ";

/// Default number of newest user images re-sent on a rebuilt turn.
pub const DEFAULT_REPLAY_RECENT_IMAGES: usize = 3;

/// Maximum image-bearing tool rows a compaction policy keeps newest-first.
pub const MAX_KEEP_TOOL_IMAGES: usize = 3;

/// Per-image send cap applied to delegated subagents when
/// `vision.max_calls_per_image` is unset.
pub const DEFAULT_DELEGATED_MAX_CALLS_PER_IMAGE: usize = 3;

/// Placeholder that replaces one retired rebuilt tool-image marker.
pub const REBUILT_IMAGE_REMOVED_MARKER: &str = "[screenshot removed to save context]";

/// Hard ceiling on native tool images carried by one outgoing request.
pub const MAX_OUTBOUND_TOOL_IMAGES: usize = 8;

/// Absolute decoded-byte ceiling for tool images in one outgoing request.
pub const MAX_OUTBOUND_TOOL_IMAGE_BYTES: usize = 8 * 1024 * 1024;

/// Minimum interval between throttled native-image age sweeps.
pub const TOOL_IMAGE_SWEEP_INTERVAL_SECS: u64 = 3600;

/// Per-session send counters retained for the replay-lifetime policy.
const MAX_TRACKED_TOOL_IMAGE_DIGESTS: usize = 256;

/// One outgoing request's native tool-image budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutboundToolImageBudget {
    /// Maximum decoded bytes for one tool image.
    pub per_image_bytes: usize,
    /// Maximum decoded bytes across every replayed tool image.
    pub total_bytes: usize,
    /// Maximum number of tool images carried by the request.
    pub max_images: usize,
    /// Maximum sends of one identical image per session (`None` is unlimited).
    pub max_calls_per_image: Option<usize>,
}

impl OutboundToolImageBudget {
    /// Resolve the request budget for a top-level (non-delegated) session.
    #[must_use]
    pub fn from_config(config: &HermesConfig) -> Self {
        Self::from_config_for_role(&config.vision, false)
    }

    /// Resolve the request budget for a delegated or top-level role.
    ///
    /// `Some(0)` disables the per-image cap everywhere; `Some(n)` applies the
    /// explicit limit everywhere. An unset limit defaults to
    /// [`DEFAULT_DELEGATED_MAX_CALLS_PER_IMAGE`] for delegated subagents and
    /// remains uncapped for top-level sessions.
    #[must_use]
    pub fn from_config_for_role(config: &VisionConfig, delegated: bool) -> Self {
        let per_image_bytes = config.embed_target_bytes_clamped();
        let max_calls_per_image = match config.max_calls_per_image {
            Some(0) => None,
            Some(limit) => Some(limit),
            None if delegated => Some(DEFAULT_DELEGATED_MAX_CALLS_PER_IMAGE),
            None => None,
        };
        Self {
            per_image_bytes,
            total_bytes: per_image_bytes
                .saturating_mul(MAX_OUTBOUND_TOOL_IMAGES)
                .min(MAX_OUTBOUND_TOOL_IMAGE_BYTES),
            max_images: MAX_OUTBOUND_TOOL_IMAGES,
            max_calls_per_image,
        }
    }
}

/// Whether the hourly native-image age sweep is due.
#[must_use]
pub const fn tool_image_sweep_due(last_sweep_epoch: u64, now_epoch: u64) -> bool {
    now_epoch.saturating_sub(last_sweep_epoch) >= TOOL_IMAGE_SWEEP_INTERVAL_SECS
}

/// Provider route that decides whether a rebuilt tool image may be sent.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ToolImageRoute {
    provider: String,
    model: String,
    accepts_tool_result_images: bool,
}

impl ToolImageRoute {
    /// Construct a route from its provider, model, and resolved capability.
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
        accepts_tool_result_images: bool,
    ) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            accepts_tool_result_images,
        }
    }

    /// Resolve the route capability from typed configuration and the curated
    /// provider list.
    ///
    /// The selected model must actually read native raster images: the curated
    /// catalog must list it, or the main model must declare
    /// `agent.supports_vision` / `providers.<p>.models.<m>.supports_vision`, or
    /// `agent.image_input_mode` must be `native`. Text-only models hosted by an
    /// otherwise capable multi-model provider therefore fail closed. The route
    /// must also accept image parts on a tool-role message: an explicit
    /// `supports_vision_tool_messages` override wins after the hard Xiaomi/MiMo
    /// veto, and routes outside the chat-completions wire form never carry
    /// tool images because the other Rust adapters refuse them.
    #[must_use]
    pub fn from_config(config: &HermesConfig, provider: &str, model: &str) -> Self {
        let provider = provider.trim().to_owned();
        let model = model.trim().to_owned();
        let accepts = route_accepts_tool_result_images(config, &provider, &model);
        Self::new(provider, model, accepts)
    }

    /// Provider label.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Model identifier.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Whether this route accepts image parts inside a tool-result message.
    #[must_use]
    pub const fn accepts_tool_result_images(&self) -> bool {
        self.accepts_tool_result_images
    }
}

/// Outcome of one tool-image replay pass over a rebuilt transcript.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ToolImageReplayOutcome {
    /// Tool images re-attached to their rebuilt tool rows.
    pub restored: usize,
}

/// One part of a tool row rebuilt from the session database as text.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RebuiltPart {
    /// Authored text, including the saved `[Image attached at: ...]` hint.
    Text(String),
    /// One `[screenshot]` marker paired with an `[Image attached at: ...]`
    /// hint and the exact retained path that hint names.
    Image {
        /// Path named by the paired hint line.
        path: String,
        /// Exact marker line that occupied the image's position.
        marker: String,
        /// Saved provider detail hint (`auto`, `low`, or `high`).
        detail: Option<String>,
    },
}

/// Resolve `vision.replay_recent_images` as an enabled window.
///
/// `0` disables image replay, including every tool image; the newest user
/// images use the returned value as their batch size. An invalid value cannot
/// be represented by [`hermes_core::VisionConfig`], so this is a direct read.
#[must_use]
pub fn resolve_replay_recent_images(config: &HermesConfig) -> usize {
    config.vision.replay_recent_images
}

/// Whether one route accepts image parts inside a tool-result message.
///
/// Both halves must hold: the selected model must actually read native raster
/// images (the curated catalog or an explicit `supports_vision` /
/// `image_input_mode: native` declaration), and the provider/route must accept
/// image parts on a tool-role message. Approved multi-model providers such as
/// OpenRouter and Nous Portal therefore never receive tool images for a
/// text-only model they also host.
#[must_use]
pub fn route_accepts_tool_result_images(
    config: &HermesConfig,
    provider: &str,
    model: &str,
) -> bool {
    if !config
        .api_mode
        .trim()
        .eq_ignore_ascii_case("chat_completions")
    {
        return false;
    }
    let provider = provider.trim().to_ascii_lowercase();
    let model = model.trim();
    let model_lower = model.to_ascii_lowercase();
    if provider == "xiaomi" || model_lower.contains("mimo") {
        return false;
    }
    let image_mode = config
        .agent
        .upstream
        .get("image_input_mode")
        .and_then(serde_json::Value::as_str)
        .map(|mode| mode.trim().to_ascii_lowercase());
    if image_mode.as_deref().is_some_and(|mode| mode == "text") {
        return false;
    }
    let model_takes_images = if image_mode.as_deref().is_some_and(|mode| mode == "native") {
        true
    } else {
        crate::native_video::configured_media_capability(
            config,
            &provider,
            model,
            "supports_vision",
        )
        .or_else(|| hermes_providers::catalog::model_supports_image_input(&provider, model))
        .unwrap_or(false)
    };
    if !model_takes_images {
        return false;
    }
    configured_tool_image_capability(config, &provider, model)
        .unwrap_or_else(|| provider_accepts_tool_image_parts(&provider, &model_lower))
}

/// Whether a provider route accepts image parts on a tool-role message.
fn provider_accepts_tool_image_parts(provider: &str, model_lower: &str) -> bool {
    if matches!(
        provider,
        "openrouter"
            | "nous"
            | "openai"
            | "openai-chat"
            | "openai-codex"
            | "azure-openai"
            | "anthropic"
            | "claude"
            | "anthropic-direct"
            | "anthropic-vertex"
            | "vertex"
            | "bedrock"
            | "google-vertex"
    ) {
        return true;
    }
    matches!(
        provider,
        "google" | "gemini" | "google-gemini" | "google-vertex-gemini"
    ) && ["gemini-3", "gemini-pro-3", "gemini-flash-3"]
        .iter()
        .any(|tag| model_lower.contains(tag))
}

/// Read one explicit tool-image capability override for the active model.
fn configured_tool_image_capability(
    config: &HermesConfig,
    provider: &str,
    model: &str,
) -> Option<bool> {
    let provider_matches =
        config.provider.trim().eq_ignore_ascii_case(provider) && config.model.trim() == model;
    let agent_override = if provider_matches {
        config
            .agent
            .upstream
            .get("supports_vision_tool_messages")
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
            .and_then(|entry| entry.get("supports_vision_tool_messages"))
            .and_then(serde_json::Value::as_bool)
    })
}

/// Split one session-DB-rebuilt row into its original text and image positions.
///
/// A row is replayable only when every standalone `[screenshot]` marker pairs
/// one-to-one, in order, with an `[Image attached at: <path>]` hint. Video
/// frame markers are owned by their saved group and never count as images, so
/// `None` means the row is ordinary typed text and must stay that way.
#[must_use]
pub fn split_rebuilt_row(content: &str) -> Option<Vec<RebuiltPart>> {
    if !content.contains("[screenshot") {
        return None;
    }
    let lines = content.lines().collect::<Vec<_>>();
    let frames = saved_video_groups(content)
        .into_iter()
        .flat_map(|group| group.start.saturating_add(1)..group.end)
        .collect::<BTreeSet<_>>();
    let markers = lines
        .iter()
        .enumerate()
        .filter(|(index, line)| !frames.contains(index) && is_photo_marker(line))
        .map(|(index, line)| (index, *line))
        .collect::<Vec<_>>();
    let hints = lines
        .iter()
        .filter_map(|line| parse_tool_image_hint_parts(line))
        .collect::<Vec<_>>();
    if markers.is_empty() || hints.len() != markers.len() {
        return None;
    }
    let mut parts = Vec::new();
    let mut start = 0_usize;
    for ((marker_index, marker), hint) in markers.into_iter().zip(hints) {
        if marker_index > start {
            parts.push(RebuiltPart::Text(lines[start..marker_index].join("\n")));
        }
        parts.push(RebuiltPart::Image {
            path: hint.path.to_owned(),
            detail: photo_marker_detail(marker).or_else(|| hint.detail.map(str::to_owned)),
            marker: marker.to_owned(),
        });
        start = marker_index.saturating_add(1);
    }
    if start < lines.len() {
        parts.push(RebuiltPart::Text(lines[start..].join("\n")));
    }
    Some(parts)
}

/// Replace every rebuilt tool-image marker with the clean retired placeholder.
///
/// The paired hint line stays as ordinary text; without its marker it no
/// longer pairs, so a later rebuilt turn leaves the row as text instead of
/// re-inflating the compacted context.
#[must_use]
pub fn strip_rebuilt_tool_images(content: &str) -> Option<String> {
    let parts = split_rebuilt_row(content)?;
    Some(
        parts
            .into_iter()
            .map(|part| match part {
                RebuiltPart::Text(text) => text,
                RebuiltPart::Image { .. } => REBUILT_IMAGE_REMOVED_MARKER.to_owned(),
            })
            .collect::<Vec<_>>()
            .join("\n"),
    )
}

/// Whether a rebuilt tool row carries images the replay can re-attach.
#[must_use]
pub fn rebuilt_row_has_image(content: &str) -> bool {
    split_rebuilt_row(content).is_some()
}

/// Suffix appended to a retained video's `<sha256>` digest directory name for
/// the cached re-encode at `<root>/<sha256>.sent.mp4`.
pub const KEPT_ENCODE_SUFFIX: &str = ".sent.mp4";

/// Historical name of the cached re-encode.
///
/// The encode now lives beside the digest directory, so this value is the
/// suffix appended to that directory name. New code should use
/// [`KEPT_ENCODE_SUFFIX`].
pub const KEPT_ENCODE_NAME: &str = KEPT_ENCODE_SUFFIX;

/// Maximum directory entries inspected by one orphan-encode sweep.
const MAX_KEPT_ENCODE_SWEEP_ENTRIES: usize = 65_536;

/// Serializes retained-media publication, encode writes, cleanup, and sweeps
/// inside one process.
///
/// A sweep checks a digest directory and unlinks its sibling while holding this
/// lock, so a capture that is creating that same digest directory cannot have
/// its freshly written encode collected before the directory becomes visible.
/// The mutex is always acquired before the cross-process `.media.lock`
/// advisory lock taken through [`RetainedMediaGuard`], so the two lock layers
/// can never be acquired in opposite orders.
static RETAINED_MEDIA_LOCK: Mutex<()> = Mutex::new(());

fn lock_retained_media() -> MutexGuard<'static, ()> {
    match RETAINED_MEDIA_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Name of the advisory lock file created inside the retained-media root.
///
/// The name is neither a SHA-256 digest directory nor a `<digest>.sent.mp4`
/// sibling, so the orphan sweep and the digest-directory bookkeeping never
/// inspect or remove it.
const MEDIA_LOCK_NAME: &str = ".media.lock";

/// Cross-process guard over one retained-media critical section.
///
/// The guard owns the exclusive advisory lock over `<root>/.media.lock` and
/// the process-wide mutex guard that was acquired before it. When the guard is
/// dropped, the lock file handle closes first, releasing the advisory lock,
/// and the process mutex is released after it. The strict acquisition order
/// (process mutex first, lock file second, never reversed) means no thread
/// ever waits on the process mutex while holding the file lock, so
/// cooperating processes cannot deadlock. Holding the lock serializes
/// capture, encode publication, removal, and sweeps across every process
/// that operates the same root, so a legacy encode cannot be replaced or an
/// orphan sibling recreated between two cooperating critical sections.
struct RetainedMediaGuard {
    /// Handle holding the exclusive `.media.lock` advisory lock.
    _file: File,
    /// Process-wide serialization acquired before `_file` was locked.
    _process: MutexGuard<'static, ()>,
    /// Policy anchored at the verified plain retained-media root.
    policy: PathPolicy,
    /// Pinned descriptor for the verified plain retained-media root.
    #[cfg(unix)]
    root_fd: OwnedFd,
}

impl RetainedMediaGuard {
    /// Acquire the process-wide mutex and then the root's advisory lock.
    ///
    /// See [`Self::lock_under`] for the lock ordering contract.
    fn lock(root: &Path) -> HermesResult<Self> {
        Self::lock_under(lock_retained_media(), root)
    }

    /// Acquire the root's cross-process advisory lock while already holding
    /// the process-wide mutex.
    ///
    /// `process` must come from [`lock_retained_media`], so the process mutex
    /// always precedes the `<root>/.media.lock` advisory lock and the two
    /// layers are never taken in opposite orders. The root must already exist
    /// and is verified as a plain directory (refusing symbolic links and
    /// reparse points) before the lock file is opened inside it, so the lock
    /// is never taken through a redirected root. The returned guard holds the
    /// policy anchored at that root and, on Unix, the pinned root descriptor
    /// used by descriptor-relative media operations.
    ///
    /// # Errors
    ///
    /// Returns an error when the root is missing or not a plain directory,
    /// the lock file entry is not a plain regular file, or the advisory lock
    /// cannot be taken.
    fn lock_under(process: MutexGuard<'static, ()>, root: &Path) -> HermesResult<Self> {
        ensure_plain_root_dir(root)?;
        let policy = PathPolicy::new(root)?;
        #[cfg(unix)]
        let root_fd = open_pinned_plain_root(root, &policy)?;
        #[cfg(unix)]
        let file = open_media_lock_file(&root_fd)?;
        #[cfg(not(unix))]
        let file = open_media_lock_file(root)?;
        file.lock()?;
        Ok(Self {
            _file: file,
            _process: process,
            policy,
            #[cfg(unix)]
            root_fd,
        })
    }

    /// The policy anchored at the verified retained-media root.
    fn policy(&self) -> &PathPolicy {
        &self.policy
    }

    /// The pinned descriptor of the verified retained-media root.
    #[cfg(unix)]
    fn root_fd(&self) -> &OwnedFd {
        &self.root_fd
    }
}

/// Open or create `<root>/.media.lock` beneath the pinned root descriptor.
///
/// The entry is opened without following a symbolic link and is verified to
/// be a regular file, so the advisory lock is taken on exactly the entry the
/// pinned root names.
///
/// # Errors
///
/// Returns [`HermesError::Security`] when the entry is a symbolic link or
/// not a regular file, and propagates every other open failure.
#[cfg(unix)]
fn open_media_lock_file(root_fd: &OwnedFd) -> HermesResult<File> {
    PathPolicy::open_lock_file_in_dir(root_fd, MEDIA_LOCK_NAME).map_err(|error| {
        if error.kind() == std::io::ErrorKind::InvalidData {
            HermesError::Security(
                "retained-media lock entry must be a plain regular file, not a symbolic link"
                    .to_owned(),
            )
        } else {
            error.into()
        }
    })
}

/// Open or create `<root>/.media.lock` on platforms without pinned
/// descriptors.
///
/// An existing lock entry that is a symbolic link, another reparse point, or
/// not a regular file is refused before the open, and the file is opened
/// read-write without truncation so every cooperating process locks the same
/// entry. The inspection and the open remain separate operations on a path
/// name: a process that does not cooperate with the root lock and swaps the
/// entry between them can redirect the open, which is the kernel syscall
/// boundary every path-name-based operation has on these platforms.
///
/// # Errors
///
/// Returns [`HermesError::Security`] when the entry is a link, a reparse
/// point, or not a regular file, and propagates every other inspection or
/// open failure.
#[cfg(not(unix))]
fn open_media_lock_file(root: &Path) -> HermesResult<File> {
    let path = root.join(MEDIA_LOCK_NAME);
    match std::fs::symlink_metadata(&path) {
        Ok(meta) => {
            if PathPolicy::metadata_is_link_or_reparse(&meta) || !meta.is_file() {
                return Err(HermesError::Security(
                    "retained-media lock entry must be a plain regular file".to_owned(),
                ));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(&path)
        .map_err(HermesError::from)
}

/// Maximum retained clips tracked by one replay state.
pub const MAX_RETAINED_CLIPS: usize = 256;

/// Maximum route-specific 413 exclusions tracked by one replay state.
pub const MAX_REPLAY_EXCLUSIONS: usize = 256;

/// Maximum provider routes tracked by one replay state.
pub const MAX_REPLAY_ROUTES: usize = 32;

/// Bounded context estimate for one native audio part.
pub const AUDIO_CONTEXT_TOKEN_ESTIMATE: usize = 2_048;

/// Kind of a retained media clip.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum ClipKind {
    /// One audio file sent as an `input_audio` part.
    Audio,
    /// One video file sent as a native `video_url` part.
    Video,
}

impl ClipKind {
    /// Whether the active route accepts this clip kind.
    #[must_use]
    pub const fn accepted(self, takes_audio: bool, takes_video: bool) -> bool {
        match self {
            Self::Audio => takes_audio,
            Self::Video => takes_video,
        }
    }
}

/// Provider route key for 413 exclusions.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ReplayRoute {
    provider: String,
    model: String,
    base_url: String,
}

impl ReplayRoute {
    /// Construct a route key from the three fields that select a provider path.
    #[must_use]
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
            base_url: base_url.into(),
        }
    }

    /// Build the replay key for a resolved native-video route.
    #[must_use]
    pub fn from_native_video(route: &NativeVideoRoute) -> Self {
        Self::new(route.provider(), route.model(), route.base_url())
    }

    /// Provider label.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Model identifier.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Endpoint base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }
}

/// One retained clip and the saved text it must reproduce.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RetainedClip {
    /// Media kind.
    pub kind: ClipKind,
    /// Exact retained path that an admission record must name.
    pub path: PathBuf,
    /// Recorded SHA-256 of the retained bytes, lowercase or uppercase hex.
    pub sha256: String,
    /// Saved transcript text that opened the clip group.
    pub saved: String,
    /// Canonical media type sent to the provider.
    pub media_type: String,
    /// Number of `[screenshot]` frame marker lines in a saved video group.
    pub frames: usize,
    /// Duration label used by an audio hint.
    pub duration_label: String,
}

impl RetainedClip {
    /// Construct a retained video clip.
    ///
    /// `frames` is the number of frame marker lines the saved text carried.
    /// Native video files use zero because the file itself is sent.
    #[must_use]
    pub fn video(
        path: impl Into<PathBuf>,
        sha256: impl Into<String>,
        media_type: impl Into<String>,
        frames: usize,
    ) -> Self {
        let path = path.into();
        Self {
            kind: ClipKind::Video,
            saved: video_saved_text(&path, frames),
            path,
            sha256: sha256.into(),
            media_type: media_type.into(),
            frames,
            duration_label: String::new(),
        }
    }

    /// Construct a retained audio clip.
    #[must_use]
    pub fn audio(
        path: impl Into<PathBuf>,
        sha256: impl Into<String>,
        media_type: impl Into<String>,
        duration_label: impl Into<String>,
    ) -> Self {
        let path = path.into();
        let duration_label = duration_label.into();
        let saved = audio_saved_text(&path, &duration_label);
        Self {
            kind: ClipKind::Audio,
            saved,
            path,
            sha256: sha256.into(),
            media_type: media_type.into(),
            frames: 0,
            duration_label,
        }
    }

    /// Replace the saved text with the exact text this chat stored.
    ///
    /// Replay refuses the clip unless the supplied text names this same path
    /// (full path or safe basename), uses the right kind, and its frame
    /// markers agree with [`Self::frames`].
    #[must_use]
    pub fn with_saved(mut self, saved: impl Into<String>) -> Self {
        self.saved = saved.into();
        self
    }

    /// Return the exact retained path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return the sanitized basename safe for model-visible notes.
    #[must_use]
    pub fn basename(&self) -> String {
        safe_basename(&self.path)
    }

    /// Whether the saved text names this clip and its frame group.
    #[must_use]
    pub fn saved_matches(&self) -> bool {
        let mut lines = self.saved.lines();
        let Some(label) = lines.next() else {
            return false;
        };
        match self.kind {
            ClipKind::Audio => audio_hint_path(label)
                .is_some_and(|label_path| label_path_matches(label_path, &self.path)),
            ClipKind::Video => {
                let Some((label_path, frames)) = video_label_fields(label) else {
                    return false;
                };
                if !label_path_matches(label_path, &self.path) || frames != self.frames {
                    return false;
                }
                let mut seen = 0_usize;
                for line in lines {
                    if is_photo_marker(line) {
                        seen = seen.saturating_add(1);
                    } else if line != AUDIO_OMITTED_MARKER || seen != self.frames {
                        return false;
                    }
                }
                seen == self.frames
            }
        }
    }
}

/// One clip rebuilt from a verified retained file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PreparedClip {
    /// Rebuilt `input_audio` attachment.
    Audio(AudioInput),
    /// Rebuilt `video_url` attachment.
    Video(VideoInput),
}

impl PreparedClip {
    /// Return the rebuilt clip kind.
    #[must_use]
    pub fn kind(&self) -> ClipKind {
        match self {
            Self::Audio(_) => ClipKind::Audio,
            Self::Video(_) => ClipKind::Video,
        }
    }
}

/// Outcome of one replay pass over a rebuilt transcript.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ClipReplayOutcome {
    /// Clips restored to typed provider parts.
    pub restored: usize,
    /// Clips replaced by their safe "not visible" note.
    pub noted: usize,
}

/// One contiguous saved video marker group.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SavedVideoGroup {
    /// Index of the group's label line.
    pub start: usize,
    /// Exclusive end index after the frame markers and optional audio marker.
    pub end: usize,
    /// Path text named by the label.
    pub path: String,
    /// Number of frame markers in the group.
    pub frames: usize,
}

/// Maximum sessions whose retained clips one replay state keeps at once.
pub const MAX_REPLAY_SESSIONS: usize = 256;

/// Identity and timestamps of one retained file on Unix.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RetainedFileState {
    ctime_secs: i64,
    ctime_nsec: i64,
    mtime_secs: i64,
    mtime_nsec: i64,
    size: u64,
    ino: u64,
    dev: u64,
    mode: u32,
}

/// Minimum change-time age before metadata can stand in for reading and hashing.
#[cfg(unix)]
const SETTLED_FILE_AGE_NS: i128 = 2_000_000_000;

/// Test-only probes shared with the root-only verifier used by each replay.
#[cfg(test)]
#[derive(Debug, Default)]
struct ReplayTestProbe {
    verified_reads: AtomicUsize,
    saved_clip_scans: AtomicUsize,
    #[cfg(unix)]
    clock_offset_ns: AtomicI64,
}

/// Per-session retained clips, admissions, prepared parts, and 413 latches.
#[derive(Clone, Debug, Default)]
struct SessionClipReplay {
    retained: Vec<RetainedClip>,
    admitted: BTreeSet<PathBuf>,
    parts: BTreeMap<String, PreparedClip>,
    #[cfg(unix)]
    part_states: BTreeMap<String, RetainedFileState>,
    too_large: BTreeSet<(ReplayRoute, String)>,
    /// Routes that returned a list-type tool-content refusal in this session.
    tool_image_refused: BTreeSet<ToolImageRoute>,
    /// Completed sends per retained tool-image payload digest.
    tool_image_sends: BTreeMap<String, usize>,
}

/// Per-agent state for retained-clip replay, isolated per [`SessionId`].
#[derive(Debug, Default)]
pub struct ClipReplayState {
    root: Option<PathBuf>,
    sessions: HashMap<SessionId, SessionClipReplay>,
    session_order: VecDeque<SessionId>,
    #[cfg(test)]
    test_probe: Arc<ReplayTestProbe>,
}

impl ClipReplayState {
    /// Create a replay state under the retained-media root.
    ///
    /// The root must exist when a clip is replayed; construction itself does
    /// not touch the filesystem so a not-yet-created profile store still works.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: Some(root.into()),
            sessions: HashMap::new(),
            session_order: VecDeque::new(),
            #[cfg(test)]
            test_probe: Arc::new(ReplayTestProbe::default()),
        }
    }

    /// Return the configured retained-media root.
    #[must_use]
    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    /// Replace the retained-media root.
    pub fn set_root(&mut self, root: impl Into<PathBuf>) {
        self.root = Some(root.into());
    }

    fn session_mut(&mut self, session_id: &SessionId) -> &mut SessionClipReplay {
        if !self.sessions.contains_key(session_id) {
            while self.sessions.len() >= MAX_REPLAY_SESSIONS {
                let Some(oldest) = self.session_order.pop_front() else {
                    break;
                };
                self.sessions.remove(&oldest);
            }
            self.session_order.push_back(session_id.clone());
        }
        self.sessions.entry(session_id.clone()).or_default()
    }

    fn session(&self, session_id: &SessionId) -> Option<&SessionClipReplay> {
        self.sessions.get(session_id)
    }

    /// A root-only view used to rebuild one clip without touching session state.
    fn verifier(&self) -> Self {
        Self {
            root: self.root.clone(),
            sessions: HashMap::new(),
            session_order: VecDeque::new(),
            #[cfg(test)]
            test_probe: Arc::clone(&self.test_probe),
        }
    }

    /// Replace one session's admission set with exactly `paths`.
    ///
    /// Only callers that read that session's own admission records should call
    /// this. A path typed by a user must never be added here.
    pub fn set_admitted_paths<I, P>(&mut self, session_id: &SessionId, paths: I)
    where
        I: IntoIterator<Item = P>,
        P: Into<PathBuf>,
    {
        self.session_mut(session_id).admitted = paths.into_iter().map(Into::into).collect();
    }

    /// Add one admitted path to one session.
    pub fn admit_path(&mut self, session_id: &SessionId, path: impl Into<PathBuf>) {
        self.session_mut(session_id).admitted.insert(path.into());
    }

    /// Remove every inherited admission for one session.
    pub fn clear_admitted_paths(&mut self, session_id: &SessionId) {
        if let Some(session) = self.sessions.get_mut(session_id) {
            session.admitted.clear();
        }
    }

    /// Copy replay state to a review fork without opening any file.
    pub fn inherit_from(&mut self, parent: &Self) {
        self.root.clone_from(&parent.root);
        self.sessions.clone_from(&parent.sessions);
        self.session_order.clone_from(&parent.session_order);
    }

    /// Register one retained clip for exactly one session.
    ///
    /// The registration is bounded; the oldest entry is evicted when the cap
    /// is reached. A changed registration for the same path replaces the old
    /// record and evicts every cached part keyed by the old saved text, so a
    /// replaced clip can never resurrect stale bytes. Re-registering identical
    /// metadata preserves the verified cache.
    pub fn retain(&mut self, session_id: &SessionId, clip: RetainedClip) {
        let session = self.session_mut(session_id);
        retain_in_session(session, clip);
    }

    /// Return the registered retained clips for one session.
    #[must_use]
    pub fn retained(&self, session_id: &SessionId) -> &[RetainedClip] {
        self.session(session_id)
            .map_or(&[], |session| session.retained.as_slice())
    }

    /// Return one session's retained clip with exactly this digest and kind.
    #[must_use]
    pub fn retained_by_digest(
        &self,
        session_id: &SessionId,
        kind: ClipKind,
        digest: &str,
    ) -> Option<&RetainedClip> {
        self.session(session_id)?
            .retained
            .iter()
            .find(|clip| clip.kind == kind && clip.sha256.eq_ignore_ascii_case(digest))
    }

    /// Return the clips rebuilt for one session during this or an earlier pass.
    #[must_use]
    pub fn rebuilt_parts(&self, session_id: &SessionId) -> Option<&BTreeMap<String, PreparedClip>> {
        self.session(session_id).map(|session| &session.parts)
    }

    /// Release every rebuilt media buffer cached for one session.
    ///
    /// Retained registrations, admissions, and route exclusions stay intact so
    /// a later request can rebuild its media from the verified retained files.
    pub fn clear_session_parts(&mut self, session_id: &SessionId) {
        if let Some(session) = self.sessions.get_mut(session_id) {
            session.parts.clear();
            #[cfg(unix)]
            session.part_states.clear();
        }
    }

    /// Release every replay buffer and registration owned by one session.
    pub fn clear_session(&mut self, session_id: &SessionId) {
        self.sessions.remove(session_id);
        self.session_order.retain(|held| held != session_id);
    }

    /// Whether `saved` was latched out for `route` in one session after a 413.
    #[must_use]
    pub fn excluded_on_route(
        &self,
        session_id: &SessionId,
        route: &ReplayRoute,
        saved: &str,
    ) -> bool {
        self.session(session_id).is_some_and(|session| {
            session
                .too_large
                .contains(&(route.clone(), saved.to_owned()))
        })
    }

    /// Restore the newest rebuilt row's clips and note every older saved clip.
    ///
    /// The pass reads only the named session's retained clips, admissions,
    /// cached parts, and 413 latches. The pass never mutates the input text on
    /// an unproven label. A clip is opened only after the exact path appears in
    /// that session's admission set, its saved marker names the same path and
    /// frame group, the file is a bounded regular file under the retained root,
    /// and its SHA-256 equals the recorded digest. `video_cap` bounds any
    /// rebuilt native video, so a cached re-encode is reused only when it fits.
    pub fn replay_newest_clips(
        &mut self,
        session_id: &SessionId,
        messages: &mut [Message],
        route: &ReplayRoute,
        takes_audio: bool,
        takes_video: bool,
        video_cap: usize,
    ) -> ClipReplayOutcome {
        let verifier = self.verifier();
        let session = self.session_mut(session_id);
        replay_session_clips(
            session,
            &verifier,
            messages,
            route,
            takes_audio,
            takes_video,
            video_cap,
        )
    }

    /// Drop every re-sent clip from a request that returned HTTP 413.
    ///
    /// The clip is replaced by its safe note in place, removed from the typed
    /// message, and latched out for `route` in that session only. The caller
    /// retries the changed request once. Later rebuilds consult the latch
    /// before doing any file work, so the same route cannot trigger the same
    /// 413 again.
    pub fn recover_replay_too_large(
        &mut self,
        session_id: &SessionId,
        status: Option<u16>,
        messages: &mut [Message],
        route: &ReplayRoute,
    ) -> bool {
        let Some(session) = self.sessions.get_mut(session_id) else {
            return false;
        };
        recover_session_too_large(session, status, messages, route)
    }

    /// Return one session's route-specific 413 exclusion count.
    #[must_use]
    pub fn exclusion_count(&self, session_id: &SessionId) -> usize {
        self.session(session_id)
            .map_or(0, |session| session.too_large.len())
    }

    /// Persist one inbound native video and admit its exact path for a session.
    ///
    /// This is the production ingestion entry point: the provider still
    /// receives the live part on this request, while the verified retained copy
    /// becomes replayable on later turns of the same session only.
    pub fn retain_native_video(
        &mut self,
        session_id: &SessionId,
        video: &VideoInput,
        frames: usize,
    ) -> HermesResult<RetainedClip> {
        let bytes = video.decoded_bytes()?;
        self.retain_media_bytes(
            session_id,
            ClipKind::Video,
            &video.media_type,
            &bytes,
            frames,
            "",
        )
    }

    /// Persist one inbound native audio clip for exactly one session.
    pub fn retain_native_audio(
        &mut self,
        session_id: &SessionId,
        audio: &AudioInput,
        duration_label: &str,
    ) -> HermesResult<RetainedClip> {
        let bytes = audio.decoded_bytes()?;
        self.retain_media_bytes(
            session_id,
            ClipKind::Audio,
            &audio.media_type,
            &bytes,
            0,
            duration_label,
        )
    }

    /// Persist inbound media bytes under a content-addressed retained path.
    ///
    /// The path is `<root>/<sha256>/clip.<extension>`, written atomically with
    /// a `0600` mode and the exact bytes whose digest names the folder. The
    /// clip is registered and its path admitted in the same session. The
    /// leaf root is verified as a plain directory on every capture, including
    /// a repeated one whose file is already present, and on Unix the policy
    /// is bound to that verified root before anything is written.
    pub fn retain_media_bytes(
        &mut self,
        session_id: &SessionId,
        kind: ClipKind,
        media_type: &str,
        bytes: &[u8],
        frames: usize,
        duration_label: &str,
    ) -> HermesResult<RetainedClip> {
        let root = self.root.clone().ok_or_else(|| {
            HermesError::Security("clip replay has no retained-media root".to_owned())
        })?;
        let limit = match kind {
            ClipKind::Audio => MAX_AUDIO_BYTES,
            ClipKind::Video => MAX_VIDEO_BYTES,
        };
        if bytes.is_empty() || bytes.len() > limit {
            return Err(HermesError::Validation(format!(
                "retained clip must be between 1 and {limit} bytes"
            )));
        }
        let digest = Redactor::sha256_hex(bytes);
        let path = root
            .join(&digest)
            .join(retained_file_name(kind, media_type));
        let process = lock_retained_media();
        let already_registered = self.session(session_id).is_some_and(|session| {
            session
                .retained
                .iter()
                .any(|clip| clip.path == path && clip.sha256.eq_ignore_ascii_case(&digest))
        });
        // Create the root only when it is positively absent. A root that
        // already exists is never passed to `ensure_private_dir`, which would
        // traverse path-name components, so a root swapped for a symbolic
        // link or a reparse point is always left for the plain-root refusal
        // inside the guard instead of being followed or skipped here.
        if matches!(
            std::fs::symlink_metadata(&root),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound
        ) {
            hermes_core::ensure_private_dir(&root)?;
        }
        // The plain-root refusal inside the guard runs on every capture,
        // including a repeated one whose file is already present, so a root
        // swapped for a symbolic link or a reparse point since the first
        // capture is refused before anything is pinned, and the advisory
        // lock serializes this capture against every cooperating process.
        let guard = RetainedMediaGuard::lock_under(process, &root)?;
        drop_misplaced_legacy_encode(guard.policy(), &root, &digest);
        // Re-check the retained entry under the lock rather than trusting an
        // earlier pre-lock observation. The registered clip can be removed on
        // disk by another actor while the lock is held or between captures, so
        // an already-registered clip whose digest directory or file is gone is
        // re-published instead of being reported as present.
        let digest_dir = root.join(&digest);
        let retained_present = plain_directory_at(&digest_dir) && plain_regular_file_at(&path);
        if !already_registered || !retained_present {
            let relative = path_for_policy(&root, guard.policy(), &path);
            guard.policy().write_atomic(relative, bytes, true)?;
        }
        let clip = match kind {
            ClipKind::Video => RetainedClip::video(&path, &digest, media_type, frames),
            ClipKind::Audio => RetainedClip::audio(&path, &digest, media_type, duration_label),
        };
        self.retain(session_id, clip.clone());
        self.admit_path(session_id, path);
        Ok(clip)
    }

    /// Retain one native tool image under this state's profile store.
    ///
    /// The returned image is re-encoded from the committed file, so the live
    /// tool result and every rebuilt turn carry byte-identical base64.
    ///
    /// # Errors
    ///
    /// Returns a security error when no profile store is configured and a
    /// security or I/O error when retention cannot complete safely.
    pub fn retain_tool_image(&self, image: &ImageInput) -> HermesResult<Option<RetainedToolImage>> {
        let root = self.root.as_deref().ok_or_else(|| {
            HermesError::Security("clip replay has no retained-media root".to_owned())
        })?;
        retain_tool_image(root, image)
    }

    /// Re-attach every retained tool image named by a rebuilt tool row.
    ///
    /// Tool images are replayed in full, outside the newest-user-image window:
    /// a live turn re-sends every tool image until the request limits retire
    /// it, so a rebuilt turn must do the same. `keep == 0` disables replay.
    /// A route that refuses image parts inside tool results, or one that
    /// already returned such a refusal in this session, clears any live tool
    /// image and leaves every rebuilt row as text.
    pub fn replay_tool_images(
        &mut self,
        session_id: &SessionId,
        messages: &mut [Message],
        route: &ToolImageRoute,
        keep: usize,
    ) -> ToolImageReplayOutcome {
        let refused = self
            .session(session_id)
            .is_some_and(|session| session.tool_image_refused.contains(route));
        if keep == 0 || !route.accepts_tool_result_images() || refused {
            clear_tool_images(messages);
            return ToolImageReplayOutcome::default();
        }
        let Some(root) = self.root.clone() else {
            return ToolImageReplayOutcome::default();
        };
        let store = ToolImageStore::new(root);
        let mut outcome = ToolImageReplayOutcome::default();
        for message in messages
            .iter_mut()
            .filter(|message| message.role == Role::Tool)
        {
            if !message.images.is_empty() {
                continue;
            }
            let Some(parts) = split_rebuilt_row(&message.content) else {
                continue;
            };
            for part in parts {
                let RebuiltPart::Image { path, detail, .. } = part else {
                    continue;
                };
                let Ok(Some(image)) = store.read_with_detail(Path::new(&path), detail.as_deref())
                else {
                    continue;
                };
                if !message.images.contains(&image) {
                    message.images.push(image);
                    outcome.restored = outcome.restored.saturating_add(1);
                }
            }
        }
        outcome
    }

    /// Bound the native tool images carried by one outgoing request.
    ///
    /// The newest images win: an image larger than the per-image target, one
    /// past the request's total decoded-byte or image-count ceiling, or one
    /// whose identical payload already reached the configured per-session send
    /// limit is removed oldest-first. Every removed marker becomes
    /// [`REBUILT_IMAGE_REMOVED_MARKER`], so a later rebuilt turn leaves the row
    /// as bounded text instead of re-inflating the request. Returns the number
    /// of images evicted.
    pub fn evict_stale_outbound_tool_images(
        &mut self,
        session_id: &SessionId,
        messages: &mut [Message],
        budget: OutboundToolImageBudget,
    ) -> usize {
        let mut entries = Vec::new();
        for (message_index, message) in messages.iter().enumerate() {
            if message.role != Role::Tool {
                continue;
            }
            for (image_index, image) in message.images.iter().enumerate() {
                entries.push((
                    message_index,
                    image_index,
                    tool_image_payload_key(image),
                    image.decoded_len(),
                ));
            }
        }
        if entries.is_empty() {
            return 0;
        }
        let session = self.session_mut(session_id);
        let mut keep = BTreeSet::new();
        let mut kept_per_digest: BTreeMap<String, usize> = BTreeMap::new();
        let mut kept_bytes = 0_usize;
        let mut kept_images = 0_usize;
        for (message_index, image_index, digest, bytes) in entries.iter().rev() {
            if *bytes > budget.per_image_bytes || kept_images >= budget.max_images {
                continue;
            }
            let prior = session.tool_image_sends.get(digest).copied().unwrap_or(0);
            let allowed = budget
                .max_calls_per_image
                .map_or(usize::MAX, |limit| limit.saturating_sub(prior));
            let already_kept = kept_per_digest.get(digest).copied().unwrap_or(0);
            if already_kept >= allowed {
                continue;
            }
            let Some(total) = kept_bytes.checked_add(*bytes) else {
                continue;
            };
            if total > budget.total_bytes {
                continue;
            }
            keep.insert((*message_index, *image_index));
            kept_bytes = total;
            kept_images = kept_images.saturating_add(1);
            *kept_per_digest.entry(digest.clone()).or_default() += 1;
        }
        for (message_index, image_index, digest, _) in &entries {
            if keep.contains(&(*message_index, *image_index)) {
                *session.tool_image_sends.entry(digest.clone()).or_default() += 1;
            }
        }
        while session.tool_image_sends.len() > MAX_TRACKED_TOOL_IMAGE_DIGESTS {
            let Some(oldest) = session.tool_image_sends.keys().next().cloned() else {
                break;
            };
            session.tool_image_sends.remove(&oldest);
        }
        let mut evicted = 0_usize;
        for (message_index, message) in messages.iter_mut().enumerate() {
            if message.role != Role::Tool || message.images.is_empty() {
                continue;
            }
            let kept_flags = (0..message.images.len())
                .map(|image_index| keep.contains(&(message_index, image_index)))
                .collect::<Vec<_>>();
            if kept_flags.iter().all(|kept| *kept) {
                continue;
            }
            let original_len = message.images.len();
            message.images = message
                .images
                .iter()
                .enumerate()
                .filter(|(image_index, _)| kept_flags.get(*image_index).copied().unwrap_or(false))
                .map(|(_, image)| image.clone())
                .collect();
            evicted = evicted.saturating_add(original_len.saturating_sub(message.images.len()));
            if let Some(rewritten) = rewrite_rebuilt_row_markers(&message.content, &kept_flags) {
                message.content = rewritten;
            } else if message.images.is_empty() {
                if let Some(retired) = retire_standalone_photo_markers(&message.content) {
                    message.content = retired;
                } else if !message.content.contains(REBUILT_IMAGE_REMOVED_MARKER) {
                    if !message.content.is_empty() {
                        message.content.push('\n');
                    }
                    message.content.push_str(REBUILT_IMAGE_REMOVED_MARKER);
                }
            }
        }
        evicted
    }

    /// Record that `route` refused image parts inside a tool result.
    pub fn latch_tool_image_refusal(&mut self, session_id: &SessionId, route: &ToolImageRoute) {
        let session = self.session_mut(session_id);
        session.tool_image_refused.insert(route.clone());
        while session.tool_image_refused.len() > MAX_REPLAY_ROUTES {
            let Some(oldest) = session.tool_image_refused.iter().next().cloned() else {
                break;
            };
            session.tool_image_refused.remove(&oldest);
        }
    }

    /// Whether `route` is already latched out for one session.
    #[must_use]
    pub fn tool_image_refusal_latched(
        &self,
        session_id: &SessionId,
        route: &ToolImageRoute,
    ) -> bool {
        self.session(session_id)
            .is_some_and(|session| session.tool_image_refused.contains(route))
    }

    /// Remove aged `tool_*` files from exactly this state's profile store.
    ///
    /// # Errors
    ///
    /// Returns a security or I/O error when the profile store cannot be
    /// inspected safely.
    pub fn sweep_aged_tool_images(
        &self,
        max_age: Duration,
        now: SystemTime,
    ) -> HermesResult<usize> {
        let Some(root) = self.root.as_deref() else {
            return Ok(0);
        };
        hermes_security::sweep_aged_tool_images(root, max_age, now)
    }

    fn read_verified_bytes(&self, clip: &RetainedClip) -> HermesResult<Vec<u8>> {
        #[cfg(test)]
        self.test_probe
            .verified_reads
            .fetch_add(1, Ordering::Relaxed);
        read_verified_bytes(self.root.as_deref(), clip)
    }

    /// Path of the cached re-encode kept beside `clip`'s digest directory.
    ///
    /// The sibling is returned only when the digest directory is a plain
    /// directory. A symbolic link is never accepted as that directory.
    #[must_use]
    pub fn kept_encode_path(&self, clip: &RetainedClip) -> Option<PathBuf> {
        kept_encode_path_from(self.root.as_deref()?, clip)
    }

    /// Read the cached re-encode when it is a bounded regular file.
    #[must_use]
    pub fn read_kept_encode(&self, clip: &RetainedClip, cap: usize) -> Option<Vec<u8>> {
        let path = self.kept_encode_path(clip)?;
        if cap == 0 {
            return None;
        }
        let root = self.root.as_deref()?;
        ensure_plain_root_dir(root).ok()?;
        let policy = PathPolicy::new(root).ok()?;
        let (file, _resolved) = policy
            .open_read_resolved(path_for_policy(root, &policy, &path))
            .ok()?;
        let metadata = file.metadata().ok()?;
        if !metadata.is_file() {
            return None;
        }
        let length = usize::try_from(metadata.len()).ok()?;
        if length == 0 || length > cap {
            return None;
        }
        let mut bytes = Vec::with_capacity(length.min(64 * 1024));
        let mut bounded = file.take(u64::try_from(cap).ok()?.saturating_add(1));
        bounded.read_to_end(&mut bytes).ok()?;
        (bytes.len() <= cap).then_some(bytes)
    }

    /// Write the cached re-encode atomically with a 0600 mode and hard bound.
    pub fn store_kept_encode(
        &self,
        clip: &RetainedClip,
        bytes: &[u8],
        cap: usize,
    ) -> HermesResult<PathBuf> {
        store_kept_encode_at(self.root.as_deref(), clip, bytes, cap)
    }

    /// Remove a retained clip together with any cached re-encode that is no
    /// longer shared.
    ///
    /// The removal holds the root's cross-process `.media.lock` across the
    /// clip unlink, the digest-directory removal, and the sibling unlink, so
    /// a cooperating capture, encode publication, or sweep (in this or any
    /// other process) can never interleave with it. The clip is verified
    /// through the policy first, then unlinked relative to a pinned parent
    /// directory on Unix, so a symlink swapped in after the check is never
    /// followed to the removal. On Unix the pinned root is also proven to be
    /// the configured plain root before anything is unlinked; elsewhere the
    /// root and the sibling are re-verified as plain entries immediately
    /// before the sibling is unlinked. A legacy `.sent.mp4` left inside the
    /// digest directory by an earlier version is removed only when it is a
    /// regular file whose SHA-256 is not the directory's digest, and only
    /// while it still carries the identity of the file that was opened and
    /// hashed. The digest directory is then removed when it is empty: a
    /// directory that is still occupied, because another retained name of the
    /// same bytes keeps it, leaves the shared sibling encode in place and
    /// finishes cleanly, while every unexpected directory-removal failure is
    /// returned as an error instead of being swallowed.
    pub fn remove_retained_clip(&self, clip: &RetainedClip) -> HermesResult<()> {
        let root = self.root.as_deref().ok_or_else(|| {
            HermesError::Security("clip replay has no retained-media root".to_owned())
        })?;
        let guard = RetainedMediaGuard::lock(root)?;
        let policy = guard.policy();
        let (_, resolved) = policy.open_read_resolved(path_for_policy(root, policy, &clip.path))?;
        #[cfg(unix)]
        {
            let root_fd = guard.root_fd();
            let rel_clip = resolved.strip_prefix(policy.root()).map_err(|_| {
                HermesError::Security("retained clip resolves outside its root".to_owned())
            })?;
            let parent = rel_clip
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let file_name = rel_clip
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| {
                    HermesError::Security("retained clip has no unlinkable file name".to_owned())
                })?;
            let (parent_fd, _) = policy.open_dir(parent)?;
            PathPolicy::unlink_regular_in_dir(&parent_fd, file_name)?;
            let Some(digest) = digest_directory_name(parent) else {
                return Ok(());
            };
            drop_misplaced_legacy_encode_in_dir(&parent_fd, &digest);
            match PathPolicy::remove_empty_dir_in_dir(root_fd, &digest) {
                Ok(true) => {
                    let sibling = sibling_encode_name(&digest);
                    match PathPolicy::unlink_regular_in_dir(root_fd, &sibling) {
                        Ok(_) => {}
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => return Err(error.into()),
                    }
                }
                // The directory is already absent, so the sibling is left for
                // a later orphan sweep rather than unlinked by this call.
                Ok(false) => {}
                // Another retained name of the same bytes still occupies the
                // directory, so the shared sibling encode must stay.
                Err(error) if error.kind() == std::io::ErrorKind::DirectoryNotEmpty => {}
                Err(error) => return Err(error.into()),
            }
        }
        #[cfg(not(unix))]
        {
            std::fs::remove_file(&resolved)?;
            let parent = resolved
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let Some(digest) = digest_directory_name(parent) else {
                return Ok(());
            };
            drop_misplaced_legacy_encode_at(root, &parent.join(KEPT_ENCODE_NAME));
            let empty = std::fs::symlink_metadata(&parent).is_ok_and(|meta| meta.is_dir())
                && std::fs::read_dir(&parent).is_ok_and(|mut entries| entries.next().is_none());
            if empty {
                std::fs::remove_dir(&parent)?;
                let sibling = parent.with_file_name(sibling_encode_name(&digest));
                // Re-verify the root and the sibling immediately before the
                // unlink so a symbolic link swapped in front of either is
                // never followed to the removal.
                if ensure_plain_root_dir(root).is_ok() && plain_regular_file_at(&sibling) {
                    match std::fs::remove_file(&sibling) {
                        Ok(()) => {}
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => return Err(error.into()),
                    }
                }
            }
        }
        Ok(())
    }

    /// Remove cached re-encodes whose digest directory no longer exists.
    ///
    /// Only a regular sibling named `<sha256>.sent.mp4` is considered, and a
    /// legacy `.sent.mp4` inside a digest directory is dropped only when its
    /// bytes are not that directory's digest. The digest entry must be
    /// positively absent before its sibling is removed: on Unix it is checked
    /// with no-follow metadata relative to the pinned root, and elsewhere
    /// with `symlink_metadata`, so an unreadable or non-directory digest entry
    /// preserves the sibling. The sweep runs under the root's cross-process
    /// `.media.lock`, so a capture that is publishing `<sha256>` in this or
    /// any other cooperating process cannot have its freshly written encode
    /// collected before the directory becomes visible. The lock file itself
    /// is neither a digest directory nor a `<digest>.sent.mp4` sibling, so it
    /// is never inspected or removed. Returns the number of sibling files
    /// removed.
    pub fn sweep_orphan_kept_encodes(&self) -> HermesResult<usize> {
        let Some(root) = self.root.as_deref() else {
            return Ok(0);
        };
        match std::fs::symlink_metadata(root) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(error) => return Err(error.into()),
            Ok(meta) if PathPolicy::metadata_is_link_or_reparse(&meta) || !meta.is_dir() => {
                return Err(HermesError::Security(
                    "retained-media root must be a plain directory".to_owned(),
                ));
            }
            Ok(_) => {}
        }
        let guard = RetainedMediaGuard::lock(root)?;
        let policy = guard.policy();
        #[cfg(unix)]
        {
            let root_fd = guard.root_fd();
            let (entries, _) = PathPolicy::read_dir_entries_in_dir_bounded(
                root_fd,
                MAX_KEPT_ENCODE_SWEEP_ENTRIES,
            )?;
            let mut removed = 0_usize;
            for entry in entries {
                if entry.is_dir() {
                    let Some(name) = entry.name().to_str() else {
                        continue;
                    };
                    if !is_sha256_hex(name) {
                        continue;
                    }
                    if let Ok((digest_fd, _)) = policy.open_dir(Path::new(name)) {
                        drop_misplaced_legacy_encode_in_dir(&digest_fd, name);
                    }
                    continue;
                }
                if !entry.is_regular_file() {
                    continue;
                }
                let Some(name) = entry.name().to_str() else {
                    continue;
                };
                let Some(digest) = name.strip_suffix(KEPT_ENCODE_SUFFIX) else {
                    continue;
                };
                if !is_sha256_hex(digest) {
                    continue;
                }
                if !PathPolicy::entry_missing_in_dir(root_fd, digest)? {
                    continue;
                }
                match PathPolicy::unlink_regular_in_dir(root_fd, name) {
                    Ok(true) => removed = removed.saturating_add(1),
                    Ok(false) => {}
                    Err(error) => return Err(error.into()),
                }
            }
            Ok(removed)
        }
        #[cfg(not(unix))]
        {
            let entries = match std::fs::read_dir(root) {
                Ok(entries) => entries,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
                Err(error) => return Err(error.into()),
            };
            let mut removed = 0_usize;
            for entry in entries.take(MAX_KEPT_ENCODE_SWEEP_ENTRIES) {
                let entry = entry?;
                let Ok(file_type) = entry.file_type() else {
                    continue;
                };
                if file_type.is_dir() {
                    let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                        continue;
                    };
                    if !is_sha256_hex(&name) {
                        continue;
                    }
                    drop_misplaced_legacy_encode(policy, root, &name);
                    continue;
                }
                if !file_type.is_file() {
                    continue;
                }
                let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                    continue;
                };
                let Some(digest) = name.strip_suffix(KEPT_ENCODE_SUFFIX) else {
                    continue;
                };
                if !is_sha256_hex(digest) {
                    continue;
                }
                // Only a positively absent digest directory lets the sibling
                // go: an entry of any other kind, or metadata that cannot be
                // read at all, keeps it.
                match std::fs::symlink_metadata(root.join(digest)) {
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(_) | Ok(_) => continue,
                }
                let sibling = entry.path();
                // Re-verify the root and the sibling immediately before the
                // unlink so a symbolic link swapped in front of either is
                // never followed to the removal.
                if ensure_plain_root_dir(root).is_err() || !plain_regular_file_at(&sibling) {
                    continue;
                }
                match std::fs::remove_file(&sibling) {
                    Ok(()) => removed = removed.saturating_add(1),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
            }
            Ok(removed)
        }
    }

    /// Return a native video part rebuilt from retained bytes or a cached encode.
    ///
    /// The source bytes are verified first. A source that already fits `cap`
    /// and is an MP4 is used directly. Otherwise the one cached re-encode is
    /// reused when present; only when it is absent is `encode` called once and
    /// its bounded output stored beside the retained digest directory.
    pub fn prepare_video_from_retained<F>(
        &self,
        clip: &RetainedClip,
        cap: usize,
        encode: F,
    ) -> Option<PreparedClip>
    where
        F: FnOnce(&[u8]) -> Option<Vec<u8>>,
    {
        prepare_video_from_root_with(self.root.as_deref(), clip, cap, encode)
    }
}

/// Free-function form of [`ClipReplayState::replay_newest_clips`].
pub fn replay_newest_clips(
    state: &mut ClipReplayState,
    session_id: &SessionId,
    messages: &mut [Message],
    route: &ReplayRoute,
    takes_audio: bool,
    takes_video: bool,
    video_cap: usize,
) -> ClipReplayOutcome {
    state.replay_newest_clips(
        session_id,
        messages,
        route,
        takes_audio,
        takes_video,
        video_cap,
    )
}

/// Free-function form of [`ClipReplayState::recover_replay_too_large`].
pub fn recover_replay_too_large(
    state: &mut ClipReplayState,
    session_id: &SessionId,
    status: Option<u16>,
    messages: &mut [Message],
    route: &ReplayRoute,
) -> bool {
    state.recover_replay_too_large(session_id, status, messages, route)
}

/// Retain one native tool image below an explicit profile `native-inputs` root.
///
/// This is the shared entry point used by the vision and browser tools and by
/// [`ClipReplayState::retain_tool_image`].
///
/// # Errors
///
/// Returns a security or I/O error when retention cannot complete safely.
pub fn retain_tool_image(
    root: &Path,
    image: &ImageInput,
) -> HermesResult<Option<RetainedToolImage>> {
    hermes_security::retain_tool_image(root, image)
}

/// Free-function form of [`ClipReplayState::sweep_aged_tool_images`].
///
/// # Errors
///
/// Returns a security or I/O error when the profile store cannot be inspected
/// safely.
pub fn sweep_aged_tool_images(
    root: &Path,
    max_age: Duration,
    now: SystemTime,
) -> HermesResult<usize> {
    hermes_security::sweep_aged_tool_images(root, max_age, now)
}

/// Drop every native tool image from a request copy that must stay text-only.
fn clear_tool_images(messages: &mut [Message]) {
    for message in messages
        .iter_mut()
        .filter(|message| message.role == Role::Tool)
    {
        message.images.clear();
    }
}

/// Stable identity of one image payload without materializing decoded bytes.
fn tool_image_payload_key(image: &ImageInput) -> String {
    Redactor::sha256_hex(image.data_base64.as_bytes())
}

/// Replace evicted rebuilt-image markers while keeping retained ones in place.
///
/// `keep` is indexed by the row's image ordinal. A marker beyond the supplied
/// flags is retired, so a malformed pairing can only reduce the request.
fn rewrite_rebuilt_row_markers(content: &str, keep: &[bool]) -> Option<String> {
    let parts = split_rebuilt_row(content)?;
    let mut ordinal = 0_usize;
    let rewritten = parts
        .into_iter()
        .map(|part| match part {
            RebuiltPart::Text(text) => text,
            RebuiltPart::Image { marker, .. } => {
                let retained = keep.get(ordinal).copied().unwrap_or(false);
                ordinal = ordinal.saturating_add(1);
                if retained {
                    marker
                } else {
                    REBUILT_IMAGE_REMOVED_MARKER.to_owned()
                }
            }
        })
        .collect::<Vec<_>>();
    Some(rewritten.join("\n"))
}

/// Retire every standalone photo marker when a row has no paired hints.
fn retire_standalone_photo_markers(content: &str) -> Option<String> {
    let mut retired = false;
    let lines = content
        .lines()
        .map(|line| {
            if is_photo_marker(line) {
                retired = true;
                REBUILT_IMAGE_REMOVED_MARKER.to_owned()
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>();
    retired.then(|| lines.join("\n"))
}

/// Run one replay pass over exactly one session's replay record.
fn replay_session_clips(
    session: &mut SessionClipReplay,
    verifier: &ClipReplayState,
    messages: &mut [Message],
    route: &ReplayRoute,
    takes_audio: bool,
    takes_video: bool,
    video_cap: usize,
) -> ClipReplayOutcome {
    let root = verifier.root();
    let registered = session.retained.clone();
    let admitted = session.admitted.clone();
    let mut outcome = ClipReplayOutcome::default();
    let mut newest = true;
    for message in messages.iter_mut().rev() {
        if message.role != Role::User {
            continue;
        }
        if !message.videos.is_empty() || !message.audio.is_empty() {
            newest = false;
            continue;
        }
        let has_saved_marker = (takes_video && message.content.contains(VIDEO_GROUP_LABEL_PREFIX))
            || (takes_audio && message.content.contains(AUDIO_HINT_PREFIX));
        if !has_saved_marker && registered.is_empty() {
            continue;
        }
        let mut candidates = registered.clone();
        if has_saved_marker {
            #[cfg(test)]
            verifier
                .test_probe
                .saved_clip_scans
                .fetch_add(1, Ordering::Relaxed);
            for candidate in
                saved_clip_candidates(&message.content, &admitted, root, takes_audio, takes_video)
            {
                if !candidates.iter().any(|held| held.saved == candidate.saved) {
                    candidates.push(candidate);
                }
            }
        }
        let matched = matched_retained(&message.content, &candidates, takes_audio, takes_video);
        if matched.is_empty() {
            continue;
        }
        let attached_here = newest
            && matched.iter().any(|clip| {
                clip.kind.accepted(takes_audio, takes_video)
                    && session.admitted.contains(&clip.path)
            });
        let mut restored_here = false;
        for clip in matched {
            let allowed = newest
                && clip.kind.accepted(takes_audio, takes_video)
                && session.admitted.contains(&clip.path)
                && clip.saved_matches()
                && !session_excluded(session, route, &clip.saved);
            let prepared = allowed
                .then(|| prepared_for(session, verifier, &clip, video_cap))
                .flatten();
            if let Some(prepared) = prepared {
                let marker = clip.saved.clone();
                if let Some(content) = replace_line_block(&message.content, &marker, "") {
                    message.content = content;
                    if clip.kind == ClipKind::Audio
                        && let Some(cleaned) =
                            replace_line_block(&message.content, AUDIO_OMITTED_MARKER, "")
                    {
                        message.content = cleaned;
                    }
                    push_prepared(message, prepared.clone());
                    retain_in_session(session, clip.clone());
                    cache_part_in_session(session, marker, prepared);
                    outcome.restored = outcome.restored.saturating_add(1);
                    restored_here = true;
                    continue;
                }
            }
            let note = clip_note(clip.kind, &clip.path);
            if let Some(content) = replace_line_block(&message.content, &clip.saved, &note) {
                message.content = content;
                outcome.noted = outcome.noted.saturating_add(1);
            }
        }
        if restored_here || attached_here {
            newest = false;
        }
    }
    outcome
}

/// Drop every rebuilt clip this session sent from a request that returned 413.
fn recover_session_too_large(
    session: &mut SessionClipReplay,
    status: Option<u16>,
    messages: &mut [Message],
    route: &ReplayRoute,
) -> bool {
    if status != Some(413) {
        return false;
    }
    let candidates: Vec<(String, PreparedClip)> = session
        .parts
        .iter()
        .filter(|(saved, _)| !session_excluded(session, route, saved.as_str()))
        .map(|(saved, part)| (saved.clone(), part.clone()))
        .collect();
    let mut dropped = false;
    for (saved, prepared) in candidates {
        let Some(retained) = session.retained.iter().find(|clip| clip.saved == saved) else {
            continue;
        };
        let found = remove_prepared_from_messages(messages, &prepared, &retained.path);
        if found {
            evict_part_in_session(session, &saved);
            latch_exclusion_in_session(session, route, saved);
            dropped = true;
        }
    }
    dropped
}

/// Remove one rebuilt part from the first user row that carries it.
fn remove_prepared_from_messages(
    messages: &mut [Message],
    prepared: &PreparedClip,
    path: &Path,
) -> bool {
    for message in messages
        .iter_mut()
        .filter(|message| message.role == Role::User)
    {
        let removed = match prepared {
            PreparedClip::Audio(audio) => message
                .audio
                .iter()
                .position(|held| held == audio)
                .map(|index| message.audio.remove(index))
                .is_some(),
            PreparedClip::Video(video) => message
                .videos
                .iter()
                .position(|held| held == video)
                .map(|index| message.videos.remove(index))
                .is_some(),
        };
        if removed {
            append_note(message, &clip_note(prepared.kind(), path));
            return true;
        }
    }
    false
}

/// Register one clip, evicting cached parts for every changed registration.
fn retain_in_session(session: &mut SessionClipReplay, clip: RetainedClip) {
    let replaced = session
        .retained
        .iter()
        .filter(|held| held.path == clip.path && **held != clip)
        .map(|held| (held.saved.clone(), held.sha256.clone()))
        .collect::<Vec<_>>();
    for (saved, digest) in replaced {
        evict_part_in_session(session, &saved);
        if !digest.eq_ignore_ascii_case(&clip.sha256) {
            session.too_large.retain(|(_, latched)| latched != &saved);
        }
    }
    session.retained.retain(|held| held.path != clip.path);
    while session.retained.len() >= MAX_RETAINED_CLIPS {
        session.retained.remove(0);
    }
    session.retained.push(clip);
}

/// Remove a prepared part and any metadata that authorized its reuse.
fn evict_part_in_session(session: &mut SessionClipReplay, saved: &str) {
    session.parts.remove(saved);
    #[cfg(unix)]
    session.part_states.remove(saved);
}

fn cache_part_in_session(session: &mut SessionClipReplay, saved: String, prepared: PreparedClip) {
    if !session.parts.contains_key(&saved)
        && session.parts.len() >= MAX_RETAINED_CLIPS
        && let Some(oldest) = session.parts.keys().next().cloned()
    {
        evict_part_in_session(session, &oldest);
    }
    session.parts.insert(saved, prepared);
}

fn session_excluded(session: &SessionClipReplay, route: &ReplayRoute, saved: &str) -> bool {
    session
        .too_large
        .contains(&(route.clone(), saved.to_owned()))
}

fn latch_exclusion_in_session(session: &mut SessionClipReplay, route: &ReplayRoute, saved: String) {
    session.too_large.insert((route.clone(), saved));
    while session.too_large.len() > MAX_REPLAY_EXCLUSIONS {
        let routes = session
            .too_large
            .iter()
            .map(|(route, _)| route.clone())
            .collect::<BTreeSet<_>>();
        if routes.len() > MAX_REPLAY_ROUTES
            && let Some(oldest) = routes.into_iter().next()
        {
            session.too_large.retain(|(route, _)| route != &oldest);
        }
        let Some(oldest) = session.too_large.iter().next().cloned() else {
            break;
        };
        session.too_large.remove(&oldest);
    }
}

/// Return the current wall clock for production settled-age checks.
#[cfg(all(unix, not(test)))]
fn replay_now(_verifier: &ClipReplayState) -> SystemTime {
    SystemTime::now()
}

/// Return a deterministically shifted wall clock for settled-age tests.
#[cfg(all(unix, test))]
fn replay_now(verifier: &ClipReplayState) -> SystemTime {
    let now = SystemTime::now();
    let offset = i128::from(verifier.test_probe.clock_offset_ns.load(Ordering::Relaxed));
    let shifted = if offset >= 0 {
        u64::try_from(offset)
            .ok()
            .and_then(|nanos| now.checked_add(Duration::from_nanos(nanos)))
    } else {
        u64::try_from(offset.saturating_neg())
            .ok()
            .and_then(|nanos| now.checked_sub(Duration::from_nanos(nanos)))
    };
    shifted.unwrap_or(SystemTime::UNIX_EPOCH)
}

/// Capture file identity only for a plain retained file in its digest folder.
///
/// Both the configured root spelling and the policy's canonical root spelling
/// are accepted. This preserves the existing macOS `/var` to `/private/var`
/// ancestor-alias behavior without accepting a file outside the pinned root or
/// a symbolic link at either the root, digest directory, or retained file.
#[cfg(unix)]
fn retained_file_state(root: &Path, clip: &RetainedClip) -> Option<RetainedFileState> {
    if !is_sha256_hex(&clip.sha256) || ensure_plain_root_dir(root).is_err() {
        return None;
    }
    let digest = clip.sha256.to_ascii_lowercase();
    if !digest_directory_is_plain(root, &digest) {
        return None;
    }
    let policy = PathPolicy::new(root).ok()?;
    let parent = clip.path.parent()?;
    if parent != root.join(&digest) && parent != policy.root().join(&digest) {
        return None;
    }
    let metadata = std::fs::symlink_metadata(&clip.path).ok()?;
    if PathPolicy::metadata_is_link_or_reparse(&metadata) || !metadata.is_file() {
        return None;
    }
    Some(RetainedFileState {
        ctime_secs: metadata.ctime(),
        ctime_nsec: metadata.ctime_nsec(),
        mtime_secs: metadata.mtime(),
        mtime_nsec: metadata.mtime_nsec(),
        size: metadata.size(),
        ino: metadata.ino(),
        dev: metadata.dev(),
        mode: metadata.mode(),
    })
}

/// Whether a file is old enough for metadata-only reuse without stale ticks.
#[cfg(unix)]
fn file_state_is_settled(state: RetainedFileState, now: SystemTime) -> bool {
    let Ok(elapsed) = now.duration_since(SystemTime::UNIX_EPOCH) else {
        return false;
    };
    let now_ns = i128::from(elapsed.as_secs()) * 1_000_000_000 + i128::from(elapsed.subsec_nanos());
    let ctime_ns = i128::from(state.ctime_secs) * 1_000_000_000 + i128::from(state.ctime_nsec);
    if ctime_ns < 0 {
        return false;
    }
    now_ns
        .checked_sub(ctime_ns)
        .is_some_and(|age| age > SETTLED_FILE_AGE_NS)
}

/// Promote a metadata state only when the verified read saw one settled file.
#[cfg(unix)]
fn record_settled_part_state(
    session: &mut SessionClipReplay,
    verifier: &ClipReplayState,
    clip: &RetainedClip,
    state_before: Option<RetainedFileState>,
    now: SystemTime,
) {
    let state_after = verifier
        .root()
        .and_then(|root| retained_file_state(root, clip));
    if let Some(before) = state_before
        && state_after == Some(before)
        && file_state_is_settled(before, now)
    {
        session.part_states.insert(clip.saved.clone(), before);
    } else {
        session.part_states.remove(&clip.saved);
    }
}

/// Rebuild one verified clip for the request, reusing a bounded cached part.
fn prepared_for(
    session: &mut SessionClipReplay,
    verifier: &ClipReplayState,
    clip: &RetainedClip,
    video_cap: usize,
) -> Option<PreparedClip> {
    #[cfg(unix)]
    let now = replay_now(verifier);
    #[cfg(unix)]
    let state_before = verifier
        .root()
        .and_then(|root| retained_file_state(root, clip));
    let cached_part = session
        .parts
        .get(&clip.saved)
        .filter(|part| part_fits_cap(part, video_cap) && part.kind() == clip.kind)
        .cloned();
    if let Some(part) = cached_part {
        #[cfg(unix)]
        if let Some(known) = session.part_states.get(&clip.saved).copied()
            && Some(known) == state_before
        {
            return Some(part);
        }
        if verifier.read_verified_bytes(clip).is_err() {
            evict_part_in_session(session, &clip.saved);
            return None;
        }
        #[cfg(unix)]
        record_settled_part_state(session, verifier, clip, state_before, now);
        return Some(part);
    }
    evict_part_in_session(session, &clip.saved);
    let prepared = match clip.kind {
        ClipKind::Video => verifier.prepare_video_from_retained(clip, video_cap, |_| None)?,
        ClipKind::Audio => {
            let bytes = verifier.read_verified_bytes(clip).ok()?;
            AudioInput::from_bytes(&clip.media_type, &bytes)
                .ok()
                .map(PreparedClip::Audio)?
        }
    };
    #[cfg(unix)]
    record_settled_part_state(session, verifier, clip, state_before, now);
    Some(prepared)
}

fn part_fits_cap(part: &PreparedClip, video_cap: usize) -> bool {
    match part {
        PreparedClip::Video(video) => video.decoded_len() <= video_cap,
        PreparedClip::Audio(_) => true,
    }
}

/// Shared source-cache-reencode path for replay and explicit callers.
fn prepare_video_from_root_with<F>(
    root: Option<&Path>,
    clip: &RetainedClip,
    cap: usize,
    encode: F,
) -> Option<PreparedClip>
where
    F: FnOnce(&[u8]) -> Option<Vec<u8>>,
{
    if clip.kind != ClipKind::Video || !clip.saved_matches() || cap == 0 {
        return None;
    }
    let source = read_verified_bytes(root, clip).ok()?;
    if clip.media_type == "video/mp4"
        && source.len() <= cap
        && let Ok(video) = VideoInput::from_bytes("video/mp4", &source)
    {
        return Some(PreparedClip::Video(video));
    }
    if let Some(kept) = read_kept_encode_from(root, clip, cap)
        && let Ok(video) = VideoInput::from_bytes(&clip.media_type, &kept)
    {
        return Some(PreparedClip::Video(video));
    }
    let encoded = encode(&source)?;
    if encoded.is_empty() || encoded.len() > cap {
        return None;
    }
    let video = VideoInput::from_bytes(&clip.media_type, &encoded).ok()?;
    // A read-only profile loses the cache but must not lose the clip. The
    // next turn simply tries to encode and cache it again.
    let _ = store_kept_encode_at(root, clip, &encoded, cap);
    Some(PreparedClip::Video(video))
}

/// Re-anchor an absolute retained-media path onto the policy's root.
///
/// The policy canonicalizes its root, so when the raw retained-media root
/// aliases a real directory through a symlinked component (macOS `/var` is a
/// symlink to `/private/var`), a path built from the raw root names the same
/// file yet fails the policy's prefix check. Stripping either root yields a
/// relative path the policy resolves under its canonical root; a path under
/// neither root stays absolute and is still refused as an escape.
fn path_for_policy<'a>(root: &Path, policy: &PathPolicy, path: &'a Path) -> &'a Path {
    path.strip_prefix(policy.root())
        .or_else(|_| path.strip_prefix(root))
        .unwrap_or(path)
}

/// Reject a retained-media root that is itself a link, a Windows reparse point
/// (a junction or mount point among them), or not a directory.
///
/// Only the leaf is inspected, so an OS-level symlink ancestor above the
/// root (macOS `/var` is a symlink to `/private/var`) still works. A leaf
/// symlink or junction is refused, because a junction reports directory
/// metadata while redirecting every later path-name-based operation, so a
/// saved root can never redirect retained media toward a directory the
/// caller never chose.
fn ensure_plain_root_dir(root: &Path) -> HermesResult<()> {
    let meta = std::fs::symlink_metadata(root)?;
    if PathPolicy::metadata_is_link_or_reparse(&meta) || !meta.is_dir() {
        return Err(HermesError::Security(
            "retained-media root must be a plain directory".to_owned(),
        ));
    }
    Ok(())
}

/// Pin the retained-media root through the policy and prove the policy
/// anchors at exactly the configured directory.
///
/// [`ensure_plain_root_dir`] refuses a leaf symlink at the configured root,
/// while [`PathPolicy::new`] canonicalizes the root; a swap of the configured
/// path between those two steps would otherwise re-anchor the policy at a
/// directory the caller never chose. The policy's pinned root descriptor is
/// therefore compared by device and inode against the no-follow metadata of
/// the configured root, failing closed on any mismatch. Ancestor symlinks
/// above the root (macOS `/var` is a link to `/private/var`) still resolve
/// through the canonicalized policy root and keep matching.
#[cfg(unix)]
fn open_pinned_plain_root(root: &Path, policy: &PathPolicy) -> HermesResult<OwnedFd> {
    let configured = std::fs::symlink_metadata(root)?;
    if configured.file_type().is_symlink() || !configured.is_dir() {
        return Err(HermesError::Security(
            "retained-media root must be a plain directory".to_owned(),
        ));
    }
    let (root_fd, _) = policy.open_dir(Path::new("."))?;
    let pinned = File::from(root_fd);
    let pinned_meta = pinned.metadata()?;
    if (pinned_meta.dev(), pinned_meta.ino()) != (configured.dev(), configured.ino()) {
        return Err(HermesError::Security(
            "retained-media root changed while being pinned".to_owned(),
        ));
    }
    Ok(OwnedFd::from(pinned))
}

/// Whether `path` names a plain directory rather than a symbolic link or
/// another Windows reparse point such as a junction.
fn plain_directory_at(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .is_ok_and(|meta| !PathPolicy::metadata_is_link_or_reparse(&meta) && meta.is_dir())
}

/// Whether `path` names a plain regular file rather than a symbolic link or
/// another Windows reparse point.
fn plain_regular_file_at(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .is_ok_and(|meta| !PathPolicy::metadata_is_link_or_reparse(&meta) && meta.is_file())
}

fn sibling_encode_name(digest: &str) -> String {
    format!("{digest}{KEPT_ENCODE_SUFFIX}")
}

fn digest_directory_name(parent: &Path) -> Option<String> {
    parent
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| is_sha256_hex(name))
        .map(str::to_owned)
}

fn kept_encode_sibling_path(root: &Path, clip: &RetainedClip) -> Option<PathBuf> {
    is_sha256_hex(&clip.sha256).then(|| {
        let digest = clip.sha256.to_ascii_lowercase();
        root.join(sibling_encode_name(&digest))
    })
}

/// Whether the digest entry is a plain directory rather than a symbolic link
/// or another Windows reparse point.
///
/// A junction would satisfy a bare `is_dir` check while redirecting the
/// sibling encode's path-based reads and writes, so it is refused here.
fn digest_directory_is_plain(root: &Path, digest: &str) -> bool {
    std::fs::symlink_metadata(root.join(digest))
        .is_ok_and(|meta| !PathPolicy::metadata_is_link_or_reparse(&meta) && meta.is_dir())
}

fn kept_encode_path_from(root: &Path, clip: &RetainedClip) -> Option<PathBuf> {
    if !is_sha256_hex(&clip.sha256) {
        return None;
    }
    let digest = clip.sha256.to_ascii_lowercase();
    digest_directory_is_plain(root, &digest).then(|| root.join(sibling_encode_name(&digest)))
}

/// Drop a legacy `.sent.mp4` left inside `digest` by an earlier version.
///
/// The caller holds the root's cross-process `.media.lock` through
/// [`RetainedMediaGuard`], so no cooperating capture, sweep, or removal can
/// interleave with this check-and-unlink. Only a regular non-symlink file
/// whose SHA-256 differs from the directory name is removed, so a real
/// attachment with that name and those bytes is preserved. The removal is
/// bound to the exact file that was opened and hashed, so an entry replaced
/// in between is left alone.
fn drop_misplaced_legacy_encode(policy: &PathPolicy, root: &Path, digest: &str) {
    #[cfg(unix)]
    {
        let _ = root;
        let Ok((digest_fd, _)) = policy.open_dir(Path::new(digest)) else {
            return;
        };
        drop_misplaced_legacy_encode_in_dir(&digest_fd, digest);
    }
    #[cfg(not(unix))]
    {
        let _ = policy;
        drop_misplaced_legacy_encode_at(root, &root.join(digest).join(KEPT_ENCODE_NAME));
    }
}

/// Drop a legacy `.sent.mp4` inside the pinned digest directory on Unix.
///
/// The caller holds the root's cross-process lock. The candidate is opened
/// without following a symbolic link and its device and inode identity is
/// captured from that descriptor before hashing; the unlink runs through
/// [`PathPolicy::unlink_matching_regular_in_dir`] only while the entry still
/// carries that identity, with the descriptor held open so the kernel cannot
/// recycle the inode first. The identity comparison and the unlink remain
/// two separate kernel calls and POSIX offers no unlink-by-inode primitive,
/// so a process outside the root lock that swaps the entry between them
/// still has the replacement unlinked by name.
#[cfg(unix)]
fn drop_misplaced_legacy_encode_in_dir(dir_fd: &OwnedFd, digest: &str) {
    let Ok(Some(mut file)) = PathPolicy::open_regular_read_in_dir(dir_fd, KEPT_ENCODE_NAME) else {
        return;
    };
    // Capture the opened file's identity before hashing so the unlink below
    // removes exactly these bytes' entry; the descriptor stays open across
    // the unlink, which keeps the kernel from recycling the inode first.
    let Ok(meta) = file.metadata() else {
        return;
    };
    let (dev, ino) = (meta.dev(), meta.ino());
    let Some(actual) = bounded_regular_sha256(&mut file) else {
        return;
    };
    if actual.eq_ignore_ascii_case(digest) {
        return;
    }
    let _ = PathPolicy::unlink_matching_regular_in_dir(dir_fd, KEPT_ENCODE_NAME, dev, ino);
}

/// Drop a legacy `.sent.mp4` left inside the digest directory of
/// `legacy_path` on platforms without pinned descriptors.
///
/// The caller holds the root's cross-process lock. The candidate is inspected
/// without following symbolic links at every step and opened by its own path
/// (never a canonicalized target). The operating-system file identity is
/// captured from that open handle before hashing, and the handle stays open
/// across the hash and the removal, which keeps the kernel from recycling
/// the identity while the entry could be replaced. Immediately before the
/// unlink, the root and digest directory are re-verified as plain entries,
/// the path is re-opened, and the fresh handle must carry the captured
/// identity; a changed entry is left in place instead of deleted. Handles
/// opened on this platform share delete access, so the unlink can run while
/// the original handle is still open. The final identity comparison and the
/// unlink remain separate operations on a path name: a process that does not
/// cooperate with the root lock and swaps the entry between them can still
/// redirect the unlink, which is the kernel syscall boundary every
/// path-name-based operation has here.
#[cfg(not(unix))]
fn drop_misplaced_legacy_encode_at(root: &Path, legacy_path: &Path) {
    let Some(digest_dir) = legacy_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    else {
        return;
    };
    if ensure_plain_root_dir(root).is_err() || !plain_directory_at(digest_dir) {
        return;
    }
    if !plain_regular_file_at(legacy_path) {
        return;
    }
    let Ok(mut file) = std::fs::File::open(legacy_path) else {
        return;
    };
    if !file.metadata().is_ok_and(|meta| meta.is_file()) {
        return;
    }
    // Capture the opened handle's identity before hashing; the handle stays
    // open across the hash and the unlink so its identity cannot be recycled
    // by a replacement in between. Platforms without a stable identity for
    // open files fail closed here and never remove the entry.
    let Ok(expected_identity) = hermes_security::file_identity(&file) else {
        return;
    };
    let Some(actual) = bounded_regular_sha256(&mut file) else {
        return;
    };
    let Some(digest) = digest_directory_name(digest_dir) else {
        return;
    };
    if actual.eq_ignore_ascii_case(&digest) {
        return;
    }
    if ensure_plain_root_dir(root).is_err()
        || !plain_directory_at(digest_dir)
        || !plain_regular_file_at(legacy_path)
    {
        return;
    }
    // Re-open the entry and require the captured identity immediately before
    // the unlink, so an entry replaced since the hash is left in place.
    let Ok(reopened) = std::fs::File::open(legacy_path) else {
        return;
    };
    let still_pinned = hermes_security::file_identity(&reopened)
        .is_ok_and(|identity| identity == expected_identity);
    if !still_pinned {
        return;
    }
    let _ = std::fs::remove_file(legacy_path);
}

fn bounded_regular_sha256(file: &mut File) -> Option<String> {
    let length = usize::try_from(file.metadata().ok()?.len()).ok()?;
    if length > MAX_VIDEO_BYTES {
        return None;
    }
    let mut hasher = Sha256Writer::new(MAX_VIDEO_BYTES);
    let mut buffer = [0_u8; 8 * 1024];
    loop {
        let read = file.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        hasher.write_all(&buffer[..read]).ok()?;
    }
    Some(hasher.finish())
}

fn store_kept_encode_at(
    root: Option<&Path>,
    clip: &RetainedClip,
    bytes: &[u8],
    cap: usize,
) -> HermesResult<PathBuf> {
    if bytes.is_empty() || bytes.len() > cap || cap == 0 {
        return Err(HermesError::Validation(format!(
            "re-encoded clip must be between 1 and {cap} bytes"
        )));
    }
    let root = root.ok_or_else(|| {
        HermesError::Security("clip replay has no retained-media root".to_owned())
    })?;
    let path = kept_encode_sibling_path(root, clip).ok_or_else(|| {
        HermesError::Security("clip replay digest is not a SHA-256 hex value".to_owned())
    })?;
    let digest = clip.sha256.to_ascii_lowercase();
    // The guard serializes the publication against every cooperating capture,
    // removal, and sweep of the same root.
    let guard = RetainedMediaGuard::lock(root)?;
    let policy = guard.policy();
    #[cfg(unix)]
    {
        let root_fd = guard.root_fd();
        // The digest directory is checked through the pinned policy walk, so
        // the encode is only ever published beside a plain directory of the
        // root the caller configured.
        if policy.open_dir(Path::new(digest.as_str())).is_err() {
            return Err(HermesError::Security(
                "retained clip digest directory is missing".to_owned(),
            ));
        }
        let encode_name = sibling_encode_name(&digest);
        PathPolicy::write_atomic_in_dir(root_fd, &encode_name, bytes)?;
    }
    #[cfg(not(unix))]
    {
        if !digest_directory_is_plain(root, &digest) {
            return Err(HermesError::Security(
                "retained clip digest directory is missing".to_owned(),
            ));
        }
        policy.write_atomic(path_for_policy(root, policy, &path), bytes, false)?;
    }
    Ok(path)
}

fn read_verified_bytes(root: Option<&Path>, clip: &RetainedClip) -> HermesResult<Vec<u8>> {
    let root = root.ok_or_else(|| {
        HermesError::Security("clip replay has no retained-media root".to_owned())
    })?;
    if !is_sha256_hex(&clip.sha256) {
        return Err(HermesError::Security(
            "clip replay digest is not a SHA-256 hex value".to_owned(),
        ));
    }
    ensure_plain_root_dir(root)?;
    let policy = PathPolicy::new(root)?;
    let (file, _resolved) =
        policy.open_read_resolved(path_for_policy(root, &policy, &clip.path))?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(
            "retained clip is not a regular file".to_owned(),
        ));
    }
    let limit = match clip.kind {
        ClipKind::Audio => MAX_AUDIO_BYTES,
        ClipKind::Video => MAX_VIDEO_BYTES,
    };
    let length = usize::try_from(metadata.len()).unwrap_or(usize::MAX);
    if length == 0 || length > limit {
        return Err(HermesError::Validation(format!(
            "retained clip must be between 1 and {limit} bytes"
        )));
    }
    let mut bytes = Vec::with_capacity(length.min(64 * 1024));
    let mut bounded = file.take(u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1));
    bounded.read_to_end(&mut bytes)?;
    if bytes.is_empty() || bytes.len() > limit {
        return Err(HermesError::Validation(format!(
            "retained clip must be between 1 and {limit} bytes"
        )));
    }
    let actual = Redactor::sha256_hex(&bytes);
    if !actual.eq_ignore_ascii_case(&clip.sha256) {
        return Err(HermesError::Security(
            "retained clip bytes no longer match their recorded SHA-256".to_owned(),
        ));
    }
    Ok(bytes)
}

fn read_kept_encode_from(root: Option<&Path>, clip: &RetainedClip, cap: usize) -> Option<Vec<u8>> {
    let root = root?;
    let path = kept_encode_path_from(root, clip)?;
    if cap == 0 {
        return None;
    }
    ensure_plain_root_dir(root).ok()?;
    let policy = PathPolicy::new(root).ok()?;
    let (file, _resolved) = policy
        .open_read_resolved(path_for_policy(root, &policy, &path))
        .ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() {
        return None;
    }
    let length = usize::try_from(metadata.len()).ok()?;
    if length == 0 || length > cap {
        return None;
    }
    let mut bytes = Vec::with_capacity(length.min(64 * 1024));
    let mut bounded = file.take(u64::try_from(cap).ok()?.saturating_add(1));
    bounded.read_to_end(&mut bytes).ok()?;
    (bytes.len() <= cap).then_some(bytes)
}

fn retained_file_name(kind: ClipKind, media_type: &str) -> String {
    let extension = match (kind, media_type) {
        (ClipKind::Video, "video/webm") | (ClipKind::Audio, "audio/webm") => "webm",
        (ClipKind::Video, "video/mov") => "mov",
        (ClipKind::Video, "video/mpeg") => "mpeg",
        (ClipKind::Video, _) => "mp4",
        (ClipKind::Audio, "audio/mpeg") => "mp3",
        (ClipKind::Audio, "audio/ogg") => "ogg",
        (ClipKind::Audio, "audio/flac") => "flac",
        (ClipKind::Audio, "audio/mp4") => "m4a",
        (ClipKind::Audio, _) => "wav",
    };
    format!("clip.{extension}")
}

fn saved_clip_candidates(
    content: &str,
    admitted: &BTreeSet<PathBuf>,
    root: Option<&Path>,
    takes_audio: bool,
    takes_video: bool,
) -> Vec<RetainedClip> {
    let lines = content.lines().collect::<Vec<_>>();
    let groups = saved_video_groups(content);
    let mut candidates = Vec::new();
    if takes_video {
        for group in groups {
            let Some(saved_lines) = lines.get(group.start..group.end) else {
                continue;
            };
            let path = admitted_path_for(&group.path, admitted, root);
            candidates.push(RetainedClip {
                kind: ClipKind::Video,
                saved: saved_lines.join("\n"),
                sha256: parent_digest(&path),
                media_type: infer_video_media_type(&path),
                path,
                frames: group.frames,
                duration_label: String::new(),
            });
        }
    }
    if takes_audio {
        for line in lines {
            let Some(path_text) = audio_hint_path(line) else {
                continue;
            };
            let path = admitted_path_for(path_text, admitted, root);
            candidates.push(RetainedClip {
                kind: ClipKind::Audio,
                saved: line.to_owned(),
                sha256: parent_digest(&path),
                media_type: infer_audio_media_type(&path),
                path,
                frames: 0,
                duration_label: String::new(),
            });
        }
    }
    candidates
}

/// Resolve a saved label to exactly one admitted path.
///
/// Full paths must match an admission verbatim. A basename label is accepted
/// only when exactly one admitted path has that basename, so two clips that
/// share a name can never be confused.
fn admitted_path_for(label: &str, admitted: &BTreeSet<PathBuf>, root: Option<&Path>) -> PathBuf {
    let label_path = Path::new(label);
    if let Some(exact) = admitted.iter().find(|path| path.as_path() == label_path) {
        return exact.clone();
    }
    let basename = safe_basename(label_path);
    let matches = admitted
        .iter()
        .filter(|path| safe_basename(path.as_path()) == basename)
        .cloned()
        .collect::<Vec<_>>();
    if matches.len() == 1 {
        return matches[0].clone();
    }
    root.map_or_else(|| label_path.to_path_buf(), |root| root.join(label_path))
}

fn parent_digest(path: &Path) -> String {
    path.parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .filter(|name| is_sha256_hex(name))
        .map_or_else(String::new, str::to_owned)
}

fn infer_video_media_type(path: &Path) -> String {
    match path
        .extension()
        .and_then(|name| name.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("webm") => "video/webm",
        Some("mov") => "video/mov",
        Some("mpeg" | "mpg") => "video/mpeg",
        _ => "video/mp4",
    }
    .to_owned()
}

fn infer_audio_media_type(path: &Path) -> String {
    match path
        .extension()
        .and_then(|name| name.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("mp3") => "audio/mpeg",
        Some("ogg") => "audio/ogg",
        Some("flac") => "audio/flac",
        Some("m4a" | "mp4") => "audio/mp4",
        Some("webm") => "audio/webm",
        _ => "audio/wav",
    }
    .to_owned()
}

fn matched_retained(
    content: &str,
    retained: &[RetainedClip],
    takes_audio: bool,
    takes_video: bool,
) -> Vec<RetainedClip> {
    let mut matched = retained
        .iter()
        .filter(|clip| clip.kind.accepted(takes_audio, takes_video))
        .filter(|clip| !clip.saved.is_empty() && content.contains(clip.saved.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    matched.sort_by_key(|clip| {
        // A video group can own a trailing audio marker line, so remove the
        // larger group before handling a separate audio hint that may point
        // into the same saved text.
        let kind_order = match clip.kind {
            ClipKind::Video => 0_u8,
            ClipKind::Audio => 1_u8,
        };
        (
            kind_order,
            content.find(clip.saved.as_str()).unwrap_or(usize::MAX),
        )
    });
    matched
}

fn push_prepared(message: &mut Message, prepared: PreparedClip) {
    match prepared {
        PreparedClip::Audio(audio) => message.audio.push(audio),
        PreparedClip::Video(video) => message.videos.push(video),
    }
}

fn append_note(message: &mut Message, note: &str) {
    if !message.content.is_empty() {
        message.content.push('\n');
    }
    message.content.push_str(note);
}

/// Build the stable model-visible video group label for a path.
#[must_use]
pub fn video_label(path: &Path, frames: usize) -> String {
    format!(
        "{VIDEO_GROUP_LABEL_PREFIX}{} | {frames} frames in order, sampled from t=0s]",
        path.display()
    )
}

/// Build the saved video text, including its frame marker lines.
#[must_use]
pub fn video_saved_text(path: &Path, frames: usize) -> String {
    let mut saved = video_label(path, frames);
    for _ in 0..frames {
        saved.push('\n');
        saved.push_str("[screenshot]");
    }
    saved
}

/// Build the saved audio hint for a path and duration label.
#[must_use]
pub fn audio_saved_text(path: &Path, duration_label: &str) -> String {
    let duration = if duration_label.trim().is_empty() {
        "length unknown"
    } else {
        duration_label.trim()
    };
    format!("{AUDIO_HINT_PREFIX}{} | {duration}]", path.display())
}

/// Build one model-visible video omission note with a safe basename.
#[must_use]
pub fn video_marker(reason: &str, path: &Path) -> String {
    format!("[video omitted: {reason}; file at {}]", safe_basename(path))
}

/// Build one model-visible audio omission note with a safe basename.
#[must_use]
pub fn audio_marker(reason: &str, path: &Path) -> String {
    format!("[audio omitted: {reason}; file at {}]", safe_basename(path))
}

/// Build a safe "not visible" note for one clip.
#[must_use]
pub fn clip_note(kind: ClipKind, path: &Path) -> String {
    match kind {
        ClipKind::Audio => audio_marker(NOT_VISIBLE, path),
        ClipKind::Video => video_marker(NOT_VISIBLE, path),
    }
}

/// Return the saved video path and frame count from one label line.
#[must_use]
pub fn video_label_fields(line: &str) -> Option<(&str, usize)> {
    let inner = line
        .strip_prefix(VIDEO_GROUP_LABEL_PREFIX)?
        .strip_suffix(']')?;
    let (path, rest) = inner.rsplit_once(" | ")?;
    if path.is_empty() {
        return None;
    }
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    let frames = digits.parse::<usize>().ok()?;
    let after = rest.get(digits.len()..)?;
    after.starts_with(" frame").then_some((path, frames))
}

/// Return the saved video path named by one full group label line.
#[must_use]
pub fn video_group_path(line: &str) -> Option<&str> {
    video_label_fields(line).map(|(path, _frames)| path)
}

/// Return the path named by one saved audio hint line.
#[must_use]
pub fn audio_hint_path(line: &str) -> Option<&str> {
    let inner = line.strip_prefix(AUDIO_HINT_PREFIX)?.strip_suffix(']')?;
    let (path, _duration) = inner.rsplit_once(" | ")?;
    (!path.is_empty()).then_some(path)
}

/// Parse every complete saved video group in `text`.
#[must_use]
pub fn saved_video_groups(text: &str) -> Vec<SavedVideoGroup> {
    let lines = text.lines().collect::<Vec<_>>();
    let mut groups = Vec::new();
    let mut index = 0_usize;
    while index < lines.len() {
        let Some((path, frames)) = video_label_fields(lines[index]) else {
            index = index.saturating_add(1);
            continue;
        };
        let frames_end = index.saturating_add(1).saturating_add(frames);
        if frames_end > lines.len()
            || !lines[index.saturating_add(1)..frames_end]
                .iter()
                .all(|line| is_photo_marker(line))
        {
            index = index.saturating_add(1);
            continue;
        }
        let end = if lines.get(frames_end) == Some(&AUDIO_OMITTED_MARKER) {
            frames_end.saturating_add(1)
        } else {
            frames_end
        };
        groups.push(SavedVideoGroup {
            start: index,
            end,
            path: path.to_owned(),
            frames,
        });
        index = end;
    }
    groups
}

/// Count standalone photo markers, excluding every frame owned by a video group.
#[must_use]
pub fn photo_marker_count(text: &str) -> usize {
    let groups = saved_video_groups(text);
    let owned = groups
        .iter()
        .flat_map(|group| group.start..group.end)
        .collect::<BTreeSet<_>>();
    text.lines()
        .enumerate()
        .filter(|(index, line)| !owned.contains(index) && is_photo_marker(line))
        .count()
}

/// Whether one line is a standalone photo marker.
#[must_use]
pub fn is_photo_marker(line: &str) -> bool {
    line == "[screenshot]"
        || line
            .strip_prefix("[screenshot detail=")
            .and_then(|rest| rest.strip_suffix(']'))
            .is_some_and(|detail| matches!(detail, "low" | "high" | "auto"))
}

/// Parse the provider detail hint carried by a standalone photo marker.
fn photo_marker_detail(line: &str) -> Option<String> {
    line.strip_prefix("[screenshot detail=")
        .and_then(|rest| rest.strip_suffix(']'))
        .filter(|detail| matches!(*detail, "low" | "high" | "auto"))
        .map(str::to_owned)
}

fn replace_line_block(content: &str, block: &str, replacement: &str) -> Option<String> {
    if block.is_empty() {
        return None;
    }
    if content == block {
        return Some(replacement.to_owned());
    }
    if let Some(rest) = content
        .strip_prefix(block)
        .and_then(|rest| rest.strip_prefix('\n'))
    {
        return Some(join_replacement(replacement, rest));
    }
    if let Some(prefix) = content
        .strip_suffix(block)
        .and_then(|prefix| prefix.strip_suffix('\n'))
    {
        return Some(join_prefix(prefix, replacement));
    }
    let needle = format!("\n{block}\n");
    if let Some(index) = content.find(&needle) {
        let mut replaced = String::with_capacity(content.len().saturating_add(replacement.len()));
        replaced.push_str(&content[..index]);
        replaced.push('\n');
        replaced.push_str(replacement);
        replaced.push('\n');
        replaced.push_str(&content[index.saturating_add(needle.len())..]);
        return Some(replaced);
    }
    None
}

fn join_replacement(replacement: &str, rest: &str) -> String {
    if replacement.is_empty() {
        rest.to_owned()
    } else {
        format!("{replacement}\n{rest}")
    }
}

fn join_prefix(prefix: &str, replacement: &str) -> String {
    if replacement.is_empty() {
        prefix.to_owned()
    } else {
        format!("{prefix}\n{replacement}")
    }
}

fn label_path_matches(label: &str, actual: &Path) -> bool {
    label == actual.to_string_lossy().as_ref() || label == safe_basename(actual).as_str()
}

/// Return the model-safe basename of `path`.
///
/// Only the final component is retained. Control and bidirectional formatting
/// characters are replaced, and the result is bounded so a malicious filename
/// cannot smuggle a path or format the note.
#[must_use]
pub fn safe_basename(path: &Path) -> String {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return "attachment".to_owned();
    };
    let mut safe = String::with_capacity(name.len().min(128));
    for character in name.chars().take(128) {
        let allowed = !character.is_control()
            && !matches!(
                character,
                '[' | ']'
                    | '|'
                    | '\u{061c}'
                    | '\u{200e}'
                    | '\u{200f}'
                    | '\u{202a}'..='\u{202e}'
                    | '\u{2066}'..='\u{2069}'
            );
        safe.push(if allowed { character } else { '_' });
    }
    let safe = safe.trim().to_owned();
    if safe.is_empty() || safe == "." || safe == ".." {
        "attachment".to_owned()
    } else {
        safe
    }
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;

    use hermes_core::{AudioInput, Message, VideoInput};

    use super::*;

    const MP4: &[u8] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00";
    const WAV: &[u8] = b"RIFF\x24\x00\x00\x00WAVEfmt ";

    fn session() -> SessionId {
        SessionId("test-session".to_owned())
    }

    const VIDEO_CAP: usize = 10 * 1024 * 1024;

    struct Fixture {
        /// Keeps the temporary directory alive for the fixture's lifetime.
        #[allow(dead_code)]
        directory: Option<tempfile::TempDir>,
        root: PathBuf,
        path: PathBuf,
        digest: String,
    }

    fn fixture_at(root: &Path, name: &str, bytes: &[u8]) -> Fixture {
        let digest = Redactor::sha256_hex(bytes);
        let folder = root.join(&digest);
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join(name);
        fs::write(&path, bytes).unwrap();
        Fixture {
            directory: None,
            root: root.to_path_buf(),
            path,
            digest,
        }
    }

    fn fixture(name: &str, bytes: &[u8]) -> Fixture {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("native-inputs");
        fs::create_dir_all(&root).unwrap();
        let mut fixture = fixture_at(&root, name, bytes);
        fixture.directory = Some(directory);
        fixture
    }

    fn shared_fixture_root() -> (tempfile::TempDir, PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("native-inputs");
        fs::create_dir_all(&root).unwrap();
        (directory, root)
    }

    fn video_input(bytes: &[u8]) -> VideoInput {
        VideoInput::from_bytes("video/mp4", bytes).unwrap()
    }

    fn audio_input(bytes: &[u8]) -> AudioInput {
        AudioInput::from_bytes("audio/wav", bytes).unwrap()
    }

    #[test]
    fn newest_admitted_clip_is_restored_and_older_ones_are_noted() {
        let (_directory, root) = shared_fixture_root();
        let old = fixture_at(&root, "old.mp4", MP4);
        let new_bytes = b"\x00\x00\x00\x18ftypmp42new";
        let new = fixture_at(&root, "new.mp4", new_bytes);
        let mut state = ClipReplayState::new(&old.root);
        let old_clip = RetainedClip::video(&old.path, &old.digest, "video/mp4", 0);
        let new_clip = RetainedClip::video(&new.path, &new.digest, "video/mp4", 0);
        state.retain(&session(), old_clip.clone());
        state.retain(&session(), new_clip.clone());
        state.admit_path(&session(), &old.path);
        state.admit_path(&session(), &new.path);
        let mut messages = vec![
            Message::user(old_clip.saved.clone()),
            Message::user("and now?"),
            Message::user(new_clip.saved.clone()),
        ];
        let outcome = state.replay_newest_clips(
            &session(),
            &mut messages,
            &ReplayRoute::new("custom", "sees-video", "https://api.example.invalid"),
            true,
            true,
            VIDEO_CAP,
        );
        assert_eq!(
            outcome,
            ClipReplayOutcome {
                restored: 1,
                noted: 1
            }
        );
        assert_eq!(messages[2].videos, vec![video_input(new_bytes)]);
        assert_eq!(messages[0].videos, [] as [VideoInput; 0]);
        assert!(messages[0].content.contains("not visible in this request"));
        assert!(
            !messages[0]
                .content
                .contains(&old.path.to_string_lossy().to_string())
        );
        assert!(messages[0].content.contains("old.mp4"));
        assert_eq!(messages[1].content, "and now?");
        assert_eq!(messages[2].content, "");
    }

    #[test]
    fn audio_and_video_are_both_restored_without_reencoding() {
        let (_directory, root) = shared_fixture_root();
        let video = fixture_at(&root, "clip.mp4", MP4);
        let audio = fixture_at(&root, "memo.wav", WAV);
        let mut state = ClipReplayState::new(&video.root);
        let video_clip = RetainedClip::video(&video.path, &video.digest, "video/mp4", 0);
        let audio_clip = RetainedClip::audio(&audio.path, &audio.digest, "audio/wav", "1.2s");
        state.admit_path(&session(), &video.path);
        state.admit_path(&session(), &audio.path);
        state.retain(&session(), video_clip.clone());
        state.retain(&session(), audio_clip.clone());
        let combined = format!(
            "{}\n{}",
            video_clip.saved.as_str(),
            audio_clip.saved.as_str()
        );
        let mut messages = vec![Message::user(combined)];
        let outcome = state.replay_newest_clips(
            &session(),
            &mut messages,
            &ReplayRoute::new("custom", "sees-both", "https://api.example.invalid"),
            true,
            true,
            VIDEO_CAP,
        );
        assert_eq!(outcome.restored, 2);
        assert_eq!(messages[0].videos, vec![video_input(MP4)]);
        assert_eq!(messages[0].audio, vec![audio_input(WAV)]);
        assert_eq!(messages[0].content, "");
    }

    #[test]
    fn a_content_addressed_copy_replays_from_its_admission_alone() {
        let fixture = fixture("admitted.mp4", MP4);
        let mut state = ClipReplayState::new(&fixture.root);
        state.admit_path(&session(), &fixture.path);
        let saved = video_saved_text(&fixture.path, 0);
        let mut messages = vec![Message::user(saved)];
        let outcome = state.replay_newest_clips(
            &session(),
            &mut messages,
            &ReplayRoute::new("custom", "sees-video", "https://api.example.invalid"),
            true,
            true,
            VIDEO_CAP,
        );
        assert_eq!(outcome.restored, 1);
        assert_eq!(messages[0].videos, vec![video_input(MP4)]);
    }

    #[test]
    fn a_content_addressed_audio_copy_replays_from_admission() {
        let fixture = fixture("voice.wav", WAV);
        let mut state = ClipReplayState::new(&fixture.root);
        state.admit_path(&session(), &fixture.path);
        let saved = audio_saved_text(&fixture.path, "1.2s");
        let mut messages = vec![Message::user(saved)];
        let outcome = state.replay_newest_clips(
            &session(),
            &mut messages,
            &ReplayRoute::new("custom", "hears-audio", "https://api.example.invalid"),
            true,
            false,
            VIDEO_CAP,
        );
        assert_eq!(outcome.restored, 1);
        assert_eq!(messages[0].audio, vec![audio_input(WAV)]);
    }

    #[test]
    fn a_typed_label_opens_nothing_without_an_admission_record() {
        let fixture = fixture("private.mp4", MP4);
        let mut state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mp4", 0);
        state.retain(&session(), clip.clone());
        let mut messages = vec![Message::user(clip.saved.clone())];
        let outcome = state.replay_newest_clips(
            &session(),
            &mut messages,
            &ReplayRoute::new("custom", "sees-video", "https://api.example.invalid"),
            true,
            true,
            VIDEO_CAP,
        );
        assert_eq!(outcome.restored, 0);
        assert_eq!(outcome.noted, 1);
        assert_eq!(messages[0].videos, [] as [VideoInput; 0]);
        assert!(messages[0].content.contains("private.mp4"));
        assert!(
            !messages[0]
                .content
                .contains(&fixture.path.to_string_lossy().to_string())
        );
        state.clear_admitted_paths(&session());
        state.admit_path(&session(), fixture.path.with_file_name("other.mp4"));
        let mut forged = vec![Message::user(clip.saved.clone())];
        state.replay_newest_clips(
            &session(),
            &mut forged,
            &ReplayRoute::new("custom", "sees-video", "https://api.example.invalid"),
            true,
            true,
            VIDEO_CAP,
        );
        assert_eq!(forged[0].videos, [] as [VideoInput; 0]);
    }

    #[test]
    fn a_digest_mismatch_refuses_replay_and_names_only_the_basename() {
        let fixture = fixture("changed.mp4", MP4);
        let mut state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, "0".repeat(64), "video/mp4", 0);
        state.admit_path(&session(), &fixture.path);
        state.retain(&session(), clip.clone());
        let mut messages = vec![Message::user(clip.saved.clone())];
        let outcome = state.replay_newest_clips(
            &session(),
            &mut messages,
            &ReplayRoute::new("custom", "sees-video", "https://api.example.invalid"),
            true,
            true,
            VIDEO_CAP,
        );
        assert_eq!(outcome.restored, 0);
        assert_eq!(messages[0].videos, [] as [VideoInput; 0]);
        assert!(messages[0].content.contains("changed.mp4"));
        assert!(
            !messages[0]
                .content
                .contains(&fixture.path.to_string_lossy().to_string())
        );
    }

    #[test]
    fn a_deleted_retained_copy_stops_being_resent() {
        let fixture = fixture("gone.mp4", MP4);
        let mut state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mp4", 0);
        state.admit_path(&session(), &fixture.path);
        state.retain(&session(), clip.clone());
        let mut first = vec![Message::user(clip.saved.clone())];
        assert_eq!(
            state
                .replay_newest_clips(
                    &session(),
                    &mut first,
                    &ReplayRoute::new("custom", "sees-video", "https://api.example.invalid"),
                    true,
                    true,
                    VIDEO_CAP,
                )
                .restored,
            1
        );
        fs::remove_file(&fixture.path).unwrap();
        let mut second = vec![Message::user(clip.saved.clone())];
        let outcome = state.replay_newest_clips(
            &session(),
            &mut second,
            &ReplayRoute::new("custom", "sees-video", "https://api.example.invalid"),
            true,
            true,
            VIDEO_CAP,
        );
        assert_eq!(outcome.restored, 0);
        assert_eq!(outcome.noted, 1);
        assert_eq!(second[0].videos, [] as [VideoInput; 0]);
    }

    #[test]
    fn a_413_from_a_content_addressed_replay_latches_it_out() {
        let fixture = fixture("latched.mp4", MP4);
        let mut state = ClipReplayState::new(&fixture.root);
        state.admit_path(&session(), &fixture.path);
        let route = ReplayRoute::new("custom", "sees-video", "https://api.example.invalid");
        let saved = video_saved_text(&fixture.path, 0);
        let mut first = vec![Message::user(saved.clone())];
        assert_eq!(
            state
                .replay_newest_clips(&session(), &mut first, &route, true, true, VIDEO_CAP)
                .restored,
            1
        );
        assert!(state.recover_replay_too_large(&session(), Some(413), &mut first, &route));
        assert_eq!(first[0].videos, [] as [VideoInput; 0]);
        assert!(first[0].content.contains("latched.mp4"));
        let mut later = vec![Message::user(saved)];
        let outcome =
            state.replay_newest_clips(&session(), &mut later, &route, true, true, VIDEO_CAP);
        assert_eq!(outcome.restored, 0);
        assert_eq!(outcome.noted, 1);
    }

    #[test]
    fn a_413_latches_the_resent_clip_out_for_only_that_route() {
        let fixture = fixture("large.mp4", MP4);
        let mut state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mp4", 0);
        state.admit_path(&session(), &fixture.path);
        state.retain(&session(), clip.clone());
        let route = ReplayRoute::new("custom", "sees-video", "https://api.example.invalid");
        let elsewhere = ReplayRoute::new("custom", "sees-video", "https://other.example.invalid");
        let mut messages = vec![Message::user(clip.saved.clone())];
        state.replay_newest_clips(&session(), &mut messages, &route, true, true, VIDEO_CAP);
        assert_eq!(messages[0].videos.len(), 1);
        assert!(!state.recover_replay_too_large(&session(), Some(400), &mut messages, &route));
        assert!(state.recover_replay_too_large(&session(), Some(413), &mut messages, &route));
        assert_eq!(messages[0].videos, [] as [VideoInput; 0]);
        assert!(messages[0].content.contains("large.mp4"));
        assert!(state.excluded_on_route(&session(), &route, &clip.saved));
        assert!(!state.recover_replay_too_large(&session(), Some(413), &mut messages, &route));
        let mut later = vec![Message::user(clip.saved.clone())];
        let outcome =
            state.replay_newest_clips(&session(), &mut later, &route, true, true, VIDEO_CAP);
        assert_eq!(outcome.restored, 0);
        assert_eq!(outcome.noted, 1);
        let mut other = vec![Message::user(clip.saved.clone())];
        assert_eq!(
            state
                .replay_newest_clips(&session(), &mut other, &elsewhere, true, true, VIDEO_CAP)
                .restored,
            1
        );
    }

    #[test]
    fn a_rebuild_that_failed_once_is_retried_on_the_next_turn() {
        let fixture = fixture("retry.mp4", MP4);
        let mut state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mp4", 0);
        state.admit_path(&session(), &fixture.path);
        state.retain(&session(), clip.clone());
        let route = ReplayRoute::new("custom", "sees-video", "https://api.example.invalid");
        fs::remove_file(&fixture.path).unwrap();
        let mut first = vec![Message::user(clip.saved.clone())];
        assert_eq!(
            state
                .replay_newest_clips(&session(), &mut first, &route, true, true, VIDEO_CAP)
                .restored,
            0
        );
        fs::write(&fixture.path, MP4).unwrap();
        let mut second = vec![Message::user(clip.saved.clone())];
        assert_eq!(
            state
                .replay_newest_clips(&session(), &mut second, &route, true, true, VIDEO_CAP)
                .restored,
            1
        );
    }

    #[test]
    fn video_frame_markers_do_not_count_as_standalone_photos() {
        let fixture = fixture("frames.mp4", MP4);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mp4", 3);
        assert!(clip.saved_matches());
        let saved = clip.saved.clone();
        let text = format!("{saved}\n[image hint]\n[screenshot]");
        assert_eq!(photo_marker_count(&text), 1);
        let groups = saved_video_groups(&text);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].frames, 3);
        assert_eq!(groups[0].path, fixture.path.to_string_lossy().to_string());
        let mut wrong = clip.clone();
        wrong.frames = 2;
        assert!(!wrong.saved_matches());
    }

    #[test]
    fn a_kept_encode_is_bounded_reused_and_removed_with_its_clip() {
        let fixture = fixture("phone.mov", MP4);
        let state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mov", 0);
        let encoded = b"\x00\x00\x00\x18ftypmp42encoded".to_vec();
        let first = state
            .prepare_video_from_retained(&clip, 4_096, |_| Some(encoded.clone()))
            .expect("first encode");
        let second = state
            .prepare_video_from_retained(&clip, 4_096, |_| panic!("cached bytes must be reused"))
            .expect("second encode");
        assert_eq!(first, second);
        let kept = state.kept_encode_path(&clip).unwrap();
        assert_eq!(
            kept,
            fixture
                .root
                .join(format!("{}{KEPT_ENCODE_SUFFIX}", fixture.digest))
        );
        assert_eq!(fs::read(&kept).unwrap(), encoded);
        assert_eq!(
            state.read_kept_encode(&clip, encoded.len()),
            Some(encoded.clone())
        );
        assert!(state.read_kept_encode(&clip, 0).is_none());
        assert!(
            state
                .read_kept_encode(&clip, encoded.len().saturating_sub(1))
                .is_none()
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&kept).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        assert!(
            state
                .store_kept_encode(&clip, &vec![0_u8; 5_000], 4_096)
                .is_err()
        );
        assert!(state.store_kept_encode(&clip, b"", 4_096).is_err());
        state.remove_retained_clip(&clip).unwrap();
        assert!(!fixture.path.exists());
        assert!(!fixture.path.parent().unwrap().exists());
        assert!(!kept.exists());
    }

    #[test]
    fn a_real_attachment_named_like_the_encode_is_never_overwritten_or_removed() {
        let fixture = fixture(KEPT_ENCODE_NAME, MP4);
        let state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mov", 0);
        let kept = state
            .kept_encode_path(&clip)
            .expect("the digest directory makes the sibling encode addressable");
        assert_eq!(
            kept,
            fixture
                .root
                .join(format!("{}{KEPT_ENCODE_SUFFIX}", fixture.digest))
        );
        assert_eq!(fixture.digest, Redactor::sha256_hex(MP4));
        let encoded = b"\x00\x00\x00\x18ftypmp42encoded".to_vec();
        let first = state
            .prepare_video_from_retained(&clip, 4_096, |_| Some(encoded.clone()))
            .expect("first encode");
        assert_eq!(fs::read(&fixture.path).unwrap(), MP4);
        assert_eq!(fs::read(&kept).unwrap(), encoded);
        let second = state
            .prepare_video_from_retained(&clip, 4_096, |_| panic!("cached bytes must be reused"))
            .expect("second encode");
        assert_eq!(first, second);
        state.remove_retained_clip(&clip).unwrap();
        assert!(!fixture.path.exists());
        assert!(!kept.exists());
    }

    #[test]
    fn aliases_of_one_digest_keep_the_shared_encode_until_the_last_is_removed() {
        let bytes = b"one digest shared by two retained names";
        let first = fixture("phone.mov", bytes);
        let folder = first.path.parent().unwrap().to_path_buf();
        let second_path = folder.join("phone-2.mov");
        fs::write(&second_path, bytes).unwrap();
        let state = ClipReplayState::new(&first.root);
        let first_clip = RetainedClip::video(&first.path, &first.digest, "video/mov", 0);
        let second_clip = RetainedClip::video(&second_path, &first.digest, "video/mov", 0);
        let kept = state.kept_encode_path(&first_clip).unwrap();
        state
            .store_kept_encode(&first_clip, b"shared encode", 4_096)
            .unwrap();

        state.remove_retained_clip(&first_clip).unwrap();
        assert!(!first.path.exists());
        assert!(second_path.exists());
        assert!(folder.exists());
        assert!(kept.exists());

        state.remove_retained_clip(&second_clip).unwrap();
        assert!(!second_path.exists());
        assert!(!folder.exists());
        assert!(!kept.exists());
    }

    #[test]
    fn a_still_occupied_digest_directory_keeps_the_sibling_without_error() {
        let fixture = fixture("phone.mov", MP4);
        let folder = fixture.path.parent().unwrap().to_path_buf();
        fs::write(folder.join("second.mov"), b"another retained name").unwrap();
        let state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mov", 0);
        let kept = state.kept_encode_path(&clip).unwrap();
        fs::write(&kept, b"cached encode").unwrap();

        // A directory that another retained name still occupies is reported
        // by its own error kind and tolerated: the removal finishes cleanly
        // and the shared sibling encode stays.
        state.remove_retained_clip(&clip).unwrap();
        assert!(!fixture.path.exists());
        assert!(folder.join("second.mov").exists());
        assert!(folder.exists());
        assert!(kept.exists());
    }

    #[test]
    fn a_legacy_encode_inside_the_digest_folder_goes_only_when_it_is_not_the_digest() {
        let fixture = fixture("phone.mov", MP4);
        let folder = fixture.path.parent().unwrap().to_path_buf();
        let legacy = folder.join(KEPT_ENCODE_NAME);
        fs::write(&legacy, b"legacy encode").unwrap();
        let state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mov", 0);
        let kept = state.kept_encode_path(&clip).unwrap();
        fs::write(&kept, b"cached encode").unwrap();

        state.remove_retained_clip(&clip).unwrap();
        assert!(!legacy.exists());
        assert!(!folder.exists());
        assert!(!kept.exists());
    }

    #[test]
    fn capture_cleans_only_mismatched_legacy_encodes_in_its_digest_folder() {
        let (_directory, root) = shared_fixture_root();
        let legacy_bytes: &[u8] = b"\x00\x00\x00\x18ftypmp42legacy-folder";
        let legacy = fixture_at(&root, "clip.mp4", legacy_bytes);
        let legacy_encode = legacy.path.parent().unwrap().join(KEPT_ENCODE_NAME);
        fs::write(&legacy_encode, b"legacy encode").unwrap();
        let real_bytes: &[u8] = b"\x00\x00\x00\x18ftypmp42real-folder";
        let real = fixture_at(&root, "clip.mp4", real_bytes);
        let real_named = real.path.parent().unwrap().join(KEPT_ENCODE_NAME);
        fs::write(&real_named, real_bytes).unwrap();
        let mut state = ClipReplayState::new(&root);

        state
            .retain_native_video(&session(), &video_input(legacy_bytes), 0)
            .expect("capture beside a legacy encode");
        assert!(!legacy_encode.exists());
        assert!(legacy.path.exists());

        state
            .retain_native_video(&session(), &video_input(real_bytes), 0)
            .expect("capture beside a real sent attachment");
        assert_eq!(fs::read(&real_named).unwrap(), real_bytes);
        assert!(real.path.exists());
    }

    #[test]
    fn capture_takes_and_releases_the_cross_process_media_lock() {
        let (_directory, root) = shared_fixture_root();
        let mut state = ClipReplayState::new(&root);
        let clip = state
            .retain_native_video(&session(), &video_input(MP4), 0)
            .expect("capture under the media lock");
        let lock_path = root.join(MEDIA_LOCK_NAME);
        assert!(
            fs::symlink_metadata(&lock_path).is_ok_and(|meta| meta.is_file()),
            "capture must create the advisory lock file inside the root"
        );

        // The lock is opened read-write without truncation, so bytes parked
        // in the lock file by an earlier critical section survive later ones.
        fs::write(&lock_path, b"lock sentinel").unwrap();
        state
            .retain_native_video(&session(), &video_input(MP4), 0)
            .expect("repeated capture under the media lock");
        state.remove_retained_clip(&clip).unwrap();
        assert_eq!(
            fs::read(&lock_path).unwrap(),
            b"lock sentinel".to_vec(),
            "critical sections must never truncate the lock file"
        );
        assert_eq!(state.sweep_orphan_kept_encodes().unwrap(), 0);
    }

    #[test]
    fn a_registered_clip_removed_on_disk_is_republished_by_a_repeated_capture() {
        let (_directory, root) = shared_fixture_root();
        let mut state = ClipReplayState::new(&root);
        let clip = state
            .retain_native_video(&session(), &video_input(MP4), 0)
            .expect("first capture");
        assert!(clip.path.exists());

        // Another actor removes the file after it was registered but before a
        // later capture. The stale registration must not make the capture
        // report success while no bytes remain on disk.
        fs::remove_file(&clip.path).unwrap();
        assert!(!clip.path.exists());

        let again = state
            .retain_native_video(&session(), &video_input(MP4), 0)
            .expect("repeated capture must re-publish the removed file");
        assert_eq!(again.path, clip.path);
        assert!(again.path.exists());
        assert_eq!(fs::read(&again.path).unwrap(), MP4);

        // The same holds when the whole digest directory vanished, not just
        // the retained file.
        fs::remove_dir_all(clip.path.parent().unwrap()).unwrap();
        assert!(!clip.path.exists());
        state
            .retain_native_video(&session(), &video_input(MP4), 0)
            .expect("repeated capture must re-publish a removed digest directory");
        assert!(clip.path.exists());
        assert_eq!(fs::read(&clip.path).unwrap(), MP4);
    }

    #[cfg(unix)]
    #[test]
    fn a_repeated_capture_refuses_a_digest_directory_swapped_for_a_symlink() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("native-inputs");
        fs::create_dir_all(&root).unwrap();
        let mut state = ClipReplayState::new(&root);
        let clip = state
            .retain_native_video(&session(), &video_input(MP4), 0)
            .expect("first capture");
        let digest_dir = clip.path.parent().unwrap().to_path_buf();
        let file_name = clip.path.file_name().unwrap().to_owned();

        let decoy = directory.path().join("decoy");
        fs::create_dir_all(&decoy).unwrap();
        fs::write(decoy.join(&file_name), MP4).unwrap();
        fs::remove_dir_all(&digest_dir).unwrap();
        symlink(&decoy, &digest_dir).unwrap();

        let error = state
            .retain_native_video(&session(), &video_input(MP4), 0)
            .expect_err("a repeated capture must refuse a symlinked digest directory");
        assert!(matches!(error, HermesError::Security(_)));
        assert_eq!(fs::read(decoy.join(&file_name)).unwrap(), MP4);
    }

    #[cfg(unix)]
    #[test]
    fn a_symbolic_media_lock_entry_is_refused() {
        use std::os::unix::fs::symlink;

        let (directory, root) = shared_fixture_root();
        let outside = directory.path().join("outside.lock");
        fs::write(&outside, b"outside lock").unwrap();
        symlink(&outside, root.join(MEDIA_LOCK_NAME)).unwrap();
        let mut state = ClipReplayState::new(&root);

        let error = state
            .retain_native_video(&session(), &video_input(MP4), 0)
            .expect_err("a symbolic lock entry must be refused");
        assert!(matches!(error, HermesError::Security(_)));
        assert!(state.sweep_orphan_kept_encodes().is_err());

        let mut names = fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(names, vec![MEDIA_LOCK_NAME.to_owned()]);
        assert_eq!(fs::read(&outside).unwrap(), b"outside lock".to_vec());
    }

    #[cfg(unix)]
    #[test]
    fn a_repeated_capture_refuses_a_root_replaced_by_a_symlink() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("native-inputs");
        fs::create_dir_all(&root).unwrap();
        let mut state = ClipReplayState::new(&root);
        let clip = state
            .retain_native_video(&session(), &video_input(MP4), 0)
            .expect("first capture under the plain root");

        // Move the real tree away and park the same digest directory under a
        // decoy, then replace the configured root with a symlink to that
        // decoy, so the repeated capture would still find its file present
        // through the link if the plain-root refusal were skipped.
        fs::rename(&root, directory.path().join("stashed")).unwrap();
        let decoy = directory.path().join("decoy");
        fs::create_dir_all(&decoy).unwrap();
        fs::rename(
            directory.path().join("stashed").join(&clip.sha256),
            decoy.join(&clip.sha256),
        )
        .unwrap();
        symlink(&decoy, &root).unwrap();

        let error = state
            .retain_native_video(&session(), &video_input(MP4), 0)
            .expect_err("a repeated capture must refuse a swapped root");
        assert!(matches!(error, HermesError::Security(_)));
        assert!(decoy.join(&clip.sha256).join("clip.mp4").exists());
    }

    #[test]
    fn a_real_sent_named_attachment_survives_cleanup_when_its_digest_matches() {
        let fixture = fixture("clip.mp4", MP4);
        let folder = fixture.path.parent().unwrap().to_path_buf();
        let named = folder.join(KEPT_ENCODE_NAME);
        fs::write(&named, MP4).unwrap();
        let state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mov", 0);
        let named_clip = RetainedClip::video(&named, &fixture.digest, "video/mov", 0);
        let kept = state.kept_encode_path(&clip).unwrap();
        assert_eq!(state.kept_encode_path(&named_clip), Some(kept.clone()));
        fs::write(&kept, b"cached encode").unwrap();

        state.remove_retained_clip(&clip).unwrap();
        assert!(!fixture.path.exists());
        assert_eq!(fs::read(&named).unwrap(), MP4);
        assert!(folder.exists());
        assert!(kept.exists());

        state.remove_retained_clip(&named_clip).unwrap();
        assert!(!named.exists());
        assert!(!folder.exists());
        assert!(!kept.exists());
    }

    #[test]
    fn the_orphan_encode_sweep_removes_only_siblings_without_a_digest_directory() {
        let fixture = fixture("clip.mp4", MP4);
        let state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mov", 0);
        let kept = state.kept_encode_path(&clip).unwrap();
        fs::write(&kept, b"cached encode").unwrap();
        let real_named = fixture.path.parent().unwrap().join(KEPT_ENCODE_NAME);
        fs::write(&real_named, MP4).unwrap();
        let other = fixture_at(&fixture.root, "clip.mp4", b"another digest");
        let legacy = other.path.parent().unwrap().join(KEPT_ENCODE_NAME);
        fs::write(&legacy, b"legacy encode").unwrap();
        let orphan = fixture
            .root
            .join(format!("{}{KEPT_ENCODE_SUFFIX}", "b".repeat(64)));
        fs::write(&orphan, b"orphan encode").unwrap();
        let not_a_digest = fixture
            .root
            .join(format!("not-a-digest{KEPT_ENCODE_SUFFIX}"));
        fs::write(&not_a_digest, b"not ours").unwrap();
        let nested_suffix =
            fixture
                .root
                .join(format!("{}{}.tmp", "c".repeat(64), KEPT_ENCODE_SUFFIX));
        fs::write(&nested_suffix, b"not ours either").unwrap();

        assert_eq!(state.sweep_orphan_kept_encodes().unwrap(), 1);
        assert!(kept.exists());
        assert!(real_named.exists());
        assert!(!legacy.exists());
        assert!(!orphan.exists());
        assert!(not_a_digest.exists());
        assert!(nested_suffix.exists());
    }

    #[test]
    fn the_orphan_sweep_keeps_a_sibling_whose_digest_entry_is_not_a_directory() {
        let (_directory, root) = shared_fixture_root();
        let state = ClipReplayState::new(&root);
        let digest = "d".repeat(64);
        let digest_entry = root.join(&digest);
        let sibling = root.join(format!("{digest}{KEPT_ENCODE_SUFFIX}"));
        fs::write(&digest_entry, b"not a directory").unwrap();
        fs::write(&sibling, b"orphan encode").unwrap();

        // A digest entry that is present but not a directory preserves the
        // sibling; only its positive absence lets the sibling go.
        assert_eq!(state.sweep_orphan_kept_encodes().unwrap(), 0);
        assert!(sibling.exists());

        fs::remove_file(&digest_entry).unwrap();
        assert_eq!(state.sweep_orphan_kept_encodes().unwrap(), 1);
        assert!(!sibling.exists());
    }

    #[cfg(unix)]
    #[test]
    fn the_orphan_sweep_keeps_a_sibling_whose_digest_entry_is_a_symlink() {
        use std::os::unix::fs::symlink;

        let (directory, root) = shared_fixture_root();
        let state = ClipReplayState::new(&root);
        let digest = "e".repeat(64);
        let outside = directory.path().join("elsewhere");
        fs::create_dir_all(&outside).unwrap();
        symlink(&outside, root.join(&digest)).unwrap();
        let sibling = root.join(format!("{digest}{KEPT_ENCODE_SUFFIX}"));
        fs::write(&sibling, b"orphan encode").unwrap();

        assert_eq!(state.sweep_orphan_kept_encodes().unwrap(), 0);
        assert!(sibling.exists());
    }

    #[test]
    fn a_media_lock_file_never_interferes_with_sweeps_or_cleanup() {
        let fixture = fixture("clip.mp4", MP4);
        let state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mov", 0);
        let kept = state.kept_encode_path(&clip).unwrap();
        fs::write(&kept, b"cached encode").unwrap();
        fs::write(fixture.root.join(MEDIA_LOCK_NAME), b"lock sentinel").unwrap();
        let orphan = fixture
            .root
            .join(format!("{}{KEPT_ENCODE_SUFFIX}", "b".repeat(64)));
        fs::write(&orphan, b"orphan encode").unwrap();

        // The lock file is neither a digest directory nor a `.sent.mp4`
        // sibling, so the sweep ignores it, still removes real orphans, and
        // keeps the encode whose digest directory exists.
        assert_eq!(state.sweep_orphan_kept_encodes().unwrap(), 1);
        assert!(!orphan.exists());
        assert!(kept.exists());
        assert_eq!(
            fs::read(fixture.root.join(MEDIA_LOCK_NAME)).unwrap(),
            b"lock sentinel".to_vec()
        );

        // Cleanup still empties and removes the digest directory beside the
        // lock file, and the lock file itself is never removed.
        state.remove_retained_clip(&clip).unwrap();
        assert!(!fixture.path.exists());
        assert!(!fixture.path.parent().unwrap().exists());
        assert!(!kept.exists());
        assert_eq!(
            fs::read(fixture.root.join(MEDIA_LOCK_NAME)).unwrap(),
            b"lock sentinel".to_vec()
        );
    }

    #[test]
    fn a_cached_encode_is_never_published_without_its_digest_directory() {
        let fixture = fixture("clip.mp4", MP4);
        fs::remove_file(&fixture.path).unwrap();
        fs::remove_dir(fixture.path.parent().unwrap()).unwrap();
        let state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mov", 0);
        let sibling = fixture
            .root
            .join(format!("{}{KEPT_ENCODE_SUFFIX}", fixture.digest));
        assert!(state.kept_encode_path(&clip).is_none());
        assert!(
            state
                .store_kept_encode(&clip, b"cached encode", 4_096)
                .is_err()
        );
        assert!(!sibling.exists());
    }

    #[cfg(unix)]
    #[test]
    fn cached_and_legacy_encodes_never_follow_symbolic_links() {
        use std::os::unix::fs::symlink;

        let fixture = fixture("clip.mp4", MP4);
        let folder = fixture.path.parent().unwrap().to_path_buf();
        let outside = fixture.root.parent().unwrap().join("outside-encode.mp4");
        fs::write(&outside, b"outside bytes").unwrap();
        let legacy = folder.join(KEPT_ENCODE_NAME);
        symlink(&outside, &legacy).unwrap();
        let state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mov", 0);

        let sibling = fixture
            .root
            .join(format!("{}{KEPT_ENCODE_SUFFIX}", fixture.digest));
        symlink(&outside, &sibling).unwrap();
        assert_eq!(state.read_kept_encode(&clip, 4_096), None);
        assert!(
            state
                .store_kept_encode(&clip, b"cached encode", 4_096)
                .is_err()
        );
        assert_eq!(state.sweep_orphan_kept_encodes().unwrap(), 0);
        assert_eq!(fs::read(&outside).unwrap(), b"outside bytes");
        assert!(sibling.symlink_metadata().unwrap().file_type().is_symlink());

        state.remove_retained_clip(&clip).unwrap();
        assert!(!fixture.path.exists());
        assert_eq!(fs::read(&outside).unwrap(), b"outside bytes");
        assert!(legacy.symlink_metadata().unwrap().file_type().is_symlink());
        assert!(sibling.symlink_metadata().unwrap().file_type().is_symlink());
    }

    #[test]
    fn a_hostile_basename_cannot_break_or_format_a_note() {
        let name = "evil\u{202e}.mp4]|\nsecond";
        let safe = safe_basename(Path::new("/tmp").join(name).as_path());
        assert!(!safe.contains(']'));
        assert!(!safe.contains('|'));
        assert!(!safe.contains('\u{202e}'));
        assert!(!safe.contains('\n'));
        assert!(safe.ends_with(".mp4___second"));
    }

    #[test]
    fn a_forged_saved_label_does_not_rebuild_a_different_path() {
        let fixture = fixture("real.mp4", MP4);
        let mut state = ClipReplayState::new(&fixture.root);
        let mut clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mp4", 0);
        state.admit_path(&session(), &fixture.path);
        clip.saved = video_saved_text(Path::new("/tmp/forged.mp4"), 0);
        state.retain(&session(), clip.clone());
        let mut messages = vec![Message::user(clip.saved.clone())];
        let outcome = state.replay_newest_clips(
            &session(),
            &mut messages,
            &ReplayRoute::new("custom", "sees-video", "https://api.example.invalid"),
            true,
            true,
            VIDEO_CAP,
        );
        assert_eq!(outcome.restored, 0);
        assert_eq!(outcome.noted, 1);
        assert_eq!(messages[0].videos, [] as [VideoInput; 0]);
    }

    #[test]
    fn session_admissions_parts_and_latches_never_cross_sessions() {
        let (_directory, root) = shared_fixture_root();
        let fixture = fixture_at(&root, "private.mp4", MP4);
        let mut state = ClipReplayState::new(&root);
        let session_a = SessionId("session-a".to_owned());
        let session_b = SessionId("session-b".to_owned());
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mp4", 0);
        state.admit_path(&session_a, &fixture.path);
        state.retain(&session_a, clip.clone());
        let route = ReplayRoute::new("custom", "sees-video", "https://api.example.invalid");

        let mut from_a = vec![Message::user(clip.saved.clone())];
        assert_eq!(
            state
                .replay_newest_clips(&session_a, &mut from_a, &route, true, true, VIDEO_CAP)
                .restored,
            1
        );
        assert!(state.rebuilt_parts(&session_b).is_none());

        let mut from_b = vec![Message::user(clip.saved.clone())];
        let outcome =
            state.replay_newest_clips(&session_b, &mut from_b, &route, true, true, VIDEO_CAP);
        assert_eq!(outcome.restored, 0);
        assert_eq!(outcome.noted, 1);
        assert_eq!(from_b[0].videos, Vec::new());
        assert!(from_b[0].content.contains("not visible in this request"));
        assert_eq!(state.retained(&session_b), []);

        assert!(state.recover_replay_too_large(&session_a, Some(413), &mut from_a, &route));
        assert!(state.excluded_on_route(&session_a, &route, &clip.saved));
        assert!(!state.excluded_on_route(&session_b, &route, &clip.saved));
        assert_eq!(state.exclusion_count(&session_b), 0);
    }

    #[test]
    fn retaining_replaced_bytes_evicts_the_cached_part() {
        let fixture = fixture("replaced.mp4", MP4);
        let mut state = ClipReplayState::new(&fixture.root);
        let route = ReplayRoute::new("custom", "sees-video", "https://api.example.invalid");
        let old_clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mp4", 0);
        state.admit_path(&session(), &fixture.path);
        state.retain(&session(), old_clip.clone());
        let mut first = vec![Message::user(old_clip.saved.clone())];
        assert_eq!(
            state
                .replay_newest_clips(&session(), &mut first, &route, true, true, VIDEO_CAP)
                .restored,
            1
        );
        assert_eq!(first[0].videos, vec![video_input(MP4)]);

        let replacement = b"\x00\x00\x00\x18ftypmp42replacement";
        fs::write(&fixture.path, replacement).unwrap();
        let new_clip = RetainedClip::video(
            &fixture.path,
            Redactor::sha256_hex(replacement),
            "video/mp4",
            0,
        );
        assert_eq!(new_clip.saved, old_clip.saved);
        state.retain(&session(), new_clip.clone());
        let mut second = vec![Message::user(new_clip.saved.clone())];
        assert_eq!(
            state
                .replay_newest_clips(&session(), &mut second, &route, true, true, VIDEO_CAP)
                .restored,
            1
        );
        assert_eq!(second[0].videos, vec![video_input(replacement)]);
    }

    #[test]
    fn inbound_media_ingestion_writes_an_admitted_content_addressed_clip() {
        let (_directory, root) = shared_fixture_root();
        let mut state = ClipReplayState::new(&root);
        let session_id = SessionId("ingest-turn".to_owned());
        let clip = state
            .retain_native_video(&session_id, &video_input(MP4), 0)
            .expect("ingest");
        assert!(clip.path.starts_with(&root));
        assert_eq!(fs::read(&clip.path).unwrap(), MP4.to_vec());
        assert_eq!(state.retained(&session_id), std::slice::from_ref(&clip));
        assert_eq!(
            state.retained_by_digest(&session_id, ClipKind::Video, &clip.sha256),
            Some(&clip)
        );
        let route = ReplayRoute::new("custom", "sees-video", "https://api.example.invalid");
        let mut messages = vec![Message::user(clip.saved.clone())];
        assert_eq!(
            state
                .replay_newest_clips(&session_id, &mut messages, &route, true, true, VIDEO_CAP)
                .restored,
            1
        );
        assert_eq!(messages[0].videos, vec![video_input(MP4)]);
        assert_eq!(state.retained(&SessionId("other-turn".to_owned())), []);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_retained_media_root_still_replays_and_refuses_escapes() {
        use std::os::unix::fs::symlink;

        // Reproduces macOS `/var` -> `/private/var` on any Unix: the
        // retained-media root is a real directory reached through a
        // symlinked ancestor, while the policy anchors at the canonicalized
        // path.
        let directory = tempfile::tempdir().unwrap();
        let real_parent = directory.path().join("real-parent");
        let real_root = real_parent.join("native-inputs");
        fs::create_dir_all(&real_root).unwrap();
        let alias_parent = directory.path().join("alias-parent");
        symlink(&real_parent, &alias_parent).unwrap();
        let alias_root = alias_parent.join("native-inputs");
        let fixture = fixture_at(&alias_root, "clip.mp4", MP4);
        let mut state = ClipReplayState::new(&alias_root);
        let clip = RetainedClip::video(&fixture.path, &fixture.digest, "video/mp4", 0);
        state.admit_path(&session(), &fixture.path);
        state.retain(&session(), clip.clone());

        let route = ReplayRoute::new("custom", "sees-video", "https://api.example.invalid");
        let mut messages = vec![Message::user(clip.saved.clone())];
        assert_eq!(
            state
                .replay_newest_clips(&session(), &mut messages, &route, true, true, VIDEO_CAP)
                .restored,
            1
        );
        assert_eq!(messages[0].videos, vec![video_input(MP4)]);

        let encoded = b"\x00\x00\x00\x18ftypmp42encoded".to_vec();
        let kept = state
            .store_kept_encode(&clip, &encoded, 4_096)
            .expect("kept encode under the aliased root");
        assert_eq!(
            kept,
            alias_root.join(format!("{}{KEPT_ENCODE_SUFFIX}", fixture.digest))
        );
        assert_eq!(state.read_kept_encode(&clip, 4_096), Some(encoded.clone()));
        assert_eq!(state.sweep_orphan_kept_encodes().unwrap(), 0);
        assert!(kept.exists());

        // A symlink inside the root is still refused by the policy walk, and
        // an absolute path outside both root spellings is still an escape.
        let outside = directory.path().join("outside.mp4");
        fs::write(&outside, MP4).unwrap();
        symlink(&outside, real_root.join("escape.mp4")).unwrap();
        let through_alias = RetainedClip::video(
            alias_root.join("escape.mp4"),
            &fixture.digest,
            "video/mp4",
            0,
        );
        assert!(state.read_verified_bytes(&through_alias).is_err());
        let outside_clip = RetainedClip::video(&outside, &fixture.digest, "video/mp4", 0);
        assert!(state.read_verified_bytes(&outside_clip).is_err());

        // A leaf symlink at the root itself is refused everywhere, even when
        // it names the very same directory the symlinked ancestor reaches.
        let leaf_link = directory.path().join("leaf-link");
        symlink(&real_root, &leaf_link).unwrap();
        let leaf_state = ClipReplayState::new(&leaf_link);
        let leaf_clip = RetainedClip::video(
            real_root.join(&fixture.digest).join("clip.mp4"),
            &fixture.digest,
            "video/mp4",
            0,
        );
        assert!(
            leaf_state
                .store_kept_encode(&leaf_clip, &encoded, 4_096)
                .is_err()
        );
        assert!(leaf_state.read_verified_bytes(&leaf_clip).is_err());
        assert_eq!(leaf_state.read_kept_encode(&leaf_clip, 4_096), None);
        assert!(leaf_state.sweep_orphan_kept_encodes().is_err());
        assert!(leaf_state.remove_retained_clip(&leaf_clip).is_err());
        assert!(fixture.path.exists());

        state.remove_retained_clip(&clip).unwrap();
        assert!(!fixture.path.exists());
        assert!(!kept.exists());
    }

    fn registered_audio_state(fixture: &Fixture) -> (ClipReplayState, RetainedClip) {
        let mut state = ClipReplayState::new(&fixture.root);
        let clip = RetainedClip::audio(&fixture.path, &fixture.digest, "audio/wav", "1.2s");
        state.admit_path(&session(), &fixture.path);
        state.retain(&session(), clip.clone());
        (state, clip)
    }

    fn replay_saved(state: &mut ClipReplayState, saved: &str) -> ClipReplayOutcome {
        let mut messages = vec![Message::user(saved)];
        state.replay_newest_clips(
            &session(),
            &mut messages,
            &ReplayRoute::new("custom", "media-reuse", "https://api.example.invalid"),
            true,
            true,
            VIDEO_CAP,
        )
    }

    #[cfg(unix)]
    #[derive(Clone, Copy)]
    enum Tamper {
        Overwrite,
        Utime,
        Delete,
        Symlink,
        Replace,
    }

    #[cfg(unix)]
    fn tamper_retained_file(fixture: &Fixture, tamper: Tamper) {
        let mut changed = WAV.to_vec();
        changed[0] ^= 1;
        match tamper {
            Tamper::Overwrite => {
                changed.push(0);
                fs::write(&fixture.path, changed).unwrap();
            }
            Tamper::Utime => {
                let modified = fs::metadata(&fixture.path).unwrap().modified().unwrap();
                // Advance past one coarse kernel timestamp tick (up to 10 ms on HZ=100)
                // because the test fast-forwards `clock_offset_ns` rather than sleeping 2 s.
                std::thread::sleep(std::time::Duration::from_millis(25));
                fs::write(&fixture.path, changed).unwrap();
                std::fs::File::options()
                    .write(true)
                    .open(&fixture.path)
                    .unwrap()
                    .set_modified(modified)
                    .unwrap();
            }
            Tamper::Delete => fs::remove_file(&fixture.path).unwrap(),
            Tamper::Symlink => {
                let moved = fixture.path.with_file_name("moved.wav");
                fs::rename(&fixture.path, &moved).unwrap();
                std::os::unix::fs::symlink(moved, &fixture.path).unwrap();
            }
            Tamper::Replace => {
                let replacement = fixture.path.with_file_name("replacement.wav");
                fs::write(&replacement, changed).unwrap();
                fs::rename(replacement, &fixture.path).unwrap();
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn settled_retained_clip_is_read_and_hashed_once_across_requests() {
        let fixture = fixture("settled.wav", WAV);
        let (mut state, clip) = registered_audio_state(&fixture);
        state
            .test_probe
            .clock_offset_ns
            .store(3_000_000_000, Ordering::Relaxed);

        assert_eq!(replay_saved(&mut state, &clip.saved).restored, 1);
        assert_eq!(replay_saved(&mut state, &clip.saved).restored, 1);

        assert_eq!(state.test_probe.verified_reads.load(Ordering::Relaxed), 1);
        assert_eq!(
            state.session(&session()).unwrap().part_states.len(),
            1,
            "the verified settled state must authorize the second replay"
        );
    }

    #[cfg(unix)]
    #[test]
    fn young_unsettled_retained_clip_is_not_stat_cached() {
        let fixture = fixture("young.wav", WAV);
        let (mut state, clip) = registered_audio_state(&fixture);
        state
            .test_probe
            .clock_offset_ns
            .store(-1_000_000_000, Ordering::Relaxed);

        assert_eq!(replay_saved(&mut state, &clip.saved).restored, 1);
        assert_eq!(replay_saved(&mut state, &clip.saved).restored, 1);

        assert_eq!(state.test_probe.verified_reads.load(Ordering::Relaxed), 2);
        assert!(state.session(&session()).unwrap().part_states.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn changed_settled_file_invalidates_cache_on_overwrite_utime_delete_symlink_and_replace() {
        for tamper in [
            Tamper::Overwrite,
            Tamper::Utime,
            Tamper::Delete,
            Tamper::Symlink,
            Tamper::Replace,
        ] {
            let fixture = fixture("tampered.wav", WAV);
            let (mut state, clip) = registered_audio_state(&fixture);
            state
                .test_probe
                .clock_offset_ns
                .store(3_000_000_000, Ordering::Relaxed);
            assert_eq!(replay_saved(&mut state, &clip.saved).restored, 1);
            tamper_retained_file(&fixture, tamper);

            let outcome = replay_saved(&mut state, &clip.saved);

            assert_eq!(outcome.restored, 0);
            assert_eq!(outcome.noted, 1);
            assert_eq!(state.test_probe.verified_reads.load(Ordering::Relaxed), 2);
            let held = state.session(&session()).unwrap();
            assert!(!held.parts.contains_key(&clip.saved));
            assert!(!held.part_states.contains_key(&clip.saved));
        }
    }

    #[test]
    fn replay_skips_line_scanning_for_chats_without_saved_clip_markers() {
        let mut state = ClipReplayState::default();
        let mut plain = vec![Message::user("first line\nsecond line")];
        state.replay_newest_clips(
            &session(),
            &mut plain,
            &ReplayRoute::new("custom", "media-reuse", "https://api.example.invalid"),
            true,
            true,
            VIDEO_CAP,
        );
        assert_eq!(state.test_probe.saved_clip_scans.load(Ordering::Relaxed), 0);

        let marked = [
            (
                video_saved_text(Path::new("/unadmitted.mp4"), 0),
                false,
                true,
            ),
            (
                audio_saved_text(Path::new("/unadmitted.wav"), "1.0s"),
                true,
                false,
            ),
        ];
        for (index, (saved, takes_audio, takes_video)) in marked.into_iter().enumerate() {
            let mut messages = vec![Message::user(saved)];
            state.replay_newest_clips(
                &session(),
                &mut messages,
                &ReplayRoute::new("custom", "media-reuse", "https://api.example.invalid"),
                takes_audio,
                takes_video,
                VIDEO_CAP,
            );
            assert_eq!(
                state.test_probe.saved_clip_scans.load(Ordering::Relaxed),
                index + 1
            );
        }
    }

    #[test]
    fn clear_session_parts_and_clear_session_drop_cached_media_buffers() {
        let fixture = fixture("clear.wav", WAV);
        let (mut state, clip) = registered_audio_state(&fixture);
        #[cfg(unix)]
        {
            state
                .test_probe
                .clock_offset_ns
                .store(3_000_000_000, Ordering::Relaxed);
        }
        assert_eq!(replay_saved(&mut state, &clip.saved).restored, 1);
        assert_eq!(state.rebuilt_parts(&session()).unwrap().len(), 1);
        #[cfg(unix)]
        assert_eq!(state.session(&session()).unwrap().part_states.len(), 1);

        state.clear_session_parts(&session());
        assert!(state.rebuilt_parts(&session()).unwrap().is_empty());
        #[cfg(unix)]
        assert!(state.session(&session()).unwrap().part_states.is_empty());
        assert_eq!(state.retained(&session()), std::slice::from_ref(&clip));

        assert_eq!(replay_saved(&mut state, &clip.saved).restored, 1);
        assert_eq!(state.rebuilt_parts(&session()).unwrap().len(), 1);
        state.clear_session(&session());
        assert!(state.rebuilt_parts(&session()).is_none());
        assert_eq!(state.retained(&session()), []);
        assert!(!state.sessions.contains_key(&session()));
        assert!(!state.session_order.contains(&session()));
    }
}
