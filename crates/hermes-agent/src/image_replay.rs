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
//! Re-encoded copies use one fixed name beside the retained file and are
//! written once with a tight bound. Later turns reuse the exact bytes, which
//! keeps the provider prompt-cache prefix stable, and cleanup removes the copy
//! together with its retained source.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};

use hermes_core::{
    AudioInput, HermesError, HermesResult, MAX_AUDIO_BYTES, MAX_VIDEO_BYTES, Message, Role,
    SessionId, VideoInput,
};
use hermes_security::{PathPolicy, Redactor};

use crate::native_video::NativeVideoRoute;

/// Stable reason carried by every clip note that replaced unavailable media.
pub const NOT_VISIBLE: &str = "sent earlier in this chat and not visible in this request; if asked about it, say you cannot see or hear it now, never guess";

/// Saved audio marker the durable text projection writes for an omitted clip.
pub const AUDIO_OMITTED_MARKER: &str = "[audio omitted: not kept in saved history]";

/// Opening text of a saved video frame group.
pub const VIDEO_GROUP_LABEL_PREFIX: &str = "[Video frames from ";

/// Opening text of a saved audio hint.
pub const AUDIO_HINT_PREFIX: &str = "[Audio attached at: ";

/// Fixed name of the cached re-encode kept beside a retained video.
pub const KEPT_ENCODE_NAME: &str = ".sent.mp4";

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

/// Per-session retained clips, admissions, prepared parts, and 413 latches.
#[derive(Clone, Debug, Default)]
struct SessionClipReplay {
    retained: Vec<RetainedClip>,
    admitted: BTreeSet<PathBuf>,
    parts: BTreeMap<String, PreparedClip>,
    too_large: BTreeSet<(ReplayRoute, String)>,
}

/// Per-agent state for retained-clip replay, isolated per [`SessionId`].
#[derive(Debug, Default)]
pub struct ClipReplayState {
    root: Option<PathBuf>,
    sessions: HashMap<SessionId, SessionClipReplay>,
    session_order: VecDeque<SessionId>,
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
    /// is reached. A newer registration for the same path replaces the old
    /// record and evicts every cached part keyed by the old saved text, so a
    /// replaced clip can never resurrect stale bytes.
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
    /// clip is registered and its path admitted in the same session.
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
        let already_registered = self.session(session_id).is_some_and(|session| {
            session
                .retained
                .iter()
                .any(|clip| clip.path == path && clip.sha256.eq_ignore_ascii_case(&digest))
        });
        let regular_file = std::fs::symlink_metadata(&path).is_ok_and(|meta| meta.is_file());
        if !already_registered || !regular_file {
            hermes_core::ensure_private_dir(&root)?;
            let policy = PathPolicy::new(&root)?;
            policy.write_atomic(path_for_policy(&root, &policy, &path), bytes, true)?;
        }
        let clip = match kind {
            ClipKind::Video => RetainedClip::video(&path, &digest, media_type, frames),
            ClipKind::Audio => RetainedClip::audio(&path, &digest, media_type, duration_label),
        };
        self.retain(session_id, clip.clone());
        self.admit_path(session_id, path);
        Ok(clip)
    }

    fn read_verified_bytes(&self, clip: &RetainedClip) -> HermesResult<Vec<u8>> {
        read_verified_bytes(self.root.as_deref(), clip)
    }

    /// Path of the cached re-encode kept beside `clip`.
    #[must_use]
    pub fn kept_encode_path(&self, clip: &RetainedClip) -> Option<PathBuf> {
        if clip.path.file_name().and_then(|name| name.to_str()) == Some(KEPT_ENCODE_NAME) {
            return None;
        }
        let root = self.root.as_deref()?;
        is_sha256_hex(&clip.sha256).then(|| {
            root.join(clip.sha256.to_ascii_lowercase())
                .join(KEPT_ENCODE_NAME)
        })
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

    /// Remove a retained clip together with its cached re-encode.
    ///
    /// The clip is verified through the policy first, then unlinked relative
    /// to a pinned parent directory on Unix, so a symlink swapped in after
    /// the check is never followed to the removal.
    pub fn remove_retained_clip(&self, clip: &RetainedClip) -> HermesResult<()> {
        let root = self.root.as_deref().ok_or_else(|| {
            HermesError::Security("clip replay has no retained-media root".to_owned())
        })?;
        ensure_plain_root_dir(root)?;
        let policy = PathPolicy::new(root)?;
        let (_, resolved) =
            policy.open_read_resolved(path_for_policy(root, &policy, &clip.path))?;
        #[cfg(unix)]
        {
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
            if is_sha256_hex(&clip.sha256) {
                match policy.open_dir(Path::new(&clip.sha256.to_ascii_lowercase())) {
                    Ok((digest_fd, _)) => {
                        PathPolicy::unlink_regular_in_dir(&digest_fd, KEPT_ENCODE_NAME)?;
                    }
                    Err(error) if hermes_error_is_not_found(&error) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        #[cfg(not(unix))]
        {
            std::fs::remove_file(&resolved)?;
            if let Some(kept) = self.kept_encode_path(clip) {
                match policy.open_read_resolved(path_for_policy(root, &policy, &kept)) {
                    Ok((_, kept_resolved)) => {
                        std::fs::remove_file(&kept_resolved)?;
                    }
                    Err(error) if hermes_error_is_not_found(&error) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(())
    }

    /// Return a native video part rebuilt from retained bytes or a cached encode.
    ///
    /// The source bytes are verified first. A source that already fits `cap`
    /// and is an MP4 is used directly. Otherwise the one cached re-encode is
    /// reused when present; only when it is absent is `encode` called once and
    /// its bounded output stored beside the retained file.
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
        let mut candidates = registered.clone();
        for candidate in
            saved_clip_candidates(&message.content, &admitted, root, takes_audio, takes_video)
        {
            if !candidates.iter().any(|held| held.saved == candidate.saved) {
                candidates.push(candidate);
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
            session.parts.remove(&saved);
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

/// Register one clip, evicting every cached part keyed by its replaced text.
fn retain_in_session(session: &mut SessionClipReplay, clip: RetainedClip) {
    let replaced = session
        .retained
        .iter()
        .filter(|held| held.path == clip.path)
        .map(|held| (held.saved.clone(), held.sha256.clone()))
        .collect::<Vec<_>>();
    for (saved, digest) in replaced {
        session.parts.remove(&saved);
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

fn cache_part_in_session(session: &mut SessionClipReplay, saved: String, prepared: PreparedClip) {
    if !session.parts.contains_key(&saved)
        && session.parts.len() >= MAX_RETAINED_CLIPS
        && let Some(oldest) = session.parts.keys().next().cloned()
    {
        session.parts.remove(&oldest);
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

/// Rebuild one verified clip for the request, reusing a bounded cached part.
fn prepared_for(
    session: &mut SessionClipReplay,
    verifier: &ClipReplayState,
    clip: &RetainedClip,
    video_cap: usize,
) -> Option<PreparedClip> {
    if let Some(part) = session.parts.get(&clip.saved)
        && part_fits_cap(part, video_cap)
        && part.kind() == clip.kind
        && verifier.read_verified_bytes(clip).is_ok()
    {
        return Some(part.clone());
    }
    session.parts.remove(&clip.saved);
    match clip.kind {
        ClipKind::Video => verifier.prepare_video_from_retained(clip, video_cap, |_| None),
        ClipKind::Audio => {
            let bytes = verifier.read_verified_bytes(clip).ok()?;
            AudioInput::from_bytes(&clip.media_type, &bytes)
                .ok()
                .map(PreparedClip::Audio)
        }
    }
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

/// Reject a retained-media root that is itself a link or not a directory.
///
/// Only the leaf is inspected, so an OS-level symlink ancestor above the
/// root (macOS `/var` is a symlink to `/private/var`) still works. A leaf
/// symlink is refused so a saved root can never redirect policy-checked
/// retained media toward a directory the caller never chose.
fn ensure_plain_root_dir(root: &Path) -> HermesResult<()> {
    let meta = std::fs::symlink_metadata(root)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(HermesError::Security(
            "retained-media root must be a plain directory".to_owned(),
        ));
    }
    Ok(())
}

/// Whether a policy error reports its target as already absent.
fn hermes_error_is_not_found(error: &HermesError) -> bool {
    matches!(
        error,
        HermesError::Io(io) if io.kind() == std::io::ErrorKind::NotFound
    )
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
    let path = kept_encode_path_from(root, clip).ok_or_else(|| {
        HermesError::Security("clip replay digest is not a SHA-256 hex value".to_owned())
    })?;
    ensure_plain_root_dir(root)?;
    let policy = PathPolicy::new(root)?;
    policy.write_atomic(path_for_policy(root, &policy, &path), bytes, true)?;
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

fn kept_encode_path_from(root: &Path, clip: &RetainedClip) -> Option<PathBuf> {
    if clip.path.file_name().and_then(|name| name.to_str()) == Some(KEPT_ENCODE_NAME) {
        return None;
    }
    is_sha256_hex(&clip.sha256).then(|| {
        root.join(clip.sha256.to_ascii_lowercase())
            .join(KEPT_ENCODE_NAME)
    })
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
        assert_eq!(fs::read(&kept).unwrap(), encoded);
        assert!(
            state
                .store_kept_encode(&clip, &vec![0_u8; 5_000], 4_096)
                .is_err()
        );
        state.remove_retained_clip(&clip).unwrap();
        assert!(!fixture.path.exists());
        assert!(!kept.exists());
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
        assert_eq!(state.read_kept_encode(&clip, 4_096), Some(encoded.clone()));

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
        assert!(leaf_state.remove_retained_clip(&leaf_clip).is_err());
        assert!(fixture.path.exists());

        state.remove_retained_clip(&clip).unwrap();
        assert!(!fixture.path.exists());
        assert!(!kept.exists());
    }
}
