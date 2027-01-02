//! Fail-closed guards for platform ingress and media delivery decisions.
//!
//! These helpers keep security-sensitive decisions separate from transport I/O.
//! Every unresolved authorization, encryption, or delivery-policy result refuses
//! only the affected operation and leaves the surrounding gateway running.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::time::Duration;

/// Maximum number of media directives considered in one SimpleX message.
pub const MAX_SIMPLEX_MEDIA_TAGS: usize = 128;

/// Default total wall-clock bound for SimpleX remote media checks.
pub const DEFAULT_SIMPLEX_MEDIA_WAIT: Duration = Duration::from_secs(10);

/// Server-side Matrix room encryption state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixRoomEncryption {
    /// An `m.room.encryption` state event is present.
    Encrypted,
    /// The server reports that no encryption state event exists.
    Plaintext,
}

/// Resolve Matrix room encryption before any media bytes are uploaded.
///
/// A definitive cache answer avoids the remote lookup. An unknown cache entry
/// is resolved from current room state. Cache and server errors propagate to the
/// caller, which must not fall back to a plaintext upload.
pub fn resolve_matrix_room_encryption<C, S, E>(read_cached: C, read_server: S) -> Result<bool, E>
where
    C: FnOnce() -> Result<Option<bool>, E>,
    S: FnOnce() -> Result<MatrixRoomEncryption, E>,
{
    if let Some(encrypted) = read_cached()? {
        return Ok(encrypted);
    }
    read_server().map(|state| matches!(state, MatrixRoomEncryption::Encrypted))
}

/// Decision for one LINE postback after consulting current sender access.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinePostbackDecision<E> {
    /// Current access permits delivering the cached answer.
    Answer,
    /// The sender is not currently authorized, including a revoked sender.
    Refuse,
    /// The configuration backend could not supply a current access verdict.
    BackendUnavailable(E),
}

impl<E> LinePostbackDecision<E> {
    /// Whether the cached answer may be delivered.
    #[must_use]
    pub const fn may_answer(&self) -> bool {
        matches!(self, Self::Answer)
    }
}

/// Judge a LINE postback using the sender's live access verdict.
///
/// No cached pairing answer is accepted. A backend failure is local to this
/// postback, so an event-loop caller can continue with its sibling events.
pub fn line_postback_decision<E>(current_access: Result<bool, E>) -> LinePostbackDecision<E> {
    match current_access {
        Ok(true) => LinePostbackDecision::Answer,
        Ok(false) => LinePostbackDecision::Refuse,
        Err(error) => LinePostbackDecision::BackendUnavailable(error),
    }
}

/// Result of applying one profile's delivery policy to a media tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimplexMediaResolution {
    /// The raw tag resolves to this exact allowed local file.
    Local(String),
    /// The raw tag may be fetched from the remote sandbox once.
    Remote,
    /// The policy refuses the tag.
    Refused,
}

/// One profile's complete reading of all media tags in a SimpleX message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimplexProfileReading {
    /// Stable identity of the profile home whose mounts interpreted the tags.
    pub home: String,
    /// Decisions keyed by the tag path exactly as written in the message.
    pub decisions: BTreeMap<String, SimplexMediaResolution>,
}

impl SimplexProfileReading {
    /// Construct an empty reading for one profile home.
    #[must_use]
    pub fn new(home: impl Into<String>) -> Self {
        Self {
            home: home.into(),
            decisions: BTreeMap::new(),
        }
    }

    /// Record how this profile resolves one raw tag path.
    pub fn insert(&mut self, raw_path: impl Into<String>, resolution: SimplexMediaResolution) {
        self.decisions.insert(raw_path.into(), resolution);
    }
}

/// SimpleX text and media that survived every applicable profile policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimplexMediaPlan {
    /// Files to upload, with repeated local or remote destinations deduplicated.
    pub files: Vec<String>,
    /// Message text after removing only the tags whose files will be uploaded.
    pub text: String,
    /// Number of tags left in place because they could not be delivered safely.
    pub refused_tags: usize,
    /// Number of remote fetches attempted, after raw-path deduplication.
    pub remote_fetches: usize,
}

impl SimplexMediaPlan {
    fn unchanged(content: &str, refused_tags: usize) -> Self {
        Self {
            files: Vec::new(),
            text: content.to_owned(),
            refused_tags,
            remote_fetches: 0,
        }
    }
}

#[derive(Debug)]
struct SimplexMediaTag<'a> {
    start: usize,
    end: usize,
    raw_path: &'a str,
}

fn simplex_media_marker_at(bytes: &[u8], start: usize) -> bool {
    const MARKER: &[u8] = b"MEDIA:";
    bytes
        .get(start..start.saturating_add(MARKER.len()))
        .is_some_and(|candidate| candidate.eq_ignore_ascii_case(MARKER))
}

fn simplex_skip_backtick_span(bytes: &[u8], start: usize) -> usize {
    let delimiter_len = bytes.get(start..).map_or(0, |tail| {
        tail.iter().take_while(|byte| **byte == b'`').count()
    });
    let delimiter_end = start.saturating_add(delimiter_len);
    let Some(delimiter) = bytes.get(start..delimiter_end) else {
        return bytes.len();
    };
    let mut cursor = delimiter_end;
    while cursor < bytes.len() {
        if bytes
            .get(cursor..cursor.saturating_add(delimiter_len))
            .is_some_and(|candidate| candidate == delimiter)
        {
            return cursor.saturating_add(delimiter_len);
        }
        cursor = cursor.saturating_add(1);
    }
    bytes.len()
}

fn simplex_skip_json_string(bytes: &[u8], start: usize) -> usize {
    let mut cursor = start.saturating_add(1);
    let mut escaped = false;
    while let Some(byte) = bytes.get(cursor) {
        if escaped {
            escaped = false;
        } else if *byte == b'\\' {
            escaped = true;
        } else if *byte == b'"' {
            return cursor.saturating_add(1);
        }
        cursor = cursor.saturating_add(1);
    }
    bytes.len()
}

fn simplex_media_tags(content: &str) -> Vec<SimplexMediaTag<'_>> {
    let bytes = content.as_bytes();
    let mut tags = Vec::new();
    let mut cursor = 0_usize;
    while cursor < bytes.len() {
        match bytes.get(cursor) {
            Some(b'`') => {
                cursor = simplex_skip_backtick_span(bytes, cursor);
                continue;
            }
            Some(b'"') => {
                cursor = simplex_skip_json_string(bytes, cursor);
                continue;
            }
            _ => {}
        }
        if !simplex_media_marker_at(bytes, cursor) {
            cursor = cursor.saturating_add(1);
            continue;
        }

        let start = cursor;
        let path_start = start.saturating_add(b"MEDIA:".len());
        let Some(tail) = content.get(path_start..) else {
            break;
        };
        let mut path_len = tail.len();
        for (relative, character) in tail.char_indices() {
            let position = path_start.saturating_add(relative);
            if character.is_whitespace() || simplex_media_marker_at(bytes, position) {
                path_len = relative;
                break;
            }
        }
        let end = path_start.saturating_add(path_len);
        let Some(raw_path) = content.get(path_start..end) else {
            break;
        };
        tags.push(SimplexMediaTag {
            start,
            end,
            raw_path,
        });
        cursor = end;
    }
    tags
}

/// Apply every profile's media policy before a SimpleX message uploads files.
///
/// A tag is delivered only when every reading resolves it to the same local
/// file, or when every reading permits a remote fetch and all readings share one
/// profile home. Missing decisions, mixed resolutions, different local files,
/// unreadable policy, and remote lookups that time out all leave the original
/// tag in the text and produce no upload for it. Repeated remote paths are
/// fetched once, and all remote work shares `wait` as one absolute deadline.
#[allow(clippy::too_many_lines)]
pub async fn plan_simplex_media_delivery<F, Fut, E>(
    content: &str,
    readings: &[Result<SimplexProfileReading, E>],
    wait: Duration,
    mut fetch_remote: F,
) -> SimplexMediaPlan
where
    F: FnMut(&str) -> Fut,
    Fut: Future<Output = Option<String>>,
{
    let tags = simplex_media_tags(content);
    if readings.is_empty()
        || tags.len() > MAX_SIMPLEX_MEDIA_TAGS
        || readings.iter().any(Result::is_err)
    {
        return SimplexMediaPlan::unchanged(content, tags.len());
    }
    let Some(deadline) = tokio::time::Instant::now().checked_add(wait) else {
        return SimplexMediaPlan::unchanged(content, tags.len());
    };

    let raw_paths = tags.iter().map(|tag| tag.raw_path).collect::<BTreeSet<_>>();
    let mut remote_cache: BTreeMap<&str, Option<String>> = BTreeMap::new();
    let mut accepted: BTreeMap<&str, String> = BTreeMap::new();
    let mut remote_fetches = 0_usize;

    for raw_path in raw_paths {
        let mut resolutions = Vec::with_capacity(readings.len());
        let mut homes = BTreeSet::new();
        let mut complete = true;
        for reading in readings {
            let Ok(reading) = reading else {
                return SimplexMediaPlan::unchanged(content, tags.len());
            };
            homes.insert(reading.home.as_str());
            let Some(resolution) = reading.decisions.get(raw_path) else {
                complete = false;
                break;
            };
            resolutions.push(resolution);
        }
        if !complete {
            continue;
        }
        let Some(first) = resolutions.first() else {
            continue;
        };
        match first {
            SimplexMediaResolution::Local(local_path) if !local_path.is_empty() => {
                if resolutions.iter().all(|resolution| {
                    matches!(resolution, SimplexMediaResolution::Local(path) if path == local_path)
                }) {
                    accepted.insert(raw_path, local_path.clone());
                }
            }
            SimplexMediaResolution::Remote
                if homes.len() == 1
                    && resolutions.iter().all(|resolution| {
                        matches!(resolution, SimplexMediaResolution::Remote)
                    }) =>
            {
                let fetched = if let Some(cached) = remote_cache.get(raw_path) {
                    cached.clone()
                } else {
                    remote_fetches = remote_fetches.saturating_add(1);
                    let fetched = match tokio::time::timeout_at(
                        deadline,
                        fetch_remote(raw_path),
                    )
                    .await
                    {
                        Ok(path) => path.filter(|path| !path.is_empty()),
                        Err(_) => None,
                    };
                    remote_cache.insert(raw_path, fetched.clone());
                    fetched
                };
                if let Some(path) = fetched {
                    accepted.insert(raw_path, path);
                }
            }
            _ => {}
        }
    }

    let mut spans = tags
        .iter()
        .filter(|tag| accepted.contains_key(tag.raw_path))
        .map(|tag| (tag.start, tag.end))
        .collect::<Vec<_>>();
    spans.sort_unstable();
    let mut seen_files = BTreeSet::new();
    let files = accepted
        .into_values()
        .filter(|path| seen_files.insert(path.clone()))
        .collect::<Vec<_>>();
    let refused_tags = tags.len().saturating_sub(spans.len());
    if spans.is_empty() {
        return SimplexMediaPlan {
            files,
            text: content.to_owned(),
            refused_tags,
            remote_fetches,
        };
    }

    let mut text = String::with_capacity(content.len());
    let mut cursor = 0_usize;
    for (start, end) in spans {
        if start < cursor {
            continue;
        }
        let (Some(prefix), Some(_)) = (content.get(cursor..start), content.get(start..end)) else {
            continue;
        };
        text.push_str(prefix);
        cursor = end;
    }
    if let Some(suffix) = content.get(cursor..) {
        text.push_str(suffix);
    }
    let text = text
        .replace("[[audio_as_voice]]", "")
        .replace("[[as_document]]", "")
        .trim()
        .to_owned();
    SimplexMediaPlan {
        files,
        text,
        refused_tags,
        remote_fetches,
    }
}

/// Validate and normalize an IRC message target.
///
/// Only outer ASCII spaces are trimmed. The remainder must be one nonempty
/// word and cannot contain whitespace used to split IRC commands, commas used
/// for target lists, or any control character.
pub fn validated_irc_target(target: &str) -> Result<&str, IrcTargetError> {
    let target = target.trim_matches(' ');
    if target.is_empty() {
        return Err(IrcTargetError::Empty);
    }
    if target
        .chars()
        .any(|character| character == ' ' || character == ',' || character.is_control())
    {
        return Err(IrcTargetError::InvalidCharacter);
    }
    Ok(target)
}

/// Why an IRC target is unsafe to place on a command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrcTargetError {
    /// The target is empty after trimming outer spaces.
    Empty,
    /// The target contains a separator, whitespace, or control character.
    InvalidCharacter,
}

/// Attribute a Slack shared file strictly to the user named by the event.
///
/// The file owner's identifier is deliberately not an input: ownership does not
/// establish who shared the file into this conversation. Missing event identity
/// stays missing and therefore cannot inherit owner authorization.
#[must_use]
pub fn slack_shared_file_sender(event_user_id: Option<&str>) -> Option<&str> {
    event_user_id.filter(|user_id| !user_id.is_empty())
}

/// Whether a Photon chat keyed as a direct message is actually shared.
///
/// iMessage group GUIDs carry `;+;`, while direct-chat GUIDs carry `;-;`.
#[must_use]
pub fn photon_dm_session_is_shared(chat_type: &str, space_id: &str) -> bool {
    chat_type == "dm" && space_id.contains(";+;")
}

/// Result of one Photon presence probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotonProbeVerdict {
    /// The presence endpoint answered successfully.
    Alive,
    /// The process is timed out or explicitly reports a hung runtime.
    Hung,
    /// The probe did not establish whether the runtime is healthy.
    Inconclusive,
}

/// Classify a Photon presence probe response.
///
/// A timeout is always [`PhotonProbeVerdict::Hung`]. A successful status is
/// [`PhotonProbeVerdict::Alive`]. A `503` is [`PhotonProbeVerdict::Hung`] only
/// when its body is a JSON object whose `outcome` is exactly `hung`; every
/// other response is [`PhotonProbeVerdict::Inconclusive`].
#[must_use]
pub fn classify_photon_probe_response(
    status_code: Option<u16>,
    body: Option<&[u8]>,
    timed_out: bool,
) -> PhotonProbeVerdict {
    if timed_out {
        return PhotonProbeVerdict::Hung;
    }
    match status_code {
        Some(200) => PhotonProbeVerdict::Alive,
        Some(503) => {
            let reports_hung = body
                .and_then(|body| serde_json::from_slice::<serde_json::Value>(body).ok())
                .is_some_and(|value| {
                    value.as_object().is_some_and(|object| {
                        object.get("outcome").and_then(serde_json::Value::as_str) == Some("hung")
                    })
                });
            if reports_hung {
                PhotonProbeVerdict::Hung
            } else {
                PhotonProbeVerdict::Inconclusive
            }
        }
        _ => PhotonProbeVerdict::Inconclusive,
    }
}

/// Watchdog action requested for one Photon probe verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotonWatchdogAction {
    /// Record probe activity and optionally restore the late-ready runtime record.
    NoteActivity {
        /// Whether the runtime record should be restored after this probe.
        restore_runtime_record: bool,
    },
    /// Start the Photon sidecar again.
    RespawnSidecar,
    /// Do not respawn or count failures while teardown or a fatal error is armed.
    StandDown,
    /// Count a hung verdict that has not reached the respawn threshold.
    CountHung {
        /// Consecutive hung probe failures after this verdict.
        failures: u32,
    },
    /// Keep the current state unchanged.
    NoOp,
}

/// Runtime liveness read by a Photon watchdog.
///
/// The public fields retain the runtime contract used by callers while the
/// watchdog state keeps the recovery flags in a separate group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhotonWatchdogRuntime {
    /// Whether the Photon adapter task is running.
    pub running: bool,
    /// Whether inbound message processing is running.
    pub inbound_running: bool,
    /// Whether the Photon sidecar process is still alive.
    pub process_alive: bool,
    /// Consecutive hung presence probes.
    pub probe_failures: u32,
    /// Number of hung probes required before a respawn is requested.
    pub probe_max_failures: u32,
    recovery: PhotonWatchdogRecovery,
}

impl PhotonWatchdogRuntime {
    const fn new() -> Self {
        Self {
            running: false,
            inbound_running: false,
            process_alive: false,
            probe_failures: 0,
            probe_max_failures: 3,
            recovery: PhotonWatchdogRecovery::new(),
        }
    }
}

impl Default for PhotonWatchdogRuntime {
    fn default() -> Self {
        Self::new()
    }
}

/// Recovery flags owned by a Photon watchdog.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PhotonWatchdogRecovery {
    /// Whether a fatal reconnect or teardown path is armed.
    pub has_fatal_error: bool,
    /// Whether a previous respawn attempt failed and must be retried.
    pub respawn_pending: bool,
    /// Whether a late-ready runtime record still needs restoring.
    pub runtime_record_pending: bool,
}

impl PhotonWatchdogRecovery {
    const fn new() -> Self {
        Self {
            has_fatal_error: false,
            respawn_pending: false,
            runtime_record_pending: false,
        }
    }
}

/// State machine for one Photon presence watchdog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhotonWatchdogState {
    runtime: PhotonWatchdogRuntime,
}

impl PhotonWatchdogState {
    /// Construct an idle watchdog with a default three-probe threshold.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            runtime: PhotonWatchdogRuntime::new(),
        }
    }

    /// Construct an idle watchdog with an explicit probe threshold.
    #[must_use]
    pub const fn with_probe_max_failures(probe_max_failures: u32) -> Self {
        let mut state = Self::new();
        state.runtime.probe_max_failures = probe_max_failures;
        state
    }

    /// Consecutive hung probes currently recorded.
    #[must_use]
    pub const fn probe_failures(&self) -> u32 {
        self.runtime.probe_failures
    }

    /// A readiness timeout arms a late-ready runtime record while the process
    /// remains alive.
    pub fn on_readiness_timeout(&mut self) {
        if self.runtime.process_alive {
            self.runtime.recovery.runtime_record_pending = true;
        }
    }

    /// Teardown or disconnect clears every pending recovery latch.
    pub fn on_teardown_or_disconnect(&mut self) {
        self.runtime.recovery.respawn_pending = false;
        self.runtime.recovery.runtime_record_pending = false;
    }

    /// A failed respawn start stays latched until a later attempt succeeds.
    pub fn on_respawn_start_failed(&mut self) {
        self.runtime.recovery.respawn_pending = true;
    }

    /// Advance the watchdog with one probe verdict.
    pub fn step_probe(&mut self, verdict: PhotonProbeVerdict) -> PhotonWatchdogAction {
        if verdict == PhotonProbeVerdict::Alive {
            self.runtime.probe_failures = 0;
            self.runtime.recovery.respawn_pending = false;
            let restore_runtime_record = self.runtime.recovery.runtime_record_pending
                && self.runtime.running
                && self.runtime.inbound_running
                && self.runtime.process_alive;
            if restore_runtime_record {
                self.runtime.recovery.runtime_record_pending = false;
            }
            return PhotonWatchdogAction::NoteActivity {
                restore_runtime_record,
            };
        }

        if self.runtime.recovery.respawn_pending {
            return if self.runtime.running
                && self.runtime.inbound_running
                && !self.runtime.recovery.has_fatal_error
            {
                PhotonWatchdogAction::RespawnSidecar
            } else {
                PhotonWatchdogAction::StandDown
            };
        }

        if verdict == PhotonProbeVerdict::Hung && !self.runtime.recovery.has_fatal_error {
            self.runtime.probe_failures = self.runtime.probe_failures.saturating_add(1);
            if self.runtime.probe_failures >= self.runtime.probe_max_failures {
                return PhotonWatchdogAction::RespawnSidecar;
            }
            return PhotonWatchdogAction::CountHung {
                failures: self.runtime.probe_failures,
            };
        }

        PhotonWatchdogAction::NoOp
    }
}

impl Default for PhotonWatchdogState {
    fn default() -> Self {
        Self::new()
    }
}

impl std::ops::Deref for PhotonWatchdogState {
    type Target = PhotonWatchdogRuntime;

    fn deref(&self) -> &Self::Target {
        &self.runtime
    }
}

impl std::ops::DerefMut for PhotonWatchdogState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.runtime
    }
}

impl std::ops::Deref for PhotonWatchdogRuntime {
    type Target = PhotonWatchdogRecovery;

    fn deref(&self) -> &Self::Target {
        &self.recovery
    }
}

impl std::ops::DerefMut for PhotonWatchdogRuntime {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.recovery
    }
}

/// Whether a Mattermost post should continue to normal agent dispatch.
///
/// Ordinary empty-type posts keep their existing behavior. Of typed posts, only
/// a nonempty `slack_attachment` link-preview card not generated by a webhook
/// passes. Own messages and redeliveries are always excluded.
#[must_use]
pub fn mattermost_post_dispatches(
    post_type: &str,
    message: &str,
    from_webhook: bool,
    own_message: bool,
    duplicate: bool,
) -> bool {
    if own_message || duplicate {
        return false;
    }
    if post_type.is_empty() {
        return true;
    }
    post_type == "slack_attachment" && !message.trim().is_empty() && !from_webhook
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn matrix_resolves_unknown_encryption_before_upload_and_never_falls_back() {
        let remote_calls = Cell::new(0);
        let encrypted = resolve_matrix_room_encryption(
            || Ok::<_, &str>(None),
            || {
                remote_calls.set(remote_calls.get() + 1);
                Ok(MatrixRoomEncryption::Encrypted)
            },
        );
        assert_eq!(encrypted, Ok(true));
        assert_eq!(remote_calls.get(), 1);

        let remote_calls = Cell::new(0);
        let cached = resolve_matrix_room_encryption(
            || Ok::<_, &str>(Some(false)),
            || {
                remote_calls.set(remote_calls.get() + 1);
                Ok(MatrixRoomEncryption::Encrypted)
            },
        );
        assert_eq!(cached, Ok(false));
        assert_eq!(remote_calls.get(), 0);

        assert_eq!(
            resolve_matrix_room_encryption(
                || Err::<Option<bool>, _>("cache unavailable"),
                || Ok(MatrixRoomEncryption::Plaintext),
            ),
            Err("cache unavailable")
        );
        assert_eq!(
            resolve_matrix_room_encryption(|| Ok::<_, &str>(None), || Err("server unavailable"),),
            Err("server unavailable")
        );
        assert_eq!(
            resolve_matrix_room_encryption(
                || Ok::<_, &str>(None),
                || Ok(MatrixRoomEncryption::Plaintext),
            ),
            Ok(false)
        );
    }

    #[test]
    fn line_postbacks_use_live_access_and_backend_errors_do_not_drop_siblings() {
        assert!(line_postback_decision(Ok::<_, &str>(true)).may_answer());
        assert_eq!(
            line_postback_decision(Ok::<_, &str>(false)),
            LinePostbackDecision::Refuse
        );

        let verdicts = [Err("offline"), Ok(false), Ok(true)];
        let mut answers = 0;
        let mut siblings_processed = 0;
        for verdict in verdicts {
            let decision = line_postback_decision(verdict);
            siblings_processed += 1;
            if decision.may_answer() {
                answers += 1;
            }
        }
        assert_eq!(siblings_processed, 3);
        assert_eq!(answers, 1);
        assert!(matches!(
            line_postback_decision(Err("offline")),
            LinePostbackDecision::BackendUnavailable("offline")
        ));
    }

    #[test]
    fn simplex_media_markers_ignore_ascii_case() {
        let tags = simplex_media_tags("media:/lower.pdf Media:/title.pdf mEdIa:/mixed.pdf");
        let paths = tags.iter().map(|tag| tag.raw_path).collect::<Vec<_>>();
        assert_eq!(paths, ["/lower.pdf", "/title.pdf", "/mixed.pdf"]);
    }

    #[test]
    fn simplex_media_markers_split_glued_tags() {
        let tags = simplex_media_tags("MEDIA:/ok.pdfMEDIA:/missing.pdf media:/onemedia:/two");
        let paths = tags.iter().map(|tag| tag.raw_path).collect::<Vec<_>>();
        assert_eq!(paths, ["/ok.pdf", "/missing.pdf", "/one", "/two"]);
    }

    #[test]
    fn simplex_media_markers_ignore_code_and_json_examples() {
        let content = concat!(
            "```text\nMEDIA:/fenced.pdf\n```\n",
            "`Media:/inline.pdf` ",
            r#"{"path":"MEDIA:/json.pdf","quote":"escaped \" MEDIA:/escaped.pdf"}"#,
            "\nMEDIA:/deliverable.pdf"
        );
        let tags = simplex_media_tags(content);
        let paths = tags.iter().map(|tag| tag.raw_path).collect::<Vec<_>>();
        assert_eq!(paths, ["/deliverable.pdf"]);
    }

    #[tokio::test]
    async fn simplex_requires_profile_agreement_and_deduplicates_delivered_files() {
        let mut first = SimplexProfileReading::new("work");
        first.insert(
            "/output/report.pdf",
            SimplexMediaResolution::Local("/mnt/work/report.pdf".to_owned()),
        );
        let mut second = SimplexProfileReading::new("work");
        second.insert(
            "/output/report.pdf",
            SimplexMediaResolution::Local("/mnt/work/report.pdf".to_owned()),
        );
        let content = "see MEDIA:/output/report.pdf and again MEDIA:/output/report.pdf";
        let plan = plan_simplex_media_delivery::<_, _, &str>(
            content,
            &[Ok(first), Ok(second)],
            DEFAULT_SIMPLEX_MEDIA_WAIT,
            |_| async { None },
        )
        .await;
        assert_eq!(plan.files, ["/mnt/work/report.pdf"]);
        assert_eq!(plan.refused_tags, 0);
        assert!(!plan.text.contains("MEDIA:"));
        assert!(plan.text.contains("see"));
        assert!(plan.text.contains("again"));

        let mut disagreement = SimplexProfileReading::new("other");
        disagreement.insert(
            "/output/report.pdf",
            SimplexMediaResolution::Local("/mnt/other/report.pdf".to_owned()),
        );
        let mut comparison = SimplexProfileReading::new("work");
        comparison.insert(
            "/output/report.pdf",
            SimplexMediaResolution::Local("/mnt/work/report.pdf".to_owned()),
        );
        let refused = plan_simplex_media_delivery::<_, _, &str>(
            content,
            &[Ok(disagreement), Ok(comparison)],
            DEFAULT_SIMPLEX_MEDIA_WAIT,
            |_| async { panic!("a disagreement must not fetch") },
        )
        .await;
        assert_eq!(refused, SimplexMediaPlan::unchanged(content, 2));

        let unreadable = plan_simplex_media_delivery::<_, _, &str>(
            content,
            &[Err("configuration unavailable")],
            DEFAULT_SIMPLEX_MEDIA_WAIT,
            |_| async { panic!("unreadable policy must not fetch") },
        )
        .await;
        assert_eq!(unreadable.text, content);
        assert!(unreadable.files.is_empty());
    }

    #[tokio::test]
    async fn simplex_remote_tags_are_deduplicated_and_wait_is_bounded() {
        let fetches = Cell::new(0);
        let mut reading = SimplexProfileReading::new("work");
        reading.insert("/sandbox/a.pdf", SimplexMediaResolution::Remote);
        reading.insert("/sandbox/b.pdf", SimplexMediaResolution::Remote);
        let content = "a MEDIA:/sandbox/a.pdf b MEDIA:/sandbox/b.pdf c MEDIA:/sandbox/a.pdf";
        let plan = plan_simplex_media_delivery::<_, _, &str>(
            content,
            &[Ok(reading.clone())],
            Duration::from_secs(1),
            |raw| {
                fetches.set(fetches.get() + 1);
                let copy = format!("/cache/{}.pdf", raw.rsplit('/').next().unwrap_or("copy"));
                async move { Some(copy) }
            },
        )
        .await;
        assert_eq!(fetches.get(), 2);
        assert_eq!(plan.remote_fetches, 2);
        assert_eq!(plan.files.len(), 2);
        assert!(!plan.text.contains("MEDIA:"));

        let timed_out = plan_simplex_media_delivery::<_, _, &str>(
            "wait MEDIA:/sandbox/a.pdf",
            &[Ok(reading)],
            Duration::from_millis(5),
            |_| async {
                tokio::time::sleep(Duration::from_secs(30)).await;
                Some("/cache/late.pdf".to_owned())
            },
        )
        .await;
        assert!(timed_out.files.is_empty());
        assert_eq!(timed_out.text, "wait MEDIA:/sandbox/a.pdf");
        assert_eq!(timed_out.remote_fetches, 1);
    }

    #[test]
    fn irc_targets_trim_only_outer_spaces_and_reject_command_separators() {
        for (valid, expected) in [
            ("#test", "#test"),
            (" #test", "#test"),
            ("#test ", "#test"),
            ("  #test  ", "#test"),
            ("nick", "nick"),
        ] {
            assert_eq!(validated_irc_target(valid), Ok(expected));
        }
        for invalid in [
            "",
            " ",
            "#test #other",
            "#test,other",
            "#te\rst",
            "#te\nst",
            "#te\0st",
            "#te\tst",
            "#test\u{85}",
            "\t#test\t",
        ] {
            assert!(validated_irc_target(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn slack_file_owner_never_substitutes_for_the_event_sender() {
        assert_eq!(slack_shared_file_sender(Some("U_SHARER")), Some("U_SHARER"));
        assert_eq!(slack_shared_file_sender(None), None);
        assert_eq!(slack_shared_file_sender(Some("")), None);
    }

    #[test]
    fn photon_group_guid_is_shared_only_when_keyed_as_dm() {
        assert!(photon_dm_session_is_shared("dm", "any;+;chat100"));
        assert!(!photon_dm_session_is_shared("dm", "any;-;+15550100100"));
        assert!(!photon_dm_session_is_shared("dm", "+15550100100"));
        assert!(!photon_dm_session_is_shared("group", "any;+;chat100"));
    }

    #[test]
    fn mattermost_link_preview_cards_pass_but_notices_and_alerts_stay_out() {
        for (post_type, message, webhook, delivered) in [
            ("slack_attachment", "https://example.invalid", false, true),
            ("", "ordinary text", false, true),
            ("slack_attachment", "", false, false),
            ("slack_attachment", "down", true, false),
            ("system_join_channel", "alice joined", false, false),
            ("custom_calls", "call started", false, false),
        ] {
            assert_eq!(
                mattermost_post_dispatches(post_type, message, webhook, false, false),
                delivered,
                "{post_type}"
            );
        }
        assert!(!mattermost_post_dispatches("", "hello", false, true, false));
        assert!(!mattermost_post_dispatches("", "hello", false, false, true));
    }

    #[test]
    fn photon_probe_distinguishes_alive_hung_and_inconclusive_responses() {
        assert_eq!(
            classify_photon_probe_response(Some(200), None, false),
            PhotonProbeVerdict::Alive
        );
        assert_eq!(
            classify_photon_probe_response(Some(200), Some(br#"{"outcome":"hung"}"#), false),
            PhotonProbeVerdict::Alive
        );
        assert_eq!(
            classify_photon_probe_response(Some(503), Some(br#"{"outcome":"hung"}"#), false),
            PhotonProbeVerdict::Hung
        );
        for body in [
            br#"{"outcome":"inconclusive"}"#.as_slice(),
            br#"{"outcome":1}"#.as_slice(),
            br#"["hung"]"#.as_slice(),
            br#"{"outcome":"hung""#.as_slice(),
            b"".as_slice(),
        ] {
            assert_eq!(
                classify_photon_probe_response(Some(503), Some(body), false),
                PhotonProbeVerdict::Inconclusive,
                "{body:?}"
            );
        }
        assert_eq!(
            classify_photon_probe_response(Some(503), None, false),
            PhotonProbeVerdict::Inconclusive
        );
        assert_eq!(
            classify_photon_probe_response(None, None, false),
            PhotonProbeVerdict::Inconclusive
        );
        assert_eq!(
            classify_photon_probe_response(Some(200), None, true),
            PhotonProbeVerdict::Hung
        );
    }

    #[test]
    fn photon_failed_respawn_retries_on_inconclusive_but_never_counts_hung() {
        let mut state = PhotonWatchdogState::with_probe_max_failures(2);
        state.running = true;
        state.inbound_running = true;
        state.process_alive = true;
        state.on_respawn_start_failed();
        assert!(state.respawn_pending);

        assert_eq!(
            state.step_probe(PhotonProbeVerdict::Inconclusive),
            PhotonWatchdogAction::RespawnSidecar
        );
        assert!(state.respawn_pending);
        assert_eq!(state.probe_failures, 0);
        assert_eq!(
            state.step_probe(PhotonProbeVerdict::Hung),
            PhotonWatchdogAction::RespawnSidecar
        );
        assert!(state.respawn_pending);
        assert_eq!(state.probe_failures, 0);

        state.has_fatal_error = true;
        assert_eq!(
            state.step_probe(PhotonProbeVerdict::Hung),
            PhotonWatchdogAction::StandDown
        );
        assert!(state.respawn_pending);
        assert_eq!(state.probe_failures, 0);

        state.on_teardown_or_disconnect();
        assert!(!state.respawn_pending);
        assert!(!state.runtime_record_pending);
    }

    #[test]
    fn photon_late_ready_record_restores_only_while_every_runtime_part_is_live() {
        let mut state = PhotonWatchdogState::with_probe_max_failures(2);
        state.running = true;
        state.inbound_running = true;
        state.process_alive = true;
        state.on_readiness_timeout();
        assert!(state.runtime_record_pending);

        state.inbound_running = false;
        assert_eq!(
            state.step_probe(PhotonProbeVerdict::Alive),
            PhotonWatchdogAction::NoteActivity {
                restore_runtime_record: false
            }
        );
        assert!(state.runtime_record_pending);

        state.inbound_running = true;
        assert_eq!(
            state.step_probe(PhotonProbeVerdict::Alive),
            PhotonWatchdogAction::NoteActivity {
                restore_runtime_record: true
            }
        );
        assert!(!state.runtime_record_pending);

        state.process_alive = false;
        state.on_readiness_timeout();
        assert!(!state.runtime_record_pending);

        state.process_alive = true;
        state.running = false;
        state.on_readiness_timeout();
        assert!(state.runtime_record_pending);
        assert_eq!(
            state.step_probe(PhotonProbeVerdict::Alive),
            PhotonWatchdogAction::NoteActivity {
                restore_runtime_record: false
            }
        );
        assert!(state.runtime_record_pending);
    }

    #[test]
    fn photon_fatal_error_never_respawns_at_the_hung_limit() {
        let mut state = PhotonWatchdogState::with_probe_max_failures(1);
        state.running = true;
        state.inbound_running = true;
        state.process_alive = true;
        state.has_fatal_error = true;
        assert_eq!(
            state.step_probe(PhotonProbeVerdict::Hung),
            PhotonWatchdogAction::NoOp
        );
        assert_eq!(state.probe_failures, 0);

        state.probe_failures = 1;
        state.on_respawn_start_failed();
        assert_eq!(
            state.step_probe(PhotonProbeVerdict::Hung),
            PhotonWatchdogAction::StandDown
        );
        assert!(state.respawn_pending);
        assert_eq!(state.probe_failures, 1);
    }
}
