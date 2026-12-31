//! Phone-app voice upload transcription before a turn reaches the agent.
//!
//! Installed phone apps submit a voice message as an uploaded recording plus
//! a fixed note saying it could not be transcribed automatically. This module
//! recognizes that exact message shape (without regex lookaround), confines
//! the named recording to the directories where uploads actually land,
//! replaces the note with the transcript, and keeps the failure/no-words
//! behavior of the shared transcription path.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use hermes_core::SecretScope;

/// The app's fallback note when it could not transcribe a voice upload.
pub const APP_UNTRANSCRIBED_NOTE: &str =
    "[voice message could not be transcribed automatically; the audio is attached above]";

/// The sentence an installed app puts before its uploaded recording marker.
pub const APP_VOICE_SENTENCE: &str = "Listen to this voice message and respond to it.";

/// Replacement label an app that transcribed first sends.
pub const TRANSCRIPT_LABEL: &str = "Transcript:";

/// Failure note shared by the general transcription path.
pub const TRANSCRIPTION_FAILED_PREFIX: &str =
    "[voice message could not be transcribed automatically; the audio is available at: ";

/// Sentinel note for a clip no engine heard words in.
pub const NO_WORDS_NOTE: &str = "[The user sent a voice message but it came through empty or inaudible - speech-to-text returned no words. Do not guess at the content; ask the user to resend or type it out.]";

/// Maximum filename bytes accepted for an app voice upload.
const MAX_VOICE_FILENAME_BYTES: usize = 128;

/// One location where an app voice upload may have been stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppVoiceClipEnvironment {
    /// Profile home (`attachments/` is the default upload store).
    pub profile_home: PathBuf,
    /// Session workspace where `<workspace>/.hermes/attachments/` may be used.
    pub workspace: PathBuf,
    /// Whether `attachments.storage` is configured as `workspace`.
    pub workspace_storage: bool,
}

/// One recognized app voice note in a submitted message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppVoiceNote {
    /// The path named after `MEDIA:`.
    pub path: String,
    /// Byte start of the whole matched note in the submitted text.
    pub start: usize,
    /// Byte end of the matched note (after the fallback note).
    pub end: usize,
}

/// Raw result reported by one speech-to-text attempt.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClipTranscription {
    /// Whether the provider reported success.
    pub success: bool,
    /// Whether the provider answered that the clip contained no speech.
    pub no_speech: bool,
    /// Transcript text (possibly empty or whitespace).
    pub transcript: String,
    /// Provider identifier or error label for diagnostics.
    pub provider: String,
    /// Failure description when the attempt failed.
    pub error: String,
}

/// Find every app voice note in `text`.
///
/// The upstream pattern requires the note to be a whole message: at the start,
/// after a blank-line join (`\n\n`), or after the queue batch's
/// `[User message]\n` prefix. The recording line must carry a path ending in
/// `voice-message-<word-or-hyphen>.m4a`, optionally followed by an
/// `@file:` line and a blank line, then the exact fallback note.
#[must_use]
pub fn app_voice_notes(text: &str) -> Vec<AppVoiceNote> {
    let mut matches = Vec::new();
    let needle = format!("{APP_VOICE_SENTENCE}\nMEDIA:");
    let mut search_from = 0_usize;
    while let Some(offset) = text.get(search_from..).and_then(|rest| rest.find(&needle)) {
        let start = search_from.saturating_add(offset);
        search_from = start.saturating_add(needle.len());
        if !is_note_boundary(text, start) {
            continue;
        }
        let path_start = start.saturating_add(needle.len());
        let Some(relative_line_end) = text.get(path_start..).and_then(|rest| rest.find('\n'))
        else {
            continue;
        };
        let path_end = path_start.saturating_add(relative_line_end);
        let path = text.get(path_start..path_end).unwrap_or_default();
        if !is_app_voice_path(path) {
            continue;
        }
        let Some(note_match_end) = validate_note_tail(text, path_end.saturating_add(1)) else {
            continue;
        };
        matches.push(AppVoiceNote {
            path: path.to_owned(),
            start,
            end: note_match_end,
        });
    }
    matches
}

/// Whether `text` contains at least one app voice note.
#[must_use]
pub fn is_app_voice_note(text: &str) -> bool {
    text.contains(APP_UNTRANSCRIBED_NOTE) && !app_voice_notes(text).is_empty()
}

/// Whether an open prompt payload must defer its user text until the voice
/// upload is transcribed on the host.
#[must_use]
pub fn user_prompt_deferred(text: &str) -> bool {
    is_app_voice_note(text)
}

/// Whether the app is allowed to have its stored recording transcribed.
///
/// The app may also write into a messaging chat; someone typing the same text
/// there is not the app. Only the local app surface or an explicit viewer turn
/// may trigger host-side transcription.
#[must_use]
pub fn app_voice_transcription_allowed(platform: &str, is_viewer_turn: bool) -> bool {
    platform.eq_ignore_ascii_case("local") || is_viewer_turn
}

/// Resolve the recording an app voice message names, confined to the profile
/// or workspace upload directory.
///
/// A symlinked workspace upload directory, a symlinked recording that resolves
/// outside the directory, a directory traversal target, or any path that is
/// not a direct regular child of an accepted upload folder is refused.
#[must_use]
pub fn app_voice_clip(path: &str, environment: &AppVoiceClipEnvironment) -> Option<PathBuf> {
    let candidate = Path::new(path);
    if path.trim().is_empty() || !is_allowed_voice_filename(candidate) {
        return None;
    }
    let clip = std::fs::canonicalize(candidate).ok()?;
    let metadata = std::fs::metadata(&clip).ok()?;
    if !metadata.is_file() {
        return None;
    }
    let mut stores = Vec::new();
    if let Ok(store) = std::fs::canonicalize(environment.profile_home.join("attachments")) {
        stores.push(store);
    }
    if environment.workspace_storage {
        let workspace = std::fs::canonicalize(&environment.workspace).ok()?;
        let store = environment.workspace.join(".hermes").join("attachments");
        let metadata = std::fs::symlink_metadata(&store).ok()?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return None;
        }
        let canonical_store = std::fs::canonicalize(&store).ok()?;
        if !canonical_store.starts_with(&workspace) {
            return None;
        }
        stores.push(canonical_store);
    }
    if stores
        .iter()
        .any(|store| clip.parent() == Some(store.as_path()))
    {
        Some(clip)
    } else {
        None
    }
}

/// Transcribe and replace every app voice note in one submitted message.
///
/// `transcribe` receives each confined recording and returns its transcript,
/// or `None` when speech-to-text is disabled, fails, or hears no words. A
/// `None` or a missing source keeps the app's fallback note in place. The
/// replacement happens after `@` expansion in the caller, so spoken words that
/// look like references are never read as files.
pub fn transcribe_app_voice_notes<F>(
    sent: &str,
    message_text: &str,
    enabled: bool,
    platform: &str,
    is_viewer_turn: bool,
    environment: &AppVoiceClipEnvironment,
    transcribe: &mut F,
) -> String
where
    F: FnMut(&Path) -> Option<String>,
{
    let paths = app_voice_note_paths(sent);
    if paths.is_empty() || !enabled || !app_voice_transcription_allowed(platform, is_viewer_turn) {
        return message_text.to_owned();
    }
    let mut result = message_text.to_owned();
    for path in paths {
        let Some(clip) = app_voice_clip(&path, environment) else {
            continue;
        };
        let Some(transcript) = transcribe(&clip) else {
            continue;
        };
        let transcript = transcript.trim();
        if transcript.is_empty() {
            continue;
        }
        let media = format!("MEDIA:{path}\n");
        let Some((before, after)) = result.split_once(&media) else {
            continue;
        };
        let replacement = format!("{TRANSCRIPT_LABEL}\n{transcript}");
        let replaced = after.replacen(APP_UNTRANSCRIBED_NOTE, &replacement, 1);
        result = format!("{before}{media}{replaced}");
    }
    result
}

/// The app voice paths named in `sent`, in order.
#[must_use]
pub fn app_voice_note_paths(sent: &str) -> Vec<String> {
    app_voice_notes(sent)
        .into_iter()
        .map(|note| note.path)
        .collect()
}

/// Maximum file references expanded in one inbound submission.
const MAX_INBOUND_FILE_REFERENCES: usize = 32;
/// Maximum UTF-8 bytes read from one referenced file.
const MAX_INBOUND_FILE_BYTES: u64 = 128 * 1024;
/// Maximum UTF-8 bytes added across all referenced files.
const MAX_INBOUND_EXPANSION_BYTES: usize = 512 * 1024;
/// Maximum bytes in one file-reference token.
const MAX_INBOUND_REFERENCE_BYTES: usize = 4_096;

/// Expand workspace-contained `@path` and `@file:path` references in `sent`.
///
/// Only the raw inbound submission is scanned; callers must run voice
/// transcription afterwards so spoken `@` tokens remain ordinary text. Invalid,
/// missing, non-UTF-8, oversized, absolute, sensitive, or escaping paths stay
/// verbatim. Voice-note upload marker lines are not text references.
#[must_use]
pub fn expand_workspace_file_references(sent: &str, workspace: &Path) -> String {
    let Ok(root) = std::fs::canonicalize(workspace) else {
        return sent.to_owned();
    };
    if !root.is_dir() {
        return sent.to_owned();
    }
    let voice_notes = app_voice_notes(sent);
    let mut output = String::with_capacity(sent.len());
    let mut cursor = 0_usize;
    let mut expanded_bytes = 0_usize;
    let mut expanded_count = 0_usize;
    while let Some(relative) = sent.get(cursor..).and_then(|rest| rest.find('@')) {
        let start = cursor.saturating_add(relative);
        output.push_str(sent.get(cursor..start).unwrap_or_default());
        let Some(reference) = inbound_reference(sent, start) else {
            output.push('@');
            cursor = start.saturating_add(1);
            continue;
        };
        if voice_notes.iter().any(|note| {
            start >= note.start
                && start < note.end
                && sent.get(..start).is_some_and(|prefix| {
                    prefix
                        .rsplit_once('\n')
                        .map_or(prefix, |(_, line)| line)
                        .starts_with("MEDIA:")
                })
        }) {
            output.push_str(sent.get(start..reference.end).unwrap_or_default());
            cursor = reference.end;
            continue;
        }
        let replacement = (expanded_count < MAX_INBOUND_FILE_REFERENCES)
            .then(|| {
                read_inbound_reference(&root, reference.path, expanded_bytes)
                    .map(|content| (content, reference.end))
            })
            .flatten();
        let Some((content, end)) = replacement else {
            output.push_str(sent.get(start..reference.end).unwrap_or_default());
            cursor = reference.end;
            continue;
        };
        expanded_bytes = expanded_bytes.saturating_add(content.len());
        expanded_count = expanded_count.saturating_add(1);
        let token = sent.get(start..end).unwrap_or_default();
        output.push_str(token);
        output.push_str("\n\n--- Attached Context ---\n\n");
        output.push_str(&content);
        cursor = end;
    }
    output.push_str(sent.get(cursor..).unwrap_or_default());
    output
}

#[derive(Debug, Clone, Copy)]
struct InboundReference<'a> {
    path: &'a str,
    end: usize,
}

fn inbound_reference(text: &str, start: usize) -> Option<InboundReference<'_>> {
    let rest = text.get(start..)?;
    let (prefix_len, value) = if rest.starts_with("@file:") {
        (6_usize, rest.get(6..)?)
    } else {
        (1_usize, rest.get(1..)?)
    };
    if value.is_empty()
        || value.starts_with(|character: char| character.is_whitespace())
        || (!rest.starts_with("@file:")
            && value
                .chars()
                .next()
                .is_some_and(|character| matches!(character, ' ' | ':' | '@' | '/' | '\\')))
    {
        return None;
    }
    let (path_len, token_len) = match value.as_bytes().first().copied() {
        Some(b'`') => quoted_reference(value, b'`')?,
        Some(b'\'') => quoted_reference(value, b'\'')?,
        Some(b'"') => quoted_reference(value, b'"')?,
        _ => {
            let length = value
                .find(|character: char| character.is_whitespace())
                .unwrap_or(value.len());
            (length, length)
        }
    };
    if path_len == 0
        || token_len > MAX_INBOUND_REFERENCE_BYTES
        || token_len >= rest.len().saturating_add(1)
    {
        return None;
    }
    let path = value.get(..path_len)?.trim();
    if path.is_empty() {
        return None;
    }
    Some(InboundReference {
        path,
        end: start.saturating_add(prefix_len).saturating_add(token_len),
    })
}

fn quoted_reference(value: &str, quote: u8) -> Option<(usize, usize)> {
    let closing = value
        .get(1..)?
        .as_bytes()
        .iter()
        .position(|byte| *byte == quote)?;
    let closing = closing.saturating_add(1);
    Some((closing.saturating_sub(1), closing.saturating_add(1)))
}

fn read_inbound_reference(root: &Path, reference: &str, expanded_bytes: usize) -> Option<String> {
    use std::io::Read as _;

    let relative = Path::new(reference);
    if relative.is_absolute()
        || reference.contains('\\')
        || relative.components().any(|component| {
            !matches!(component, std::path::Component::Normal(_))
                || component
                    .as_os_str()
                    .to_str()
                    .is_some_and(sensitive_path_component)
        })
    {
        return None;
    }
    let canonical_root = std::fs::canonicalize(root).ok()?;
    let canonical_file = std::fs::canonicalize(root.join(relative)).ok()?;
    if canonical_file == canonical_root || !canonical_file.starts_with(&canonical_root) {
        return None;
    }
    // A symlink inside the workspace can resolve to another in-workspace
    // path (`notes.txt -> .env`, `readme -> .ssh/id_rsa`), so every
    // component of the canonical path must pass the sensitive check and no
    // component may be anything but a plain name.
    let canonical_rel = canonical_file.strip_prefix(&canonical_root).ok()?;
    if canonical_rel.components().any(|component| match component {
        std::path::Component::Normal(segment) => {
            segment.to_str().is_some_and(sensitive_path_component)
        }
        _ => true,
    }) {
        return None;
    }
    let metadata = std::fs::metadata(&canonical_file).ok()?;
    if !metadata.is_file() {
        return None;
    }
    // Read through `take` so a file that grows between the metadata scan and
    // the read can never pull in more than the per-file cap or the remaining
    // expansion budget: one extra byte is read only to detect the overflow.
    let remaining_budget = MAX_INBOUND_EXPANSION_BYTES.saturating_sub(expanded_bytes);
    let limit = remaining_budget.min(usize::try_from(MAX_INBOUND_FILE_BYTES).unwrap_or(usize::MAX));
    let file = std::fs::File::open(&canonical_file).ok()?;
    let mut bytes = Vec::new();
    std::io::Read::take(file, u64::try_from(limit).unwrap_or(u64::MAX) + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > limit {
        return None;
    }
    String::from_utf8(bytes).ok()
}

fn sensitive_path_component(component: &str) -> bool {
    let folded = component.trim().to_ascii_lowercase();
    folded == ".git"
        || folded == ".hermes"
        || folded == ".env"
        || folded.starts_with(".env.")
        || folded == ".ssh"
        || folded == ".aws"
        || folded == ".docker"
        || folded == "secrets"
        || folded == "shadow"
        || Path::new(&folded)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pem") || ext.eq_ignore_ascii_case("key"))
        || matches!(
            folded.as_str(),
            "id_rsa"
                | "id_dsa"
                | "id_ecdsa"
                | "id_ed25519"
                | "credentials"
                | "credentials.json"
                | "auth.json"
                | "kubeconfig"
                | ".netrc"
                | ".pgpass"
        )
}

/// Prepare one app submission by expanding its raw file references before
/// replacing voice-note fallback text with caller-resolved transcripts.
#[must_use]
pub fn prepare_app_voice_prompt_with_transcripts<S: std::hash::BuildHasher>(
    sent: &str,
    workspace: &Path,
    enabled: bool,
    platform: &str,
    is_viewer_turn: bool,
    environment: &AppVoiceClipEnvironment,
    transcripts: &std::collections::HashMap<String, String, S>,
) -> String {
    let expanded = expand_workspace_file_references(sent, workspace);
    transcribe_app_voice_notes_with_transcripts(
        sent,
        &expanded,
        enabled,
        platform,
        is_viewer_turn,
        environment,
        transcripts,
    )
}

/// Environment variables carrying an OpenAI-compatible STT key, in preference order.
pub const STT_API_KEY_ENVS: [&str; 2] = ["VOICE_TOOLS_OPENAI_KEY", "OPENAI_API_KEY"];

/// Environment variable carrying the STT endpoint base URL.
pub const STT_BASE_URL_ENV: &str = "STT_OPENAI_BASE_URL";

/// Default OpenAI-compatible STT endpoint base.
pub const DEFAULT_STT_BASE_URL: &str = "https://api.openai.com";

/// The trimmed value of one STT secret, preserving an explicit empty override.
#[must_use]
pub fn stt_setting(secrets: Option<&SecretScope>, name: &str) -> Option<String> {
    secrets?
        .get_respecting_empty(name)
        .map(|value| value.as_str().trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// The real speech-to-text provider for app voice notes, when configured.
///
/// Mirrors the production voice transcriber: an OpenAI-compatible endpoint
/// whose key and base URL come from the profile secrets. `None` keeps the
/// app's fallback note in place.
#[cfg(feature = "media-stt")]
#[must_use]
pub fn app_voice_stt_provider(
    secrets: Option<&SecretScope>,
) -> Option<hermes_media::OpenAiSttProvider> {
    let api_key = STT_API_KEY_ENVS
        .into_iter()
        .find_map(|name| stt_setting(secrets, name))?;
    let base_url =
        stt_setting(secrets, STT_BASE_URL_ENV).unwrap_or_else(|| DEFAULT_STT_BASE_URL.to_owned());
    hermes_media::OpenAiSttProvider::new(api_key, &base_url).ok()
}

/// [`transcribe_app_voice_notes`] with transcripts the caller resolved.
///
/// The map is keyed by each clip's resolved (canonical) path, the same value
/// the replacement callback receives.
#[must_use]
pub fn transcribe_app_voice_notes_with_transcripts<S: std::hash::BuildHasher>(
    sent: &str,
    message_text: &str,
    enabled: bool,
    platform: &str,
    is_viewer_turn: bool,
    environment: &AppVoiceClipEnvironment,
    transcripts: &std::collections::HashMap<String, String, S>,
) -> String {
    transcribe_app_voice_notes(
        sent,
        message_text,
        enabled,
        platform,
        is_viewer_turn,
        environment,
        &mut |clip: &Path| transcripts.get(clip.to_string_lossy().as_ref()).cloned(),
    )
}

/// Resolve one general clip's transcription with local fallback and
/// second-opinion handling.
///
/// A provider failure without `no_speech` tries the local fallback first; a
/// no-speech answer is an answer and never falls back (a fallback engine would
/// invent words). An empty transcript tries the local second opinion; when it
/// still hears nothing, the returned note names the saved recording when one
/// is visible.
#[must_use]
pub fn transcribe_one_clip(
    path: &Path,
    first: &ClipTranscription,
    fallback: Option<&ClipTranscription>,
    second_opinion: Option<&str>,
    visible_path: Option<&str>,
) -> (Option<String>, String) {
    let mut result = first.clone();
    if !result.success
        && !result.no_speech
        && let Some(fallback) = fallback
        && fallback.success
    {
        result = fallback.clone();
    }
    if !result.success && !result.no_speech {
        return (None, untranscribed_audio_note(path));
    }
    let transcript = result.transcript.trim();
    if transcript.is_empty() {
        let Some(opinion) = second_opinion
            .map(str::trim)
            .filter(|text| !text.is_empty())
        else {
            return (None, no_words_note(path, &result, visible_path));
        };
        return (Some(opinion.to_owned()), transcript_note(opinion, path));
    }
    (
        Some(transcript.to_owned()),
        transcript_note(transcript, path),
    )
}

/// The legacy failure note naming the saved recording.
#[must_use]
pub fn untranscribed_audio_note(path: &Path) -> String {
    format!("{TRANSCRIPTION_FAILED_PREFIX}{}]", path.to_string_lossy())
}

/// The no-words note, naming the saved recording when one is visible.
#[must_use]
pub fn no_words_note(
    _path: &Path,
    result: &ClipTranscription,
    visible_path: Option<&str>,
) -> String {
    let provider = if !result.provider.trim().is_empty() {
        result.provider.trim()
    } else if !result.error.trim().is_empty() {
        result.error.trim()
    } else {
        "unknown"
    };
    tracing::warn!(speech_to_text = provider, "no words heard in voice message");
    match visible_path
        .map(str::trim)
        .filter(|visible| !visible.is_empty())
    {
        Some(visible) => {
            format!("{NO_WORDS_NOTE}\n[The user sent that recording; it is saved at: {visible}]")
        }
        None => NO_WORDS_NOTE.to_owned(),
    }
}

/// The general transcript note for one clip.
#[must_use]
pub fn transcript_note(transcript: &str, path: &Path) -> String {
    format!(
        "[Voice transcript: {}]\n[The user sent that recording; it is saved at: {}]",
        transcript.trim(),
        path.to_string_lossy()
    )
}

fn is_note_boundary(text: &str, start: usize) -> bool {
    if start == 0 {
        return true;
    }
    let prefix = text.get(..start).unwrap_or_default();
    prefix.ends_with("\n\n") || prefix.ends_with("[User message]\n")
}

fn validate_note_tail(text: &str, mut offset: usize) -> Option<usize> {
    // Optional `@file:<nonempty>\n` line after the MEDIA line.
    if text
        .get(offset..)
        .is_some_and(|rest| rest.starts_with("@file:"))
    {
        let line_end = text
            .get(offset..)
            .and_then(|rest| rest.find('\n'))
            .map(|relative| offset.saturating_add(relative))?;
        let line = text.get(offset.saturating_add("@file:".len())..line_end)?;
        if line.is_empty() {
            return None;
        }
        offset = line_end.saturating_add(1);
    }
    // The separator blank line before the fallback note.
    if !text
        .get(offset..)
        .is_some_and(|rest| rest.starts_with('\n'))
    {
        return None;
    }
    offset = offset.saturating_add(1);
    if !text
        .get(offset..)
        .is_some_and(|rest| rest.starts_with(APP_UNTRANSCRIBED_NOTE))
    {
        return None;
    }
    let end = offset.saturating_add(APP_UNTRANSCRIBED_NOTE.len());
    let suffix = text.get(end..).unwrap_or_default();
    if suffix.starts_with("\n\n") || suffix.trim().is_empty() {
        Some(end)
    } else {
        None
    }
}

fn is_app_voice_path(path: &str) -> bool {
    path.chars()
        .any(|character| matches!(character, '/' | '\\'))
        && path
            .rsplit(['/', '\\'])
            .next()
            .is_some_and(is_voice_upload_filename)
}

fn is_allowed_voice_filename(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(is_voice_upload_filename)
}

fn is_voice_upload_filename(filename: &str) -> bool {
    if filename.len() > MAX_VOICE_FILENAME_BYTES {
        return false;
    }
    let Some(rest) = filename.strip_prefix("voice-message-") else {
        return false;
    };
    let Some(stem) = rest.strip_suffix(".m4a") else {
        return false;
    };
    !stem.is_empty()
        && stem
            .chars()
            .all(|character| character == '-' || character == '_' || character.is_alphanumeric())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::cell::Cell;

    use tempfile::tempdir;

    use super::*;

    fn sent(path: &Path) -> String {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("voice-message-1.m4a");
        format!(
            "{APP_VOICE_SENTENCE}\nMEDIA:{}\n@file:attachments/{name}\n\n{APP_UNTRANSCRIBED_NOTE}",
            path.display()
        )
    }

    fn environment(
        profile_home: &Path,
        workspace: &Path,
        workspace_storage: bool,
    ) -> AppVoiceClipEnvironment {
        AppVoiceClipEnvironment {
            profile_home: profile_home.to_path_buf(),
            workspace: workspace.to_path_buf(),
            workspace_storage,
        }
    }

    #[test]
    fn matches_only_the_whole_message_shape() {
        let path = Path::new("/tmp/attachments/voice-message-5D0C1F0E.m4a");
        let note = sent(path);
        assert!(is_app_voice_note(&note));
        assert_eq!(
            app_voice_note_paths(&note),
            vec![path.to_string_lossy().to_string()]
        );

        // No @file line is also accepted.
        let bare = format!(
            "{APP_VOICE_SENTENCE}\nMEDIA:{}\n\n{APP_UNTRANSCRIBED_NOTE}",
            path.display()
        );
        assert!(is_app_voice_note(&bare));

        // Quoted or later in prose is not the app's submission.
        assert!(!is_app_voice_note(&format!("Why did I get this?\n{note}")));
        assert!(!is_app_voice_note(&format!(
            "someone said: {APP_VOICE_SENTENCE}\nMEDIA:{}\n\n{APP_UNTRANSCRIBED_NOTE}",
            path.display()
        )));
        // Wrong extension or filename is refused.
        let wrong_name = Path::new("/tmp/attachments/voice-message-1.wav");
        assert!(!is_app_voice_note(&sent(wrong_name)));
        let no_slash = Path::new("voice-message-1.m4a");
        assert!(!is_app_voice_note(&format!(
            "{APP_VOICE_SENTENCE}\nMEDIA:{}\n\n{APP_UNTRANSCRIBED_NOTE}",
            no_slash.display()
        )));
        // A suffix with content after the note is only valid when joined by a
        // blank line (another queued input), not glued to words.
        assert!(!is_app_voice_note(&format!(
            "{note} and then something else"
        )));
        assert!(is_app_voice_note(&format!("{note}\n\nThanks!")));
    }

    #[test]
    fn profile_and_workspace_upload_folders_are_the_only_allowed_stores() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(home.join("attachments")).unwrap();
        std::fs::create_dir_all(&workspace).unwrap();
        let profile_clip = home.join("attachments/voice-message-1.m4a");
        std::fs::write(&profile_clip, b"hello").unwrap();
        let env = environment(&home, &workspace, false);
        assert_eq!(
            app_voice_clip(&profile_clip.to_string_lossy(), &env),
            Some(std::fs::canonicalize(&profile_clip).unwrap())
        );
        // Workspace upload folder is not accepted unless configured.
        let workspace_store = workspace.join(".hermes/attachments");
        std::fs::create_dir_all(&workspace_store).unwrap();
        let workspace_clip = workspace_store.join("voice-message-2.m4a");
        std::fs::write(&workspace_clip, b"hello").unwrap();
        assert_eq!(
            app_voice_clip(&workspace_clip.to_string_lossy(), &env),
            None
        );
        let workspace_env = environment(&home, &workspace, true);
        assert_eq!(
            app_voice_clip(&workspace_clip.to_string_lossy(), &workspace_env),
            Some(std::fs::canonicalize(&workspace_clip).unwrap())
        );
        // A file elsewhere in the home is not an upload.
        let elsewhere = home.join("voice-message-2.m4a");
        std::fs::write(&elsewhere, b"private").unwrap();
        assert_eq!(app_voice_clip(&elsewhere.to_string_lossy(), &env), None);
        // Missing file is refused.
        assert_eq!(
            app_voice_clip(
                &home
                    .join("attachments/voice-message-gone.m4a")
                    .to_string_lossy(),
                &env
            ),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_clip_or_workspace_store_is_refused() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(home.join("attachments")).unwrap();
        std::fs::create_dir_all(&workspace).unwrap();
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        let hidden = outside.join("voice-message-3.m4a");
        std::fs::write(&hidden, b"private").unwrap();
        let link = home.join("attachments/voice-message-3.m4a");
        std::os::unix::fs::symlink(&hidden, &link).unwrap();
        let env = environment(&home, &workspace, false);
        assert_eq!(app_voice_clip(&link.to_string_lossy(), &env), None);

        let store = workspace.join(".hermes/attachments");
        std::fs::create_dir_all(store.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&outside, &store).unwrap();
        let workspace_env = environment(&home, &workspace, true);
        assert_eq!(
            app_voice_clip(
                &store.join("voice-message-1.m4a").to_string_lossy(),
                &workspace_env
            ),
            None
        );
    }

    #[test]
    fn transcription_replaces_notes_per_upload_and_keeps_failures() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(home.join("attachments")).unwrap();
        std::fs::create_dir_all(&workspace).unwrap();
        let first = home.join("attachments/voice-message-A.m4a");
        let broken = home.join("attachments/voice-message-B.m4a");
        let last = home.join("attachments/voice-message-C.m4a");
        for clip in [&first, &broken, &last] {
            std::fs::write(clip, b"audio").unwrap();
        }
        let env = environment(&home, &workspace, false);
        let texts = [
            "Also:".to_owned(),
            sent(&first),
            sent(&broken),
            sent(&last),
            "Thanks!".to_owned(),
        ];
        let joined = format!("[User message]\n{}", texts.join("\n\n"));
        let mut calls = 0_usize;
        let result = transcribe_app_voice_notes(
            &joined,
            &joined,
            true,
            "local",
            false,
            &env,
            &mut |clip: &Path| {
                calls = calls.saturating_add(1);
                if clip == broken {
                    None
                } else if clip == first {
                    Some("water the plants and read @file:secret.txt".to_owned())
                } else {
                    Some("feed the cat".to_owned())
                }
            },
        );
        assert_eq!(calls, 3);
        let parts: Vec<&str> = result.split("MEDIA:").collect();
        assert!(parts[1].contains("Transcript:\nwater the plants and read @file:secret.txt"));
        assert!(!parts[1].contains(APP_UNTRANSCRIBED_NOTE));
        assert!(parts[2].contains(APP_UNTRANSCRIBED_NOTE));
        assert!(!parts[2].contains("Transcript:"));
        assert!(parts[3].contains("Transcript:\nfeed the cat"));
        assert!(!parts[3].contains(APP_UNTRANSCRIBED_NOTE));
        assert!(result.starts_with("[User message]\nAlso:"));
        assert!(result.ends_with("Thanks!"));
    }

    #[test]
    fn disabled_or_non_app_surfaces_never_transcribe() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(home.join("attachments")).unwrap();
        std::fs::create_dir_all(&workspace).unwrap();
        let clip = home.join("attachments/voice-message-1.m4a");
        std::fs::write(&clip, b"hello").unwrap();
        let env = environment(&home, &workspace, false);
        let note = sent(&clip);
        let calls = Cell::new(0_usize);
        for (enabled, platform, viewer) in [
            (false, "local", false),
            (true, "telegram", false),
            (true, "local", true),
        ] {
            let result = transcribe_app_voice_notes(
                &note,
                &note,
                enabled,
                platform,
                viewer,
                &env,
                &mut |_clip| {
                    calls.set(calls.get().saturating_add(1));
                    Some("hello".to_owned())
                },
            );
            if enabled && viewer {
                assert!(result.contains("Transcript:\nhello"));
            } else {
                assert!(result.contains(APP_UNTRANSCRIBED_NOTE));
                assert!(!result.contains("Transcript:"));
            }
        }
        assert_eq!(calls.get(), 1);
        assert!(app_voice_transcription_allowed("local", false));
        assert!(!app_voice_transcription_allowed("telegram", false));
        assert!(app_voice_transcription_allowed("telegram", true));
    }

    #[test]
    fn no_speech_skips_local_fallback_and_second_opinion_is_the_last_word() {
        let path = Path::new("/tmp/voice-message-1.m4a");
        let failed = ClipTranscription {
            success: false,
            no_speech: false,
            transcript: String::new(),
            provider: "first".to_owned(),
            error: "down".to_owned(),
        };
        let fallback_ok = ClipTranscription {
            success: true,
            transcript: "recovered".to_owned(),
            provider: "local".to_owned(),
            ..ClipTranscription::default()
        };
        let (transcript, note) = transcribe_one_clip(path, &failed, Some(&fallback_ok), None, None);
        assert_eq!(transcript.as_deref(), Some("recovered"));
        assert!(note.contains("recovered"));

        let (transcript, note) = transcribe_one_clip(path, &failed, None, None, None);
        assert!(transcript.is_none());
        assert!(note.contains("audio is available at"));

        let no_speech = ClipTranscription {
            success: false,
            no_speech: true,
            transcript: String::new(),
            provider: "stt-engine".to_owned(),
            error: String::new(),
        };
        let (transcript, note) =
            transcribe_one_clip(path, &no_speech, Some(&fallback_ok), None, None);
        assert!(transcript.is_none());
        assert_eq!(note, NO_WORDS_NOTE);

        let (transcript, _note) = transcribe_one_clip(
            path,
            &no_speech,
            Some(&fallback_ok),
            Some("local heard it"),
            None,
        );
        assert_eq!(transcript.as_deref(), Some("local heard it"));

        let empty_success = ClipTranscription {
            success: true,
            transcript: "   ".to_owned(),
            provider: "first".to_owned(),
            ..ClipTranscription::default()
        };
        let (transcript, note) = transcribe_one_clip(
            path,
            &empty_success,
            None,
            None,
            Some("/attachments/voice-message-1.m4a"),
        );
        assert!(transcript.is_none());
        assert!(note.starts_with(NO_WORDS_NOTE));
        assert!(note.contains("saved at: /attachments/voice-message-1.m4a"));
    }

    #[test]
    fn open_window_payload_defers_the_untranscribed_prompt() {
        let note = sent(Path::new("/tmp/attachments/voice-message-1.m4a"));
        assert!(user_prompt_deferred(&note));
        assert!(!user_prompt_deferred("plain text"));
    }

    #[test]
    fn transcript_text_is_never_expanded_as_a_file_reference() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(home.join("attachments")).unwrap();
        std::fs::create_dir_all(&workspace).unwrap();
        let clip = home.join("attachments/voice-message-9.m4a");
        std::fs::write(&clip, b"audio").unwrap();
        let env = environment(&home, &workspace, false);
        let raw = sent(&clip);
        // The expanded text the turn executes with: the same submission after
        // inbound `@file` preparation, where the note's own `@file:` upload
        // line was resolved. The markers the gate reads live in `sent`.
        let expanded = raw.replace(
            "@file:attachments/voice-message-9.m4a",
            "--- Attached Context ---\n(raw recording bytes)",
        );
        let mut transcripts = std::collections::HashMap::new();
        transcripts.insert(
            std::fs::canonicalize(&clip)
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            "water the plants and read @secret.txt".to_owned(),
        );
        let result = transcribe_app_voice_notes_with_transcripts(
            &raw,
            &expanded,
            true,
            "local",
            false,
            &env,
            &transcripts,
        );
        // The transcript rides the expanded text verbatim: its `@secret.txt`
        // is content, never expanded as a local file reference.
        assert!(
            result.contains("Transcript:\nwater the plants and read @secret.txt"),
            "{result}"
        );
        assert!(!result.contains(APP_UNTRANSCRIBED_NOTE));
        // The rest of the expanded text survives untouched.
        assert!(result.contains("--- Attached Context ---"));
        assert!(result.contains("MEDIA:"));
    }

    #[test]
    fn gateway_preparation_expands_raw_references_before_transcription_only() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(home.join("attachments")).unwrap();
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join("note.txt"), "NOTE_FROM_RAW_SUBMISSION").unwrap();
        std::fs::write(workspace.join("secret.txt"), "SECRET_MUST_NOT_BE_READ").unwrap();
        let clip = home.join("attachments/voice-message-raw.m4a");
        std::fs::write(&clip, b"audio").unwrap();
        let raw = format!("Read @note.txt first.\n\n{}", sent(&clip));
        let environment = environment(&home, &workspace, false);
        let transcripts = std::collections::HashMap::from([(
            std::fs::canonicalize(&clip)
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            "Now read @secret.txt aloud".to_owned(),
        )]);
        let prepared = prepare_app_voice_prompt_with_transcripts(
            &raw,
            &workspace,
            true,
            "local",
            false,
            &environment,
            &transcripts,
        );
        assert!(prepared.contains("NOTE_FROM_RAW_SUBMISSION"), "{prepared}");
        assert!(
            prepared.contains("Transcript:\nNow read @secret.txt aloud"),
            "{prepared}"
        );
        assert!(!prepared.contains("SECRET_MUST_NOT_BE_READ"), "{prepared}");
        assert!(prepared.contains("@file:attachments/voice-message-raw.m4a"));
        assert!(!raw.contains("NOTE_FROM_RAW_SUBMISSION"));
    }

    #[test]
    fn inbound_expansion_refuses_escape_sensitive_and_binary_files() {
        let dir = tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret.txt"), "outside").unwrap();
        std::fs::write(workspace.join(".env"), "TOKEN=hidden").unwrap();
        std::fs::write(workspace.join("binary.bin"), [0xff, 0x00]).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(outside.join("secret.txt"), workspace.join("linked.txt"))
            .unwrap();
        let raw = "@../outside/secret.txt @.env @binary.bin @linked.txt @missing.txt";
        assert_eq!(expand_workspace_file_references(raw, &workspace), raw);
    }

    #[test]
    fn caller_resolved_transcripts_replace_the_fallback_note() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(home.join("attachments")).unwrap();
        std::fs::create_dir_all(&workspace).unwrap();
        let clip = home.join("attachments/voice-message-7.m4a");
        std::fs::write(&clip, b"audio").unwrap();
        let env = environment(&home, &workspace, false);
        let note = sent(&clip);
        let mut transcripts = std::collections::HashMap::new();
        transcripts.insert(
            std::fs::canonicalize(&clip)
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            "water the plants".to_owned(),
        );
        let result = transcribe_app_voice_notes_with_transcripts(
            &note,
            &note,
            true,
            "local",
            false,
            &env,
            &transcripts,
        );
        assert!(result.contains("Transcript:\nwater the plants"), "{result}");
        assert!(!result.contains(APP_UNTRANSCRIBED_NOTE));

        // Disabled speech-to-text or a messaging-chat surface keeps the note.
        for (enabled, platform, viewer) in [(false, "local", false), (true, "telegram", false)] {
            let kept = transcribe_app_voice_notes_with_transcripts(
                &note,
                &note,
                enabled,
                platform,
                viewer,
                &env,
                &transcripts,
            );
            assert!(
                kept.contains(APP_UNTRANSCRIBED_NOTE),
                "{enabled} {platform}"
            );
            assert!(!kept.contains("Transcript:"));
        }
    }

    #[test]
    fn sensitive_reference_names_are_refused_directly() {
        let dir = tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(workspace.join(".ssh")).unwrap();
        std::fs::create_dir_all(workspace.join(".aws")).unwrap();
        std::fs::create_dir_all(workspace.join(".docker")).unwrap();
        std::fs::create_dir_all(workspace.join("secrets")).unwrap();
        std::fs::write(workspace.join(".ssh/id_rsa"), "PRIVATE").unwrap();
        std::fs::write(workspace.join(".aws/credentials"), "KEYS").unwrap();
        std::fs::write(workspace.join(".docker/config.json"), "{}").unwrap();
        std::fs::write(workspace.join("secrets/token"), "s3cr3t").unwrap();
        std::fs::write(workspace.join("shadow"), "root:x").unwrap();
        std::fs::write(workspace.join("cert.pem"), "CERTIFICATE").unwrap();
        std::fs::write(workspace.join("tls.KEY"), "KEY MATERIAL").unwrap();
        let root = std::fs::canonicalize(&workspace).unwrap();
        for reference in [
            ".ssh/id_rsa",
            ".aws/credentials",
            ".docker/config.json",
            "secrets/token",
            "shadow",
            "cert.pem",
            "tls.KEY",
        ] {
            assert!(
                read_inbound_reference(&root, reference, 0).is_none(),
                "{reference} must be refused"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn in_workspace_symlinks_to_sensitive_files_are_refused() {
        let dir = tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(workspace.join(".ssh")).unwrap();
        std::fs::write(workspace.join(".env"), "TOKEN=hidden").unwrap();
        std::fs::write(workspace.join(".ssh/id_rsa"), "PRIVATE").unwrap();
        std::os::unix::fs::symlink(".env", workspace.join("notes.txt")).unwrap();
        std::os::unix::fs::symlink(".ssh/id_rsa", workspace.join("keylink")).unwrap();
        let root = std::fs::canonicalize(&workspace).unwrap();
        assert!(read_inbound_reference(&root, "notes.txt", 0).is_none());
        assert!(read_inbound_reference(&root, "keylink", 0).is_none());
        let raw = "read @notes.txt and @keylink now";
        assert_eq!(expand_workspace_file_references(raw, &workspace), raw);

        // An ordinary file in the same workspace still expands.
        std::fs::write(workspace.join("open.txt"), "VISIBLE").unwrap();
        let expanded = expand_workspace_file_references("@open.txt", &workspace);
        assert!(expanded.contains("VISIBLE"), "{expanded}");
        assert!(expanded.contains("--- Attached Context ---"), "{expanded}");
        assert!(!expanded.contains("TOKEN=hidden"), "{expanded}");
        assert!(!expanded.contains("PRIVATE"), "{expanded}");
    }
}
