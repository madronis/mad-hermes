//! Attachments and voice notes for a gateway `/bg` background task.
//!
//! Pure-Rust port of upstream `d45443626bc` and `f0a869a734a` across
//! `gateway/run_background.py`, `gateway/run_inbound.py`,
//! `gateway/run_inbound_transcription.py`, and `gateway/slash_commands.py`.
//! A background task takes no native chat media: a picture is described into
//! text, a voice note is transcribed, an audio file or video is named by its
//! path, and a quoted reply's attachments are marked as context from the
//! replied-to message rather than the sender's request.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

/// Prefix of a relay-generated temporary media basename.
const RELAY_MEDIA_PREFIX: &str = "relay_media_";

/// Display name used when a relay temp name carries no original filename.
const UNKNOWN_ATTACHMENT_NAME: &str = "(original filename unknown)";

/// Maximum filename characters retained in a display name.
const MAX_ATTACHMENT_NAME_CHARS: usize = 255;

/// Message-level type an inbound gateway message declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackgroundMessageType {
    /// Plain text message.
    #[default]
    Text,
    /// Voice note eligible for speech-to-text.
    Voice,
    /// Audio file attachment (never treated as speech-to-text input).
    Audio,
    /// Photo message.
    Photo,
    /// Document attachment.
    Document,
    /// Video message.
    Video,
}

/// Where one inbound attachment came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundAttachmentOrigin {
    /// The sender attached it directly.
    Sender,
    /// It arrived in a forwarded message.
    Forwarded,
    /// It came from the message the sender replied to.
    Quoted,
}

/// One attachment on the message that invoked `/bg`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundAttachment {
    /// Local cached path or remote URL.
    pub path: String,
    /// Per-attachment MIME type, when the adapter supplied one.
    pub media_type: String,
    /// Original filename supplied by the adapter, when any.
    pub original_name: String,
    /// Whether the attachment is the sender's, forwarded, or quoted.
    pub origin: BackgroundAttachmentOrigin,
    /// Whether the adapter already merged this file's text into the message.
    pub text_inlined: bool,
}

/// The inbound message that invoked `/bg`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BackgroundMessage {
    /// Message-level media type, used only when an attachment has no MIME.
    pub message_type: BackgroundMessageType,
    /// Adapter-provided attachment note appended to the prompt.
    pub attachment_note: Option<String>,
    /// Attachments in transport order.
    pub attachments: Vec<BackgroundAttachment>,
}

/// Inbound media paths split by how a chat turn treats each attachment.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClassifiedBackgroundMedia {
    /// Images to describe with vision enrichment.
    pub images: Vec<String>,
    /// Speech-to-text voice clips.
    pub voice_clips: Vec<String>,
    /// Audio files named by path, never transcribed as the sender.
    pub audio_files: Vec<String>,
    /// Videos named by path.
    pub videos: Vec<String>,
}

fn normalized_mime(attachment: &BackgroundAttachment) -> String {
    attachment.media_type.trim().to_ascii_lowercase()
}

fn is_image(attachment: &BackgroundAttachment, message_type: BackgroundMessageType) -> bool {
    let mime = normalized_mime(attachment);
    if mime.is_empty() {
        message_type == BackgroundMessageType::Photo
    } else {
        mime.starts_with("image/")
    }
}

fn is_audio(attachment: &BackgroundAttachment, message_type: BackgroundMessageType) -> bool {
    let mime = normalized_mime(attachment);
    if mime.is_empty() {
        matches!(
            message_type,
            BackgroundMessageType::Voice | BackgroundMessageType::Audio
        )
    } else {
        mime.starts_with("audio/")
    }
}

fn is_stt_input(attachment: &BackgroundAttachment, message_type: BackgroundMessageType) -> bool {
    if matches!(
        message_type,
        BackgroundMessageType::Audio | BackgroundMessageType::Document
    ) {
        return false;
    }
    let mime = normalized_mime(attachment);
    mime.starts_with("audio/")
        || (message_type == BackgroundMessageType::Voice
            && (mime.is_empty() || mime == "application/octet-stream"))
}

fn is_video(attachment: &BackgroundAttachment, message_type: BackgroundMessageType) -> bool {
    let mime = normalized_mime(attachment);
    if mime.is_empty() {
        message_type == BackgroundMessageType::Video
    } else {
        mime.starts_with("video/")
    }
}

/// Split the message's attachments by how a chat turn treats each one.
///
/// A per-attachment MIME wins over the message-level type, so a document sent
/// beside an image is never routed as an image. Audio on an `AUDIO` or
/// `DOCUMENT` message is an audio file, never speech-to-text input. When
/// `pending_stt_prepared` is true the voice clips were already prepared.
#[must_use]
pub fn classify_media(
    message: &BackgroundMessage,
    pending_stt_prepared: bool,
) -> ClassifiedBackgroundMedia {
    let mut classified = ClassifiedBackgroundMedia::default();
    for attachment in &message.attachments {
        if is_image(attachment, message.message_type) {
            classified.images.push(attachment.path.clone());
        }
        if is_audio(attachment, message.message_type) {
            if matches!(
                message.message_type,
                BackgroundMessageType::Audio | BackgroundMessageType::Document
            ) {
                classified.audio_files.push(attachment.path.clone());
            } else if !pending_stt_prepared && is_stt_input(attachment, message.message_type) {
                classified.voice_clips.push(attachment.path.clone());
            }
        }
        if is_video(attachment, message.message_type) {
            classified.videos.push(attachment.path.clone());
        }
    }
    classified
}

fn is_format_control(character: char) -> bool {
    matches!(
        character,
        '\u{00ad}'
            | '\u{061c}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206f}'
            | '\u{feff}'
    )
}

fn clean_attachment_filename(raw: &str) -> String {
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let filtered: String = base
        .chars()
        .filter(|character| !character.is_control() && !is_format_control(*character))
        .collect();
    let trimmed = filtered.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return String::new();
    }
    if trimmed.chars().count() <= MAX_ATTACHMENT_NAME_CHARS {
        return trimmed.to_owned();
    }
    let extension = trimmed
        .rsplit_once('.')
        .filter(|(stem, extension)| !stem.is_empty() && extension.chars().count() <= 16)
        .map(|(_, extension)| extension);
    let keep = match extension {
        Some(extension) => MAX_ATTACHMENT_NAME_CHARS.saturating_sub(extension.chars().count() + 1),
        None => MAX_ATTACHMENT_NAME_CHARS,
    };
    let stem: String = trimmed.chars().take(keep).collect();
    match extension {
        Some(extension) => format!("{stem}.{extension}"),
        None => stem,
    }
}

fn sanitize_display_name(name: &str) -> String {
    name.chars()
        .map(|character| {
            if character.is_alphanumeric() || matches!(character, '_' | '.' | '-' | ' ') {
                character
            } else {
                '_'
            }
        })
        .collect()
}

/// Display-safe attachment name, never a relay temporary or storage path.
///
/// The adapter's original filename wins when usable. A relay temp basename
/// with no original name reports the unknown-filename placeholder; any other
/// basename falls back to its suffix after generated numeric prefixes.
#[must_use]
pub fn attachment_display_name(path: &str, original_name: &str) -> String {
    let basename = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let mut name = clean_attachment_filename(original_name);
    if name.is_empty() {
        if basename.starts_with(RELAY_MEDIA_PREFIX) {
            return UNKNOWN_ATTACHMENT_NAME.to_owned();
        }
        let mut parts = basename.splitn(3, '_');
        let first = parts.next();
        let second = parts.next();
        let third = parts.next();
        name = match (first, second, third) {
            (Some(_), Some(_), Some(rest)) => rest.to_owned(),
            _ => basename.to_owned(),
        };
    }
    sanitize_display_name(&name)
}

fn visible_agent_path(path: &str) -> Option<&str> {
    (!path.is_empty() && !path.contains("://")).then_some(path)
}

/// Render a transcript note or the neutral untranscribed marker for one clip.
#[must_use]
pub fn audio_marker(transcript: Option<&str>, path: &str) -> String {
    let visible = visible_agent_path(path);
    if let Some(transcript) = transcript {
        let location = visible.unwrap_or("unavailable in this sandbox");
        return format!("\"{transcript}\"\n[User sent audio: {location}]");
    }
    let location = visible.map_or_else(
        || "unavailable in this sandbox".to_owned(),
        |path| format!("available at: {path}"),
    );
    format!("[voice message could not be transcribed automatically; the audio is {location}]")
}

fn join_nonempty(parts: &[&str]) -> String {
    parts
        .iter()
        .map(|part| part.trim())
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn prepend_prefix(prefix: &str, text: &str) -> String {
    if text.trim().is_empty() {
        prefix.to_owned()
    } else {
        format!("{prefix}\n\n{text}")
    }
}

/// Build the context note for one non-media document attachment.
#[must_use]
pub fn build_document_context_note(
    display_name: &str,
    agent_path: Option<&str>,
    mime_type: &str,
    content_inlined: bool,
) -> String {
    let mime = mime_type.to_ascii_lowercase();
    let Some(path) = agent_path else {
        let inline = if content_inlined {
            " Its content has been included below."
        } else {
            ""
        };
        return format!(
            "[The user sent a document: '{display_name}'. File unavailable in this sandbox.{inline}]"
        );
    };
    if mime.starts_with("text/") && content_inlined {
        return format!(
            "[The user sent a text document: '{display_name}'. Its content has been included below. The file is also saved at: {path}]"
        );
    }
    if mime.starts_with("text/") {
        return format!(
            "[The user sent a text document: '{display_name}'. It is saved at: {path}. Its content is not inlined here. Read the cached file yourself before answering when the user's request involves its contents.]"
        );
    }
    format!(
        "[The user sent a document: '{display_name}'. It is saved at: {path}. Its text is not inlined here (it's a binary format such as PDF or DOCX). To read it, extract the document's text yourself \u{2014} for example with the terminal tool or the pdf skill's OCR support \u{2014} before answering, instead of asking the user to paste the contents.]"
    )
}

fn extension_is_text(path: &str) -> bool {
    let Some((_, extension)) = path.rsplit_once('.') else {
        return false;
    };
    let extension = extension.to_ascii_lowercase();
    matches!(
        extension.as_str(),
        "txt"
            | "md"
            | "csv"
            | "log"
            | "json"
            | "xml"
            | "yaml"
            | "yml"
            | "toml"
            | "ini"
            | "cfg"
            | "html"
            | "htm"
            | "css"
            | "js"
            | "mjs"
            | "ts"
            | "tsx"
            | "jsx"
            | "py"
            | "rs"
            | "go"
            | "java"
            | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "sh"
            | "bash"
            | "zsh"
            | "sql"
            | "rst"
    )
}

fn fallback_document_mime(path: &str) -> &'static str {
    if extension_is_text(path) {
        "text/plain"
    } else {
        "application/octet-stream"
    }
}

fn original_names(message: &BackgroundMessage) -> BTreeMap<String, String> {
    message
        .attachments
        .iter()
        .filter(|attachment| !attachment.original_name.is_empty())
        .map(|attachment| (attachment.path.clone(), attachment.original_name.clone()))
        .collect()
}

/// Prepend one path-pointing note per audio-file and video attachment.
///
/// File contents are never inlined: the agent must open or analyze the path
/// itself instead of asking the user to describe the attachment.
#[must_use]
pub fn prepend_inbound_media_file_notes(
    message_text: &str,
    audio_file_paths: &[String],
    video_paths: &[String],
    names: &BTreeMap<String, String>,
) -> String {
    let mut text = message_text.to_owned();
    let kinds = [
        (
            "an audio file attachment",
            "audio",
            "transcribe or process",
            "a transcription or media tool",
            audio_file_paths,
        ),
        (
            "a video attachment",
            "video",
            "inspect or process",
            "a video analysis or media tool",
            video_paths,
        ),
    ];
    for (kind, noun, verb, tool, paths) in kinds {
        for path in paths {
            let original = names.get(path).map_or("", String::as_str);
            let display = attachment_display_name(path, original);
            if let Some(agent_path) = visible_agent_path(path) {
                text = format!(
                    "[The user sent {kind}: '{display}'. It is saved at: {agent_path}. Its content is not inlined here. If the user's request involves what the {noun} contains, {verb} it yourself \u{2014} for example by passing the path to {tool} \u{2014} instead of asking the user to describe it. Only ask what to do with it if their intent is genuinely unclear.]\n\n{text}"
                );
            } else {
                text = format!(
                    "[The user sent {kind}: '{display}'. File unavailable in this sandbox.]\n\n{text}"
                );
            }
        }
    }
    text
}

/// Prepend a context note per non-media attachment.
///
/// Anything not classified as image, audio, or video is a document. Only an
/// adapter that injected the file's text sets `text_inlined`, so an unflagged
/// file tells the agent to read the path itself.
#[must_use]
pub fn prepend_inbound_document_notes(message: &BackgroundMessage, message_text: &str) -> String {
    let mut text = message_text.to_owned();
    for attachment in &message.attachments {
        if is_image(attachment, message.message_type)
            || is_audio(attachment, message.message_type)
            || is_video(attachment, message.message_type)
        {
            continue;
        }
        let mime = normalized_mime(attachment);
        let mime = if mime.is_empty() || mime == "application/octet-stream" {
            fallback_document_mime(&attachment.path).to_owned()
        } else {
            mime
        };
        let display = attachment_display_name(&attachment.path, &attachment.original_name);
        let note = build_document_context_note(
            &display,
            visible_agent_path(&attachment.path),
            &mime,
            attachment.text_inlined,
        );
        text = format!("{note}\n\n{text}");
    }
    text
}

/// Prepend the quoted-reply attachment context.
///
/// The background agent never sees the chat, so this marker is the only thing
/// that tells it the quoted files belong to the message the user replied to.
#[must_use]
pub fn prepend_reply_context(message: &BackgroundMessage, message_text: &str) -> String {
    let quoted: Vec<String> = message
        .attachments
        .iter()
        .filter(|attachment| attachment.origin == BackgroundAttachmentOrigin::Quoted)
        .map(|attachment| {
            let display = attachment_display_name(&attachment.path, &attachment.original_name);
            visible_agent_path(&attachment.path).map_or(display, str::to_owned)
        })
        .collect();
    if quoted.is_empty() {
        return message_text.to_owned();
    }
    let prefix = format!(
        "[From the message the user replied to, not sent by the user: {}]",
        quoted.join(", ")
    );
    prepend_prefix(&prefix, message_text)
}

/// The turn text and voice transcripts one `/bg` task hands to its agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundPromptResult {
    /// Enriched prompt text.
    pub text: String,
    /// Successful voice transcripts, in attachment order.
    pub transcripts: Vec<String>,
}

fn enrich_inbound_voice<T>(
    message_text: &str,
    clips: &[String],
    stt_enabled: bool,
    transcribe: &mut T,
) -> (String, Vec<String>)
where
    T: FnMut(&str) -> Option<String>,
{
    let mut notes = Vec::new();
    let mut transcripts = Vec::new();
    for path in clips {
        if !stt_enabled {
            notes.push(format!("[The user sent a voice message: {path}]"));
            continue;
        }
        let transcript = transcribe(path)
            .map(|text| text.trim().to_owned())
            .filter(|text| !text.is_empty());
        if let Some(transcript) = transcript {
            notes.push(audio_marker(Some(transcript.as_str()), path));
            transcripts.push(transcript);
        } else {
            notes.push(audio_marker(None, path));
        }
    }
    if notes.is_empty() {
        return (message_text.to_owned(), transcripts);
    }
    (
        prepend_prefix(&notes.join("\n\n"), message_text),
        transcripts,
    )
}

/// Prepare the agent prompt for one `/bg` background task.
///
/// Runs the same attachment steps as a chat turn, in order: attachment note,
/// image description, voice transcription, audio/video path notes, document
/// notes, and the quoted-reply context prefix. `transcribe` returns `None`
/// when a clip cannot be transcribed; `vision` returns `None` when image
/// analysis fails and the existing text is kept.
#[must_use]
pub fn prepare_background_prompt<T, V>(
    prompt: &str,
    message: &BackgroundMessage,
    stt_enabled: bool,
    mut transcribe: T,
    mut vision: V,
) -> BackgroundPromptResult
where
    T: FnMut(&str) -> Option<String>,
    V: FnMut(&str, &[String]) -> Option<String>,
{
    let attachment_note = message.attachment_note.as_deref().unwrap_or_default();
    let mut text = join_nonempty(&[prompt, attachment_note]);
    let classified = classify_media(message, false);
    if !classified.images.is_empty()
        && let Some(enriched) = vision(&text, &classified.images)
    {
        text = enriched;
    }
    let mut transcripts = Vec::new();
    if !classified.voice_clips.is_empty() {
        (text, transcripts) =
            enrich_inbound_voice(&text, &classified.voice_clips, stt_enabled, &mut transcribe);
    }
    let names = original_names(message);
    text = prepend_inbound_media_file_notes(
        &text,
        &classified.audio_files,
        &classified.videos,
        &names,
    );
    text = prepend_inbound_document_notes(message, &text);
    text = prepend_reply_context(message, &text);
    BackgroundPromptResult { text, transcripts }
}

/// Maximum characters quoted in a `/bg` started or completion notice.
pub const BACKGROUND_PREVIEW_LIMIT_CHARS: usize = 60;

/// Notice prompt for a `/bg` run before and after voice transcription.
///
/// A typed prompt wins. Otherwise a voice-only request quotes the joined
/// successful transcripts once they exist, and falls back to the localized
/// voice prompt label when no transcript is available.
#[must_use]
pub fn background_quoted_prompt(
    prompt: &str,
    transcripts: &[String],
    voice_prompt: &str,
) -> String {
    let prompt = prompt.trim();
    if !prompt.is_empty() {
        return prompt.to_owned();
    }
    if !transcripts.is_empty() {
        return transcripts.join(" ");
    }
    voice_prompt.trim().to_owned()
}

/// Cut a notice preview to `limit` characters, appending `...` when cut.
#[must_use]
pub fn background_preview(text: &str, limit: usize) -> String {
    let mut characters = text.chars();
    let head: String = characters.by_ref().take(limit).collect();
    if characters.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

/// Outcome of deciding whether a `/bg` invocation has anything to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackgroundCommandDecision {
    /// Neither a prompt nor sender-spoken audio is present: show usage.
    Usage,
    /// Run the task with `prompt` and show `preview` in the started notice.
    Run {
        /// Prompt argument, empty when a sender voice note is the whole request.
        prompt: String,
        /// Notice preview, falling back to the localized voice prompt label.
        preview: String,
    },
}

/// Decide whether `/bg` has work to run and which preview to show.
///
/// Only the sender's own speech-to-text-eligible audio can satisfy the request
/// when no prompt is typed. Audio from a quoted reply is context, never the
/// sender's request, so it alone shows usage.
#[must_use]
pub fn background_command_decision(
    command_args: &str,
    message: &BackgroundMessage,
    voice_prompt: &str,
) -> BackgroundCommandDecision {
    let prompt = command_args.trim();
    let classified = classify_media(message, false);
    let sender_spoken = message.attachments.iter().any(|attachment| {
        attachment.origin != BackgroundAttachmentOrigin::Quoted
            && classified
                .voice_clips
                .iter()
                .any(|path| path.as_str() == attachment.path.as_str())
    });
    if prompt.is_empty() && !sender_spoken {
        return BackgroundCommandDecision::Usage;
    }
    let preview = if prompt.is_empty() {
        voice_prompt.trim().to_owned()
    } else {
        prompt.to_owned()
    };
    BackgroundCommandDecision::Run {
        prompt: prompt.to_owned(),
        preview,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    fn attachment(
        path: &str,
        media_type: &str,
        original_name: &str,
        origin: BackgroundAttachmentOrigin,
    ) -> BackgroundAttachment {
        BackgroundAttachment {
            path: path.to_owned(),
            media_type: media_type.to_owned(),
            original_name: original_name.to_owned(),
            origin,
            text_inlined: false,
        }
    }

    #[test]
    fn media_classification_prefers_per_attachment_mime_over_message_type() {
        let message = BackgroundMessage {
            message_type: BackgroundMessageType::Voice,
            attachment_note: None,
            attachments: vec![
                attachment(
                    "/tmp/voice.ogg",
                    "audio/ogg",
                    "voice.ogg",
                    BackgroundAttachmentOrigin::Sender,
                ),
                attachment(
                    "/tmp/photo.png",
                    "image/png",
                    "photo.png",
                    BackgroundAttachmentOrigin::Sender,
                ),
                attachment(
                    "/tmp/clip.mp4",
                    "video/mp4",
                    "clip.mp4",
                    BackgroundAttachmentOrigin::Sender,
                ),
                attachment(
                    "/tmp/report.pdf",
                    "application/pdf",
                    "report.pdf",
                    BackgroundAttachmentOrigin::Sender,
                ),
            ],
        };
        let classified = classify_media(&message, false);
        assert_eq!(classified.images, vec!["/tmp/photo.png".to_owned()]);
        assert_eq!(classified.voice_clips, vec!["/tmp/voice.ogg".to_owned()]);
        assert_eq!(classified.videos, vec!["/tmp/clip.mp4".to_owned()]);
        assert_eq!(classified.audio_files.len(), 0);

        // A Voice message whose attachment is a PDF is a document, not voice.
        let voice_pdf = BackgroundMessage {
            message_type: BackgroundMessageType::Voice,
            attachment_note: None,
            attachments: vec![attachment(
                "/tmp/scan.pdf",
                "application/pdf",
                "",
                BackgroundAttachmentOrigin::Sender,
            )],
        };
        let classified = classify_media(&voice_pdf, false);
        assert_eq!(classified.voice_clips.len(), 0);

        // AUDIO and DOCUMENT audio are file attachments, never STT input.
        for message_type in [
            BackgroundMessageType::Audio,
            BackgroundMessageType::Document,
        ] {
            let file = BackgroundMessage {
                message_type,
                attachment_note: None,
                attachments: vec![attachment(
                    "/tmp/song.mp3",
                    "audio/mpeg",
                    "song.mp3",
                    BackgroundAttachmentOrigin::Sender,
                )],
            };
            let classified = classify_media(&file, false);
            assert_eq!(classified.voice_clips.len(), 0);
            assert_eq!(classified.audio_files, vec!["/tmp/song.mp3".to_owned()]);
        }
    }

    #[test]
    fn attachment_display_names_never_leak_relay_temp_names() {
        assert_eq!(
            attachment_display_name("/tmp/whatever", "../dir/report final.pdf"),
            "report final.pdf"
        );
        assert_eq!(
            attachment_display_name("/tmp/relay_media_abc123", ""),
            UNKNOWN_ATTACHMENT_NAME
        );
        assert_eq!(
            attachment_display_name("/tmp/telegram_123_photo.png", ""),
            "photo.png"
        );
        assert_eq!(attachment_display_name("/tmp/plain.bin", ""), "plain.bin");
        assert_eq!(
            attachment_display_name("/tmp/ignored", "bad\u{202e}name.txt"),
            "badname.txt"
        );
    }

    #[test]
    fn document_context_notes_tell_the_agent_what_to_do() {
        let inlined =
            build_document_context_note("notes.txt", Some("/tmp/notes.txt"), "text/plain", true);
        assert!(inlined.contains("content has been included below"));
        let not_inlined =
            build_document_context_note("notes.txt", Some("/tmp/notes.txt"), "text/plain", false);
        assert!(not_inlined.contains("Read the cached file yourself"));
        let binary = build_document_context_note(
            "report.pdf",
            Some("/tmp/report.pdf"),
            "application/pdf",
            false,
        );
        assert!(binary.contains("binary format such as PDF or DOCX"));
        let unavailable = build_document_context_note("lost.pdf", None, "application/pdf", false);
        assert!(unavailable.contains("File unavailable in this sandbox"));
    }

    #[test]
    fn background_prompt_carries_every_attachment_kind_in_chat_order() {
        let message = BackgroundMessage {
            message_type: BackgroundMessageType::Voice,
            attachment_note: Some("see the attached files".to_owned()),
            attachments: vec![
                attachment(
                    "/tmp/photo.png",
                    "image/png",
                    "photo.png",
                    BackgroundAttachmentOrigin::Sender,
                ),
                attachment(
                    "/tmp/voice.ogg",
                    "audio/ogg",
                    "voice.ogg",
                    BackgroundAttachmentOrigin::Sender,
                ),
                attachment(
                    "/tmp/clip.mp4",
                    "video/mp4",
                    "clip.mp4",
                    BackgroundAttachmentOrigin::Sender,
                ),
                attachment(
                    "/tmp/notes.pdf",
                    "application/pdf",
                    "notes.pdf",
                    BackgroundAttachmentOrigin::Sender,
                ),
                attachment(
                    "/tmp/old.pdf",
                    "application/pdf",
                    "old.pdf",
                    BackgroundAttachmentOrigin::Quoted,
                ),
            ],
        };
        let result = prepare_background_prompt(
            "summarize the attachments",
            &message,
            true,
            |_path| Some("why did the build fail".to_owned()),
            |text, images| {
                assert_eq!(images.len(), 1);
                assert_eq!(images[0], "/tmp/photo.png");
                Some(format!("[a build failure screenshot]\n\n{text}"))
            },
        );
        assert_eq!(
            result.transcripts,
            vec!["why did the build fail".to_owned()]
        );
        assert!(result.text.starts_with(
            "[From the message the user replied to, not sent by the user: /tmp/old.pdf]"
        ));
        assert!(result.text.contains("[a build failure screenshot]"));
        assert!(result.text.contains("see the attached files"));
        assert!(
            result
                .text
                .contains("\"why did the build fail\"\n[User sent audio: /tmp/voice.ogg]")
        );
        assert!(
            result
                .text
                .contains("The user sent a video attachment: 'clip.mp4'")
        );
        assert!(
            result
                .text
                .contains("The user sent a document: 'notes.pdf'")
        );
        assert!(
            result
                .text
                .contains("summarize the attachments\n\nsee the attached files")
        );
    }

    #[test]
    fn background_prompt_keeps_going_when_voice_or_vision_enrichment_fails() {
        let message = BackgroundMessage {
            message_type: BackgroundMessageType::Voice,
            attachment_note: None,
            attachments: vec![attachment(
                "/tmp/voice.ogg",
                "audio/ogg",
                "voice.ogg",
                BackgroundAttachmentOrigin::Sender,
            )],
        };
        let result =
            prepare_background_prompt("", &message, true, |_path| None, |_text, _images| None);
        assert_eq!(result.transcripts.len(), 0);
        assert!(
            result
                .text
                .contains("could not be transcribed automatically")
        );

        let disabled = prepare_background_prompt(
            "",
            &message,
            false,
            |_path| Some("must not be called".to_owned()),
            |_text, _images| None,
        );
        assert_eq!(disabled.transcripts.len(), 0);
        assert!(
            disabled
                .text
                .contains("[The user sent a voice message: /tmp/voice.ogg]")
        );
    }

    #[test]
    fn sender_voice_alone_runs_but_quoted_audio_alone_shows_usage() {
        let own_voice = BackgroundMessage {
            message_type: BackgroundMessageType::Voice,
            attachment_note: None,
            attachments: vec![attachment(
                "/tmp/voice.ogg",
                "audio/ogg",
                "voice.ogg",
                BackgroundAttachmentOrigin::Sender,
            )],
        };
        assert_eq!(
            background_command_decision("", &own_voice, "voice message"),
            BackgroundCommandDecision::Run {
                prompt: String::new(),
                preview: "voice message".to_owned(),
            }
        );
        assert_eq!(
            background_command_decision("   ", &own_voice, "voice message"),
            BackgroundCommandDecision::Run {
                prompt: String::new(),
                preview: "voice message".to_owned(),
            }
        );

        let quoted_only = BackgroundMessage {
            message_type: BackgroundMessageType::Voice,
            attachment_note: None,
            attachments: vec![attachment(
                "/tmp/quoted.ogg",
                "audio/ogg",
                "quoted.ogg",
                BackgroundAttachmentOrigin::Quoted,
            )],
        };
        assert_eq!(
            background_command_decision("", &quoted_only, "voice message"),
            BackgroundCommandDecision::Usage
        );
        assert_eq!(
            background_command_decision("sum this up", &quoted_only, "voice message"),
            BackgroundCommandDecision::Run {
                prompt: "sum this up".to_owned(),
                preview: "sum this up".to_owned(),
            }
        );

        let audio_file = BackgroundMessage {
            message_type: BackgroundMessageType::Audio,
            attachment_note: None,
            attachments: vec![attachment(
                "/tmp/song.mp3",
                "audio/mpeg",
                "song.mp3",
                BackgroundAttachmentOrigin::Sender,
            )],
        };
        assert_eq!(
            background_command_decision("", &audio_file, "voice message"),
            BackgroundCommandDecision::Usage
        );
    }

    #[test]
    fn audio_file_video_and_document_notes_are_prepended() {
        let message = BackgroundMessage {
            message_type: BackgroundMessageType::Audio,
            attachment_note: None,
            attachments: vec![
                attachment(
                    "/tmp/song.mp3",
                    "audio/mpeg",
                    "song.mp3",
                    BackgroundAttachmentOrigin::Sender,
                ),
                attachment(
                    "/tmp/clip.mp4",
                    "video/mp4",
                    "clip.mp4",
                    BackgroundAttachmentOrigin::Sender,
                ),
                attachment(
                    "/tmp/readme.md",
                    "application/octet-stream",
                    "readme.md",
                    BackgroundAttachmentOrigin::Sender,
                ),
            ],
        };
        let result = prepare_background_prompt(
            "look at these",
            &message,
            true,
            |_path| None,
            |_text, _images| None,
        );
        assert!(
            result
                .text
                .contains("The user sent an audio file attachment: 'song.mp3'")
        );
        assert!(
            result
                .text
                .contains("The user sent a video attachment: 'clip.mp4'")
        );
        assert!(
            result
                .text
                .contains("The user sent a text document: 'readme.md'")
        );
        assert_eq!(
            audio_marker(Some("hello"), "/tmp/voice.ogg"),
            "\"hello\"\n[User sent audio: /tmp/voice.ogg]"
        );
    }

    #[test]
    fn voice_only_notices_quote_the_transcript_and_cut_at_sixty_characters() {
        let transcripts = vec![
            "compare the flights".to_owned(),
            "and book the cheaper one".to_owned(),
        ];
        assert_eq!(
            background_quoted_prompt("confirm it", &transcripts, "voice message"),
            "confirm it"
        );
        assert_eq!(
            background_quoted_prompt("", &transcripts, "voice message"),
            "compare the flights and book the cheaper one"
        );
        assert_eq!(
            background_quoted_prompt("   ", &[], "voice message"),
            "voice message"
        );

        let long = "a".repeat(BACKGROUND_PREVIEW_LIMIT_CHARS + 1);
        let mut expected = "a".repeat(BACKGROUND_PREVIEW_LIMIT_CHARS);
        expected.push_str("...");
        assert_eq!(
            background_preview(&long, BACKGROUND_PREVIEW_LIMIT_CHARS),
            expected
        );
        let exact = "b".repeat(BACKGROUND_PREVIEW_LIMIT_CHARS);
        assert_eq!(
            background_preview(&exact, BACKGROUND_PREVIEW_LIMIT_CHARS),
            exact
        );
    }
}
