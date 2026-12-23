//! Public human-prompt fields carried on `message.start` for peer viewers.
//!
//! A session can be watched by a client that did not submit its current turn
//! (another window, a reconnecting client, or a viewer that only subscribes to
//! the running turn). Such a viewer paints the assistant's stream but has no
//! user bubble for the prompt, so the turn's `message.start` carries the public
//! human-prompt fields built here:
//!
//! - `user_text`: the prompt text, with an expanded slash-skill invocation
//!   projected back to the `/name task` the user typed,
//! - `user_attachment_refs`: local `@image:` / `@file:` refs for staged
//!   attachments,
//! - `user_submission_id`: the submitting client's idempotent submission id so
//!   that client skips duplicating its own optimistic bubble,
//! - `user_prompt_deferred`: the prompt is too large, or its stored row would
//!   differ from the live frame (a quoted reply), so the viewer hydrates the
//!   canonical row when the turn settles,
//! - `user_prompt_batch`: the deferred prompt is a compiled queue batch whose
//!   single stored row joins several sends.
//!
//! Every field is bounded: prompt text stops at
//! [`START_USER_TEXT_LIMIT_CHARS`], attachment refs are capped in count and
//! length, and no caller-supplied metadata (sender ids, tokens, provenance) is
//! ever copied onto the wire. Gateways redact both their own and the profile's
//! registered secrets before broadcasting the resulting object.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use serde_json::{Map, Value};

/// Longest prompt text carried inline on `message.start`.
///
/// A longer prompt (a large paste or an expanded skill body) is deferred so a
/// viewer hydrates the canonical stored row instead of a truncated bubble.
pub const START_USER_TEXT_LIMIT_CHARS: usize = 65_536;

/// Most attachment refs carried on one `message.start`.
pub const MAX_USER_ATTACHMENT_REFS: usize = 32;

/// Longest single `@image:` / `@file:` attachment ref carried on the wire.
pub const MAX_USER_ATTACHMENT_REF_CHARS: usize = 4_096;

/// Longest submission id kept as `user_submission_id`.
///
/// The gateway already bounds client input ids; this is the contract's own
/// independent ceiling so a future caller cannot widen the frame.
pub const MAX_USER_SUBMISSION_ID_CHARS: usize = 256;

/// Image suffixes that make a bare attachment path an `@image:` ref.
pub const IMAGE_ATTACHMENT_SUFFIXES: [&str; 9] = [
    ".avif", ".bmp", ".gif", ".heic", ".heif", ".jpeg", ".jpg", ".png", ".webp",
];

/// Audio suffixes that keep a bare attachment path a clip (`@file:`).
pub const AUDIO_ATTACHMENT_SUFFIXES: [&str; 12] = [
    ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".weba", ".aiff", ".aif",
    ".amr",
];

/// Video suffixes that keep a bare attachment path a clip (`@file:`).
pub const VIDEO_ATTACHMENT_SUFFIXES: [&str; 11] = [
    ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mpeg", ".mpg", ".3gp", ".wmv", ".flv", ".webm",
];

/// Opening tag an expanded slash-skill user message starts with.
const SKILL_CONTEXT_OPEN: &str = "<skill_context name=\"";

/// Closing tag that ends the injected skill body.
const SKILL_CONTEXT_CLOSE: &str = "</skill_context>";

/// Longest skill name accepted when projecting an expanded invocation.
const MAX_SKILL_NAME_CHARS: usize = 64;

/// Longest file extension inspected before falling back to a plain file.
const MAX_SUFFIX_BYTES: usize = 16;

/// How a staged attachment renders in a peer viewer's bubble.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttachmentKind {
    /// A raster image, rendered as `@image:`.
    Image,
    /// An audio clip, rendered as `@file:`.
    Audio,
    /// A video clip, rendered as `@file:`.
    Video,
    /// Any other file, rendered as `@file:`.
    File,
}

/// One attachment staged for the prompt being admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerPromptAttachment<'a> {
    /// Local path the turn will read.
    pub path: &'a str,
    /// Optional MIME type reported by the submitting client.
    pub mime: Option<&'a str>,
}

/// The prompt being admitted, reduced to what a peer viewer may see.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PeerUserPrompt<'a> {
    /// Prompt text as submitted.
    pub text: &'a str,
    /// Attachments staged for this turn, in submission order.
    pub attachments: &'a [PeerPromptAttachment<'a>],
    /// The submitting client's idempotent submission id.
    pub submission_id: Option<&'a str>,
    /// Producer notice or automation turn: never painted as a user bubble.
    pub automation: bool,
    /// A quoted reply whose stored row carries the quote header the live frame
    /// does not, so the viewer hydrates on settle instead.
    pub quoted_reply: bool,
    /// A compiled queue batch: one stored row joins several sends.
    pub compiled_batch: bool,
}

/// Public human-prompt fields for one `message.start` frame.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StartUserPrompt {
    /// Prompt text, or `None` when only attachments were sent.
    pub user_text: Option<String>,
    /// `@image:` / `@file:` refs for staged attachments.
    pub user_attachment_refs: Vec<String>,
    /// The submitting client's submission id.
    pub user_submission_id: Option<String>,
    /// The viewer must hydrate the stored row when the turn settles.
    pub user_prompt_deferred: bool,
    /// The deferred prompt is a compiled queue batch.
    pub user_prompt_batch: bool,
}

impl StartUserPrompt {
    /// True when the frame carries no public prompt field at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.user_text.is_none()
            && self.user_attachment_refs.is_empty()
            && self.user_submission_id.is_none()
            && !self.user_prompt_deferred
            && !self.user_prompt_batch
    }

    /// Serialize the present fields; deferred markers are emitted only when set.
    #[must_use]
    pub fn to_json_object(&self) -> Map<String, Value> {
        let mut object = Map::new();
        if let Some(text) = self.user_text.as_ref().filter(|text| !text.is_empty()) {
            object.insert("user_text".to_owned(), Value::String(text.clone()));
        }
        if !self.user_attachment_refs.is_empty() {
            object.insert(
                "user_attachment_refs".to_owned(),
                Value::Array(
                    self.user_attachment_refs
                        .iter()
                        .map(|reference| Value::String(reference.clone()))
                        .collect(),
                ),
            );
        }
        if let Some(submission_id) = self.user_submission_id.as_ref() {
            object.insert(
                "user_submission_id".to_owned(),
                Value::String(submission_id.clone()),
            );
        }
        if self.user_prompt_deferred {
            object.insert("user_prompt_deferred".to_owned(), Value::Bool(true));
        }
        if self.user_prompt_batch {
            object.insert("user_prompt_batch".to_owned(), Value::Bool(true));
        }
        object
    }
}

/// Classify one attachment path (and optional MIME type) by its rendering kind.
#[must_use]
pub fn attachment_kind(path: &str, mime: Option<&str>) -> AttachmentKind {
    if let Some(kind) = mime.and_then(mime_attachment_kind) {
        return kind;
    }
    if has_suffix(path, &IMAGE_ATTACHMENT_SUFFIXES) {
        return AttachmentKind::Image;
    }
    if has_suffix(path, &AUDIO_ATTACHMENT_SUFFIXES) {
        return AttachmentKind::Audio;
    }
    if has_suffix(path, &VIDEO_ATTACHMENT_SUFFIXES) {
        return AttachmentKind::Video;
    }
    AttachmentKind::File
}

/// True when the path names an audio or video clip rather than an image.
#[must_use]
pub fn is_audio_video_clip(path: &str) -> bool {
    has_suffix(path, &AUDIO_ATTACHMENT_SUFFIXES) || has_suffix(path, &VIDEO_ATTACHMENT_SUFFIXES)
}

/// Build the bounded `@image:` / `@file:` ref for one staged path.
///
/// Returns `None` for a blank path or a ref longer than
/// [`MAX_USER_ATTACHMENT_REF_CHARS`]. Values that would be ambiguous inside a
/// reference are quoted with the first of `` ` ``, `"`, or `'` the value does
/// not already contain, matching the client syntax the agent reads back.
#[must_use]
pub fn attachment_reference(path: &str, mime: Option<&str>) -> Option<String> {
    let path = path.trim();
    if path.is_empty() || path.chars().count() > MAX_USER_ATTACHMENT_REF_CHARS {
        return None;
    }
    let prefix = if attachment_kind(path, mime) == AttachmentKind::Image {
        "@image:"
    } else {
        "@file:"
    };
    let reference = format!("{prefix}{}", format_reference_value(path));
    if reference.chars().count() > MAX_USER_ATTACHMENT_REF_CHARS {
        return None;
    }
    Some(reference)
}

/// Quote a reference value so it reads back whole, or return it bare.
#[must_use]
pub fn format_reference_value(value: &str) -> String {
    if !needs_reference_quoting(value) {
        return value.to_owned();
    }
    for quote in ['`', '"', '\''] {
        if !value.contains(quote) {
            return format!("{quote}{value}{quote}");
        }
    }
    value.to_owned()
}

/// Project an expanded slash-skill message back to the invocation the user typed.
///
/// The agent renders a slash skill into the user channel as
/// `<skill_context name="deploy">...</skill_context>` followed by the task text.
/// A peer viewer must see `/deploy fix it`, never the injected skill body, so
/// this returns `None` for content that is not such a message and otherwise the
/// label plus the whitespace-collapsed task text.
///
/// An instruction longer than [`START_USER_TEXT_LIMIT_CHARS`] projects to a
/// string over that limit (only a bounded prefix is copied), so the caller
/// defers the prompt instead of painting a truncated bubble.
#[must_use]
pub fn project_skill_invocation(text: &str) -> Option<String> {
    let rest = text.strip_prefix(SKILL_CONTEXT_OPEN)?;
    let name_end = rest.find("\">")?;
    let name = &rest[..name_end];
    if !is_projectable_skill_name(name) {
        return None;
    }
    let body_and_prompt = &rest[name_end + "\">".len()..];
    let close = body_and_prompt.find(SKILL_CONTEXT_CLOSE)?;
    let instruction = body_and_prompt[close + SKILL_CONTEXT_CLOSE.len()..].trim();
    let label = format!("/{name}");
    if instruction.chars().count() > START_USER_TEXT_LIMIT_CHARS {
        let prefix = leading_chars(instruction, START_USER_TEXT_LIMIT_CHARS + 1);
        return Some(format!("{label} {prefix}"));
    }
    let collapsed = collapse_whitespace(instruction);
    if collapsed.is_empty() {
        return Some(label);
    }
    Some(format!("{label} {collapsed}"))
}

/// Build the public prompt fields for an admitted human turn.
///
/// Automation and hidden turns produce no fields. A compiled queue batch or a
/// quoted reply is deferred, because its live frame cannot paint the canonical
/// stored row; everything else carries the bounded text and attachment refs.
#[must_use]
pub fn start_user_prompt(input: &PeerUserPrompt<'_>) -> StartUserPrompt {
    if input.automation {
        return StartUserPrompt::default();
    }
    let mut fields = StartUserPrompt {
        user_submission_id: bounded_submission_id(input.submission_id),
        ..StartUserPrompt::default()
    };
    if input.compiled_batch {
        fields.user_prompt_deferred = true;
        fields.user_prompt_batch = true;
        return fields;
    }
    if input.quoted_reply {
        fields.user_prompt_deferred = true;
        return fields;
    }
    let projected = project_skill_invocation(input.text);
    let text = projected.as_deref().unwrap_or(input.text);
    let mut refs = Vec::new();
    let mut seen = BTreeSet::new();
    for attachment in input.attachments {
        if refs.len() >= MAX_USER_ATTACHMENT_REFS {
            break;
        }
        if let Some(reference) = attachment_reference(attachment.path, attachment.mime)
            && seen.insert(reference.clone())
        {
            refs.push(reference);
        }
    }
    if text.trim().is_empty() && refs.is_empty() {
        // Nothing public to paint: not even the submission identity is sent.
        return StartUserPrompt::default();
    }
    if text.chars().count() > START_USER_TEXT_LIMIT_CHARS {
        fields.user_prompt_deferred = true;
        return fields;
    }
    if !text.is_empty() {
        fields.user_text = Some(text.to_owned());
    }
    fields.user_attachment_refs = refs;
    fields
}

/// Build the public prompt fields for a standalone gateway turn.
///
/// Mirrors [`start_user_prompt`] for callers that stage image paths separately
/// from the prompt text (the gateway keeps staged media in one list, so every
/// non-clip path is an image and clips stay `@file:` so they render a player).
/// Any display kind means the turn is not a visible human prompt.
#[must_use]
pub fn standalone_start_user_prompt(
    text: &str,
    image_paths: &[String],
    display_kind: Option<&str>,
    submission_id: Option<&str>,
    quoted_reply: bool,
) -> StartUserPrompt {
    if display_kind.is_some() {
        return StartUserPrompt::default();
    }
    let projected = project_skill_invocation(text);
    let prompt_text = projected.as_deref().unwrap_or(text);
    let mut refs = Vec::new();
    let mut seen = BTreeSet::new();
    for path in image_paths {
        if refs.len() >= MAX_USER_ATTACHMENT_REFS {
            break;
        }
        let mime = (!is_audio_video_clip(path)).then_some("image/*");
        if let Some(reference) = attachment_reference(path, mime)
            && seen.insert(reference.clone())
        {
            refs.push(reference);
        }
    }
    if prompt_text.trim().is_empty() && refs.is_empty() {
        return StartUserPrompt::default();
    }
    let mut fields = StartUserPrompt {
        user_submission_id: bounded_submission_id(submission_id),
        ..StartUserPrompt::default()
    };
    if quoted_reply {
        fields.user_prompt_deferred = true;
        return fields;
    }
    if prompt_text.chars().count() > START_USER_TEXT_LIMIT_CHARS {
        fields.user_prompt_deferred = true;
        return fields;
    }
    if !prompt_text.is_empty() {
        fields.user_text = Some(prompt_text.to_owned());
    }
    fields.user_attachment_refs = refs;
    fields
}

fn bounded_submission_id(submission_id: Option<&str>) -> Option<String> {
    let submission_id = submission_id?.trim();
    if submission_id.is_empty() || submission_id.chars().count() > MAX_USER_SUBMISSION_ID_CHARS {
        return None;
    }
    Some(submission_id.to_owned())
}

fn mime_attachment_kind(mime: &str) -> Option<AttachmentKind> {
    let mime = mime.trim();
    if starts_with_ignore_ascii_case(mime, "image/") {
        Some(AttachmentKind::Image)
    } else if starts_with_ignore_ascii_case(mime, "audio/") {
        Some(AttachmentKind::Audio)
    } else if starts_with_ignore_ascii_case(mime, "video/") {
        Some(AttachmentKind::Video)
    } else {
        None
    }
}

fn starts_with_ignore_ascii_case(value: &str, prefix: &str) -> bool {
    value
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn has_suffix(path: &str, suffixes: &[&str]) -> bool {
    let path = path.trim();
    let Some(dot) = path.rfind('.') else {
        return false;
    };
    let suffix = &path[dot..];
    suffix.len() <= MAX_SUFFIX_BYTES
        && suffixes
            .iter()
            .any(|candidate| suffix.eq_ignore_ascii_case(candidate))
}

fn needs_reference_quoting(value: &str) -> bool {
    value.chars().any(|character| {
        character.is_whitespace()
            || matches!(
                character,
                '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | '"' | '\'' | '`'
            )
    })
}

fn is_projectable_skill_name(name: &str) -> bool {
    let name = name.strip_prefix('/').unwrap_or(name);
    !name.is_empty()
        && name.chars().count() <= MAX_SKILL_NAME_CHARS
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'/'))
}

fn collapse_whitespace(text: &str) -> String {
    let mut collapsed = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !collapsed.is_empty() {
            collapsed.push(' ');
        }
        collapsed.push_str(word);
    }
    collapsed
}

fn leading_chars(text: &str, max_chars: usize) -> &str {
    text.char_indices()
        .nth(max_chars)
        .map_or(text, |(index, _)| &text[..index])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn attachment<'a>(path: &'a str, mime: Option<&'a str>) -> PeerPromptAttachment<'a> {
        PeerPromptAttachment { path, mime }
    }

    #[test]
    fn mobile_prompt_carries_text_and_attachment_refs() {
        let attachments = [
            attachment("/tmp/hermes/err 1.png", Some("image/png")),
            attachment("/tmp/hermes/trace.log", Some("text/plain")),
        ];
        let fields = start_user_prompt(&PeerUserPrompt {
            text: "Look at these two error screenshots",
            attachments: &attachments,
            submission_id: Some("sub-mobile-1"),
            ..PeerUserPrompt::default()
        });
        assert_eq!(
            Value::Object(fields.to_json_object()),
            json!({
                "user_submission_id": "sub-mobile-1",
                "user_text": "Look at these two error screenshots",
                "user_attachment_refs": [
                    "@image:`/tmp/hermes/err 1.png`",
                    "@file:/tmp/hermes/trace.log"
                ]
            })
        );
    }

    #[test]
    fn attachments_alone_are_a_visible_prompt() {
        let attachments = [attachment("/cache/native/shot.jpg", None)];
        let fields = start_user_prompt(&PeerUserPrompt {
            text: "",
            attachments: &attachments,
            submission_id: Some("sub-shot"),
            ..PeerUserPrompt::default()
        });
        assert_eq!(fields.user_text, None);
        assert_eq!(
            fields.user_attachment_refs,
            ["@image:/cache/native/shot.jpg"]
        );
    }

    #[test]
    fn automation_and_display_kinds_are_never_user_bubbles() {
        let automation = start_user_prompt(&PeerUserPrompt {
            text: "job done",
            automation: true,
            ..PeerUserPrompt::default()
        });
        assert!(automation.is_empty());
        assert!(
            standalone_start_user_prompt("hidden prompt", &[], Some("hidden"), Some("s2"), false)
                .is_empty()
        );
    }

    #[test]
    fn oversized_pastes_are_deferred_without_copying_text() {
        let huge = "x".repeat(START_USER_TEXT_LIMIT_CHARS + 1);
        let fields = start_user_prompt(&PeerUserPrompt {
            text: &huge,
            submission_id: Some("sub-big"),
            ..PeerUserPrompt::default()
        });
        assert_eq!(
            fields,
            StartUserPrompt {
                user_submission_id: Some("sub-big".to_owned()),
                user_prompt_deferred: true,
                ..StartUserPrompt::default()
            }
        );
    }

    #[test]
    fn compiled_batches_and_quoted_sends_defer_to_stored_history() {
        let batched = start_user_prompt(&PeerUserPrompt {
            text: "[Internal notification, not user input]\njob done\n\n[User message]\nhello",
            submission_id: Some("sub-human-2"),
            compiled_batch: true,
            ..PeerUserPrompt::default()
        });
        assert_eq!(
            batched,
            StartUserPrompt {
                user_submission_id: Some("sub-human-2".to_owned()),
                user_prompt_deferred: true,
                user_prompt_batch: true,
                ..StartUserPrompt::default()
            }
        );
        let quoted = start_user_prompt(&PeerUserPrompt {
            text: "Yes, ship it",
            submission_id: Some("sub-quote-1"),
            quoted_reply: true,
            ..PeerUserPrompt::default()
        });
        assert_eq!(
            quoted,
            StartUserPrompt {
                user_submission_id: Some("sub-quote-1".to_owned()),
                user_prompt_deferred: true,
                ..StartUserPrompt::default()
            }
        );
    }

    #[test]
    fn standalone_clips_keep_file_refs_and_images_keep_image_refs() {
        let images = [
            "/tmp/hermes/photo.png".to_owned(),
            "/tmp/hermes/clip.mp4".to_owned(),
            "/tmp/hermes/note.ogg".to_owned(),
        ];
        let fields =
            standalone_start_user_prompt("watch these", &images, None, Some("s-clips"), false);
        assert_eq!(
            Value::Object(fields.to_json_object()),
            json!({
                "user_submission_id": "s-clips",
                "user_text": "watch these",
                "user_attachment_refs": [
                    "@image:/tmp/hermes/photo.png",
                    "@file:/tmp/hermes/clip.mp4",
                    "@file:/tmp/hermes/note.ogg"
                ]
            })
        );
    }

    #[test]
    fn standalone_quoted_sends_defer_after_naming_the_submission() {
        let fields = standalone_start_user_prompt("Agreed", &[], None, Some("s-quote"), true);
        assert_eq!(
            fields,
            StartUserPrompt {
                user_submission_id: Some("s-quote".to_owned()),
                user_prompt_deferred: true,
                ..StartUserPrompt::default()
            }
        );
    }

    #[test]
    fn expanded_skill_invocations_project_back_to_the_typed_invocation() {
        let bare = "<skill_context name=\"github\">\nFull GitHub skill instructions.\n</skill_context>\n\n";
        let with_instruction = "<skill_context name=\"work\">\nDetailed workflow guide.\n</skill_context>\n\nfix   it\nnow";
        assert_eq!(
            Value::Object(
                start_user_prompt(&PeerUserPrompt {
                    text: bare,
                    submission_id: Some("sub-gh"),
                    ..PeerUserPrompt::default()
                })
                .to_json_object()
            ),
            json!({"user_submission_id": "sub-gh", "user_text": "/github"})
        );
        assert_eq!(
            standalone_start_user_prompt(with_instruction, &[], None, Some("sub-work"), false)
                .user_text,
            Some("/work fix it now".to_owned())
        );
        assert_eq!(
            project_skill_invocation("plain user text"),
            None,
            "unscaffolded text is never rewritten"
        );
        assert_eq!(
            project_skill_invocation("<skill_context name=\"bad name\">x</skill_context>"),
            None,
            "an unprojectable skill name leaves the scaffold alone"
        );
    }

    #[test]
    fn oversized_skill_bodies_project_to_the_typed_invocation() {
        let body = "Detailed workflow guide. ".repeat(4_000);
        let expanded = format!("<skill_context name=\"work\">\n{body}\n</skill_context>\n\nfix it");
        assert!(expanded.chars().count() > START_USER_TEXT_LIMIT_CHARS);
        let projected = project_skill_invocation(&expanded).unwrap_or_default();
        assert_eq!(projected, "/work fix it");
        let fields = start_user_prompt(&PeerUserPrompt {
            text: &expanded,
            submission_id: Some("sub-work"),
            ..PeerUserPrompt::default()
        });
        assert_eq!(
            fields,
            StartUserPrompt {
                user_submission_id: Some("sub-work".to_owned()),
                user_text: Some("/work fix it".to_owned()),
                ..StartUserPrompt::default()
            }
        );
    }

    #[test]
    fn oversized_skill_instructions_defer_instead_of_painting_a_prefix() {
        let instruction = "z".repeat(START_USER_TEXT_LIMIT_CHARS + 10);
        let expanded =
            format!("<skill_context name=\"work\">\nbody\n</skill_context>\n\n{instruction}");
        let projected = project_skill_invocation(&expanded).unwrap_or_default();
        assert!(projected.chars().count() > START_USER_TEXT_LIMIT_CHARS);
        let fields = start_user_prompt(&PeerUserPrompt {
            text: &expanded,
            submission_id: Some("sub-work"),
            ..PeerUserPrompt::default()
        });
        assert_eq!(
            fields,
            StartUserPrompt {
                user_submission_id: Some("sub-work".to_owned()),
                user_prompt_deferred: true,
                ..StartUserPrompt::default()
            }
        );
    }

    #[test]
    fn attachment_refs_are_bounded_deduped_and_quoted() {
        let quoted = attachment_reference("/tmp/it's here.png", None).unwrap_or_default();
        assert_eq!(quoted, "@image:`/tmp/it's here.png`");
        assert_eq!(
            attachment_reference("/tmp/plain.png", None),
            Some("@image:/tmp/plain.png".to_owned())
        );
        assert_eq!(attachment_reference("   ", None), None);
        assert_eq!(
            attachment_reference(
                &format!("/tmp/{}.png", "x".repeat(MAX_USER_ATTACHMENT_REF_CHARS)),
                None
            ),
            None
        );

        let long_name = format!("/tmp/{}.png", "y".repeat(64));
        let attachments = [
            attachment(long_name.as_str(), None),
            attachment(long_name.as_str(), None),
            attachment("/tmp/second.mp4", None),
        ];
        let fields = start_user_prompt(&PeerUserPrompt {
            text: "",
            attachments: &attachments,
            ..PeerUserPrompt::default()
        });
        assert_eq!(fields.user_attachment_refs.len(), 2);
        assert_eq!(
            fields.user_attachment_refs[0],
            format!("@image:{long_name}")
        );
        assert_eq!(fields.user_attachment_refs[1], "@file:/tmp/second.mp4");
    }

    #[test]
    fn attachment_ref_counts_are_capped() {
        let paths: Vec<String> = (0..MAX_USER_ATTACHMENT_REFS + 8)
            .map(|index| format!("/tmp/shot-{index}.png"))
            .collect();
        let attachments: Vec<PeerPromptAttachment<'_>> = paths
            .iter()
            .map(|path| attachment(path.as_str(), Some("image/png")))
            .collect();
        let fields = start_user_prompt(&PeerUserPrompt {
            text: "many",
            attachments: &attachments,
            ..PeerUserPrompt::default()
        });
        assert_eq!(fields.user_attachment_refs.len(), MAX_USER_ATTACHMENT_REFS);
    }

    #[test]
    fn attachment_kinds_follow_mime_then_suffix() {
        assert_eq!(
            attachment_kind("/tmp/unknown.bin", Some("image/png")),
            AttachmentKind::Image
        );
        assert_eq!(
            attachment_kind("/tmp/shot.PNG", None),
            AttachmentKind::Image
        );
        assert_eq!(
            attachment_kind("/tmp/voice.ogg", None),
            AttachmentKind::Audio
        );
        assert_eq!(
            attachment_kind("/tmp/clip.mp4", None),
            AttachmentKind::Video
        );
        assert_eq!(
            attachment_kind("/tmp/notes.txt", None),
            AttachmentKind::File
        );
        assert!(is_audio_video_clip("/tmp/clip.webm"));
        assert!(!is_audio_video_clip("/tmp/shot.png"));
    }

    #[test]
    fn submission_ids_are_bounded_and_trimmed() {
        let fields = start_user_prompt(&PeerUserPrompt {
            text: "hello",
            submission_id: Some("  sub-1  "),
            ..PeerUserPrompt::default()
        });
        assert_eq!(fields.user_submission_id.as_deref(), Some("sub-1"));
        let oversized = "s".repeat(MAX_USER_SUBMISSION_ID_CHARS + 1);
        let fields = start_user_prompt(&PeerUserPrompt {
            text: "hello",
            submission_id: Some(oversized.as_str()),
            ..PeerUserPrompt::default()
        });
        assert_eq!(fields.user_submission_id, None);
    }

    #[test]
    fn json_object_omits_absent_and_false_fields() {
        let empty = StartUserPrompt::default().to_json_object();
        assert!(empty.is_empty());
        let deferred = StartUserPrompt {
            user_prompt_deferred: true,
            ..StartUserPrompt::default()
        }
        .to_json_object();
        assert_eq!(
            deferred.get("user_prompt_deferred"),
            Some(&Value::Bool(true))
        );
        assert_eq!(deferred.get("user_prompt_batch"), None);
        assert_eq!(deferred.get("user_text"), None);
    }
}
