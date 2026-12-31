//! Web audio router parity for dictation and hands-free voice chat.
//!
//! Pure-Rust port of the web audio router behavior changed by upstream
//! `4548c0c6512` (hands-free speech check), `9742b38f5f6` (manual-end takes
//! are never dropped, live recipe), and the dictation gate timeout from
//! `efbf055c91d`. The HTTP and WebSocket transports stay thin: upload
//! validation, purpose parsing, transcription response mapping, live capture
//! bounds, and the speech-check grace window live here so every surface uses
//! the same rules.

#![forbid(unsafe_code)]

use std::future::Future;

use base64::Engine as _;
use hermes_security::Redactor;
use serde_json::{Value, json};

/// Maximum accepted uploaded audio payload (25 MiB).
pub const MAX_TRANSCRIPTION_UPLOAD_BYTES: usize = 25 * 1024 * 1024;

/// Maximum live-stream audio kept for the hands-free speech check (60 seconds).
pub const MAX_CHECKED_STREAM_SECONDS: u32 = 60;

/// How long a finished live transcript waits for the speech check (250 ms).
pub const SPEECH_CHECK_GRACE: std::time::Duration = std::time::Duration::from_millis(250);

/// Lower accepted WebSocket input sample rate in Hz.
pub const MIN_STREAM_SAMPLE_RATE: u32 = 8_000;

/// Upper accepted WebSocket input sample rate in Hz.
pub const MAX_STREAM_SAMPLE_RATE: u32 = 48_000;

/// Full speech-to-text gate timeout for a browser-hosted desktop (10 seconds).
pub const STT_GATE_TIMEOUT_MILLIS: u64 = 10_000;

/// Shorter answer timeout for a non-browser desktop (3 seconds).
pub const STT_ANSWER_TIMEOUT_MILLIS: u64 = 3_000;

/// Validate and decode one posted recording.
///
/// `mime_type` follows the desktop payload: when present and non-empty it
/// overrides the data URL's media type. A malformed payload fails before any
/// temporary file is written.
pub fn posted_recording(
    data_url: Option<&str>,
    mime_type: Option<&str>,
) -> Result<PostedRecording, AudioUploadError> {
    posted_recording_with_limit(data_url, mime_type, MAX_TRANSCRIPTION_UPLOAD_BYTES)
}

fn posted_recording_with_limit(
    data_url: Option<&str>,
    declared_mime_type: Option<&str>,
    max_bytes: usize,
) -> Result<PostedRecording, AudioUploadError> {
    let data_url = data_url.map_or_default(str::trim);
    if !data_url.starts_with("data:") {
        return Err(AudioUploadError::InvalidAudioPayload);
    }
    let Some((header, encoded)) = data_url.split_once(',') else {
        return Err(AudioUploadError::InvalidAudioPayload);
    };
    if !header.contains(";base64") {
        return Err(AudioUploadError::MustBeBase64);
    }
    let header_mime = header
        .strip_prefix("data:")
        .unwrap_or_default()
        .split(';')
        .next()
        .unwrap_or_default();
    let header_mime = if header_mime.is_empty() {
        "audio/webm"
    } else {
        header_mime
    };
    let raw_mime_type = declared_mime_type
        .filter(|value| !value.is_empty())
        .unwrap_or(header_mime)
        .trim();
    let normalized_mime_type = raw_mime_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if !normalized_mime_type.starts_with("audio/") && normalized_mime_type != "video/webm" {
        return Err(AudioUploadError::NotAudioRecording);
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|_| AudioUploadError::InvalidEncoding)?;
    if bytes.is_empty() {
        return Err(AudioUploadError::EmptyRecording);
    }
    if bytes.len() > max_bytes {
        return Err(AudioUploadError::TooLarge);
    }
    Ok(PostedRecording {
        bytes,
        extension: audio_extension_for_mime(raw_mime_type),
        mime_type: normalized_mime_type,
    })
}

/// Pick the temporary-file extension for an accepted audio media type.
#[must_use]
pub fn audio_extension_for_mime(mime_type: &str) -> &'static str {
    let normalized = mime_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    match normalized.as_str() {
        "audio/aac" => ".aac",
        "audio/flac" => ".flac",
        "audio/m4a" | "audio/x-m4a" => ".m4a",
        "audio/mp3" | "audio/mpeg" => ".mp3",
        "audio/mp4" => ".mp4",
        "audio/ogg" => ".ogg",
        "audio/wav" | "audio/wave" | "audio/x-wav" => ".wav",
        _ => ".webm",
    }
}

/// A decoded audio recording ready for temporary-file transcription.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostedRecording {
    /// Decoded audio bytes.
    pub bytes: Vec<u8>,
    /// Temporary-file suffix chosen from the media type.
    pub extension: &'static str,
    /// Normalized media type used for validation.
    pub mime_type: String,
}

/// Why a posted recording was rejected before transcription.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioUploadError {
    /// The payload was not a `data:` URL with a comma separator.
    InvalidAudioPayload,
    /// The data URL did not declare `;base64`.
    MustBeBase64,
    /// The media type was neither `audio/*` nor `video/webm`.
    NotAudioRecording,
    /// The base64 body failed strict decoding.
    InvalidEncoding,
    /// The decoded recording contained no bytes.
    EmptyRecording,
    /// The decoded recording exceeded the upload bound.
    TooLarge,
}

impl AudioUploadError {
    /// HTTP status code returned to the dashboard client.
    #[must_use]
    pub const fn status_code(self) -> u16 {
        match self {
            Self::TooLarge => 413,
            Self::InvalidAudioPayload
            | Self::MustBeBase64
            | Self::NotAudioRecording
            | Self::InvalidEncoding
            | Self::EmptyRecording => 400,
        }
    }

    /// HTTP error detail text.
    #[must_use]
    pub const fn detail(self) -> &'static str {
        match self {
            Self::InvalidAudioPayload => "Invalid audio payload",
            Self::MustBeBase64 => "Audio payload must be base64 encoded",
            Self::NotAudioRecording => "Payload must be an audio recording",
            Self::InvalidEncoding => "Audio payload is not valid base64",
            Self::EmptyRecording => "Audio recording is empty",
            Self::TooLarge => "Audio recording is too large",
        }
    }
}

/// What a transcription request is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptionPurpose {
    /// Dictation and voice notes: always transcribe, never speech-check.
    Dictation,
    /// Hands-free Voice Chat: drop a take in which nobody spoke.
    Conversation,
}

impl TranscriptionPurpose {
    /// Read the `?purpose=` query value; only exact `conversation` opts in.
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        if raw == Some("conversation") {
            Self::Conversation
        } else {
            Self::Dictation
        }
    }

    /// Whether this take asks transcription to check that somebody spoke.
    #[must_use]
    pub const fn hands_free(self) -> bool {
        matches!(self, Self::Conversation)
    }
}

/// The speech detector's answer for one hands-free take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechCheck {
    /// Somebody spoke; keep the take.
    Spoke,
    /// Nobody spoke; drop a hands-free take before transcription.
    NoSpeech,
    /// The detector is missing, failed, or is unsure; keep the take.
    Unknown,
}

impl SpeechCheck {
    /// Convert the detector's `Option<bool>` answer; `None` is unknown.
    #[must_use]
    pub const fn from_detector(answer: Option<bool>) -> Self {
        match answer {
            Some(true) => Self::Spoke,
            Some(false) => Self::NoSpeech,
            None => Self::Unknown,
        }
    }

    /// JSON value for the response's `speech` field (`null` when unknown).
    #[must_use]
    pub const fn json_value(self) -> Value {
        match self {
            Self::Spoke => Value::Bool(true),
            Self::NoSpeech => Value::Bool(false),
            Self::Unknown => Value::Null,
        }
    }
}

/// JSON body returned by `POST /api/audio/speech-check`.
#[must_use]
pub fn speech_check_response(check: SpeechCheck) -> Value {
    json!({ "ok": true, "speech": check.json_value() })
}

/// Raw speech-to-text result reported by the media layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptionResult {
    /// Whether transcription completed.
    pub success: bool,
    /// Transcript text, untrimmed.
    pub transcript: String,
    /// Provider name, when reported.
    pub provider: Option<String>,
    /// Error text when `success` is false.
    pub error: Option<String>,
}

/// HTTP result of `POST /api/audio/transcribe`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscribeResponse {
    /// HTTP 200 with the trimmed transcript (empty when nobody spoke).
    Ok {
        /// Trimmed transcript text.
        transcript: String,
        /// Provider name, when reported.
        provider: Option<String>,
    },
    /// HTTP 400 with a credential-redacted error detail.
    Error {
        /// Redacted client-facing detail.
        detail: String,
    },
}

impl TranscribeResponse {
    /// HTTP status code for this response.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        match self {
            Self::Ok { .. } => 200,
            Self::Error { .. } => 400,
        }
    }

    /// JSON body for this response.
    #[must_use]
    pub fn json(&self) -> Value {
        match self {
            Self::Ok {
                transcript,
                provider,
            } => json!({
                "ok": true,
                "transcript": transcript,
                "provider": provider,
            }),
            Self::Error { detail } => json!({ "detail": detail }),
        }
    }
}

/// Map one media-layer transcription result to the HTTP response.
#[must_use]
pub fn transcribe_response(result: TranscriptionResult) -> TranscribeResponse {
    if !result.success {
        let error = result
            .error
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| "Transcription failed".to_owned());
        if error.to_ascii_lowercase().contains("empty transcript") {
            return TranscribeResponse::Ok {
                transcript: String::new(),
                provider: result.provider,
            };
        }
        return TranscribeResponse::Error {
            detail: Redactor::redact_text(&error, None),
        };
    }
    TranscribeResponse::Ok {
        transcript: result.transcript.trim().to_owned(),
        provider: result.provider,
    }
}

/// Apply the hands-free speech check before a provider transcription.
///
/// A conversation take in which the detector finds no speech returns an empty
/// transcript without invoking `provider`. Unknown detector answers and every
/// dictation or voice-note take pass through to transcription.
#[must_use]
pub fn speech_checked_transcription(
    purpose: TranscriptionPurpose,
    speech: SpeechCheck,
    provider: impl FnOnce() -> TranscriptionResult,
) -> TranscribeResponse {
    if purpose.hands_free() && speech == SpeechCheck::NoSpeech {
        return TranscribeResponse::Ok {
            transcript: String::new(),
            provider: None,
        };
    }
    transcribe_response(provider())
}

/// Live-stream capture state for `WS /api/audio/transcribe-stream`.
///
/// Only a hands-free conversation stream that is not a preview keeps its PCM
/// for the speech check. A manual end (`sent` beside `eos`) and any stream
/// longer than [`MAX_CHECKED_STREAM_SECONDS`] disable the check so the user's
/// words are never dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamCapture {
    purpose: TranscriptionPurpose,
    preview: bool,
    sample_rate: u32,
    input_rate_set: bool,
    heard: Option<Vec<u8>>,
    ended: bool,
}

impl StreamCapture {
    /// Start capture for one stream connection.
    #[must_use]
    pub fn new(purpose: TranscriptionPurpose, preview: bool) -> Self {
        let heard =
            (purpose == TranscriptionPurpose::Conversation && !preview).then(Vec::<u8>::new);
        Self {
            purpose,
            preview,
            sample_rate: 0,
            input_rate_set: false,
            heard,
            ended: false,
        }
    }

    /// Apply the first client message's `sample_rate` (8000 through 48000 Hz).
    pub fn set_input_rate(&mut self, rate: u32) -> Result<(), String> {
        if !(MIN_STREAM_SAMPLE_RATE..=MAX_STREAM_SAMPLE_RATE).contains(&rate) {
            return Err(format!("unsupported sample_rate {rate}"));
        }
        self.sample_rate = rate;
        self.input_rate_set = true;
        Ok(())
    }

    /// Feed one binary PCM frame into the optional speech-check buffer.
    pub fn push_audio(&mut self, bytes: &[u8]) {
        let Some(heard) = self.heard.as_mut() else {
            return;
        };
        heard.extend_from_slice(bytes);
        let rate = usize::try_from(self.sample_rate).unwrap_or(usize::MAX);
        let limit = usize::try_from(MAX_CHECKED_STREAM_SECONDS)
            .ok()
            .and_then(|seconds| seconds.checked_mul(2))
            .and_then(|bytes_per_second| bytes_per_second.checked_mul(rate));
        if limit.is_none_or(|limit| heard.len() > limit) {
            self.heard = None;
        }
    }

    /// Record end of stream; `sent_by_hand` disables the speech check.
    pub fn end_of_stream(&mut self, sent_by_hand: bool) {
        self.ended = true;
        if sent_by_hand {
            self.heard = None;
        }
    }

    /// Whether the client cleanly ended the stream.
    #[must_use]
    pub const fn ended(&self) -> bool {
        self.ended
    }

    /// Whether this connection is a preview-only stream.
    #[must_use]
    pub const fn is_preview(&self) -> bool {
        self.preview
    }

    /// Purpose this stream was opened with.
    #[must_use]
    pub const fn purpose(&self) -> TranscriptionPurpose {
        self.purpose
    }

    /// Rate accepted from the first client message.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Whether the first client message set a valid sample rate.
    #[must_use]
    pub const fn input_rate_set(&self) -> bool {
        self.input_rate_set
    }

    /// PCM the speech check should inspect, or `None` when this take is not
    /// checked (dictation, preview, manual end, too long, or no audio).
    #[must_use]
    pub fn speech_check_input(&self) -> Option<(&[u8], u32)> {
        self.heard
            .as_deref()
            .filter(|bytes| !bytes.is_empty())
            .map(|pcm| (pcm, self.sample_rate))
    }
}

/// Clear a successful transcript when the hands-free check finished within
/// [`SPEECH_CHECK_GRACE`] and found no speech.
///
/// `check` is `None` when the check is still running, failed, or was not
/// requested; finished words are then kept rather than dropped.
#[must_use]
pub fn apply_speech_check_grace(
    result: TranscriptionResult,
    check: Option<SpeechCheck>,
) -> TranscriptionResult {
    if check == Some(SpeechCheck::NoSpeech) && result.success {
        TranscriptionResult {
            transcript: String::new(),
            ..result
        }
    } else {
        result
    }
}

/// Run the stream finalizer and speech check side by side.
///
/// Once the finalizer returns, the check gets at most [`SPEECH_CHECK_GRACE`]
/// to answer `NoSpeech`. A check still running at the deadline is left behind
/// and cannot cost the user their words.
pub async fn finalize_with_speech_check<F, C>(finalize: F, check: C) -> TranscriptionResult
where
    F: Future<Output = TranscriptionResult> + Send + 'static,
    C: Future<Output = Option<SpeechCheck>> + Send + 'static,
{
    let check_task = tokio::spawn(check);
    let result = finalize.await;
    let verdict = match tokio::time::timeout(SPEECH_CHECK_GRACE, check_task).await {
        Ok(Ok(verdict)) => verdict,
        Ok(Err(_)) | Err(_) => None,
    };
    apply_speech_check_grace(result, verdict)
}

/// Final frame sent on `WS /api/audio/transcribe-stream`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamFinalFrame {
    /// `{"type":"final","transcript":...,"provider":...}`
    Final {
        /// Final transcript text.
        transcript: String,
        /// Provider name, empty when absent.
        provider: String,
    },
    /// `{"type":"error","message":...}` with a redacted message.
    Error {
        /// Redacted client-facing error message.
        message: String,
    },
}

impl StreamFinalFrame {
    /// Build the final frame from a media-layer result.
    #[must_use]
    pub fn from_result(result: &TranscriptionResult) -> Self {
        if result.success {
            Self::Final {
                transcript: result.transcript.clone(),
                provider: result.provider.clone().unwrap_or_default(),
            }
        } else {
            let message = result
                .error
                .clone()
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| "transcription failed".to_owned());
            Self::Error {
                message: Redactor::redact_text(&message, None),
            }
        }
    }

    /// JSON body of this frame.
    #[must_use]
    pub fn json(&self) -> Value {
        match self {
            Self::Final {
                transcript,
                provider,
            } => json!({
                "type": "final",
                "transcript": transcript,
                "provider": provider,
            }),
            Self::Error { message } => json!({
                "type": "error",
                "message": message,
            }),
        }
    }
}

/// Dictation gate timeout for one desktop host.
///
/// A browser-hosted desktop waits for the full gate timeout; the Electron
/// host keeps its shorter answer timeout.
#[must_use]
pub const fn stt_gate_timeout_millis(browser_hosted: bool) -> u64 {
    if browser_hosted {
        STT_GATE_TIMEOUT_MILLIS
    } else {
        STT_ANSWER_TIMEOUT_MILLIS
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::cell::Cell;
    use std::time::Duration;

    use super::*;

    fn encoded(payload: &[u8]) -> String {
        base64::engine::general_purpose::STANDARD.encode(payload)
    }

    fn successful(transcript: &str) -> TranscriptionResult {
        TranscriptionResult {
            success: true,
            transcript: transcript.to_owned(),
            provider: Some("groq".to_owned()),
            error: None,
        }
    }

    #[test]
    fn uploaded_recordings_validate_payload_mime_size_and_extension() {
        let clip = encoded(&[1, 2, 3]);
        let data_url = format!("data:audio/wav;base64,{clip}");
        let recording = posted_recording(Some(data_url.as_str()), None).unwrap();
        assert_eq!(recording.bytes, vec![1, 2, 3]);
        assert_eq!(recording.extension, ".wav");
        assert_eq!(recording.mime_type, "audio/wav");

        // A declared media type overrides the data URL and chooses its suffix.
        let recording =
            posted_recording(Some(data_url.as_str()), Some("audio/ogg; codecs=opus")).unwrap();
        assert_eq!(recording.extension, ".ogg");
        assert_eq!(recording.mime_type, "audio/ogg");

        // Missing header media type falls back to audio/webm; video/webm is accepted.
        let no_header_mime = format!("data:;base64,{clip}");
        let recording = posted_recording(Some(no_header_mime.as_str()), None).unwrap();
        assert_eq!(recording.extension, ".webm");
        let video = format!("data:video/webm;base64,{clip}");
        assert_eq!(
            posted_recording(Some(video.as_str()), None)
                .unwrap()
                .extension,
            ".webm"
        );

        let invalid = posted_recording(Some(clip.as_str()), None).unwrap_err();
        assert_eq!(invalid.status_code(), 400);
        assert_eq!(invalid.detail(), "Invalid audio payload");

        let missing_marker = posted_recording(Some("data:audio/wav,AAAA"), None).unwrap_err();
        assert_eq!(
            missing_marker.detail(),
            "Audio payload must be base64 encoded"
        );

        let not_audio = posted_recording(Some("data:text/plain;base64,AAAA"), None).unwrap_err();
        assert_eq!(not_audio.detail(), "Payload must be an audio recording");

        let bad_base64 = posted_recording(Some("data:audio/wav;base64,@@"), None).unwrap_err();
        assert_eq!(bad_base64.detail(), "Audio payload is not valid base64");

        let empty = posted_recording(Some("data:audio/wav;base64,"), None).unwrap_err();
        assert_eq!(empty.detail(), "Audio recording is empty");

        // The upload bound is enforced independently of the large default cap.
        let exact = format!("data:audio/wav;base64,{}", encoded(&[0, 1, 2]));
        assert!(posted_recording_with_limit(Some(exact.as_str()), None, 3).is_ok());
        let oversized = format!("data:audio/wav;base64,{}", encoded(&[0, 1, 2, 3]));
        let error = posted_recording_with_limit(Some(oversized.as_str()), None, 3).unwrap_err();
        assert_eq!(error.status_code(), 413);
        assert_eq!(error.detail(), "Audio recording is too large");
    }

    #[test]
    fn only_a_hands_free_take_without_speech_is_dropped() {
        let cases = [
            (
                TranscriptionPurpose::Conversation,
                SpeechCheck::NoSpeech,
                false,
                "",
            ),
            (
                TranscriptionPurpose::Conversation,
                SpeechCheck::Spoke,
                true,
                "Subtitles by the example community",
            ),
            (
                TranscriptionPurpose::Conversation,
                SpeechCheck::Unknown,
                true,
                "Subtitles by the example community",
            ),
            (
                TranscriptionPurpose::Dictation,
                SpeechCheck::NoSpeech,
                true,
                "Subtitles by the example community",
            ),
        ];
        for (purpose, speech, provider_called, heard) in cases {
            let calls = Cell::new(false);
            let response = speech_checked_transcription(purpose, speech, || {
                calls.set(true);
                successful("Subtitles by the example community")
            });
            assert_eq!(response.status_code(), 200);
            match response {
                TranscribeResponse::Ok { transcript, .. } => assert_eq!(transcript, heard),
                TranscribeResponse::Error { .. } => panic!("expected a transcript"),
            }
            assert_eq!(calls.get(), provider_called);
        }

        assert_eq!(
            TranscriptionPurpose::parse(Some("conversation")),
            TranscriptionPurpose::Conversation
        );
        assert_eq!(
            TranscriptionPurpose::parse(Some("dictation")),
            TranscriptionPurpose::Dictation
        );
        assert_eq!(
            TranscriptionPurpose::parse(None),
            TranscriptionPurpose::Dictation
        );
        assert!(TranscriptionPurpose::Conversation.hands_free());
        assert!(!TranscriptionPurpose::Dictation.hands_free());
    }

    #[test]
    fn transcription_errors_are_mapped_and_redacted() {
        let empty = transcribe_response(TranscriptionResult {
            success: false,
            transcript: String::new(),
            provider: Some("openai".to_owned()),
            error: Some("Empty transcript returned".to_owned()),
        });
        assert_eq!(empty.status_code(), 200);
        assert_eq!(
            empty.json(),
            json!({ "ok": true, "transcript": "", "provider": "openai" })
        );

        let leaked = "provider rejected sk-abcdefghijklmnop1234567890";
        let failed = transcribe_response(TranscriptionResult {
            success: false,
            transcript: String::new(),
            provider: None,
            error: Some(leaked.to_owned()),
        });
        assert_eq!(failed.status_code(), 400);
        match failed {
            TranscribeResponse::Error { detail } => {
                assert!(!detail.contains("sk-abcdefghijklmnop1234567890"));
                assert!(detail.contains("[REDACTED]"));
            }
            TranscribeResponse::Ok { .. } => panic!("expected an error"),
        }

        let trimmed = transcribe_response(TranscriptionResult {
            success: true,
            transcript: "  hello there  ".to_owned(),
            provider: Some("groq".to_owned()),
            error: None,
        });
        assert_eq!(
            trimmed.json(),
            json!({ "ok": true, "transcript": "hello there", "provider": "groq" })
        );
    }

    #[test]
    fn live_stream_capture_checks_only_hands_free_unended_takes() {
        let mut dictation = StreamCapture::new(TranscriptionPurpose::Dictation, false);
        dictation.set_input_rate(16_000).unwrap();
        dictation.push_audio(&[1, 0]);
        dictation.end_of_stream(false);
        assert_eq!(dictation.speech_check_input(), None);
        assert!(dictation.ended());

        let mut preview = StreamCapture::new(TranscriptionPurpose::Conversation, true);
        preview.set_input_rate(16_000).unwrap();
        preview.push_audio(&[1, 0]);
        preview.end_of_stream(false);
        assert_eq!(preview.speech_check_input(), None);
        assert!(preview.is_preview());

        let mut conversation = StreamCapture::new(TranscriptionPurpose::Conversation, false);
        assert_eq!(
            conversation.set_input_rate(7_999),
            Err("unsupported sample_rate 7999".to_owned())
        );
        assert!(!conversation.input_rate_set());
        conversation.set_input_rate(16_000).unwrap();
        assert!(conversation.input_rate_set());
        conversation.push_audio(&[1, 0, 2, 0]);
        conversation.end_of_stream(false);
        assert_eq!(
            conversation.speech_check_input(),
            Some((&[1_u8, 0, 2, 0][..], 16_000))
        );

        let mut manual = StreamCapture::new(TranscriptionPurpose::Conversation, false);
        manual.set_input_rate(16_000).unwrap();
        manual.push_audio(&[1, 0]);
        manual.end_of_stream(true);
        assert_eq!(manual.speech_check_input(), None);

        let mut too_long = StreamCapture::new(TranscriptionPurpose::Conversation, false);
        too_long.set_input_rate(8_000).unwrap();
        let over = vec![0_u8; 60 * 2 * 8_000 + 2];
        too_long.push_audio(&over);
        assert_eq!(too_long.speech_check_input(), None);
        assert_eq!(too_long.sample_rate(), 8_000);
        assert_eq!(too_long.purpose(), TranscriptionPurpose::Conversation);
    }

    #[tokio::test]
    async fn finished_stream_transcript_waits_at_most_the_grace_for_the_check() {
        let cleared = finalize_with_speech_check(
            async { successful("Subtitles by the example community") },
            async { Some(SpeechCheck::NoSpeech) },
        )
        .await;
        assert_eq!(cleared.transcript, "");

        let kept = finalize_with_speech_check(async { successful("real words") }, async {
            Some(SpeechCheck::Spoke)
        })
        .await;
        assert_eq!(kept.transcript, "real words");

        let unknown = finalize_with_speech_check(async { successful("real words") }, async {
            Some(SpeechCheck::Unknown)
        })
        .await;
        assert_eq!(unknown.transcript, "real words");

        let slow = tokio::time::timeout(
            Duration::from_millis(800),
            finalize_with_speech_check(async { successful("finished words do not wait") }, async {
                tokio::time::sleep(Duration::from_secs(2)).await;
                Some(SpeechCheck::NoSpeech)
            }),
        )
        .await
        .unwrap();
        assert_eq!(slow.transcript, "finished words do not wait");

        assert_eq!(
            apply_speech_check_grace(successful("kept"), None).transcript,
            "kept"
        );
    }

    #[test]
    fn speech_check_and_stream_frames_match_the_client_protocol() {
        assert_eq!(
            speech_check_response(SpeechCheck::from_detector(None)),
            json!({ "ok": true, "speech": null })
        );
        assert_eq!(
            speech_check_response(SpeechCheck::from_detector(Some(false))),
            json!({ "ok": true, "speech": false })
        );
        assert_eq!(
            speech_check_response(SpeechCheck::from_detector(Some(true))),
            json!({ "ok": true, "speech": true })
        );

        let final_frame = StreamFinalFrame::from_result(&successful("hello"));
        assert_eq!(
            final_frame.json(),
            json!({ "type": "final", "transcript": "hello", "provider": "groq" })
        );

        let error_frame = StreamFinalFrame::from_result(&TranscriptionResult {
            success: false,
            transcript: String::new(),
            provider: None,
            error: Some("failed with sk-abcdefghijklmnop1234567890".to_owned()),
        });
        match error_frame {
            StreamFinalFrame::Error { message } => {
                assert!(!message.contains("sk-abcdefghijklmnop1234567890"));
                assert!(message.contains("[REDACTED]"));
            }
            StreamFinalFrame::Final { .. } => panic!("expected an error frame"),
        }
    }

    #[test]
    fn dictation_gate_timeout_matches_the_desktop_host() {
        assert_eq!(stt_gate_timeout_millis(true), 10_000);
        assert_eq!(stt_gate_timeout_millis(false), 3_000);
        assert_eq!(audio_extension_for_mime("audio/mpeg"), ".mp3");
        assert_eq!(audio_extension_for_mime("audio/x-m4a; codecs=aac"), ".m4a");
    }
}
